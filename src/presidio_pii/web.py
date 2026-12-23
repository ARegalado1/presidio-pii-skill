"""Local HTTP servers.

ui:    desktop app (single page) on 127.0.0.1, with idle auto-exit so nothing lingers.
serve: Presidio-REST-compatible endpoints (/analyze, /anonymize, /health) so v1 scripts
       and other agents can use this engine in place of the Docker containers.
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import APP_ID, __version__
from .config import accuracy_mode
from .core import MappingStore, restore, scrub
from .engine import ACCURACY_HEADER, LocalEngine, make_engine
from .errors import BlockedError, PiiError
from .extract import extract_bytes

STATIC = Path(__file__).with_name("static")
MAX_BODY = 40 * 1024 * 1024
LOOPBACK = {"127.0.0.1", "localhost", "[::1]"}


class AppState:
    def __init__(self, cfg: dict, store: MappingStore, engine=None, idle_exit: float = 0):
        self.cfg = cfg
        self.store = store
        self.engine = engine
        self.engine_error: dict | None = None
        self.ready = threading.Event()
        self.idle_exit = idle_exit
        self.last_beat: float | None = None
        self.started = time.time()
        self.servers: list[ThreadingHTTPServer] = []
        self.scrubber = None

    def warm(self, backend: str | None = None):
        def _run():
            try:
                if self.engine is None:
                    self.engine = make_engine(self.cfg, backend)
                self.engine.health()
            except BlockedError as exc:
                self.engine_error = exc.to_dict()
            except Exception as exc:  # pragma: no cover
                self.engine_error = {"error": f"{exc.__class__.__name__}: {exc}"}
            finally:
                self.ready.set()

        threading.Thread(target=_run, daemon=True).start()

    def get_engine(self):
        self.ready.wait(timeout=300)
        if self.engine_error or self.engine is None:
            raise BlockedError((self.engine_error or {}).get("detail", "engine not ready"), extra={"analyzer": "DOWN"})
        return self.engine

    def accuracy(self) -> str:
        """What this server's detection provides; stamped on every response so http clients never downgrade."""
        acc = getattr(self.engine, "accuracy", None) or self.cfg.get("accuracy") or "standard"
        return str(acc).lower()

    def shutdown(self):
        for srv in self.servers:
            threading.Thread(target=srv.shutdown, daemon=True).start()


def _make_handler(state: AppState, mode: str):
    class Handler(BaseHTTPRequestHandler):
        server_version = f"{APP_ID}/{__version__}"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # keep request logs (and anything near PII) out of stderr
            return

        # ---- helpers -------------------------------------------------
        def _host_ok(self) -> bool:
            bound = self.server.server_address[0]
            if bound not in ("127.0.0.1", "::1", "localhost"):
                return True
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0].lower()
            return host in LOOPBACK

        def _send(self, status: int, body: bytes, ctype: str):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(ACCURACY_HEADER, state.accuracy())
            if ctype.startswith("text/html"):
                self.send_header("Content-Security-Policy",
                                 "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
                                 "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, payload):
            self._send(status, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def _body(self) -> dict:
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                raise PiiError("Request too large")
            raw = self.rfile.read(length) if length else b"{}"
            data = json.loads(raw.decode("utf-8") or "{}")
            if not isinstance(data, dict):
                raise PiiError("JSON object expected")
            return data

        # ---- routing -------------------------------------------------
        def do_GET(self):
            if not self._host_ok():
                return self._json(403, {"error": "forbidden host"})
            path = self.path.split("?", 1)[0]
            if path == "/health":
                if "application/json" in (self.headers.get("Accept") or "").lower():
                    return self._json(200, {"status": "up", "app": APP_ID, "version": __version__,
                                            "accuracy": state.accuracy(),
                                            "ready": state.ready.is_set() and not state.engine_error})
                return self._send(200, b"Presidio Analyzer service is up", "text/plain; charset=utf-8")
            if path == "/v2/status" and state.scrubber is not None:
                ready = state.ready.is_set() and not state.engine_error
                return self._json(200 if ready else 503, {**state.scrubber.status(), "accuracy": state.accuracy(),
                                                          "ready": ready, "error": state.engine_error})
            if mode == "ui":
                if path in ("/", "/index.html"):
                    return self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
                if path == "/api/status":
                    return self._json(200, self._status())
                if path == "/api/sessions":
                    return self._json(200, {"sessions": state.store.list()})
            return self._json(404, {"error": "not found"})

        def do_POST(self):
            if not self._host_ok():
                return self._json(403, {"error": "forbidden host"})
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype != "application/json":  # forces a CORS preflight for any cross-site caller
                return self._json(415, {"error": "application/json required"})
            path = self.path.split("?", 1)[0]
            try:
                data = self._body()
                if path == "/analyze":
                    return self._json(200, self._analyze(data))
                if path == "/anonymize":
                    return self._json(200, self._anonymize(data))
                if path == "/v2/scrub" and state.scrubber is not None:
                    texts, found = state.scrubber.scrub_texts(data.get("texts"))
                    return self._json(200, {"texts": texts, "entities": found})
                if path == "/v2/restore" and state.scrubber is not None:
                    texts, n, missing = state.scrubber.restore_texts(data.get("texts"),
                                                                     json_escape=bool(data.get("json_escape")))
                    return self._json(200, {"texts": texts, "replacements": n, "unresolved": missing})
                if mode == "ui":
                    if path == "/api/scrub":
                        result = scrub(data.get("text", ""), state.get_engine(), state.cfg, state.store,
                                       data.get("session_id") or None, include_originals=True)
                        return self._json(200, result)
                    if path == "/api/restore":
                        result = restore(data.get("text", ""), state.store, data.get("session_id", ""),
                                         keep=bool(data.get("keep", True)))
                        return self._json(200, result)
                    if path == "/api/extract":
                        raw = base64.b64decode(data.get("data_b64", ""))
                        return self._json(200, {"text": extract_bytes(data.get("name", "file.txt"), raw)})
                    if path == "/api/forget":
                        sid = data.get("session_id") or ""
                        return self._json(200, {"deleted": bool(sid) and state.store.delete(sid)})
                    if path == "/api/heartbeat":
                        state.last_beat = time.time()
                        return self._json(200, {"ok": True})
                    if path == "/api/quit":
                        self._json(200, {"ok": True})
                        state.shutdown()
                        return None
                return self._json(404, {"error": "not found"})
            except BlockedError as exc:
                return self._json(503, exc.to_dict())
            except PiiError as exc:
                return self._json(400, exc.to_dict())
            except (ValueError, KeyError) as exc:
                return self._json(400, {"error": f"Bad request: {exc}"})

        # ---- endpoint bodies ------------------------------------------
        def _status(self) -> dict:
            engine = state.engine
            return {
                "app": APP_ID, "version": __version__, "ready": state.ready.is_set() and not state.engine_error,
                "loading": not state.ready.is_set(), "error": state.engine_error,
                "engine": engine.describe() if engine else None, "accuracy": state.accuracy(),
                "mapping_dir": str(state.store.dir),
                "ttl_hours": state.cfg.get("mapping_ttl_hours"),
            }

        def _analyze(self, data: dict) -> list:
            engine = state.get_engine()
            text = data.get("text", "")
            if not isinstance(text, str):
                raise PiiError("text must be a string")
            ad_hoc = data.get("ad_hoc_recognizers") or []
            if isinstance(engine, LocalEngine):
                results = engine.analyze(text, ad_hoc)
            else:
                results = engine.analyze(text)
            threshold = float(data.get("score_threshold") or 0)
            wanted = set(data.get("entities") or [])
            return [{**r, "analysis_explanation": None, "recognition_metadata": {}} for r in results
                    if r["score"] >= threshold and (not wanted or r["entity_type"] in wanted)]

        def _anonymize(self, data: dict) -> dict:
            from presidio_anonymizer import AnonymizerEngine
            from presidio_anonymizer.entities import OperatorConfig, RecognizerResult

            results = [RecognizerResult(r["entity_type"], int(r["start"]), int(r["end"]), float(r.get("score", 0)))
                       for r in data.get("analyzer_results", [])]
            operators = {k: OperatorConfig(v.get("type", "replace"), {kk: vv for kk, vv in v.items() if kk != "type"})
                         for k, v in (data.get("anonymizers") or {}).items()}
            out = AnonymizerEngine().anonymize(text=data.get("text", ""), analyzer_results=results, operators=operators or None)
            return {"text": out.text, "items": [{"operator": i.operator, "entity_type": i.entity_type, "start": i.start,
                                                 "end": i.end, "text": i.text} for i in out.items]}

    return Handler


def _instance_status(port: int, path: str, timeout: float = 1.5) -> dict | None:
    """Status JSON of a presidio-pii instance on this port, or None if none is running there."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:  # 503 while warming still means "ours"
        try:
            data = json.loads(exc.read().decode("utf-8"))
        except Exception:
            return None
    except Exception:
        return None
    return data if isinstance(data, dict) and data.get("app") == APP_ID else None


def _existing_instance(port: int) -> bool:
    return _instance_status(port, "/api/status", timeout=1) is not None


def _require_same_accuracy(cfg: dict, status: dict, what: str, port: int) -> None:
    """Reusing a running instance is only safe if it detects with the accuracy asked for."""
    wanted = accuracy_mode(cfg)
    running = status.get("accuracy")
    if running != wanted:
        raise BlockedError(
            f"A presidio-pii {what} is already running on port {port} with accuracy "
            f"{running or 'unknown (older version)'}, but {wanted} was requested. Stop it first "
            f"(Ctrl+C in its terminal, close its window, or end the process; if autostart is on, run "
            f"`presidio-pii autostart disable` too), or use another port.",
            extra={"accuracy": wanted, "running_accuracy": running, "port": port})


def open_window(url: str) -> None:
    """Open as a chromeless app window (Edge/Chrome) when available, else the default browser."""
    candidates = []
    if sys.platform.startswith("win"):
        for base in (os.environ.get("ProgramFiles(x86)"), os.environ.get("ProgramFiles"), os.environ.get("LOCALAPPDATA")):
            if base:
                candidates += [Path(base) / "Microsoft/Edge/Application/msedge.exe",
                               Path(base) / "Google/Chrome/Application/chrome.exe"]
    elif sys.platform == "darwin":
        candidates += [Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
                       Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge")]
    for exe in candidates:
        if exe.is_file():
            try:
                flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                subprocess.Popen([str(exe), f"--app={url}", "--window-size=1320,920"], creationflags=flags,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True)
                return
            except OSError:
                continue
    webbrowser.open(url)


def run_ui(cfg: dict, store: MappingStore, *, port: int = 8765, open_browser: bool = True,
           idle_exit: float = 0, backend: str | None = None, log=print) -> int:
    running = _instance_status(port, "/api/status", timeout=1)
    if running is not None:
        _require_same_accuracy(cfg, running, "app", port)
        log(f"Already running at http://127.0.0.1:{port}/")
        if open_browser:
            open_window(f"http://127.0.0.1:{port}/")
        return 0

    state = AppState(cfg, store, idle_exit=idle_exit)
    server = None
    for candidate in range(port, port + 20):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", candidate), _make_handler(state, "ui"))
            break
        except OSError:
            continue
    if server is None:
        log("No free port found")
        return 1
    server.daemon_threads = True
    state.servers.append(server)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    state.warm(backend)

    if idle_exit:
        def _watch():
            while True:
                time.sleep(5)
                now = time.time()
                if state.last_beat is None and now - state.started > max(600, idle_exit):
                    break  # window never connected
                if state.last_beat is not None and now - state.last_beat > idle_exit:
                    break
            state.shutdown()

        threading.Thread(target=_watch, daemon=True).start()

    log(f"PII Scrubber running at {url}  (Ctrl+C to stop)")
    if open_browser:
        open_window(url)
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def run_serve(cfg: dict, store: MappingStore, *, host: str = "127.0.0.1", analyzer_port: int = 5002,
              anonymizer_port: int = 5001, log=print) -> int:
    state = AppState(cfg, store, engine=LocalEngine(cfg))
    state.warm()
    state.ready.wait()
    if state.engine_error:
        log(json.dumps(state.engine_error))
        return 2
    servers = []
    for port in dict.fromkeys([analyzer_port, anonymizer_port]):
        srv = ThreadingHTTPServer((host, port), _make_handler(state, "serve"))
        srv.daemon_threads = True
        servers.append(srv)
    state.servers.extend(servers)
    for srv in servers[1:]:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    log(f"Presidio-compatible API on {host}: analyzer :{analyzer_port}, anonymizer :{anonymizer_port}  (Ctrl+C to stop)")
    try:
        servers[0].serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        for srv in servers:
            srv.server_close()
    return 0


def gateway_running(port: int) -> bool:
    return _instance_status(port, "/v2/status") is not None


def run_gateway(cfg: dict, store: MappingStore, *, host: str = "127.0.0.1", port: int | None = None,
                proxy_port: int | None = None, log=print) -> int:
    """The always-on local service: Presidio-compatible /analyze, the /v2 scrub/restore API used by the
    Hermes plugin, and (unless proxy_port == 0) the OpenAI/Anthropic-compatible scrubbing proxy.
    One process, one warm engine, one vault."""
    from .service import Scrubber

    gw = cfg.get("gateway") or {}
    port = int(port if port is not None else gw.get("port", 5002))
    proxy_port = int(proxy_port if proxy_port is not None else gw.get("proxy_port", 8787))
    running = _instance_status(port, "/v2/status")
    if running is not None:
        _require_same_accuracy(cfg, running, "gateway", port)
        log(f"presidio-pii gateway already running on {host}:{port}")
        return 0

    state = AppState(cfg, store, engine=LocalEngine(cfg))
    state.scrubber = Scrubber(cfg, state.get_engine)
    try:
        api = ThreadingHTTPServer((host, port), _make_handler(state, "serve"))
    except OSError as exc:
        log(f"Port {port} is busy ({exc}); is Docker Presidio or another service using it?")
        return 1
    api.daemon_threads = True
    state.servers.append(api)

    proxy = None
    if proxy_port:
        from .proxy import make_server as make_proxy

        try:
            proxy = make_proxy(cfg, host=host, port=proxy_port, scrubber=state.scrubber, log=log,
                               engine_status=lambda: (state.ready.is_set() and not state.engine_error,
                                                      state.engine_error))
        except OSError as exc:
            log(f"Proxy port {proxy_port} is busy ({exc}); continuing without the proxy")
        if proxy is not None:
            proxy.daemon_threads = True
            state.servers.append(proxy)
            threading.Thread(target=proxy.serve_forever, kwargs={"poll_interval": 0.5}, daemon=True).start()

    state.warm()
    log(f"presidio-pii gateway {__version__}: API http://{host}:{port}  (/v2/scrub, /v2/restore, /analyze)"
        + (f", proxy http://{host}:{proxy_port}/<openai|anthropic|openrouter|...>/..." if proxy else ""))
    try:
        api.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        for srv in state.servers:
            srv.server_close()
    return 0
