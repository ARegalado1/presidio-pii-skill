"""PII-scrubbing reverse proxy for OpenAI- and Anthropic-compatible clients.

Point any client's base URL at the proxy and prefix the path with an upstream name:

    OpenAI SDK      base_url = http://127.0.0.1:8787/openai/v1
    Anthropic SDK   base_url = http://127.0.0.1:8787/anthropic
    OpenRouter      base_url = http://127.0.0.1:8787/openrouter/v1

POST /<upstream>/<rest> is forwarded to <upstream base>/<rest> (query string kept). JSON request
bodies are scrubbed (user-visible text -> deterministic vault tokens) before anything leaves the
machine; tokens in the reply are restored, including streamed (SSE) replies where a token may be
split across deltas. If detection is unavailable the request is refused with HTTP 503 and the
upstream is never contacted (fail closed).

Stdlib only. Request/response bodies and auth headers are never logged.
"""

from __future__ import annotations

import gzip
import http.client
import ipaddress
import json
import re
import socket
import socketserver
import ssl
import sys
import threading
import time
import urllib.parse
import urllib.request
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable

from . import __version__
from .engine import make_engine
from .errors import BlockedError, PiiError
from .payload import map_strings, transform_request
from .service import MAX_TEXTS, Scrubber

__all__ = ["DEFAULT_UPSTREAMS", "make_server", "run_proxy", "ProxyState", "StreamRestorer", "SSERestorer",
           "restore_obj"]

DEFAULT_UPSTREAMS = {
    "openai": "https://api.openai.com",
    "anthropic": "https://api.anthropic.com",
    "openrouter": "https://openrouter.ai/api",
}
MAX_BODY = 64 * 1024 * 1024
MAX_LINE = 64 * 1024 * 1024
MAX_HOLD = 64  # longest possible token, e.g. "[ FI_PERSONAL_IDENTITY_CODE_7f3a2c91 ]"
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

_REQ_DROP = frozenset({"connection", "keep-alive", "proxy-connection", "te", "trailer", "trailers",
                       "transfer-encoding", "upgrade", "host", "content-length", "accept-encoding", "expect",
                       "http2-settings"})
_RESP_DROP = frozenset({"connection", "keep-alive", "proxy-connection", "te", "trailer", "trailers",
                        "transfer-encoding", "upgrade", "content-length", "date", "server"})

# Response parts that must NOT be restored: clients send them back verbatim and the request
# scrubber skips them (signed thinking, encrypted reasoning, refusals, server-side tool blocks),
# so restoring would put raw PII on the wire next turn (and break signatures).
_SKIP_TYPES = frozenset({"thinking", "redacted_thinking", "reasoning", "refusal", "server_tool_use",
                         "mcp_tool_use", "mcp_list_tools", "mcp_approval_request"})
_SKIP_KEYS = frozenset({"reasoning", "reasoning_content", "reasoning_details", "thinking", "signature",
                        "encrypted_content", "refusal", "citations"})
_ANTHROPIC_EVENTS = frozenset({"message_start", "content_block_start", "content_block_delta",
                               "content_block_stop", "message_delta", "message_stop", "ping", "error"})
_RESPONSES_END = frozenset({"response.completed", "response.incomplete", "response.failed", "response.done"})

_BRACKET_PREFIX = re.compile(r"\[\s*(?:[A-Za-z][A-Za-z0-9_]*\s*)?")
_BARE_TAIL = re.compile(r"(?<![A-Za-z0-9_\[])[A-Z][A-Z0-9_]*(?:_[0-9a-f]{0,8})?\Z")


def _dumps(obj) -> bytes:
    try:
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    except UnicodeEncodeError:  # lone surrogates: fall back to \u escapes (still valid JSON)
        return json.dumps(obj, ensure_ascii=True, separators=(",", ":")).encode("ascii")


def _is_loopback_host(host: str) -> bool:
    h = (host or "").strip().lower().strip("[]")
    if h == "localhost":
        return True
    try:
        return ipaddress.ip_address(h).is_loopback
    except ValueError:
        return False


def _restorable(d: dict) -> bool:
    t = d.get("type")
    if not isinstance(t, str):
        return True
    if t in _SKIP_TYPES:
        return False
    if t.endswith("_tool_result") and t != "tool_result":
        return False
    if t.endswith("_call") and t not in ("function_call", "custom_tool_call"):
        return False
    return True


# ---------------------------------------------------------------------------
# Restoring complete objects (non-streaming bodies, *.done events)
# ---------------------------------------------------------------------------

def _restore_leaf(s: str, restore: Callable[[str], str]) -> str:
    if "_" not in s:
        return s
    if s.lstrip()[:1] in ("{", "["):  # JSON-encoded tool arguments: restore leaves, re-dump
        try:
            parsed = json.loads(s)
        except ValueError:
            parsed = None
        if isinstance(parsed, (dict, list)):
            new = map_strings(parsed, lambda x: _restore_leaf(x, restore))
            return json.dumps(new, ensure_ascii=False) if new != parsed else s
    return restore(s)


def restore_obj(obj, restore: Callable[[str], str]):
    """Copy of a response object with vault tokens restored in every user-visible string leaf."""
    if isinstance(obj, str):
        return _restore_leaf(obj, restore)
    if isinstance(obj, list):
        return [restore_obj(v, restore) for v in obj]
    if isinstance(obj, dict):
        if not _restorable(obj):
            return obj
        out = {}
        for k, v in obj.items():
            if k in _SKIP_KEYS:
                out[k] = v
            elif k == "input" and obj.get("type") == "tool_use":  # Anthropic tool input: every leaf
                out[k] = map_strings(v, lambda x: _restore_leaf(x, restore))
            else:
                out[k] = restore_obj(v, restore)
        return out
    return obj


# ---------------------------------------------------------------------------
# Streaming restore
# ---------------------------------------------------------------------------

def _hold_from(buf: str) -> int:
    """Index from which `buf` might be the beginning of a token that the next delta completes."""
    n = len(buf)
    cut = n
    i = buf.rfind("[", max(0, n - MAX_HOLD))
    if i != -1 and _BRACKET_PREFIX.fullmatch(buf, i):
        cut = i
    m = _BARE_TAIL.search(buf, max(0, n - MAX_HOLD))
    if m and m.start() < cut:
        cut = m.start()
    return cut


class StreamRestorer:
    """Restores tokens in one streamed text field whose deltas may split a token anywhere."""

    def __init__(self, restore: Callable[[str], str], *, family: str = "", meta: dict | None = None):
        self._restore = restore
        self.buf = ""
        self.family = family
        self.meta = meta or {}

    def feed(self, text: str) -> str:
        self.buf += text
        cut = _hold_from(self.buf)
        out, self.buf = self.buf[:cut], self.buf[cut:]
        return self._restore(out) if out else ""

    def flush(self) -> str:
        out, self.buf = self.buf, ""
        return self._restore(out) if out else ""


class SSERestorer:
    """Per-response SSE event rewriter for OpenAI Chat, OpenAI Responses and Anthropic Messages."""

    def __init__(self, restore_plain: Callable[[str], str], restore_json: Callable[[str], str]):
        self._plain, self._json = restore_plain, restore_json
        self._fields: dict[tuple, StreamRestorer] = {}
        self._chat_template: dict | None = None
        self._seq_offset = 0
        self._emitted_seq: int | None = None

    # ---- public --------------------------------------------------------
    def process(self, lines: list[bytes]) -> bytes:
        raw = b"".join(lines)
        data_vals = []
        for line in lines:
            s = line.rstrip(b"\r\n")
            if s.startswith(b"data:"):
                v = s[5:]
                data_vals.append(v[1:] if v.startswith(b" ") else v)
        if not data_vals:
            return raw
        data = b"\n".join(data_vals)
        if data.strip() == b"[DONE]":
            return self.finish() + raw
        try:
            obj = json.loads(data)
        except ValueError:
            return raw
        if not isinstance(obj, dict):
            return raw
        pre, changed = self._dispatch(obj)
        head = b"".join(p for p in pre if p)
        if not changed:
            return head + raw
        out, wrote = [], False
        for line in lines:
            if line.rstrip(b"\r\n").startswith(b"data:"):
                if not wrote:
                    out.append(b"data: " + _dumps(obj) + b"\n")
                    wrote = True
                continue
            out.append(line)
        return head + b"".join(out)

    def finish(self) -> bytes:
        """Flush every held buffer as synthetic delta events (end of stream)."""
        out = []
        for key in list(self._fields):
            f = self._fields.pop(key)
            text = f.flush()
            if text:
                out.append(self._synthetic(key, f, text))
        return b"".join(out)

    # ---- helpers -------------------------------------------------------
    def _field(self, key: tuple, json_mode: bool, family: str, meta: dict | None = None) -> StreamRestorer:
        f = self._fields.get(key)
        if f is None:
            f = self._fields[key] = StreamRestorer(self._json if json_mode else self._plain, family=family, meta=meta)
        return f

    def _flush_key(self, key: tuple) -> bytes:
        f = self._fields.pop(key, None)
        if f is None:
            return b""
        text = f.flush()
        return self._synthetic(key, f, text) if text else b""

    def _generic(self, obj: dict) -> bool:
        t = obj.get("type")
        if isinstance(t, str) and any(w in t for w in ("reasoning", "thinking", "refusal")):
            return False
        new = restore_obj(obj, self._plain)
        if new != obj:
            obj.clear()
            obj.update(new)
            return True
        return False

    def _synthetic(self, key: tuple, f: StreamRestorer, text: str) -> bytes:
        if f.family == "chat":
            _, idx, kind, *rest = key
            delta = {"content": text} if kind == "content" else \
                {"tool_calls": [{"index": rest[0], "function": {"arguments": text}}]}
            ev = dict(self._chat_template or {"object": "chat.completion.chunk"})
            ev["choices"] = [{"index": idx, "delta": delta, "finish_reason": None}]
            return b"data: " + _dumps(ev) + b"\n\n"
        if f.family == "anth":
            ev = {"type": "content_block_delta", "index": key[1],
                  "delta": {"type": f.meta["dtype"], f.meta["field"]: text}}
            return b"event: content_block_delta\ndata: " + _dumps(ev) + b"\n\n"
        ev = dict(f.meta.get("template") or {})
        ev["delta"] = text
        if "logprobs" in ev:
            ev["logprobs"] = []
        ev.pop("sequence_number", None)
        if self._emitted_seq is not None:
            self._seq_offset += 1
            self._emitted_seq += 1
            ev["sequence_number"] = self._emitted_seq
        return b"event: " + str(ev.get("type", "")).encode("utf-8") + b"\ndata: " + _dumps(ev) + b"\n\n"

    def _dispatch(self, obj: dict) -> tuple[list[bytes], bool]:
        if isinstance(obj.get("choices"), list):
            return self._chat(obj)
        t = obj.get("type")
        if isinstance(t, str):
            if t.startswith("response."):
                return self._responses(obj, t)
            if t in _ANTHROPIC_EVENTS:
                return self._anthropic(obj, t)
        return [], self._generic(obj)

    # ---- OpenAI Chat Completions ---------------------------------------
    def _chat(self, obj: dict) -> tuple[list[bytes], bool]:
        self._chat_template = {k: v for k, v in obj.items() if k not in ("choices", "usage")}
        pre: list[bytes] = []
        changed = False
        for ch in obj["choices"]:
            if not isinstance(ch, dict):
                continue
            idx = ch.get("index", 0)
            delta = ch.get("delta") if isinstance(ch.get("delta"), dict) else None
            slots = []
            if delta is not None:
                if isinstance(delta.get("content"), str):
                    slots.append((("chat", idx, "content"), delta, "content", False))
                for tc in delta.get("tool_calls") or []:
                    fn = tc.get("function") if isinstance(tc, dict) else None
                    if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                        slots.append((("chat", idx, "tool", tc.get("index", 0)), fn, "arguments", True))
            finish = ch.get("finish_reason") is not None
            keys = {s[0] for s in slots}
            if slots or finish:  # another field of this choice ended (or the choice did): flush it first
                for key in [k for k in self._fields if k[:2] == ("chat", idx) and k not in keys]:
                    pre.append(self._flush_key(key))
            for key, container, field, json_mode in slots:
                f = self._field(key, json_mode, "chat")
                new = f.feed(container[field])
                if finish:
                    new += f.flush()
                    self._fields.pop(key, None)
                if new != container[field]:
                    container[field] = new
                    changed = True
            if delta is None and isinstance(ch.get("message"), dict):  # non-standard full message chunk
                changed = self._generic(ch) or changed
        return pre, changed

    # ---- Anthropic Messages --------------------------------------------
    def _anthropic(self, obj: dict, t: str) -> tuple[list[bytes], bool]:
        if t == "content_block_delta":
            d = obj.get("delta")
            if not isinstance(d, dict):
                return [], False
            spec = {"text_delta": ("text", False), "input_json_delta": ("partial_json", True)}.get(d.get("type"))
            if not spec or not isinstance(d.get(spec[0]), str):
                return [], False  # thinking / signature / citations deltas pass through untouched
            field, json_mode = spec
            f = self._field(("anth", obj.get("index", 0)), json_mode, "anth", {"dtype": d["type"], "field": field})
            new = f.feed(d[field])
            if new != d[field]:
                d[field] = new
                return [], True
            return [], False
        if t == "content_block_stop":
            return [self._flush_key(("anth", obj.get("index", 0)))], False
        if t == "message_stop":
            return [self.finish()], False
        return [], self._generic(obj)

    # ---- OpenAI Responses ----------------------------------------------
    def _responses(self, obj: dict, t: str) -> tuple[list[bytes], bool]:
        pre: list[bytes] = []
        changed = False
        seq = obj.get("sequence_number")
        has_seq = isinstance(seq, int) and not isinstance(seq, bool)
        delta_kinds = {"response.output_text.delta": ("text", False),
                       "response.function_call_arguments.delta": ("args", True),
                       "response.custom_tool_call_input.delta": ("custom", False)}
        done_kinds = {"response.output_text.done": "text", "response.function_call_arguments.done": "args",
                      "response.custom_tool_call_input.done": "custom"}

        def key_for(kind):
            item = obj.get("item_id", obj.get("output_index"))
            return ("resp", kind, item, obj.get("content_index", 0) if kind == "text" else 0)

        if t in delta_kinds:
            kind, json_mode = delta_kinds[t]
            if isinstance(obj.get("delta"), str):
                template = {k: v for k, v in obj.items() if k != "delta"}
                f = self._field(key_for(kind), json_mode, "resp", {"template": template})
                new = f.feed(obj["delta"])
                if new != obj["delta"]:
                    obj["delta"] = new
                    changed = True
        elif t in done_kinds:
            pre.append(self._flush_key(key_for(done_kinds[t])))
            changed = self._generic(obj)
        elif t in _RESPONSES_END:
            pre.append(self.finish())
            changed = self._generic(obj)
        else:
            changed = self._generic(obj)
        if has_seq:
            new_seq = seq + self._seq_offset
            if new_seq != obj.get("sequence_number"):
                obj["sequence_number"] = new_seq
                changed = True
            self._emitted_seq = new_seq
        return pre, changed


# ---------------------------------------------------------------------------
# Server state
# ---------------------------------------------------------------------------

class _Blocked(Exception):
    def __init__(self, err: BlockedError):
        super().__init__(err.message)
        self.err = err


class _HttpError(Exception):
    def __init__(self, status: int, etype: str, message: str):
        super().__init__(message)
        self.status, self.etype, self.message = status, etype, message


class _ClientGone(Exception):
    pass


class ProxyState:
    def __init__(self, cfg: dict, *, engine=None, vault=None, upstreams: dict | None = None,
                 scrubber: Scrubber | None = None, log: Callable[[str], None] | None = None,
                 engine_status: Callable[[], tuple[bool, dict | None]] | None = None):
        gw = cfg.get("gateway") or {}
        self.engine_status = engine_status  # shared engine (gateway mode): () -> (ready, error)
        self.cfg = cfg
        self.log = log or (lambda *_a, **_k: None)
        self.engine = engine
        self.engine_error: dict | None = None
        self._engine_lock = threading.Lock()
        self.owns_engine = scrubber is None
        if scrubber is None:
            scrubber = Scrubber(cfg, self.get_engine, vault)
        self.scrubber = scrubber
        self.engine_ready = False
        if upstreams is None:
            upstreams = {**DEFAULT_UPSTREAMS, **(gw.get("upstreams") or {})}
        self.upstreams: dict[str, str] = {}
        for name, url in upstreams.items():
            parts = urllib.parse.urlsplit(str(url))
            if not NAME_RE.match(str(name)) or parts.scheme not in ("http", "https") or not parts.hostname:
                raise PiiError(f"Invalid upstream {name!r} -> {url!r} (need name=[A-Za-z0-9._-], http(s) URL)")
            self.upstreams[str(name)] = str(url).rstrip("/")
        self.include_system = bool(gw.get("include_system", True))
        self.timeout = float(gw.get("upstream_timeout", 600))
        self.block_non_json = bool(gw.get("block_non_json", False))
        self.allowed_origins = {str(o).rstrip("/").lower() for o in gw.get("allowed_origins") or []}
        self.loopback_only = True
        self.ssl_context = ssl.create_default_context()

    @property
    def vault(self):
        return self.scrubber.vault

    # ---- engine ----------------------------------------------------------
    def get_engine(self):
        with self._engine_lock:
            if self.engine is None:
                try:
                    self.engine = make_engine(self.cfg)
                except BlockedError:
                    raise
                except Exception as exc:
                    raise BlockedError(f"Detection engine could not be created: {exc.__class__.__name__}: {exc}") from exc
            return self.engine

    def warm(self) -> threading.Thread | None:
        if not self.owns_engine:
            return None

        def _run():
            try:
                eng = self.get_engine()
                load = getattr(eng, "load", None)
                if callable(load):
                    load()
                else:
                    eng.analyze("Warm-up check.")
                self.engine_ready, self.engine_error = True, None
                self.log(f"[pii-proxy] detection engine ready ({getattr(eng, 'describe', lambda: 'custom')()})")
            except Exception as exc:
                self.engine_error = exc.to_dict() if isinstance(exc, PiiError) else {"error": exc.__class__.__name__}
                self.log("[pii-proxy] WARNING: detection engine unavailable; requests are blocked (503) until it recovers")

        t = threading.Thread(target=_run, name="pii-proxy-warm", daemon=True)
        t.start()
        return t

    # ---- scrub / restore -------------------------------------------------
    def _scrub_batch(self, texts: list[str]) -> tuple[list[str], int]:
        out, found = [], 0
        for i in range(0, len(texts), MAX_TEXTS):
            part, n = self.scrubber.scrub_texts(texts[i:i + MAX_TEXTS])
            out.extend(part)
            found += n
        return out, found

    def scrub_request(self, data: dict) -> tuple[bool, int, int]:
        """Scrub a request dict in place. Returns (changed, entities_found, binary_parts_unscrubbed)."""
        stats = {"changed": False, "found": 0}

        def batch(texts: list[str]) -> list[str]:
            out, found = self._scrub_batch(texts)
            stats["found"] += found
            if out != texts:
                stats["changed"] = True
            return out

        _, _, n_binary = transform_request(data, batch, include_system=self.include_system)
        # Shapes payload.py does not cover: legacy completions `prompt`, embeddings `input: [str, ...]`.
        for key in ("prompt", "input"):
            value = data.get(key)
            if key == "prompt" and isinstance(value, str) and value.strip():
                data[key] = batch([value])[0]
            elif isinstance(value, list) and value and all(isinstance(v, str) for v in value):
                data[key] = batch(value)
        self.engine_ready, self.engine_error = True, None
        return stats["changed"], stats["found"], n_binary

    def restore_text(self, text: str, json_escape: bool = False) -> str:
        if not text or "_" not in text:
            return text
        return self.scrubber.restore_texts([text], json_escape=json_escape)[0][0]

    def restore_plain(self, text: str) -> str:
        return self.restore_text(text, False)

    def restore_json(self, text: str) -> str:
        return self.restore_text(text, True)

    # ---- upstream connection ----------------------------------------------
    def open_connection(self, url: urllib.parse.SplitResult) -> http.client.HTTPConnection:
        https = url.scheme == "https"
        host, port = url.hostname, url.port or (443 if https else 80)
        proxy = None
        if not _is_loopback_host(host):
            env = urllib.request.getproxies_environment()
            if env.get(url.scheme) and not urllib.request.proxy_bypass_environment(host):
                proxy = urllib.parse.urlsplit(env[url.scheme] if "://" in env[url.scheme] else "http://" + env[url.scheme])
        if proxy is None:
            if https:
                return http.client.HTTPSConnection(host, port, timeout=self.timeout, context=self.ssl_context)
            return http.client.HTTPConnection(host, port, timeout=self.timeout)
        tunnel_headers = {}
        if proxy.username:
            import base64
            cred = f"{urllib.parse.unquote(proxy.username)}:{urllib.parse.unquote(proxy.password or '')}"
            tunnel_headers["Proxy-Authorization"] = "Basic " + base64.b64encode(cred.encode()).decode()
        cls = http.client.HTTPSConnection if https else http.client.HTTPConnection
        kwargs = {"context": self.ssl_context} if https else {}
        conn = cls(proxy.hostname, proxy.port or 8080, timeout=self.timeout, **kwargs)
        conn.set_tunnel(host, port, headers=tunnel_headers)
        return conn


def _blocked_payload(err: BlockedError) -> dict:
    info = err.to_dict()
    message = f"{info.get('error')} {info.get('message')} Detail: {info.get('detail')}"
    return {"type": "error",
            "error": {"type": "pii_protection_unavailable", "code": "pii_protection_unavailable",
                      "message": message, "param": None},
            "blocked": info}


def _decode(raw: bytes, encoding: str) -> bytes | None:
    enc = (encoding or "identity").strip().lower()
    if enc in ("", "identity"):
        return raw
    try:
        if enc in ("gzip", "x-gzip"):
            return gzip.decompress(raw)
        if enc == "deflate":
            try:
                return zlib.decompress(raw)
            except zlib.error:
                return zlib.decompress(raw, -zlib.MAX_WBITS)
    except (OSError, zlib.error, EOFError):
        return None
    return None


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------

class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = f"presidio-pii-proxy/{__version__}"
    sys_version = ""

    def log_message(self, format, *args):  # noqa: A002 - never log request lines near PII
        return

    def do_GET(self):
        self._handle()

    do_POST = do_PUT = do_PATCH = do_DELETE = do_HEAD = do_OPTIONS = do_GET

    # ---- small helpers -----------------------------------------------------
    @property
    def state(self) -> ProxyState:
        return self.server.state  # type: ignore[attr-defined]

    def _host_ok(self) -> bool:
        if not self.state.loopback_only:
            return True
        host = (self.headers.get("Host") or "").strip()
        if not host:
            return False
        if host.startswith("["):
            host = host[1:host.find("]")] if "]" in host else host
        elif host.count(":") == 1:
            host = host.rsplit(":", 1)[0]
        return _is_loopback_host(host)

    def _origin_ok(self) -> bool:
        origin = self.headers.get("Origin")
        if origin is None:
            return True
        o = origin.strip().rstrip("/").lower()
        if o in self.state.allowed_origins:
            return True
        try:
            return o != "null" and _is_loopback_host(urllib.parse.urlsplit(o).hostname or "")
        except ValueError:
            return False

    def _send_json(self, status: int, payload, *, close: bool = False, headers=()) -> int:
        body = _dumps(payload)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in headers:
            self.send_header(k, v)
        if close:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)
        return status

    def _drain(self):
        """Consume an unread request body so closing the socket doesn't reset it (WinError 10053)."""
        try:
            self._read_body()
        except (_HttpError, OSError, ValueError):
            pass

    def _error(self, status: int, etype: str, message: str, *, close: bool = True, drain: bool = False) -> int:
        if drain:
            self._drain()
        return self._send_json(status, {"type": "error", "error": {"type": etype, "code": etype, "message": message,
                                                                    "param": None}}, close=close)

    def _read_body(self) -> bytes | None:
        te = (self.headers.get("Transfer-Encoding") or "").lower()
        if "chunked" in te:
            data = bytearray()
            while True:
                line = self.rfile.readline(65537)
                try:
                    size = int(line.split(b";", 1)[0].strip(), 16)
                except ValueError:
                    raise _HttpError(400, "invalid_request_error", "Malformed chunked request body") from None
                if size == 0:
                    while self.rfile.readline(65537) not in (b"\r\n", b"\n", b""):
                        pass
                    return bytes(data)
                if len(data) + size > MAX_BODY:
                    raise _HttpError(413, "request_too_large", "Request body too large")
                data += self.rfile.read(size)
                self.rfile.readline(65537)
        length = self.headers.get("Content-Length")
        if length is None:
            return None
        try:
            n = int(length)
        except ValueError:
            raise _HttpError(400, "invalid_request_error", "Bad Content-Length") from None
        if n < 0 or n > MAX_BODY:
            raise _HttpError(413, "request_too_large", "Request body too large")
        return self.rfile.read(n) if n else b""

    def _forward_headers(self, drop_content_encoding: bool) -> list[tuple[str, str]]:
        conn_tokens = {t.strip().lower() for t in (self.headers.get("Connection") or "").split(",") if t.strip()}
        out = []
        for k, v in self.headers.items():
            lk = k.lower()
            if lk in _REQ_DROP or lk.startswith("proxy-") or lk in conn_tokens:
                continue
            if drop_content_encoding and lk == "content-encoding":
                continue
            out.append((k, v))
        out.append(("Accept-Encoding", "identity"))
        return out

    # ---- main --------------------------------------------------------------
    def _handle(self):
        state = self.state
        t0 = time.monotonic()
        method = self.command
        status, label, found = 0, "-", 0
        try:
            if not self._host_ok():
                status = self._error(403, "forbidden_host", "Host must be a loopback name (DNS-rebinding protection).",
                                     drain=True)
                return
            if not self._origin_ok():
                status = self._error(403, "forbidden_origin", "Cross-origin browser requests are not allowed.", drain=True)
                return
            if not self.path.startswith("/"):
                status = self._error(400, "invalid_request_error", "Reverse proxy only: use /<upstream>/<path>.",
                                     drain=True)
                return
            path, _, query = self.path.partition("?")
            if path.rstrip("/") in ("/health", "/healthz") and method in ("GET", "HEAD"):
                label = "/health"
                status = self._health()
                return
            parts = path.split("/", 2)
            name = parts[1] if len(parts) > 1 else ""
            rest = parts[2] if len(parts) > 2 else ""
            base = state.upstreams.get(name)
            if not base:
                status = self._error(404, "not_found_error",
                                     f"Unknown upstream. Use /<upstream>/..., one of: {', '.join(sorted(state.upstreams))}",
                                     drain=True)
                return
            label = f"/{name}/{rest}"
            body = self._read_body()
            body, found, drop_ce = self._scrub(method, body)
            target = urllib.parse.urlsplit(base + "/" + rest + ("?" + query if query else ""))
            status = self._proxy(method, target, body, self._forward_headers(drop_ce), found)
        except _Blocked as exc:
            status = self._send_json(503, _blocked_payload(exc.err), headers=[("x-should-retry", "false")])
        except _HttpError as exc:
            status = self._error(exc.status, exc.etype, exc.message)
        except _ClientGone:
            self.close_connection = True
            status = status or 499
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True
            status = status or 499
        finally:
            ms = int((time.monotonic() - t0) * 1000)
            state.log(f"[pii-proxy] {method} {label} -> {status} pii={found} {ms}ms")

    def _health(self) -> int:
        st = self.state
        ready, error = st.engine_ready, st.engine_error
        if st.engine_status is not None:
            ready, error = st.engine_status()
        engine = "ready" if ready else ("unavailable" if error else "loading")
        if not st.owns_engine and st.engine_status is None and not ready:
            engine = "external"
        payload = {"status": "ok", "version": __version__, "engine": engine, "engine_ready": ready,
                   "upstreams": sorted(st.upstreams), "include_system": st.include_system}
        if error:
            payload["engine_error"] = error
        return self._send_json(200, payload)

    def _scrub(self, method: str, body: bytes | None) -> tuple[bytes | None, int, bool]:
        if method != "POST" or not body:
            return body, 0, False
        ctype = (self.headers.get("Content-Type") or "").lower()
        cenc = (self.headers.get("Content-Encoding") or "identity").strip().lower()
        decoded = _decode(body, cenc)
        if decoded is None:
            raise _HttpError(415, "unsupported_content_encoding",
                             f"Cannot inspect a '{cenc}' request body for PII; send it uncompressed.")
        looks_json = "json" in ctype or decoded.lstrip()[:1] == b"{"
        if not looks_json:
            if self.state.block_non_json:
                raise _HttpError(415, "pii_unscrubbable_body", "Non-JSON request bodies are blocked by gateway config.")
            return body, 0, False
        try:
            data = json.loads(decoded)
        except ValueError:
            if "json" in ctype:
                raise _HttpError(400, "invalid_request_error", "Request body is not valid JSON.") from None
            return body, 0, False
        if not isinstance(data, dict):
            return body, 0, False
        try:
            changed, found, n_binary = self.state.scrub_request(data)
        except BlockedError as exc:
            raise _Blocked(exc) from None
        except Exception as exc:  # anything else: fail closed, never send unscrubbed
            raise _Blocked(BlockedError(f"PII scrubbing failed ({exc.__class__.__name__}); request withheld.")) from None
        if n_binary:
            self.state.log(f"[pii-proxy] note: {n_binary} image/file part(s) forwarded without scrubbing")
        if not changed and cenc in ("", "identity"):
            return body, found, False
        return _dumps(data) if changed else decoded, found, cenc not in ("", "identity")

    def _proxy(self, method: str, url: urllib.parse.SplitResult, body: bytes | None,
               headers: list[tuple[str, str]], found: int) -> int:
        state = self.state
        conn = state.open_connection(url)
        try:
            path = (url.path or "/") + ("?" + url.query if url.query else "")
            try:
                conn.putrequest(method, path, skip_accept_encoding=True)
                for k, v in headers:
                    conn.putheader(k, v)
                if body is not None or method in ("POST", "PUT", "PATCH"):
                    conn.putheader("Content-Length", str(len(body or b"")))
                conn.endheaders(body or None)
                resp = conn.getresponse()
            except (OSError, http.client.HTTPException) as exc:
                return self._error(502, "upstream_unreachable",
                                   f"Could not reach upstream {url.hostname}: {exc.__class__.__name__}: {exc}")
            try:
                return self._relay(method, resp, found)
            finally:
                resp.close()
        finally:
            conn.close()

    def _relay(self, method: str, resp: http.client.HTTPResponse, found: int) -> int:
        state = self.state
        status = resp.status
        ctype = (resp.getheader("Content-Type") or "").lower()
        cenc = (resp.getheader("Content-Encoding") or "identity").strip().lower()
        headers = [(k, v) for k, v in resp.getheaders() if k.lower() not in _RESP_DROP]
        extra = [("X-PII-Scrubbed", str(found))]

        if method == "HEAD" or status in (204, 304) or 100 <= status < 200:
            self.send_response(status, resp.reason)
            for k, v in headers + extra:
                self.send_header(k, v)
            if method == "HEAD" and resp.getheader("Content-Length") is not None:
                self.send_header("Content-Length", resp.getheader("Content-Length"))
            elif status not in (204, 304) and not 100 <= status < 200:
                self.send_header("Content-Length", "0")
            self.end_headers()
            return status

        if "text/event-stream" in ctype and cenc in ("", "identity"):
            return self._relay_sse(resp, headers + extra)

        if "json" in ctype or ctype.startswith("text/"):
            raw = resp.read()
            data = _decode(raw, cenc)
            out, drop_ce = raw, False
            if data is not None:
                new = self._restore_body(data, ctype)
                if new is not data or cenc not in ("", "identity"):
                    out, drop_ce = new, cenc not in ("", "identity")
            self.send_response(status, resp.reason)
            for k, v in headers + extra:
                if drop_ce and k.lower() == "content-encoding":
                    continue
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)
            return status

        # Anything else (audio, files): stream through untouched.
        length = resp.getheader("Content-Length")
        chunked = length is None and self.request_version != "HTTP/1.0"
        self.send_response(status, resp.reason)
        for k, v in headers + extra:
            self.send_header(k, v)
        if length is not None:
            self.send_header("Content-Length", length)
        elif chunked:
            self.send_header("Transfer-Encoding", "chunked")
        else:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        write = self._writer(chunked)
        reader = getattr(resp, "read1", resp.read)
        while True:
            block = reader(65536)
            if not block:
                break
            write(block)
        if chunked:
            write(None)
        return status

    def _restore_body(self, data: bytes, ctype: str) -> bytes:
        state = self.state
        if "json" in ctype:
            try:
                obj = json.loads(data)
            except ValueError:
                obj = None
            if obj is not None:
                new = restore_obj(obj, state.restore_plain)
                return _dumps(new) if new != obj else data
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            return data
        new_text = state.restore_plain(text)
        return new_text.encode("utf-8", "surrogatepass") if new_text != text else data

    def _writer(self, chunked: bool):
        def write(data: bytes | None):
            try:
                if data is None:
                    self.wfile.write(b"0\r\n\r\n")
                elif data:
                    self.wfile.write(b"%X\r\n%s\r\n" % (len(data), data) if chunked else data)
                else:
                    return
                self.wfile.flush()
            except OSError as exc:
                raise _ClientGone() from exc
        return write

    def _relay_sse(self, resp: http.client.HTTPResponse, headers: list[tuple[str, str]]) -> int:
        state = self.state
        chunked = self.request_version != "HTTP/1.0"
        self.send_response(resp.status, resp.reason)
        for k, v in headers:
            self.send_header(k, v)
        if chunked:
            self.send_header("Transfer-Encoding", "chunked")
        else:
            self.send_header("Connection", "close")
            self.close_connection = True
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        write = self._writer(chunked)
        sse = SSERestorer(state.restore_plain, state.restore_json)
        event: list[bytes] = []
        try:
            while True:
                line = resp.readline(MAX_LINE)
                if not line:
                    break
                event.append(line)
                if line in (b"\n", b"\r\n"):
                    write(sse.process(event))
                    event = []
        except (OSError, http.client.HTTPException):
            pass  # upstream dropped mid-stream: flush what we hold and end cleanly
        if event:
            write(sse.process(event))
        write(sse.finish())
        if chunked:
            write(None)
        return resp.status


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------

class _ProxyServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = not sys.platform.startswith("win")  # on Windows SO_REUSEADDR allows port hijacking

    def server_bind(self):
        if sys.platform.startswith("win") and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        socketserver.TCPServer.server_bind(self)  # skip HTTPServer's slow getfqdn()
        host, port = self.server_address[:2]
        self.server_name, self.server_port = str(host), port

    def handle_error(self, request, client_address):
        """Clients dropping keep-alive sockets is normal; never dump tracebacks (they may hold request data)."""
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionError, TimeoutError, socket.timeout)):
            return
        state = getattr(self, "state", None)
        if state is not None:
            state.log(f"[pii-proxy] internal error: {exc.__class__.__name__}")


class _ProxyServer6(_ProxyServer):
    address_family = socket.AF_INET6


def make_server(cfg: dict, *, host: str = "127.0.0.1", port: int = 8787, engine=None, vault=None,
                upstreams: dict | None = None, scrubber: Scrubber | None = None,
                log: Callable[[str], None] | None = None,
                engine_status: Callable[[], tuple[bool, dict | None]] | None = None) -> ThreadingHTTPServer:
    """Build (but do not start) the proxy server. `server.state` holds the ProxyState.

    upstreams=None -> DEFAULT_UPSTREAMS merged with cfg['gateway']['upstreams']; an explicit dict is used as-is.
    scrubber given -> share its engine/vault/cache (engine and vault args are then ignored).
    """
    state = ProxyState(cfg, engine=engine, vault=vault, upstreams=upstreams, scrubber=scrubber, log=log,
                       engine_status=engine_status)
    state.loopback_only = _is_loopback_host(host)
    cls = _ProxyServer6 if ":" in host else _ProxyServer
    server = cls((host, port), _Handler)
    server.state = state  # type: ignore[attr-defined]
    return server


def run_proxy(cfg: dict, *, host: str = "127.0.0.1", port: int = 8787, engine=None, vault=None,
              upstreams: dict | None = None, scrubber: Scrubber | None = None,
              log: Callable[[str], None] | None = print) -> int:
    """Serve until Ctrl+C (returns 0). Returns 1 if the address cannot be bound or config is invalid."""
    log = log or (lambda *_a, **_k: None)
    try:
        server = make_server(cfg, host=host, port=port, engine=engine, vault=vault, upstreams=upstreams,
                             scrubber=scrubber, log=log)
    except (OSError, PiiError) as exc:
        log(f"[pii-proxy] cannot start on {host}:{port}: {exc}")
        return 1
    state = server.state  # type: ignore[attr-defined]
    bhost, bport = server.server_address[:2]
    shown = f"[{bhost}]" if ":" in str(bhost) else bhost
    log(f"[pii-proxy] listening on http://{shown}:{bport}  (v{__version__}, include_system={state.include_system})")
    for name, url in sorted(state.upstreams.items()):
        log(f"[pii-proxy]   /{name}/...  ->  {url}/...")
    if not state.loopback_only:
        log("[pii-proxy] WARNING: bound to a non-loopback address; anyone who can reach it can use the proxy "
            "and have vault tokens restored.")
    state.warm()
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        log("[pii-proxy] stopping")
    finally:
        server.server_close()
        try:
            state.vault.save()
        except Exception:
            pass
    return 0
