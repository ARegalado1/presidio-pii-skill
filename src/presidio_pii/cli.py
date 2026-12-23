"""Command line entry points: `presidio-pii` (console) and `presidio-pii-app` (windowed)."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from . import __version__
from .config import data_dir, load_config, mapping_dir, user_config_path
from .core import MappingStore, restore, scrub
from .engine import make_engine
from .errors import BlockedError, PiiError
from .extract import extract_file


def _utf8_stdio():
    for stream in (sys.stdout, sys.stderr, sys.stdin):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass


def _emit(payload, as_text: str | None = None):
    if as_text is not None:
        sys.stdout.write(as_text)
        if not as_text.endswith("\n"):
            sys.stdout.write("\n")
    else:
        sys.stdout.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _duration(value: str) -> float:
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([smhd]?)\s*", value or "")
    if not m:
        raise argparse.ArgumentTypeError("use e.g. 30m, 24h, 7d")
    return float(m.group(1)) * {"": 1, "s": 1, "m": 60, "h": 3600, "d": 86400}[m.group(2)]


def _read_input(words: list[str], file: str | None) -> str:
    if file:
        return extract_file(file)
    if words:
        return " ".join(words)
    if sys.stdin is not None and not sys.stdin.isatty():
        return sys.stdin.read().strip()
    raise PiiError("No input text (pass text, --file, or pipe via stdin)")


def _store(cfg: dict) -> MappingStore:
    store = MappingStore(mapping_dir())
    ttl = cfg.get("mapping_ttl_hours")
    if ttl:
        store.purge(older_than=float(ttl) * 3600)
    return store


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="presidio-pii",
                                description="Local, fail-closed PII scrubbing for AI workflows (Microsoft Presidio).")
    p.add_argument("--version", action="version", version=f"presidio-pii {__version__}")
    p.add_argument("--config", help="extra JSON config file (merged over defaults)")
    p.add_argument("--preset", action="append", default=[],
                   help="add a recognizer preset: a bundled name (e.g. sea-cool) or a .json path; repeatable")
    p.add_argument("--backend", choices=["auto", "local", "http"], help="detection backend (default: auto)")
    p.add_argument("--accuracy", choices=["standard", "high"],
                   help="high adds the GLiNER model: catches more, runs slower (needs the 'accurate' extra)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("health", help="check that PII detection is working (exit 0 healthy, 2 blocked)")

    s = sub.add_parser("scrub", help="replace PII with [TYPE_N] tokens and save a reversible mapping")
    s.add_argument("session_id", nargs="?", help="session id (reuse it to keep tokens consistent); auto if omitted")
    s.add_argument("text", nargs="*", help="text to scrub (else --file or stdin)")
    s.add_argument("-f", "--file", help="read input from a file (.txt .md .csv .json .eml .pdf .docx ...)")
    s.add_argument("-o", "--out", help="write the scrubbed text to this file")
    s.add_argument("--text-only", action="store_true", help="print only the scrubbed text")
    s.add_argument("--details", action="store_true", help="include per-token detections (no original values)")

    r = sub.add_parser("restore", help="swap tokens back to the original values")
    r.add_argument("session_id")
    r.add_argument("text", nargs="*", help="text to restore (else --file or stdin)")
    r.add_argument("-f", "--file", help="read input from a file")
    r.add_argument("-o", "--out", help="write the restored text to this file")
    r.add_argument("--keep", action="store_true", help="keep the mapping (default: delete after restore)")
    r.add_argument("--strict", action="store_true", help="only exact [TYPE_N] tokens (default also fixes TYPE_N / lowercase)")
    r.add_argument("--text-only", action="store_true", help="print only the restored text")

    sub.add_parser("sessions", help="list stored mappings (no PII shown)")

    g = sub.add_parser("purge", help="delete stored mappings")
    g.add_argument("session_ids", nargs="*")
    g.add_argument("--older-than", type=_duration, help="e.g. 24h, 7d")
    g.add_argument("--all", action="store_true")

    u = sub.add_parser("ui", help="open the desktop app (local web window)")
    u.add_argument("--port", type=int, default=8765)
    u.add_argument("--no-browser", action="store_true")
    u.add_argument("--idle-exit", type=float, default=0, help="exit N seconds after the window closes (0 = never)")

    v = sub.add_parser("serve", help="run a Presidio-compatible REST API (drop-in for the Docker containers)")
    v.add_argument("--host", default="127.0.0.1")
    v.add_argument("--analyzer-port", type=int, default=5002)
    v.add_argument("--anonymizer-port", type=int, default=5001)

    gw = sub.add_parser("gateway", help="run the always-on local service: /v2 scrub API for agents + LLM proxy")
    gw.add_argument("--host", default="127.0.0.1")
    gw.add_argument("--port", type=int, help="API port (default 5002, Presidio-compatible)")
    gw.add_argument("--proxy-port", type=int, help="LLM proxy port (default 8787; 0 disables the proxy)")

    h = sub.add_parser("hermes", help="install the Hermes Agent plugin (scrubs every LLM request in a profile)")
    h.add_argument("action", choices=["install", "uninstall", "status"])
    h.add_argument("--hermes-home", help="Hermes home (default: $HERMES_HOME, %%LOCALAPPDATA%%\\hermes or ~/.hermes)")
    h.add_argument("--profile", default="default", help="Hermes profile name (default: default)")

    a = sub.add_parser("autostart", help="start the gateway service automatically at login")
    a.add_argument("action", choices=["enable", "disable", "status"])

    m = sub.add_parser("models", help="download the model used by --accuracy high")
    m.add_argument("action", choices=["download"])

    b = sub.add_parser("bench", help="measure detection on the bundled fictional benchmark")
    b.add_argument("--split", choices=["dev", "test"], default="test")
    b.add_argument("--limit", type=int, help="only the first N documents")
    b.add_argument("--compare", action="store_true", help="run both standard and high accuracy")
    b.add_argument("--json", action="store_true", help="print raw results as JSON")

    c = sub.add_parser("verify", help="leak test: show what an AI provider receives with and without the proxy")
    c.add_argument("--json", action="store_true", help="print raw results as JSON")

    sub.add_parser("config", help="show effective settings and file locations")
    return p


def run(argv: list[str] | None = None) -> int:
    _utf8_stdio()
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config, presets=args.preset)
        if args.accuracy:
            cfg["accuracy"] = args.accuracy
        if args.cmd == "health":
            try:
                _emit(make_engine(cfg, args.backend).health())
                return 0
            except BlockedError as exc:
                _emit({"status": "unhealthy", **exc.to_dict()})
                return exc.exit_code

        if args.cmd == "scrub":
            store = _store(cfg)
            text = _read_input(args.text, args.file)
            result = scrub(text, make_engine(cfg, args.backend), cfg, store, args.session_id)
            if not args.details:
                result.pop("detections", None)
            if args.out:
                Path(args.out).write_text(result["text"], encoding="utf-8")
                result["output_file"] = str(Path(args.out).resolve())
                if not args.text_only:
                    result.pop("text")
            if args.text_only:
                _emit(None, result["text"] if not args.out else result["output_file"])
            else:
                _emit(result)
            return 0

        if args.cmd == "restore":
            store = _store(cfg)
            text = _read_input(args.text, args.file)
            result = restore(text, store, args.session_id, keep=args.keep, lenient=not args.strict)
            if args.out:
                Path(args.out).write_text(result["text"], encoding="utf-8")
                result["output_file"] = str(Path(args.out).resolve())
                result.pop("text")
            if args.text_only:
                _emit(None, result.get("text", result.get("output_file", "")))
            else:
                _emit(result)
            return 0

        if args.cmd == "sessions":
            _emit({"mapping_dir": str(mapping_dir()), "sessions": _store(cfg).list()})
            return 0

        if args.cmd == "purge":
            store = MappingStore(mapping_dir())
            if not (args.all or args.session_ids or args.older_than is not None):
                raise PiiError("Say what to purge: session ids, --older-than, or --all")
            removed = store.purge(older_than=None if args.all else args.older_than, session_ids=args.session_ids)
            _emit({"removed": removed, "count": len(removed)})
            return 0

        if args.cmd == "ui":
            from .web import run_ui

            return run_ui(cfg, _store(cfg), port=args.port, open_browser=not args.no_browser,
                          idle_exit=args.idle_exit, backend=args.backend)

        if args.cmd == "serve":
            from .web import run_serve

            return run_serve(cfg, MappingStore(mapping_dir()), host=args.host, analyzer_port=args.analyzer_port,
                             anonymizer_port=args.anonymizer_port)

        if args.cmd == "gateway":
            from .web import run_gateway

            return run_gateway(cfg, MappingStore(mapping_dir()), host=args.host, port=args.port,
                               proxy_port=args.proxy_port)

        if args.cmd == "hermes":
            from . import install

            _emit(getattr(install, f"hermes_{args.action}")(args.hermes_home, args.profile))
            return 0

        if args.cmd == "autostart":
            from . import install

            _emit(getattr(install, f"autostart_{args.action}")())
            return 0

        if args.cmd == "models":
            from .engine import download_models

            _emit(download_models(cfg))
            return 0

        if args.cmd == "bench":
            from . import bench

            modes = ["standard", "high"] if args.compare else [cfg.get("accuracy", "standard")]
            results = []
            for mode in modes:
                mcfg = {**cfg, "accuracy": mode}
                # In-process by default: a running service may use different settings.
                results.append(bench.run(mcfg, make_engine(mcfg, args.backend or "local"), split=args.split,
                                         limit=args.limit))
            _emit(results, None if args.json else bench.format_report(results))
            return 0

        if args.cmd == "verify":
            from . import verify

            result = verify.run(cfg, make_engine(cfg, args.backend or "local"))
            _emit(result, None if args.json else verify.format_report(result))
            return 0 if result["passed"] else 1

        if args.cmd == "config":
            shown = {k: v for k, v in cfg.items() if k not in ("recognizers", "_sources")}
            shown["recognizers"] = [r.get("name") for r in cfg.get("recognizers", [])]
            from .config import available_presets

            _emit({"version": __version__, "config_sources": cfg["_sources"], "user_config_path": str(user_config_path()),
                   "available_presets": available_presets(),
                   "mapping_dir": str(mapping_dir()), "data_dir": str(data_dir()), "settings": shown})
            return 0
    except PiiError as exc:
        _emit(exc.to_dict())
        return exc.exit_code
    return 1


def main() -> None:
    sys.exit(run())


def app_main() -> None:
    """Windowed launcher (no console). Logs to the data dir; exits when the window has been closed for 3 min."""
    log_dir = data_dir()
    log_dir.mkdir(parents=True, exist_ok=True)
    log = open(log_dir / "app.log", "a", encoding="utf-8", buffering=1)
    sys.stdout = sys.stdout or log
    sys.stderr = sys.stderr or log
    if sys.stdin is None:
        import io

        sys.stdin = io.StringIO("")
    try:
        from .web import run_ui

        cfg = load_config()
        code = run_ui(cfg, _store(cfg), port=8765, open_browser=True, idle_exit=180,
                      log=lambda m: log.write(m + "\n"))
    except Exception as exc:  # pragma: no cover
        log.write(f"fatal: {exc!r}\n")
        code = 1
    sys.exit(code)


if __name__ == "__main__":
    main()


def gateway_main() -> None:
    """Console-less launcher for the always-on gateway (autostart / Hermes plugin use this)."""
    log_dir = data_dir()
    log_dir.mkdir(parents=True, exist_ok=True)
    log = open(log_dir / "gateway.log", "a", encoding="utf-8", buffering=1)
    sys.stdout = log
    sys.stderr = log
    import time as _t
    print(f"--- {_t.strftime('%Y-%m-%d %H:%M:%S')} gateway start", flush=True)
    sys.exit(run(["gateway", *sys.argv[1:]]))
