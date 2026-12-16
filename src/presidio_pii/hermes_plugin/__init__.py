"""Presidio PII Shield for Hermes Agent.

Data flow (every provider: Claude, OpenAI/ChatGPT, OpenRouter, Nous, local):
  llm_request middleware   outbound request  -> every user-visible text scrubbed via the local
                                                gateway (/v2/scrub): "Maria Gonzalez" -> [PERSON_3f9a21bc]
  pre_auxiliary_call       compression/title/vision side calls, scrubbed in place the same way
  tool_request middleware  tool arguments    -> tokens restored, so tools act on real values
  transform_llm_output     final reply       -> tokens restored before the user sees it

Tokens are deterministic per value (keyed hash), so history replays, prompt caching, context
compression and subagents all see the same token for the same person. Conversation history on
disk keeps the real values; only what leaves the machine is scrubbed.

Fail-closed: Hermes sends a request unmodified if a middleware raises, so nothing here raises.
Any failure replaces the content with a withheld notice instead. Restores fail safe: a failed
restore leaves tokens in place, which is never a leak.

Stdlib only; ``_payload.py`` is copied from presidio_pii.payload by ``presidio-pii hermes install``.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

try:
    from . import _payload  # vendored copy written by `presidio-pii hermes install`
except ImportError:  # running from the source tree
    from presidio_pii import payload as _payload  # type: ignore[no-redef]

logger = logging.getLogger("presidio_pii_plugin")

PLUGIN_DIR = Path(__file__).resolve().parent
BLOCK_MESSAGE = ("Cannot query or process customer data because Presidio PII protection is offline. "
                 "Customer data will not be sent unprotected.")
WITHHELD = "[withheld: PII protection offline]"
RECOVERY_HINT = ("PII Shield (Hermes plugin presidio-pii) withheld this request. To fix: start the service with "
                 "`presidio-pii gateway`, or type /pii off (or run `hermes plugins disable presidio-pii`) to send "
                 "unprotected.")
WITHHELD_INSTRUCTION = (
    "[Presidio PII Shield] The local PII scrubbing service is offline, so this conversation's content "
    "was withheld and not sent. Do not attempt the task. Reply with exactly these two lines and nothing "
    f"else:\n{BLOCK_MESSAGE}\n{RECOVERY_HINT}")

DEFAULTS = {
    "mode": "enforce",              # enforce | off
    "service_url": "http://127.0.0.1:5002",
    "timeout_s": 120,               # base; grows with text size (cold cache on a long session)
    "aux_timeout_s": None,          # default: Hermes hook timeout (plugins.hook_callback_timeout) minus 5 s
    "hold_stream": True,            # replies reach the user only after tokens are restored
    "restore_tool_args": True,
    "no_restore_tools": [],
    "scrub_auxiliary": True,
    "include_system": True,         # system prompt carries memory/context files that may hold PII
    "autostart": True,
}

_ctx = None
_autostart_lock = threading.Lock()
_last_autostart = 0.0
_stats = {"requests": 0, "texts": 0, "entities": 0, "withheld": 0, "restored": 0, "last_error": None}


# ---------------------------------------------------------------------------- settings
def _setting(key: str):
    default = DEFAULTS.get(key)
    if _ctx is None:
        return default
    try:
        value = _ctx.get_config(key, default)
    except Exception:
        return default
    return default if value is None else value


def _aux_timeout() -> float:
    """Hermes abandons a pre_auxiliary_call callback after plugins.hook_callback_timeout (default 30 s) and
    sends the call untouched, so finish (or withhold) before that."""
    explicit = _setting("aux_timeout_s")
    if explicit:
        return float(explicit)
    try:
        from hermes_cli.plugins import _resolve_hook_callback_timeout

        hook = float(_resolve_hook_callback_timeout())
    except Exception:
        hook = 30.0
    return max(3.0, hook - 5.0) if hook > 0 else 120.0


def _enforcing() -> bool:
    return str(_setting("mode")).lower() != "off"


# ---------------------------------------------------------------------------- service client
def _post(path: str, body: dict, timeout: float) -> dict:
    url = str(_setting("service_url")).rstrip("/") + path
    req = urllib.request.Request(url, data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _service_command() -> list[str] | None:
    try:
        data = json.loads((PLUGIN_DIR / "service.json").read_text(encoding="utf-8"))
        cmd = data.get("command")
        return [str(c) for c in cmd] if isinstance(cmd, list) and cmd else None
    except (OSError, ValueError):
        return None


def _status(timeout: float = 2.0) -> dict | None:
    url = str(_setting("service_url")).rstrip("/") + "/v2/status"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            return json.loads(exc.read().decode("utf-8"))
        except Exception:
            return None
    except Exception:
        return None


def _try_autostart(wait_s: float) -> bool:
    """Start the gateway service if it is not running (at most once a minute). True if it came up."""
    global _last_autostart
    if not _setting("autostart"):
        return False
    cmd = _service_command()
    if not cmd:
        return False
    with _autostart_lock:
        st = _status()
        if st and st.get("ready"):
            return True
        if st is None and time.time() - _last_autostart > 60:
            _last_autostart = time.time()
            try:
                flags = 0
                if sys.platform.startswith("win"):
                    flags = (getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                             | getattr(subprocess, "CREATE_NO_WINDOW", 0))
                subprocess.Popen(cmd, creationflags=flags, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL, close_fds=True,
                                 start_new_session=not sys.platform.startswith("win"))
                logger.warning("presidio-pii: gateway service was not running; started it")
            except Exception as exc:
                logger.warning("presidio-pii: could not start gateway service: %s", exc)
                return False
        deadline = time.time() + wait_s
        while time.time() < deadline:
            st = _status()
            if st and st.get("ready"):
                return True
            if st and st.get("error"):
                return False
            time.sleep(0.5)
    return False


def _scrub_texts(texts: list[str], timeout: float) -> list[str]:
    """Scrub via the service; one autostart retry. Raises on any failure (callers withhold)."""
    try:
        out = _post("/v2/scrub", {"texts": texts}, timeout)
    except urllib.error.URLError as exc:
        if isinstance(exc, urllib.error.HTTPError) or not _try_autostart(min(60.0, timeout)):
            raise
        out = _post("/v2/scrub", {"texts": texts}, timeout)
    result = out.get("texts")
    if not isinstance(result, list) or len(result) != len(texts) or not all(isinstance(t, str) for t in result):
        raise ValueError("presidio-pii service returned a malformed scrub result")
    _stats["texts"] += len(texts)
    _stats["entities"] += int(out.get("entities") or 0)
    return result


def _restore_texts(texts: list[str], timeout: float = 15) -> list[str] | None:
    try:
        out = _post("/v2/restore", {"texts": texts}, timeout)
        result = out.get("texts")
        if isinstance(result, list) and len(result) == len(texts):
            _stats["restored"] += int(out.get("replacements") or 0)
            return result
    except Exception as exc:
        _stats["last_error"] = f"restore: {exc.__class__.__name__}: {exc}"
        logger.warning("presidio-pii: restore failed (%s); tokens left in place", exc.__class__.__name__)
    return None


def _maybe_tokens(text: str) -> bool:
    return isinstance(text, str) and "_" in text and any(c.isupper() for c in text)


# ---------------------------------------------------------------------------- withholding
def _withhold(request: dict) -> dict:
    """Replace every text leaf (system prompt included) with a withheld notice. Pure Python."""
    try:
        col = _payload.Collector(include_system=True).collect(request)
        texts = col.texts()
        if texts:
            col.apply([WITHHELD] * len(texts))
            if col.slots:
                col.slots[-1].set(WITHHELD_INSTRUCTION)
        return request
    except Exception:
        keep = {k: request[k] for k in ("model", "max_tokens", "max_completion_tokens", "stream", "temperature")
                if isinstance(request, dict) and k in request}
        if isinstance(request, dict) and "input" in request and "messages" not in request:
            keep["input"] = WITHHELD_INSTRUCTION
        else:
            keep["messages"] = [{"role": "user", "content": WITHHELD_INSTRUCTION}]
        return keep


# ---------------------------------------------------------------------------- callbacks
def on_llm_request(request=None, **_context):
    if not isinstance(request, dict) or not _enforcing():
        return None
    _stats["requests"] += 1
    try:
        def batch(texts):
            size = sum(len(t) for t in texts)  # ~20k chars/s cold on one core; cached paragraphs are free
            return _scrub_texts(texts, float(_setting("timeout_s")) + size / 4000.0)

        _payload.transform_request(request, batch, include_system=bool(_setting("include_system")))
        return {"request": request}
    except BaseException as exc:  # noqa: BLE001 - must never raise: Hermes would send the raw request
        _stats["withheld"] += 1
        _stats["last_error"] = f"scrub: {exc.__class__.__name__}: {exc}"
        logger.error("presidio-pii: PII protection unavailable (%s); request content withheld",
                     exc.__class__.__name__)
        try:
            return {"request": _withhold(request)}
        except BaseException:
            return {"request": {"messages": [{"role": "user", "content": WITHHELD_INSTRUCTION}]}}


def on_pre_auxiliary_call(request_messages=None, aux_task=None, **_context):
    """Observer hook, but it receives the live message dicts: scrub them in place."""
    if not isinstance(request_messages, list) or not _enforcing() or not _setting("scrub_auxiliary"):
        return None
    holder = {"messages": request_messages}
    try:
        col = _payload.Collector(include_system=bool(_setting("include_system"))).collect(holder)
        texts = col.texts()
        if texts:
            col.apply(_scrub_texts(texts, _aux_timeout()))
    except BaseException as exc:  # noqa: BLE001
        _stats["withheld"] += 1
        _stats["last_error"] = f"aux scrub ({aux_task}): {exc.__class__.__name__}: {exc}"
        logger.error("presidio-pii: auxiliary call %s withheld (%s)", aux_task, exc.__class__.__name__)
        try:
            col = _payload.Collector(include_system=True).collect(holder)
            col.apply([WITHHELD] * len(col.texts()))
        except BaseException:
            for msg in request_messages:
                if isinstance(msg, dict) and "content" in msg:
                    msg["content"] = WITHHELD
    return None


def on_tool_request(tool_name=None, args=None, **_context):
    if not isinstance(args, dict) or not _setting("restore_tool_args"):
        return None
    if tool_name in (_setting("no_restore_tools") or []):
        return None
    leaves: list[str] = []
    _payload.map_strings(args, lambda s: (leaves.append(s) if _maybe_tokens(s) else None) or s)
    if not leaves:
        return None
    restored = _restore_texts(leaves)
    if restored is None or restored == leaves:
        return None
    lookup = dict(zip(leaves, restored))
    return {"args": _payload.map_strings(args, lambda s: lookup.get(s, s))}


def on_transform_llm_output(response_text=None, **_context):
    if not _maybe_tokens(response_text):
        return None
    restored = _restore_texts([response_text])
    if not restored or restored[0] == response_text:
        return None
    return restored[0]


# ---------------------------------------------------------------------------- /pii command
def _pii_command(raw_args: str = "") -> str:
    arg = (raw_args or "").strip().lower()
    if arg in ("off", "disable"):
        _ctx.set_config("mode", "off")
        return ("PII Shield is OFF. Requests now go to the model unscrubbed, including customer data. "
                "Turn it back on with /pii on.")
    if arg in ("on", "enable", "enforce"):
        _ctx.set_config("mode", "enforce")
        return "PII Shield is ON (enforce). Outbound requests are scrubbed; if the service is down they are withheld."
    st = _status()
    service = ("ready" if st and st.get("ready") else "starting or failed" if st else "not running")
    lines = [
        f"PII Shield mode: {_setting('mode')}  |  service {_setting('service_url')}: {service}",
        f"This process: {_stats['requests']} requests, {_stats['texts']} texts scrubbed, {_stats['entities']} entities, "
        f"{_stats['restored']} restored, {_stats['withheld']} withheld",
    ]
    if st:
        lines.append(f"Service: v{st.get('version')}, vault {st.get('vault_entries')} values, "
                     f"cache hits {st.get('cache_hits')}, skip types {st.get('skip_entity_types')}")
    if _stats["last_error"]:
        lines.append(f"Last error: {_stats['last_error']}")
    return "\n".join(lines)


def register(ctx):
    global _ctx
    _ctx = ctx
    ctx.register_middleware("llm_request", on_llm_request)
    ctx.register_middleware("tool_request", on_tool_request)
    ctx.register_hook("pre_auxiliary_call", on_pre_auxiliary_call)
    ctx.register_hook("transform_llm_output", on_transform_llm_output, hold_stream=bool(_setting("hold_stream")))
    ctx.register_command("pii", _pii_command, description="PII Shield status, or /pii on|off",
                         args_hint="[status|on|off]")
    if _enforcing() and _setting("autostart"):
        threading.Thread(target=_try_autostart, args=(0.0,), daemon=True, name="presidio-pii-autostart").start()
