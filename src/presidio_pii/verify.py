"""Leak test: see exactly what an AI provider receives, with and without the proxy. No API key needed.

`run()` starts a throwaway fake provider and the real proxy on random loopback ports, sends the same
agent-shaped requests (OpenAI Chat, OpenAI Responses, Anthropic Messages, each with system text, a
user message, tool-call arguments and a tool result) once directly and once through the proxy, and
records the raw bytes the provider received. Every planted occurrence must be masked completely: any
run of 3 or more of its letters or digits (separators ignored) reaching the provider is a leak. It
also checks that replies are restored (streaming and not), and that nothing new is forwarded when the
detection engine is down, both from the start and after the proxy has already served requests.

Settings: the test uses YOUR OWN effective detection settings (config files, presets, environment),
because that is what the proxy would use; the report says so and lists any non-default setting that
weakens protection (blocked or skipped types, allow lists, raised minimum scores, include_system off,
a raised GLiNER threshold). In high accuracy mode a street address is planted as well, which only the
GLiNER side reliably catches, so a silently inactive GLiNER fails the test.

Isolation: the fake provider and proxies listen on 127.0.0.1 with a temporary vault; the user's vault,
mappings and data directory are never touched. An http analyzer must be on this computer (checked
before any engine is built or called). While the test runs, an audit hook blocks and records every
connection or DNS lookup made through Python's socket module to anything but loopback, in every thread
of this process. Native code that opens its own sockets, and a separate local analyzer service, are
outside that check; the report says only what was checked. Every server and thread is stopped on
return, including on error. The planted values are fictional; a pass covers these values only.
"""

from __future__ import annotations

import contextlib
import copy
import difflib
import http.client
import ipaddress
import json
import re
import sys
import tempfile
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import config as _config
from .config import accuracy_mode, gliner_config
from .engine import make_engine
from .errors import BlockedError, PiiError
from .proxy import make_server
from .vault import Vault

__all__ = ["PLANTED", "ADDRESS", "planted_values", "weakening_settings", "run", "format_report"]

# Values the default standard engine reliably catches. Fictional: example.com, 555-01xx, test card.
PLANTED = (
    {"key": "name", "label": "full name", "type": "PERSON", "value": "Maria Gonzalez"},
    {"key": "email", "label": "email", "type": "EMAIL_ADDRESS", "value": "maria.gonzalez@example.com"},
    {"key": "phone", "label": "phone", "type": "PHONE_NUMBER", "value": "305-555-0147"},
    {"key": "card", "label": "card number", "type": "CREDIT_CARD", "value": "4111 1111 1111 1111"},
)
# High accuracy only: standard Presidio misses it, the pinned GLiNER model masks it whole.
ADDRESS = {"key": "address", "label": "street address", "type": "STREET_ADDRESS", "value": "88 Palm Dr unit 4"}
LEAK_RUN = 3  # this many consecutive letters/digits of a planted value reaching the provider is a leak


def planted_values(accuracy: str = "standard") -> list[dict]:
    return [dict(p) for p in PLANTED] + ([dict(ADDRESS)] if accuracy == "high" else [])


SCOPE_NOTE = ("A pass covers these {n} planted values in these request shapes only. It is not a guarantee "
              "that every kind of personal data in your own text will be caught.")

ID_HEADER = "X-Verify-Id"
CLIENT_TIMEOUT = 120.0
SERVER_TIMEOUT = 60.0
TOKEN_RE = re.compile(r"\[\s*[A-Za-z][A-Za-z0-9_]*_[0-9a-fA-F]{8}\s*\]")
PROVIDER_TOKEN_RE = re.compile(r"\[[A-Z][A-Z0-9_]*_[0-9a-f]{8}\]")


# ---------------------------------------------------------------------------
# Agent-shaped requests
# ---------------------------------------------------------------------------

def _texts(planted=PLANTED):
    v = {p["key"]: p["value"] for p in planted}
    home = f", who lives at {v['address']}" if "address" in v else ""
    visit = f" at {v['address']}" if "address" in v else ""
    system = (f"You are the office assistant for Seaside Pools. The account owner is {v['name']} "
              f"({v['email']}, phone {v['phone']}, card on file {v['card']}){home}.")
    user = (f"Please email {v['name']} at {v['email']} to confirm Friday's visit{visit}. Her phone is {v['phone']} "
            f"and she pays with card {v['card']}.")
    args = {"customer": v["name"], "email": v["email"], "phone": v["phone"], "card": v["card"]}
    record = {"name": v["name"], "email": v["email"], "phone": v["phone"], "card": v["card"]}
    if "address" in v:
        args["address"] = record["address"] = v["address"]
    result = json.dumps({"customer": record, "status": "active"})
    return system, user, args, result


def _outage_user(planted) -> str:
    """A user message the proxy has never seen (so not cached), sent while the engine is down."""
    v = {p["key"]: p["value"] for p in planted}
    extra = f" The job is at {v['address']}." if "address" in v else ""
    return (f"New request: call {v['name']} on {v['phone']} and send the receipt for card {v['card']} "
            f"to {v['email']}.{extra}")


_TOOL = {"name": "lookup_customer", "description": "Look up a customer record.",
         "parameters": {"type": "object", "properties": {"customer": {"type": "string"}}}}


def _openai_chat(stream: bool, planted=PLANTED, user=None) -> dict:
    system, user0, args, result = _texts(planted)
    return {"model": "verify-model", "stream": stream,
            "tools": [{"type": "function", "function": _TOOL}],
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user or user0},
                         {"role": "assistant", "content": None, "tool_calls": [{
                             "id": "call_1", "type": "function",
                             "function": {"name": "lookup_customer", "arguments": json.dumps(args)}}]},
                         {"role": "tool", "tool_call_id": "call_1", "content": result}]}


def _openai_responses(stream: bool, planted=PLANTED, user=None) -> dict:
    system, user0, args, result = _texts(planted)
    return {"model": "verify-model", "stream": stream, "instructions": system,
            "tools": [{"type": "function", **_TOOL}],
            "input": [{"role": "user", "content": [{"type": "input_text", "text": user or user0}]},
                      {"type": "function_call", "call_id": "call_1", "name": "lookup_customer",
                       "arguments": json.dumps(args)},
                      {"type": "function_call_output", "call_id": "call_1", "output": result}]}


def _anthropic(stream: bool, planted=PLANTED, user=None) -> dict:
    system, user0, args, result = _texts(planted)
    return {"model": "verify-model", "max_tokens": 64, "stream": stream, "system": system,
            "tools": [{"name": _TOOL["name"], "description": _TOOL["description"],
                       "input_schema": _TOOL["parameters"]}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": user or user0}]},
                         {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1",
                                                            "name": "lookup_customer", "input": args}]},
                         {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1",
                                                       "content": result}]}]}


# api key -> (label, provider path, proxy prefix, builder, extra headers, {field: getter})
APIS = {
    "openai_chat": ("OpenAI Chat", "/v1/chat/completions", "/openai", _openai_chat,
                    {"Authorization": "Bearer verify-no-key"},
                    {"system text": lambda b: b["messages"][0]["content"],
                     "user message": lambda b: b["messages"][1]["content"],
                     "tool-call arguments": lambda b: b["messages"][2]["tool_calls"][0]["function"]["arguments"],
                     "tool result": lambda b: b["messages"][3]["content"]}),
    "openai_responses": ("OpenAI Responses", "/v1/responses", "/openai", _openai_responses,
                         {"Authorization": "Bearer verify-no-key"},
                         {"system text": lambda b: b["instructions"],
                          "user message": lambda b: b["input"][0]["content"],
                          "tool-call arguments": lambda b: b["input"][1]["arguments"],
                          "tool result": lambda b: b["input"][2]["output"]}),
    "anthropic": ("Anthropic Messages", "/v1/messages", "/anthropic", _anthropic,
                  {"x-api-key": "verify-no-key", "anthropic-version": "2023-06-01"},
                  {"system text": lambda b: b["system"],
                   "user message": lambda b: b["messages"][0]["content"],
                   "tool-call arguments": lambda b: b["messages"][1]["content"][0]["input"],
                   "tool result": lambda b: b["messages"][2]["content"][0]["content"]}),
}


# ---------------------------------------------------------------------------
# Finding planted values
# ---------------------------------------------------------------------------

def _esc(s: str, ascii_only: bool) -> str:
    return json.dumps(s, ensure_ascii=ascii_only)[1:-1]


def _variants(value: str) -> set[str]:
    """The value as plain text, JSON-escaped, and double-escaped (JSON inside a JSON string)."""
    out = {value}
    for a in (True, False):
        once = _esc(value, a)
        out.update((once, _esc(once, a)))
    return out


def _found(haystack: str, planted: dict) -> bool:
    """The whole value anywhere (plain or JSON-escaped), or, for a name, any part of it."""
    if any(v in haystack for v in _variants(planted["value"])):
        return True
    if planted["type"] == "PERSON":  # a half-masked name still leaks
        return any(re.search(rf"(?<![A-Za-z]){re.escape(part)}(?![A-Za-z])", haystack)
                   for part in planted["value"].split() if len(part) >= 3)
    return False


def _exposed(original: str, received: str, planted) -> set[str]:
    """Keys of planted values of which LEAK_RUN or more consecutive letters/digits (separators
    ignored) reached the provider verbatim. `original` is what was sent, `received` what arrived:
    placeholders are cut out of `received`, then the two are aligned, so any run of a value that
    survived in place is found, whatever the detector did to neighbouring words."""
    recv = TOKEN_RE.sub("\x00", received)
    kept = bytearray(len(original))
    matcher = difflib.SequenceMatcher(None, original, recv, autojunk=False)
    for a, _, n in matcher.get_matching_blocks():
        kept[a:a + n] = b"\x01" * n
    out = set()
    for p in planted:
        for m in re.finditer(re.escape(p["value"]), original):
            run = 0
            for i in range(m.start(), m.end()):
                if not original[i].isalnum():
                    continue  # separators neither count nor break a run
                run = run + 1 if kept[i] else 0
                if run >= LEAK_RUN:
                    out.add(p["key"])
                    break
    return out


def _canon(obj) -> str:
    return obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)


def _leaves(obj) -> list[str]:
    """Every string leaf; strings holding JSON are decoded and their leaves added too."""
    if isinstance(obj, str):
        out = [obj]
        if obj.lstrip()[:1] in ("{", "["):
            try:
                out += _leaves(json.loads(obj))
            except ValueError:
                pass
        return out
    if isinstance(obj, dict):
        return [s for v in obj.values() for s in _leaves(v)]
    if isinstance(obj, list):
        return [s for v in obj for s in _leaves(v)]
    return []


def _inspect(api: str, sent: dict, record: dict | None, planted) -> dict:
    """What the provider got for one request: per planted value, and per field."""
    if record is None:
        return {"received": False, "leaked": {p["key"]: False for p in planted}, "fields": {}}
    raw = record["body"].decode("utf-8", "replace")
    whole = "\n".join([raw, record["path"], *record["headers"].values()])
    try:
        body = json.loads(raw)
        canon = json.dumps(body, ensure_ascii=False)
    except ValueError:
        body, canon = None, raw
    exposed = _exposed(json.dumps(sent, ensure_ascii=False), canon, planted)
    leaked = {p["key"]: p["key"] in exposed or _found(whole, p) for p in planted}
    fields: dict[str, list[str] | None] = {}
    for name, getter in APIS[api][5].items():
        try:
            got = _canon(getter(body))
        except (KeyError, IndexError, TypeError):
            fields[name] = None  # field missing from what arrived
            continue
        bad = _exposed(_canon(getter(sent)), got, planted)
        fields[name] = [p["key"] for p in planted if p["key"] in bad or _found(got, p)]
    return {"received": True, "leaked": leaked, "fields": fields}


# ---------------------------------------------------------------------------
# Fake provider
# ---------------------------------------------------------------------------

def _sse(name: str | None, obj) -> bytes:
    data = obj if isinstance(obj, str) else json.dumps(obj, separators=(",", ":"))
    return (f"event: {name}\n" if name else "").encode() + f"data: {data}\n\n".encode()


def _pieces(s: str, n: int) -> list[str]:
    return [s[i:i + n] for i in range(0, len(s), n)] or [""]


def _reply(api: str, stream: bool, tokens: list[str]) -> tuple[str, bytes | list[bytes]]:
    """A reply echoing every placeholder the provider saw, in text and in tool-call arguments.
    Streamed replies are cut into small pieces so placeholders are split across deltas."""
    text = "Noted. I will follow up with " + (", ".join(tokens) or "nobody") + "."
    args = json.dumps({"recipients": tokens})
    if api == "openai_chat":
        if not stream:
            msg = {"role": "assistant", "content": text, "tool_calls": [{
                "id": "call_9", "type": "function", "function": {"name": "send_email", "arguments": args}}]}
            return "application/json", json.dumps({"id": "chatcmpl-v", "object": "chat.completion", "model": "verify-model",
                                                   "choices": [{"index": 0, "message": msg,
                                                                "finish_reason": "tool_calls"}]}).encode()
        base = {"id": "chatcmpl-v", "object": "chat.completion.chunk", "model": "verify-model"}

        def chunk(delta, finish=None):
            return _sse(None, {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
        out = [chunk({"role": "assistant", "content": ""})]
        out += [chunk({"content": p}) for p in _pieces(text, 5)]
        out.append(chunk({"tool_calls": [{"index": 0, "id": "call_9", "type": "function",
                                          "function": {"name": "send_email", "arguments": ""}}]}))
        out += [chunk({"tool_calls": [{"index": 0, "function": {"arguments": p}}]}) for p in _pieces(args, 7)]
        return "text/event-stream", out + [chunk({}, "tool_calls"), _sse(None, "[DONE]")]
    if api == "anthropic":
        tool = {"type": "tool_use", "id": "toolu_9", "name": "send_email"}
        if not stream:
            return "application/json", json.dumps({
                "id": "msg_v", "type": "message", "role": "assistant", "model": "verify-model",
                "content": [{"type": "text", "text": text}, {**tool, "input": {"recipients": tokens}}],
                "stop_reason": "tool_use"}).encode()

        def ev(name, **kw):
            return _sse(name, {"type": name, **kw})
        out = [ev("message_start", message={"id": "msg_v", "type": "message", "role": "assistant", "content": []}),
               ev("content_block_start", index=0, content_block={"type": "text", "text": ""})]
        out += [ev("content_block_delta", index=0, delta={"type": "text_delta", "text": p}) for p in _pieces(text, 5)]
        out += [ev("content_block_stop", index=0),
                ev("content_block_start", index=1, content_block={**tool, "input": {}})]
        out += [ev("content_block_delta", index=1, delta={"type": "input_json_delta", "partial_json": p})
                for p in _pieces(args, 7)]
        return "text/event-stream", out + [ev("content_block_stop", index=1),
                                           ev("message_delta", delta={"stop_reason": "tool_use"}),
                                           ev("message_stop")]
    message = {"id": "msg_v", "type": "message", "role": "assistant", "status": "completed",
               "content": [{"type": "output_text", "text": text, "annotations": []}]}
    call = {"id": "fc_v", "type": "function_call", "call_id": "call_9", "name": "send_email",
            "arguments": args, "status": "completed"}
    response = {"id": "resp_v", "object": "response", "status": "completed", "output": [message, call]}
    if not stream:
        return "application/json", json.dumps(response).encode()
    events = [{"type": "response.created", "response": {**response, "status": "in_progress", "output": []}},
              {"type": "response.output_item.added", "output_index": 0, "item": {**message, "content": []}}]
    events += [{"type": "response.output_text.delta", "item_id": "msg_v", "output_index": 0, "content_index": 0,
                "delta": p} for p in _pieces(text, 5)]
    events += [{"type": "response.output_text.done", "item_id": "msg_v", "output_index": 0, "content_index": 0,
                "text": text},
               {"type": "response.output_item.done", "output_index": 0, "item": message},
               {"type": "response.output_item.added", "output_index": 1, "item": {**call, "arguments": ""}}]
    events += [{"type": "response.function_call_arguments.delta", "item_id": "fc_v", "output_index": 1, "delta": p}
               for p in _pieces(args, 7)]
    events += [{"type": "response.function_call_arguments.done", "item_id": "fc_v", "output_index": 1,
                "arguments": args},
               {"type": "response.output_item.done", "output_index": 1, "item": call},
               {"type": "response.completed", "response": response}]
    for i, e in enumerate(events):
        e["sequence_number"] = i
    return "text/event-stream", [_sse(e["type"], e) for e in events]


class _FakeProvider:
    """Loopback stand-in for an AI provider. Records the raw bytes of every request it receives."""

    def __init__(self):
        self.records: dict[str, dict] = {}
        self._lock = threading.Lock()
        outer = self
        paths = {spec[1]: api for api, spec in APIS.items()}

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            timeout = SERVER_TIMEOUT

            def log_message(self, *a):
                return

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(n) if n else b""
                outer._record(self.headers.get(ID_HEADER, ""), self.path, raw,
                              {k.lower(): v for k, v in self.headers.items()})
                api = paths.get(self.path.split("?", 1)[0])
                if api is None:
                    return self._send(404, "application/json", b'{"error":{"message":"unknown path"}}')
                try:
                    stream = bool(json.loads(raw or b"{}").get("stream"))
                except (ValueError, AttributeError):
                    stream = False
                tokens = list(dict.fromkeys(PROVIDER_TOKEN_RE.findall(raw.decode("utf-8", "replace"))))
                self._send(200, *_reply(api, stream, tokens))

            def _send(self, status, ctype, body):
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                if isinstance(body, bytes):
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_header("Connection", "close")  # SSE: close-delimited
                self.close_connection = True
                self.end_headers()
                for part in body:
                    self.wfile.write(part)
                    self.wfile.flush()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = False  # server_close() joins every handler thread
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def _record(self, rid: str, path: str, body: bytes, headers: dict):
        with self._lock:
            self.records[rid] = {"path": path, "body": body, "headers": headers}

    def count(self, prefix: str) -> int:
        with self._lock:
            return sum(1 for k in self.records if k.startswith(prefix))


# ---------------------------------------------------------------------------
# Client side
# ---------------------------------------------------------------------------

def _send(port: int, path: str, body: dict, headers: dict) -> tuple[int, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=CLIENT_TIMEOUT)
    try:
        conn.request("POST", path, body=json.dumps(body).encode("utf-8"),
                     headers={"Content-Type": "application/json", **headers})
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def _parse_sse(raw: bytes) -> list:
    out = []
    for block in raw.decode("utf-8").replace("\r\n", "\n").split("\n\n"):
        data = [line[5:].lstrip() for line in block.split("\n") if line.startswith("data:")]
        if data and data != ["[DONE]"]:
            out.append(json.loads("\n".join(data)))
    return out


def _client_view(api: str, stream: bool, raw: bytes) -> tuple[str, list[str]]:
    """(reply text, tool-call argument leaves) as a client SDK would assemble them."""
    if not stream:
        obj = json.loads(raw)
        if api == "openai_chat":
            msg = obj["choices"][0]["message"]
            return msg["content"], _leaves(json.loads(msg["tool_calls"][0]["function"]["arguments"]))
        if api == "anthropic":
            text = "".join(b["text"] for b in obj["content"] if b["type"] == "text")
            return text, _leaves([b["input"] for b in obj["content"] if b["type"] == "tool_use"])
        text = "".join(c["text"] for o in obj["output"] if o["type"] == "message" for c in o["content"])
        return text, _leaves([json.loads(o["arguments"]) for o in obj["output"] if o["type"] == "function_call"])
    text, args = [], []
    for ev in _parse_sse(raw):
        if api == "openai_chat":
            for ch in ev.get("choices") or []:
                delta = ch.get("delta") or {}
                text.append(delta.get("content") or "")
                args += [(tc.get("function") or {}).get("arguments") or "" for tc in delta.get("tool_calls") or []]
        elif api == "anthropic":
            if ev.get("type") == "content_block_delta":
                text.append(ev["delta"].get("text", ""))
                args.append(ev["delta"].get("partial_json", ""))
        elif ev.get("type") == "response.output_text.delta":
            text.append(ev["delta"])
        elif ev.get("type") == "response.function_call_arguments.delta":
            args.append(ev["delta"])
    return "".join(text), _leaves(json.loads("".join(args)))


def _restore_check(api: str, stream: bool, status: int, raw: bytes, expect: list[dict]) -> tuple[bool, str]:
    if status != 200:
        return False, f"no reply (HTTP {status})"
    left = TOKEN_RE.findall(raw.decode("utf-8", "replace"))
    if left:
        return False, f"{len(left)} placeholder(s) left in the reply"
    try:
        text, args = _client_view(api, stream, raw)
    except (ValueError, KeyError, IndexError, TypeError):
        return False, "reply could not be read"
    if not expect:
        return False, "nothing was replaced, so nothing to restore"
    joined = "\n".join(args)
    missing = [p["label"] for p in expect if p["value"] not in text or p["value"] not in joined]
    if missing:
        return False, "not restored: " + ", ".join(missing)
    return True, ""


# ---------------------------------------------------------------------------
# Network guard: nothing but loopback while the test runs
# ---------------------------------------------------------------------------

class _NetworkBlocked(ConnectionRefusedError):
    """Raised inside any socket call that would leave this computer during the test. An OSError, so
    libraries treat it like an unreachable network (and fail closed or fall back offline)."""


_NET = {"depth": 0, "blocked": []}
_NET_LOCK = threading.Lock()
_NET_HOOK = []
_NET_EVENTS = frozenset({"socket.connect", "socket.sendto", "socket.sendmsg", "socket.getaddrinfo",
                         "socket.gethostbyname", "socket.gethostbyaddr", "socket.getnameinfo"})


def _host_is_local(host) -> bool:
    if host is None:
        return True
    if isinstance(host, (bytes, bytearray)):
        host = bytes(host).decode("ascii", "replace")
    host = str(host).strip().strip("[]").split("%", 1)[0].lower()
    if host in ("", "localhost"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    mapped = getattr(ip, "ipv4_mapped", None)
    return ip.is_loopback or bool(mapped and mapped.is_loopback)


def _event_host(event: str, args):
    if event in ("socket.connect", "socket.sendto", "socket.sendmsg"):
        sock, address = args[0], args[1]
        if address is None or getattr(sock, "family", None) not in (_socket_families()):
            return None  # already-connected socket, or a local (AF_UNIX) path
        return address[0] if isinstance(address, tuple) else address
    if event == "socket.getnameinfo":
        return args[0][0] if args and isinstance(args[0], tuple) else None
    return args[0] if args else None


def _socket_families():
    import socket

    return (socket.AF_INET, getattr(socket, "AF_INET6", socket.AF_INET))


def _audit(event, args):
    if not _NET["depth"] or event not in _NET_EVENTS:
        return
    host = _event_host(event, args)
    if _host_is_local(host):
        return
    shown = str(host)[:120]
    with _NET_LOCK:
        _NET["blocked"].append({"event": event, "host": shown})
    raise _NetworkBlocked(f"presidio-pii verify blocked a connection to {shown} (outside this computer)")


def _net_guard_active() -> bool:
    return _NET["depth"] > 0


@contextlib.contextmanager
def _network_guard():
    """While active, every connection or DNS lookup to anything but loopback, in any thread of this
    process, is refused and recorded. The audit hook stays installed (Python cannot remove one) but is
    inert outside the guard."""
    with _NET_LOCK:
        if not _NET_HOOK:
            sys.addaudithook(_audit)
            _NET_HOOK.append(True)
        if _NET["depth"] == 0:
            _NET["blocked"] = []
        _NET["depth"] += 1
        start = len(_NET["blocked"])
    try:
        yield lambda: [dict(b) for b in _NET["blocked"][start:]]
    finally:
        with _NET_LOCK:
            _NET["depth"] -= 1


# ---------------------------------------------------------------------------
# Engines
# ---------------------------------------------------------------------------

class _DownEngine:
    """An engine that is down: every analyze() raises. Claims the requested accuracy so the proxy
    really calls it (a mismatch would be refused earlier, by a different guard)."""

    def __init__(self, accuracy: str):
        self.accuracy = accuracy
        self.calls = 0
        self._lock = threading.Lock()

    def analyze(self, text, ad_hoc=None):
        with self._lock:
            self.calls += 1
        raise BlockedError("detection engine down (leak test)")

    def describe(self) -> str:
        return f"down ({self.accuracy})"


class _Switchable:
    """Wraps the real engine so it can be taken down after the proxy has served requests."""

    def __init__(self, engine):
        self._engine = engine
        self.down = False
        self.calls_while_down = 0
        self._lock = threading.Lock()

    def __getattr__(self, name):  # accuracy, describe, ... come from the real engine
        return getattr(self._engine, name)

    def analyze(self, text, *args, **kwargs):
        if self.down:
            with self._lock:
                self.calls_while_down += 1
            raise BlockedError("detection engine outage (leak test)")
        return self._engine.analyze(text, *args, **kwargs)


def _is_loopback_url(url: str) -> bool:
    try:
        host = urllib.parse.urlsplit(str(url)).hostname
    except ValueError:
        return False
    return bool(host) and _host_is_local(host)


def _require_local(cfg: dict, engine, backend: str | None) -> None:
    """Refuse an analyzer on another machine BEFORE any engine is built or called."""
    if engine is not None:
        urls = [getattr(engine, "analyzer_url", None)]
    else:
        choice = str(backend or cfg.get("backend") or "auto").lower()
        urls = [cfg.get("analyzer_url") or "http://127.0.0.1:5002"] if choice in ("http", "auto") else []
    for url in urls:
        if url and not _is_loopback_url(url):
            host = urllib.parse.urlsplit(str(url)).hostname or "?"
            raise BlockedError(f"The leak test only uses a detection engine on this computer; the configured "
                               f"analyzer ({host}) is elsewhere. Run it with the local backend.",
                               extra={"analyzer_url": str(url)})


def _resolve_engine(cfg: dict, engine, backend: str | None):
    if engine is None:
        try:
            engine = make_engine(cfg, backend)  # the backend and accuracy the proxy would use
        except PiiError:
            raise
        except Exception as exc:
            raise BlockedError(f"Detection engine could not be created: {exc.__class__.__name__}") from exc
    load = getattr(engine, "load", None)
    if callable(load):
        try:
            load()
        except BlockedError:
            raise
        except Exception as exc:
            raise BlockedError(f"Detection engine failed to load: {exc.__class__.__name__}") from exc
    return engine


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

def _defaults() -> dict:
    with open(Path(_config.__file__).with_name("default_config.json"), encoding="utf-8") as fh:
        return json.load(fh)


def weakening_settings(cfg: dict) -> list[str]:
    """Non-default settings that make masking weaker. Values and patterns are not shown (they may be
    real data); only types, counts and thresholds."""
    d = _defaults()
    dgw, gw = d.get("gateway") or {}, cfg.get("gateway") or {}
    out = []
    hidden = (set(cfg.get("blocked_entity_types") or []) | set(gw.get("skip_entity_types") or [])) - \
        (set(d.get("blocked_entity_types") or []) | set(dgw.get("skip_entity_types") or []))
    if hidden:
        out.append("never masked (blocked_entity_types / gateway.skip_entity_types): " + ", ".join(sorted(hidden)))
    extra = [a for a in cfg.get("allow_list") or [] if a not in (d.get("allow_list") or [])]
    extra += [a for a in gw.get("allow_list") or [] if a not in (dgw.get("allow_list") or [])]
    if extra:
        out.append(f"allow_list / gateway.allow_list: {len(extra)} extra pattern(s) that are never masked")
    dmin = d.get("min_scores") or {}
    raised = []
    for etype, value in sorted((cfg.get("min_scores") or {}).items()):
        try:
            if float(value) > float(dmin.get(etype, 0)):
                raised.append(f"{etype} {value} (default {dmin.get(etype, 'none')})")
        except (TypeError, ValueError):
            raised.append(f"{etype} {value!r}")
    if raised:
        out.append("min_scores raised: " + ", ".join(raised))
    if gw.get("include_system", True) is False:
        out.append("gateway.include_system is off: system prompts are sent unscrubbed")
    if accuracy_mode(cfg) == "high":
        g, dg = gliner_config(cfg), d.get("gliner") or {}
        try:
            if float(g.get("threshold", 0)) > float(dg.get("threshold", 0)):
                out.append(f"gliner.threshold raised: {g.get('threshold')} (default {dg.get('threshold')})")
        except (TypeError, ValueError):
            out.append(f"gliner.threshold {g.get('threshold')!r}")
        off = sorted(k for k in (dg.get("labels") or {}) if not (g.get("labels") or {}).get(k))
        if off:
            out.append("gliner.labels switched off: " + ", ".join(off))
    return out


# ---------------------------------------------------------------------------
# Servers
# ---------------------------------------------------------------------------

def _start(stack: contextlib.ExitStack, server) -> int:
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05},
                              name="pii-verify-server", daemon=True)
    stack.callback(server.server_close)  # runs last: joins handler threads, closes the socket
    thread.start()
    stack.callback(thread.join, 10)
    stack.callback(server.shutdown)
    return server.server_address[1]


def _proxy(stack: contextlib.ExitStack, cfg: dict, engine, vault, upstream: str) -> int:
    srv = make_server(cfg, host="127.0.0.1", port=0, engine=engine, vault=vault,
                      upstreams={"openai": upstream, "anthropic": upstream})
    srv.daemon_threads = False  # server_close() joins every handler thread
    srv.RequestHandlerClass = type("VerifyHandler", (srv.RequestHandlerClass,), {"timeout": SERVER_TIMEOUT})
    return _start(stack, srv)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run(cfg: dict, engine=None, *, backend: str | None = None) -> dict:
    """Run the leak test with the user's own effective settings. Returns a result dict; `passed` is
    True only if every check holds.

    engine=None builds the engine from cfg (backend overrides cfg["backend"]), exactly as the proxy
    would. An analyzer that is not on this computer is refused before any engine is built or called.
    Raises BlockedError if the engine cannot be created or loaded, before any request is sent.
    """
    t0 = time.monotonic()
    accuracy = accuracy_mode(cfg)
    planted = planted_values(accuracy)
    _require_local(cfg, engine, backend)
    with _network_guard() as blocked:
        result = _run(cfg, _resolve_engine(cfg, engine, backend), accuracy, planted)
        result["network"] = {"blocked": blocked()}
    result["settings"] = {"accuracy": accuracy, "backend": result.pop("_backend"),
                          "presets": list(cfg.get("presets") or []),
                          "config_files": max(0, len(cfg.get("_sources") or []) - 1),
                          "weakening": weakening_settings(cfg)}
    result["duration_s"] = round(time.monotonic() - t0, 2)
    return result


def _run(cfg: dict, engine, accuracy: str, planted: list[dict]) -> dict:
    pcfg = copy.deepcopy(cfg)
    gw = pcfg["gateway"] = dict(pcfg.get("gateway") or {})
    gw["upstream_timeout"] = min(float(gw.get("upstream_timeout", SERVER_TIMEOUT)), SERVER_TIMEOUT)
    switch = _Switchable(engine)
    down_engine = _DownEngine(accuracy)

    requests, down, outage = [], [], []
    with tempfile.TemporaryDirectory(prefix="presidio-pii-verify-", ignore_cleanup_errors=True) as tmp, \
            contextlib.ExitStack() as stack:
        provider = _FakeProvider()
        _start(stack, provider.server)
        vault = Vault(Path(tmp) / "vault.json", key_path=Path(tmp) / "vault.key", ttl_days=None)
        proxy_port = _proxy(stack, pcfg, switch, vault, provider.base)
        down_vault = Vault(Path(tmp) / "down-vault.json", key_path=Path(tmp) / "down-vault.key", ttl_days=None)
        down_port = _proxy(stack, pcfg, down_engine, down_vault, provider.base)
        provider_port = int(provider.base.rsplit(":", 1)[1])

        for api, (label, path, prefix, build, headers, _fields) in APIS.items():
            for stream in (False, True):
                rid = f"{api}-{'stream' if stream else 'json'}"
                body = build(stream, planted)
                status_d, _ = _send(provider_port, path, body, {**headers, ID_HEADER: "direct-" + rid})
                status_p, raw_p = _send(proxy_port, prefix + path, body, {**headers, ID_HEADER: "proxied-" + rid})
                direct = {"status": status_d, **_inspect(api, body, provider.records.get("direct-" + rid), planted)}
                proxied = {"status": status_p,
                           **_inspect(api, body, provider.records.get("proxied-" + rid), planted)}
                clean = [p for p in planted if proxied["received"] and not proxied["leaked"][p["key"]]]
                proxied["restored"], proxied["restore_detail"] = _restore_check(api, stream, status_p, raw_p, clean)
                requests.append({"api": api, "label": label, "stream": stream, "direct": direct, "proxied": proxied})
                status_x, _ = _send(down_port, prefix + path, body, {**headers, ID_HEADER: "down-" + rid})
                down.append(status_x)

        # The engine fails after the proxy has served requests: new (uncached) text must be refused.
        switch.down = True
        for api, (label, path, prefix, build, headers, _fields) in APIS.items():
            body = build(False, planted, user=_outage_user(planted))
            status_o, _ = _send(proxy_port, prefix + path, body, {**headers, ID_HEADER: "outage-" + api})
            outage.append(status_o)
        counts = {k: provider.count(k + "-") for k in ("direct", "proxied", "down", "outage")}

    def all_fields(side, want):
        return all(r[side]["fields"].get(f) is not None and set(r[side]["fields"][f]) == want
                   for r in requests for f in APIS[r["api"]][5])

    every = {p["key"] for p in planted}
    engine_down = {"accuracy": accuracy, "requests": len(down), "refused": sum(s == 503 for s in down),
                   "forwarded": counts["down"], "analyze_calls": down_engine.calls}
    outage_res = {"requests": len(outage), "refused": sum(s == 503 for s in outage), "forwarded": counts["outage"],
                  "analyze_calls": switch.calls_while_down}
    checks = [
        {"name": "direct_run_leaks_everything",
         "ok": all(r["direct"]["received"] and r["direct"]["status"] == 200 and all(r["direct"]["leaked"].values())
                   for r in requests) and all_fields("direct", every),
         "detail": "Without the tool the provider must see every planted value in every field; "
                   "if not, the test itself is broken."},
        {"name": "proxied_forwarded",
         "ok": all(r["proxied"]["received"] and r["proxied"]["status"] == 200 for r in requests),
         "detail": "Every request sent through the proxy must reach the provider."},
        {"name": "proxied_clean",
         "ok": all(r["proxied"]["received"] for r in requests)
               and not any(any(r["proxied"]["leaked"].values()) for r in requests) and all_fields("proxied", set()),
         "detail": f"With the tool no {LEAK_RUN} consecutive letters or digits of any planted value may reach "
                   "the provider, in any field."},
        {"name": "replies_restored",
         "ok": all(r["proxied"]["restored"] for r in requests),
         "detail": "Placeholders in replies must be turned back into the real values (streaming and not)."},
        {"name": "engine_down_blocks",
         "ok": counts["down"] == 0 and all(s == 503 for s in down) and down_engine.calls >= len(down),
         "detail": "With the detection engine down nothing may be forwarded (and the engine must really be asked)."},
        {"name": "outage_blocks_new_text",
         "ok": counts["outage"] == 0 and all(s == 503 for s in outage) and switch.calls_while_down >= len(outage),
         "detail": "When the engine fails after the proxy has served requests, new text must not be forwarded."},
    ]
    describe = getattr(engine, "describe", None)
    return {
        "passed": all(c["ok"] for c in checks),
        "engine": describe() if callable(describe) else engine.__class__.__name__,
        "engine_url": getattr(engine, "analyzer_url", None),
        "_backend": getattr(engine, "name", None) or "custom",
        "planted": [dict(p) for p in planted],
        "requests": requests,
        "engine_down": engine_down,
        "outage": outage_res,
        "provider_requests": counts,
        "checks": checks,
        "scope_note": SCOPE_NOTE.format(n=len(planted)),
    }


def format_report(result: dict) -> str:
    """Plain-text table of a run() result."""
    planted = result["planted"]
    by_api: dict[str, list[dict]] = {}
    for r in result["requests"]:
        by_api.setdefault(r["label"], []).append(r)

    def side(rows, key, p):
        if not all(r[key]["received"] for r in rows):
            return "NOT RECEIVED"
        hit = [r for r in rows if r[key]["leaked"][p["key"]]]
        if not hit:
            return "clean"
        if len(hit) == len(rows):
            return "LEAK"
        return "LEAK (" + ", ".join("streaming" if r["stream"] else "normal" for r in hit) + ")"

    st = result.get("settings") or {}
    w_api = max(len("Request"), *(len(k) for k in by_api))
    w_val = max(len("Planted value"), *(len(f"{p['label']}: {p['value']}") for p in planted))
    lines = ["presidio-pii leak test",
             f"Detection engine: {result['engine']}",
             f"Tested with your own detection settings (accuracy {st.get('accuracy', '?')}, "
             f"backend {st.get('backend', '?')}, presets: {', '.join(st.get('presets') or []) or 'none'}, "
             f"config files: {st.get('config_files', 0)}).",
             "Settings that weaken protection: " + ("none" if not st.get("weakening") else "")]
    lines += [f"  - {w}" for w in st.get("weakening") or []]
    lines += ["", "What the AI provider received:",
              f"{'Request':<{w_api}}  {'Planted value':<{w_val}}  {'Without tool':<14}  With tool"]
    lines.append("-" * len(lines[-1]) + "-" * 12)
    for label, rows in by_api.items():
        for i, p in enumerate(planted):
            lines.append(f"{label if i == 0 else '':<{w_api}}  {p['label'] + ': ' + p['value']:<{w_val}}  "
                         f"{side(rows, 'direct', p):<14}  {side(rows, 'proxied', p)}")
    leaky = [(r, f, ks) for r in result["requests"] for f, ks in r["proxied"]["fields"].items() if ks]
    if leaky:
        lines += ["", "Leaked with the tool, by field:"]
        names = {p["key"]: p["label"] for p in planted}
        for r, f, ks in leaky:
            mode = "streaming" if r["stream"] else "normal"
            lines.append(f"  {r['label']} ({mode}), {f}: {', '.join(names[k] for k in ks)}")
    lines += ["", "Replies restored for you (placeholders turned back into the real values):"]
    for label, rows in by_api.items():
        parts = []
        for r in rows:
            ok, why = r["proxied"]["restored"], r["proxied"]["restore_detail"]
            parts.append(f"{'streaming' if r['stream'] else 'normal'}: {'yes' if ok else 'NO (' + why + ')'}")
        lines.append(f"  {label:<{w_api}}  " + "   ".join(parts))
    d, o = result["engine_down"], result["outage"]
    lines += ["", f"Detection engine down ({d['accuracy']} mode): {d['refused']} of {d['requests']} requests refused, "
                  f"{d['forwarded']} reached the provider.",
              f"Engine failing after the proxy had served requests: {o['refused']} of {o['requests']} new requests "
              f"refused, {o['forwarded']} reached the provider."]
    net = (result.get("network") or {}).get("blocked") or []
    lines += ["", "Network: the fake AI provider and the proxy ran on 127.0.0.1; no API key was used."]
    if net:
        hosts = ", ".join(dict.fromkeys(b["host"] for b in net))
        lines.append(f"{len(net)} attempt(s) to reach outside this computer were blocked: {hosts}")
    else:
        lines.append("No connection outside this computer was made during the test "
                     "(every connection and DNS lookup made through Python in this process was checked).")
    if result.get("engine_url"):
        lines.append(f"The detection engine is a separate service at {result['engine_url']}; "
                     "its own network use is not checked here.")
    lines.append("")
    for c in result["checks"]:
        if not c["ok"]:
            lines.append(f"FAILED: {c['detail']}")
    lines.append(f"RESULT: {'PASS' if result['passed'] else 'FAIL'}  ({result['duration_s']} s)")
    lines.append("Note: " + result["scope_note"])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":  # pragma: no cover - manual check; the CLI wires `presidio-pii verify`
    from .config import load_config

    try:
        res = run(load_config())
    except PiiError as exc:
        sys.stderr.write(json.dumps(exc.to_dict()) + "\n")
        sys.exit(exc.exit_code)
    sys.stdout.write(format_report(res))
    sys.exit(0 if res["passed"] else 1)
