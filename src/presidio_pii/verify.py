"""Leak test: see exactly what an AI provider receives, with and without the proxy. No API key needed.

`run()` starts a throwaway fake provider and the real proxy on random loopback ports, sends the same
agent-shaped requests (OpenAI Chat, OpenAI Responses, Anthropic Messages, each with system text, a
user message, tool-call arguments and a tool result) once directly and once through the proxy, and
records what the provider received. It also checks that replies are restored exactly (streaming and
not), and that nothing new is forwarded when the detection engine is down, both from the start and
after the proxy has already served requests.

How masking is checked: every field is built from a fixed template, so the text before and after each
planted value is known. In what the provider received, each value's slot is found by that surrounding
text; after removing placeholder tokens NO letter or digit may remain in the slot. If a detector also
masked the surrounding words, the slot is widened to the next anchor that is still there and the same
rule applies, ignoring only the template's own words. If what remains cannot be pinned to one value,
the value is reported as COULD NOT VERIFY, which fails the test. The direct run must deliver every
field exactly as sent, or the test itself is broken.

Settings: the test uses YOUR OWN effective detection settings (config files, presets, environment),
because that is what the proxy would use. The report says so and lists, by name only, every detection
setting changed from the bundled defaults, marking those known to weaken protection. In high accuracy
mode a street address is planted as well, which only the GLiNER side reliably catches.

Isolation: the fake provider and proxies listen on 127.0.0.1 with a temporary vault; the user's vault,
mappings and data directory are never touched. An http analyzer must be on this computer (checked
before any engine is built or called). While the test runs, an audit hook refuses and counts every
connection or DNS lookup made through Python's socket module to anything but loopback, in every thread
of this process; the hook proves it is active with a private event on every run, or the test refuses
to run. Native code that opens its own sockets, and a separate local analyzer service, are outside that
check; the report says only what was checked. Every server and thread is stopped on return, including
on error. The planted values are fictional; a pass covers these values only.
"""

from __future__ import annotations

import contextlib
import copy
import http.client
import ipaddress
import json
import re
import secrets
import sys
import tempfile
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import config as _config
from .config import accuracy_mode
from .engine import make_engine
from .errors import BlockedError, PiiError
from .proxy import make_server
from .vault import Vault

__all__ = ["PLANTED", "ADDRESS", "planted_values", "templates", "check_field", "changed_settings", "run",
           "format_report"]

# Values the default standard engine reliably catches. Fictional: example.com, 555-01xx, test card.
PLANTED = (
    {"key": "name", "label": "full name", "type": "PERSON", "value": "Maria Gonzalez"},
    {"key": "email", "label": "email", "type": "EMAIL_ADDRESS", "value": "maria.gonzalez@example.com"},
    {"key": "phone", "label": "phone", "type": "PHONE_NUMBER", "value": "305-555-0147"},
    {"key": "card", "label": "card number", "type": "CREDIT_CARD", "value": "4111 1111 1111 1111"},
)
# High accuracy only: standard Presidio misses it, the pinned GLiNER model masks it whole.
ADDRESS = {"key": "address", "label": "street address", "type": "STREET_ADDRESS", "value": "88 Palm Dr unit 4"}


def planted_values(accuracy: str = "standard") -> list[dict]:
    return [dict(p) for p in PLANTED] + ([dict(ADDRESS)] if accuracy == "high" else [])


SCOPE_NOTE = ("A pass covers these {n} planted values in these request shapes only. It is not a guarantee "
              "that every kind of personal data in your own text will be caught.")

ID_HEADER = "X-Verify-Id"
CLIENT_TIMEOUT = 120.0
SERVER_TIMEOUT = 60.0
ECHO_PREFIX = "You wrote: "
TOKEN_RE = re.compile(r"\[\s*[A-Za-z][A-Za-z0-9_]*_[0-9a-fA-F]{8}\s*\]")  # lenient: anything token-like
VAULT_TOKEN_RE = re.compile(r"\[[A-Z][A-Z0-9_]*_[0-9a-f]{8}\]")  # exactly what the proxy writes
SLOT_RE = re.compile(r"@@(\w+)@@")
WORD_RE = re.compile(r"[^\W_]+")  # a run of letters or digits
FIELDS = ("system text", "user message", "tool-call arguments", "tool result")


# ---------------------------------------------------------------------------
# Templates: every field is fixed text with one slot per planted value
# ---------------------------------------------------------------------------

def templates(keys) -> dict[str, str]:
    """field -> template, with @@key@@ where each planted value goes."""
    s = {k: f"@@{k}@@" for k in keys}
    high = "address" in s
    system = ("You are the office assistant for Seaside Pools. The account owner is {name} "
              "({email}, phone {phone}, stored card {card})" + (", who lives at {address}" if high else "") + ".")
    user = ("Please email {name} at {email} to confirm Friday's visit" + (" to {address}" if high else "")
            + ". Her phone is {phone} and she pays with card {card}.")
    args = {"customer": s["name"], "email": s["email"], "phone": s["phone"], "card": s["card"]}
    record = {"name": s["name"], "email": s["email"], "phone": s["phone"], "card": s["card"]}
    if high:
        args["address"] = record["address"] = s["address"]
    return {"system text": system.format(**s), "user message": user.format(**s),
            "tool-call arguments": json.dumps(args), "tool result": json.dumps({"customer": record, "status": "active"})}


def _render(template: str, values: dict) -> str:
    return SLOT_RE.sub(lambda m: values[m.group(1)], template)


def _wordlist(text: str) -> list[str]:
    return [w.lower() for w in WORD_RE.findall(text)]


def _alnum(value: str) -> str:
    return "".join(ch for ch in value.lower() if ch.isalnum())


def check_field(received: str, template: str, values: dict) -> dict[str, str]:
    """Per planted key: "clean", "leak" or "unverified".

    The literal text around each slot is located in `received` (in order); the slot is what lies
    between. After removing placeholder tokens a slot must hold no letter or digit at all.

    A literal that is gone (masked along with a value) merges the slots on both sides into one wider
    slot. There, only the missing literals' complete words, in their original order, are accepted (no
    template word can come from a planted value: templates() guarantees it, a test enforces it). Any
    other word left over is:
    - contained in exactly one of the merged values and not a piece of a template word: a leak of it;
    - contained in several, or a piece of a template word that a value also contains: "unverified";
    - in no merged value but a piece of a missing template word: harmless (a partly masked word);
    - anything else: "unverified" for every merged value.
    So a word left over is never silently accepted unless it provably cannot come from a value."""
    parts = SLOT_RE.split(template)
    lits, keys = parts[0::2], parts[1::2]
    status = {k: "clean" for k in keys}

    def mark(key: str, state: str):
        if status[key] == "clean" or (state == "leak" and status[key] == "unverified"):
            status[key] = state

    def judge(region: str, group: list[str], tmpl_words: list[str], widened: bool):
        left = _wordlist(VAULT_TOKEN_RE.sub(" ", region))
        if not widened:  # both anchors found: the slot holds exactly one value
            if left:
                mark(group[0], "leak")
            return
        i, others = 0, []
        for w in left:
            try:
                i = tmpl_words.index(w, i) + 1
            except ValueError:
                others.append(w)
        for w in others:
            piece = any(w in t and w != t for t in tmpl_words)
            owners = [k for k in group if w in _alnum(values[k])]
            if len(owners) == 1 and not piece:
                mark(owners[0], "leak")
            elif owners:
                for k in owners:
                    mark(k, "unverified")
            elif not piece:
                for k in group:
                    mark(k, "unverified")

    pos, tw, wide = 0, [], False
    if received.startswith(lits[0]):
        pos = len(lits[0])
    else:
        tw, wide = _wordlist(lits[0]), True
    group = [keys[0]]
    for j in range(1, len(keys)):
        idx = received.find(lits[j], pos)
        if idx >= 0:
            judge(received[pos:idx], group, tw, wide)
            pos, group, tw, wide = idx + len(lits[j]), [keys[j]], [], False
        else:
            group.append(keys[j])
            tw, wide = tw + _wordlist(lits[j]), True
    end = len(received) - len(lits[-1])
    if received.endswith(lits[-1]) and end >= pos:
        judge(received[pos:end], group, tw, wide)
    else:
        judge(received[pos:], group, tw + _wordlist(lits[-1]), True)
    return status


# ---------------------------------------------------------------------------
# Agent-shaped requests
# ---------------------------------------------------------------------------

_TOOL = {"name": "lookup_customer", "description": "Look up a customer record.",
         "parameters": {"type": "object", "properties": {"customer": {"type": "string"}}}}


def _openai_chat(stream: bool, f: dict) -> dict:
    return {"model": "verify-model", "stream": stream,
            "tools": [{"type": "function", "function": _TOOL}],
            "messages": [{"role": "system", "content": f["system text"]},
                         {"role": "user", "content": f["user message"]},
                         {"role": "assistant", "content": None, "tool_calls": [{
                             "id": "call_1", "type": "function",
                             "function": {"name": "lookup_customer", "arguments": f["tool-call arguments"]}}]},
                         {"role": "tool", "tool_call_id": "call_1", "content": f["tool result"]}]}


def _openai_responses(stream: bool, f: dict) -> dict:
    return {"model": "verify-model", "stream": stream, "instructions": f["system text"],
            "tools": [{"type": "function", **_TOOL}],
            "input": [{"role": "user", "content": [{"type": "input_text", "text": f["user message"]}]},
                      {"type": "function_call", "call_id": "call_1", "name": "lookup_customer",
                       "arguments": f["tool-call arguments"]},
                      {"type": "function_call_output", "call_id": "call_1", "output": f["tool result"]}]}


def _anthropic(stream: bool, f: dict) -> dict:
    return {"model": "verify-model", "max_tokens": 64, "stream": stream, "system": f["system text"],
            "tools": [{"name": _TOOL["name"], "description": _TOOL["description"],
                       "input_schema": _TOOL["parameters"]}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": f["user message"]}]},
                         {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1", "name": "lookup_customer",
                                                            "input": json.loads(f["tool-call arguments"])}]},
                         {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1",
                                                       "content": f["tool result"]}]}]}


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
                          "user message": lambda b: b["input"][0]["content"][0]["text"],
                          "tool-call arguments": lambda b: b["input"][1]["arguments"],
                          "tool result": lambda b: b["input"][2]["output"]}),
    "anthropic": ("Anthropic Messages", "/v1/messages", "/anthropic", _anthropic,
                  {"x-api-key": "verify-no-key", "anthropic-version": "2023-06-01"},
                  {"system text": lambda b: b["system"],
                   "user message": lambda b: b["messages"][0]["content"][0]["text"],
                   "tool-call arguments": lambda b: b["messages"][1]["content"][0]["input"],
                   "tool result": lambda b: b["messages"][2]["content"][0]["content"]}),
}


def _field(api: str, name: str, body) -> str | None:
    """A field as text (a JSON object field is serialized like its template), or None if absent."""
    try:
        value = APIS[api][5][name](body)
    except (KeyError, IndexError, TypeError):
        return None
    if isinstance(value, str):
        return value
    return json.dumps(value) if isinstance(value, (dict, list)) else None


# ---------------------------------------------------------------------------
# What the provider received
# ---------------------------------------------------------------------------

def _variants(value: str) -> set[str]:
    """The value as plain text, JSON-escaped, and double-escaped (JSON inside a JSON string)."""
    out = {value}
    for ascii_only in (True, False):
        once = json.dumps(value, ensure_ascii=ascii_only)[1:-1]
        out.update((once, json.dumps(once, ensure_ascii=ascii_only)[1:-1]))
    return out


def _found(haystack: str, planted: dict) -> bool:
    return any(v in haystack for v in _variants(planted["value"]))


def _load(record: dict):
    try:
        return json.loads(record["body"].decode("utf-8", "replace"))
    except ValueError:
        return None


def _inspect_direct(api: str, record: dict | None, rendered: dict, planted) -> dict:
    """Without the tool the provider must get every field exactly as sent."""
    if record is None:
        return {"received": False, "exact": False, "fields": {}, "values": {p["key"]: False for p in planted}}
    body = _load(record)
    got = {name: _field(api, name, body) for name in FIELDS}
    fields = {name: got[name] == rendered[name] for name in FIELDS}
    values = {p["key"]: all(g is not None and p["value"] in g for g in got.values()) for p in planted}
    return {"received": True, "exact": all(fields.values()), "fields": fields, "values": values}


def _inspect_proxied(api: str, record: dict | None, tmpl: dict, values: dict, planted) -> dict:
    """With the tool: per field and per value "clean", "leak" or "unverified"."""
    keys = [p["key"] for p in planted]
    if record is None:
        return {"received": False, "values": {k: "unverified" for k in keys}, "fields": {}}
    body = _load(record)
    whole = "\n".join([record["body"].decode("utf-8", "replace"), record["path"], *record["headers"].values()])
    fields = {}
    for name in FIELDS:
        got = _field(api, name, body)
        fields[name] = {k: "unverified" for k in keys} if got is None else check_field(got, tmpl[name], values)
    status = {}
    for p in planted:
        seen = {f[p["key"]] for f in fields.values()}
        status[p["key"]] = ("leak" if "leak" in seen or _found(whole, p)
                            else "unverified" if "unverified" in seen else "clean")
    return {"received": True, "values": status, "fields": fields}


# ---------------------------------------------------------------------------
# Fake provider
# ---------------------------------------------------------------------------

def _sse(name: str | None, obj) -> bytes:
    data = obj if isinstance(obj, str) else json.dumps(obj, separators=(",", ":"))
    return (f"event: {name}\n" if name else "").encode() + f"data: {data}\n\n".encode()


def _pieces(s: str, n: int) -> list[str]:
    return [s[i:i + n] for i in range(0, len(s), n)] or [""]


def _reply(api: str, stream: bool, echo: str) -> tuple[str, bytes | list[bytes]]:
    """A reply echoing the user message exactly as the provider received it, in the text and in
    tool-call arguments, so order and separators are kept. Streamed replies are cut into small pieces
    so placeholders are split across deltas."""
    text = ECHO_PREFIX + echo
    args = json.dumps({"note": echo})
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
                "content": [{"type": "text", "text": text}, {**tool, "input": {"note": echo}}],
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
                    body = json.loads(raw or b"{}")
                except ValueError:
                    body = {}
                stream = bool(body.get("stream")) if isinstance(body, dict) else False
                self._send(200, *_reply(api, stream, _field(api, "user message", body) or ""))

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


def _client_view(api: str, stream: bool, raw: bytes) -> tuple[str, dict]:
    """(reply text, tool-call arguments) as a client SDK would assemble them."""
    if not stream:
        obj = json.loads(raw)
        if api == "openai_chat":
            msg = obj["choices"][0]["message"]
            return msg["content"], json.loads(msg["tool_calls"][0]["function"]["arguments"])
        if api == "anthropic":
            text = "".join(b["text"] for b in obj["content"] if b["type"] == "text")
            return text, next(b["input"] for b in obj["content"] if b["type"] == "tool_use")
        text = "".join(c["text"] for o in obj["output"] if o["type"] == "message" for c in o["content"])
        return text, json.loads(next(o["arguments"] for o in obj["output"] if o["type"] == "function_call"))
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
    return "".join(text), json.loads("".join(args))


def _restore_check(api: str, stream: bool, status: int, raw: bytes, original: str,
                   provider_saw: str | None) -> tuple[bool, str]:
    """The provider echoed the user message it received; the client must get the original back exactly."""
    if status != 200:
        return False, f"no reply (HTTP {status})"
    left = TOKEN_RE.findall(raw.decode("utf-8", "replace"))
    if left:
        return False, f"{len(left)} placeholder(s) left in the reply"
    try:
        text, args = _client_view(api, stream, raw)
    except (ValueError, KeyError, IndexError, TypeError, StopIteration):
        return False, "reply could not be read"
    if provider_saw is None or provider_saw == original:
        return False, "nothing in the message was replaced, so restoring could not be checked"
    if text != ECHO_PREFIX + original:
        return False, "reply text did not come back exactly as written"
    if not isinstance(args, dict) or args.get("note") != original:
        return False, "tool-call arguments did not come back exactly as written"
    return True, ""


# ---------------------------------------------------------------------------
# Network guard: nothing but loopback while the test runs
# ---------------------------------------------------------------------------

class _NetworkBlocked(ConnectionRefusedError):
    """Raised inside any socket call that would leave this computer during the test. An OSError, so
    libraries treat it like an unreachable network (and fail closed or fall back offline)."""


_NET = {"depth": 0, "blocked": [], "probes": set()}
_NET_LOCK = threading.Lock()
_NET_EVENTS = frozenset({"socket.connect", "socket.sendto", "socket.sendmsg", "socket.getaddrinfo",
                         "socket.gethostbyname", "socket.gethostbyaddr", "socket.getnameinfo"})
_PROBE_EVENT = "presidio_pii.verify.probe"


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
    if event == _PROBE_EVENT:
        _NET["probes"].add(args[0])
        return
    if not _NET["depth"] or event not in _NET_EVENTS:
        return
    if _host_is_local(_event_host(event, args)):
        return
    with _NET_LOCK:
        _NET["blocked"].append(event)  # the kind only: hostnames may come from unrelated threads
    raise _NetworkBlocked("presidio-pii verify blocked a connection outside this computer")


def _net_guard_active() -> bool:
    return _NET["depth"] > 0


@contextlib.contextmanager
def _network_guard():
    """While active, every connection or DNS lookup to anything but loopback, in any thread of this
    process, is refused and counted. The hook is installed once (Python cannot remove one) and is inert
    outside the guard. A private audit event proves on every run that the hook really is called:
    another hook can silently refuse new hooks."""
    with _NET_LOCK:
        if not _NET.get("installed"):
            sys.addaudithook(_audit)
            _NET["installed"] = True
    nonce = secrets.token_hex(8)
    sys.audit(_PROBE_EVENT, nonce)
    if nonce not in _NET["probes"]:
        raise BlockedError("The leak test could not install its network check (another audit hook in this "
                           "process refused it), so it cannot promise that nothing leaves this computer.")
    _NET["probes"].discard(nonce)
    with _NET_LOCK:
        if _NET["depth"] == 0:
            _NET["blocked"] = []
        _NET["depth"] += 1
        start = len(_NET["blocked"])
    try:
        yield lambda: list(_NET["blocked"][start:])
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

# Keys that do not affect what is detected (where things run, how long they are kept).
_NOT_DETECTION = ("backend", "analyzer_url", "anonymizer_url", "mapping_ttl_hours", "gateway.port", "gateway.proxy_port",
                  "gateway.vault_ttl_days", "gateway.upstreams", "gateway.upstream_timeout",
                  "gateway.allowed_origins")
_TYPE_LISTS = ("blocked_entity_types", "gateway.skip_entity_types")
_ALLOW_LISTS = ("allow_list", "gateway.allow_list")
_MISSING = object()


def _defaults() -> dict:
    with open(Path(_config.__file__).with_name("default_config.json"), encoding="utf-8") as fh:
        return json.load(fh)


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if str(k).startswith("_") or any(key == n or key.startswith(n + ".") for n in _NOT_DETECTION):
            continue
        if isinstance(v, dict) and v:
            out.update(_flatten(v, key + "."))
        else:
            out[key] = v
    return out


def _num(v, default=0.0) -> float | None:
    if v is _MISSING or v is None:
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def changed_settings(cfg: dict) -> list[dict]:
    """Every detection setting that differs from the bundled defaults, by key name (values are never
    shown: they may be real data), each marked `weakens` if it is known to make masking weaker.
    Expects an effective config (defaults merged in, as load_config returns); keys it does not set are
    taken to be at their default."""
    dflt = _defaults()
    a, b = _flatten(cfg), _flatten(dflt)
    hidden = set(cfg.get("blocked_entity_types") or []) | set((cfg.get("gateway") or {}).get("skip_entity_types") or [])
    out = []
    # A default GLiNER label can be removed (set to null): compare the union of label keys.
    has_labels = isinstance((cfg.get("gliner") or {}).get("labels"), dict)
    labels = {k for k in b if k.startswith("gliner.labels.")} if has_labels else set()
    for key in sorted(set(a) | labels):  # load_config merges the defaults in, so other keys are all in `a`
        new, old = a.get(key, _MISSING), b.get(key, _MISSING)
        if key in _TYPE_LISTS + _ALLOW_LISTS:
            new_set = set(new) if isinstance(new, list) else set()
            old_set = set(old) if isinstance(old, list) else set()
            if new_set == old_set:
                continue
            weakens = bool(new_set - old_set)
        else:
            if new == old:
                continue
            weakens = False
            if key.startswith("min_scores.") or key == "default_min_score":
                n, o = _num(new), _num(old)
                weakens = n is None or o is None or n > o
            elif key == "gateway.include_system":
                weakens = new is False
            elif key == "gliner.threshold":
                n, o = _num(new, None), _num(old, None)
                weakens = n is None or o is None or n > o
            elif key.startswith("gliner.labels."):
                weakens = not isinstance(new, str) or new in hidden  # removed, or now never masked
        out.append({"key": key, "weakens": weakens})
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
    Raises BlockedError if the network check cannot be installed, or the engine cannot be created or
    loaded, before any request is sent.
    """
    t0 = time.monotonic()
    accuracy = accuracy_mode(cfg)
    planted = planted_values(accuracy)
    _require_local(cfg, engine, backend)
    with _network_guard() as blocked:
        result = _run(cfg, _resolve_engine(cfg, engine, backend), accuracy, planted)
        events = blocked()
    result["network"] = {"blocked": len(events), "kinds": sorted(set(events))}
    result["settings"] = {"accuracy": accuracy, "backend": result.pop("_backend"),
                          "presets": list(cfg.get("presets") or []),
                          "config_files": max(0, len(cfg.get("_sources") or []) - 1),
                          "changed": changed_settings(cfg)}
    result["duration_s"] = round(time.monotonic() - t0, 2)
    return result


def _run(cfg: dict, engine, accuracy: str, planted: list[dict]) -> dict:
    pcfg = copy.deepcopy(cfg)
    gw = pcfg["gateway"] = dict(pcfg.get("gateway") or {})
    gw["upstream_timeout"] = min(float(gw.get("upstream_timeout", SERVER_TIMEOUT)), SERVER_TIMEOUT)
    switch = _Switchable(engine)
    down_engine = _DownEngine(accuracy)
    values = {p["key"]: p["value"] for p in planted}
    tmpl = templates(values)
    rendered = {name: _render(t, values) for name, t in tmpl.items()}
    outage_fields = {**rendered, "user message": (
        f"New request: call {values['name']} on {values['phone']} and send the receipt for card {values['card']} "
        f"to {values['email']}." + (f" The job is at {values['address']}." if "address" in values else ""))}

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

        for api, (label, path, prefix, build, headers, _getters) in APIS.items():
            for stream in (False, True):
                rid = f"{api}-{'stream' if stream else 'json'}"
                body = build(stream, rendered)
                status_d, _ = _send(provider_port, path, body, {**headers, ID_HEADER: "direct-" + rid})
                status_p, raw_p = _send(proxy_port, prefix + path, body, {**headers, ID_HEADER: "proxied-" + rid})
                rec_p = provider.records.get("proxied-" + rid)
                direct = {"status": status_d, **_inspect_direct(api, provider.records.get("direct-" + rid),
                                                                rendered, planted)}
                proxied = {"status": status_p, **_inspect_proxied(api, rec_p, tmpl, values, planted)}
                saw = _field(api, "user message", _load(rec_p)) if rec_p else None
                proxied["restored"], proxied["restore_detail"] = _restore_check(
                    api, stream, status_p, raw_p, rendered["user message"], saw)
                requests.append({"api": api, "label": label, "stream": stream, "direct": direct, "proxied": proxied})
                status_x, _ = _send(down_port, prefix + path, body, {**headers, ID_HEADER: "down-" + rid})
                down.append(status_x)

        # The engine fails after the proxy has served requests: new (uncached) text must be refused.
        switch.down = True
        for api, (label, path, prefix, build, headers, _getters) in APIS.items():
            status_o, _ = _send(proxy_port, prefix + path, build(False, outage_fields),
                                {**headers, ID_HEADER: "outage-" + api})
            outage.append(status_o)
        counts = {k: provider.count(k + "-") for k in ("direct", "proxied", "down", "outage")}

    engine_down = {"accuracy": accuracy, "requests": len(down), "refused": sum(s == 503 for s in down),
                   "forwarded": counts["down"], "analyze_calls": down_engine.calls}
    outage_res = {"requests": len(outage), "refused": sum(s == 503 for s in outage), "forwarded": counts["outage"],
                  "analyze_calls": switch.calls_while_down}
    checks = [
        {"name": "direct_run_leaks_everything",
         "ok": all(r["direct"]["received"] and r["direct"]["status"] == 200 and r["direct"]["exact"] for r in requests),
         "detail": "Without the tool the provider must receive every field exactly as sent, with every planted "
                   "value complete; if not, the test itself is broken."},
        {"name": "proxied_forwarded",
         "ok": all(r["proxied"]["received"] and r["proxied"]["status"] == 200 for r in requests),
         "detail": "Every request sent through the proxy must reach the provider."},
        {"name": "proxied_clean",
         "ok": all(r["proxied"]["received"] and set(r["proxied"]["values"].values()) == {"clean"} for r in requests),
         "detail": "With the tool no letter or digit of any planted value may reach the provider, in any field; "
                   "a value that could not be verified counts as a failure."},
        {"name": "replies_restored",
         "ok": all(r["proxied"]["restored"] for r in requests),
         "detail": "Replies must come back exactly as the original text (streaming and not)."},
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


_SHOWN = {"clean": "clean", "leak": "LEAK", "unverified": "COULD NOT VERIFY"}


def format_report(result: dict) -> str:
    """Plain-text table of a run() result."""
    planted = result["planted"]
    by_api: dict[str, list[dict]] = {}
    for r in result["requests"]:
        by_api.setdefault(r["label"], []).append(r)

    def mode(r):
        return "streaming" if r["stream"] else "normal"

    def direct(rows, p):
        if not all(r["direct"]["received"] for r in rows):
            return "NOT RECEIVED"
        return "LEAK" if all(r["direct"]["values"][p["key"]] for r in rows) else "INCOMPLETE"

    def proxied(rows, p):
        if not all(r["proxied"]["received"] for r in rows):
            return "NOT RECEIVED"
        states = [r["proxied"]["values"][p["key"]] for r in rows]
        worst = "leak" if "leak" in states else "unverified" if "unverified" in states else "clean"
        if worst == "clean" or len(set(states)) == 1:
            return _SHOWN[worst]
        return f"{_SHOWN[worst]} ({', '.join(mode(r) for r, s in zip(rows, states) if s == worst)})"

    st = result.get("settings") or {}
    changed = st.get("changed") or []
    w_api = max(len("Request"), *(len(k) for k in by_api))
    w_val = max(len("Planted value"), *(len(f"{p['label']}: {p['value']}") for p in planted))
    lines = ["presidio-pii leak test",
             f"Detection engine: {result['engine']}",
             f"Tested with your own detection settings (accuracy {st.get('accuracy', '?')}, "
             f"backend {st.get('backend', '?')}, presets: {', '.join(st.get('presets') or []) or 'none'}, "
             f"config files: {st.get('config_files', 0)}).",
             "Settings changed from the defaults:" + (" none" if not changed else "")]
    lines += [f"  - {c['key']}" + ("  (weakens protection)" if c["weakens"] else "") for c in changed]
    lines += ["", "What the AI provider received:",
              f"{'Request':<{w_api}}  {'Planted value':<{w_val}}  {'Without tool':<14}  With tool"]
    lines.append("-" * len(lines[-1]) + "-" * 12)
    for label, rows in by_api.items():
        for i, p in enumerate(planted):
            lines.append(f"{label if i == 0 else '':<{w_api}}  {p['label'] + ': ' + p['value']:<{w_val}}  "
                         f"{direct(rows, p):<14}  {proxied(rows, p)}")
    names = {p["key"]: p["label"] for p in planted}
    bad = [(r, f, {k: s for k, s in st_.items() if s != "clean"})
           for r in result["requests"] for f, st_ in r["proxied"]["fields"].items()]
    bad = [b for b in bad if b[2]]
    if bad:
        lines += ["", "Problems with the tool, by field:"]
        for r, f, st_ in bad:
            lines.append(f"  {r['label']} ({mode(r)}), {f}: "
                         + ", ".join(f"{names[k]} {_SHOWN[s]}" for k, s in st_.items()))
        if any("unverified" in st_.values() for _, _, st_ in bad):
            lines.append("  COULD NOT VERIFY: the words around the value were changed too, so the test could not "
                         "tell which value the remaining text belongs to. Counted as a failure.")
    lines += ["", "Replies restored for you (the original text came back exactly):"]
    for label, rows in by_api.items():
        parts = []
        for r in rows:
            ok, why = r["proxied"]["restored"], r["proxied"]["restore_detail"]
            parts.append(f"{mode(r)}: {'yes' if ok else 'NO (' + why + ')'}")
        lines.append(f"  {label:<{w_api}}  " + "   ".join(parts))
    d, o = result["engine_down"], result["outage"]
    lines += ["", f"Detection engine down ({d['accuracy']} mode): {d['refused']} of {d['requests']} requests refused, "
                  f"{d['forwarded']} reached the provider.",
              f"Engine failing after the proxy had served requests: {o['refused']} of {o['requests']} new requests "
              f"refused, {o['forwarded']} reached the provider."]
    net = result.get("network") or {}
    lines += ["", "Network: the fake AI provider and the proxy ran on 127.0.0.1; no API key was used."]
    if net.get("blocked"):
        lines.append(f"{net['blocked']} attempt(s) to reach outside this computer were blocked "
                     f"({', '.join(net.get('kinds') or [])}).")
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
        res = run(load_config(), backend="local")
    except PiiError as exc:
        sys.stderr.write(json.dumps(exc.to_dict()) + "\n")
        sys.exit(exc.exit_code)
    sys.stdout.write(format_report(res))
    sys.exit(0 if res["passed"] else 1)
