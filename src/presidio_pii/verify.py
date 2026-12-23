"""Leak test: see exactly what an AI provider receives, with and without the proxy. No API key needed.

`run()` starts a throwaway fake provider and the real proxy on random loopback ports, sends the same
agent-shaped requests (OpenAI Chat, OpenAI Responses, Anthropic Messages, each with system text, a
user message, tool-call arguments and a tool result) once directly and once through the proxy, and
records the raw bytes the provider received. It also checks that replies are restored (streaming and
not) and that nothing is forwarded when the detection engine is down.

Everything runs on 127.0.0.1 with a temporary vault: the user's vault, mappings and data directory
are never touched, nothing leaves the machine, and every server and thread is stopped on return,
including on error. The planted values are fictional; a pass covers these values only.
"""

from __future__ import annotations

import contextlib
import copy
import http.client
import ipaddress
import json
import re
import tempfile
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .engine import make_engine
from .errors import BlockedError, PiiError
from .proxy import make_server
from .vault import Vault

__all__ = ["PLANTED", "run", "format_report"]

# Values the default standard engine reliably catches. Fictional: example.com, 555-01xx, test card.
PLANTED = (
    {"key": "name", "label": "full name", "type": "PERSON", "value": "Maria Gonzalez"},
    {"key": "email", "label": "email", "type": "EMAIL_ADDRESS", "value": "maria.gonzalez@example.com"},
    {"key": "phone", "label": "phone", "type": "PHONE_NUMBER", "value": "305-555-0147"},
    {"key": "card", "label": "card number", "type": "CREDIT_CARD", "value": "4111 1111 1111 1111"},
)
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

def _texts():
    v = {p["key"]: p["value"] for p in PLANTED}
    system = (f"You are the office assistant for Seaside Pools. The account owner is {v['name']} "
              f"({v['email']}, phone {v['phone']}, card on file {v['card']}).")
    user = (f"Please email {v['name']} at {v['email']} to confirm Friday's visit. Her phone is {v['phone']} "
            f"and she pays with card {v['card']}.")
    args = {"customer": v["name"], "email": v["email"], "phone": v["phone"], "card": v["card"]}
    result = json.dumps({"customer": {"name": v["name"], "email": v["email"], "phone": v["phone"],
                                      "card": v["card"]}, "status": "active"})
    return system, user, args, result


_TOOL = {"name": "lookup_customer", "description": "Look up a customer record.",
         "parameters": {"type": "object", "properties": {"customer": {"type": "string"}}}}


def _openai_chat(stream: bool) -> dict:
    system, user, args, result = _texts()
    return {"model": "verify-model", "stream": stream,
            "tools": [{"type": "function", "function": _TOOL}],
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user},
                         {"role": "assistant", "content": None, "tool_calls": [{
                             "id": "call_1", "type": "function",
                             "function": {"name": "lookup_customer", "arguments": json.dumps(args)}}]},
                         {"role": "tool", "tool_call_id": "call_1", "content": result}]}


def _openai_responses(stream: bool) -> dict:
    system, user, args, result = _texts()
    return {"model": "verify-model", "stream": stream, "instructions": system,
            "tools": [{"type": "function", **_TOOL}],
            "input": [{"role": "user", "content": [{"type": "input_text", "text": user}]},
                      {"type": "function_call", "call_id": "call_1", "name": "lookup_customer",
                       "arguments": json.dumps(args)},
                      {"type": "function_call_output", "call_id": "call_1", "output": result}]}


def _anthropic(stream: bool) -> dict:
    system, user, args, result = _texts()
    return {"model": "verify-model", "max_tokens": 64, "stream": stream, "system": system,
            "tools": [{"name": _TOOL["name"], "description": _TOOL["description"],
                       "input_schema": _TOOL["parameters"]}],
            "messages": [{"role": "user", "content": [{"type": "text", "text": user}]},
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
    if any(v in haystack for v in _variants(planted["value"])):
        return True
    if planted["type"] == "PERSON":  # a half-masked name still leaks
        return any(re.search(rf"(?<![A-Za-z]){re.escape(part)}(?![A-Za-z])", haystack)
                   for part in planted["value"].split() if len(part) >= 3)
    return False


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


def _inspect(api: str, record: dict | None) -> dict:
    """What the provider got for one request: per planted value, and per field."""
    if record is None:
        return {"received": False, "leaked": {p["key"]: False for p in PLANTED}, "fields": {}}
    raw = record["body"].decode("utf-8", "replace")
    whole = "\n".join([raw, record["path"], *record["headers"].values()])
    fields: dict[str, list[str] | None] = {}
    try:
        body = json.loads(raw)
    except ValueError:
        body = None
    for name, getter in APIS[api][5].items():
        try:
            text = "\n".join(_leaves(getter(body)))
        except (KeyError, IndexError, TypeError):
            fields[name] = None  # field missing from what arrived
            continue
        fields[name] = [p["key"] for p in PLANTED if _found(text, p)]
    return {"received": True, "leaked": {p["key"]: _found(whole, p) for p in PLANTED}, "fields": fields}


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
# Servers
# ---------------------------------------------------------------------------

class _DownEngine:
    def analyze(self, text, ad_hoc=None):
        raise BlockedError("detection engine down (leak test)")


def _is_loopback_url(url: str) -> bool:
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _resolve_engine(cfg: dict, engine):
    if engine is None:
        engine = make_engine(cfg)  # honours the configured backend; errors propagate (fail closed)
        url = getattr(engine, "analyzer_url", None)
        if url and not _is_loopback_url(url):
            raise BlockedError("The leak test only runs against a detection engine on this computer; "
                               "the configured analyzer is remote.")
    load = getattr(engine, "load", None)
    if callable(load):
        try:
            load()
        except BlockedError:
            raise
        except Exception as exc:
            raise BlockedError(f"Detection engine failed to load: {exc.__class__.__name__}") from exc
    return engine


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

def run(cfg: dict, engine=None) -> dict:
    """Run the leak test. Returns a result dict; `passed` is True only if every check holds.

    engine=None builds the engine from cfg (the same backend and accuracy the proxy would use).
    Raises BlockedError if that engine cannot be created or loaded, before anything is sent.
    """
    t0 = time.monotonic()
    engine = _resolve_engine(cfg, engine)
    pcfg = copy.deepcopy(cfg)
    gw = pcfg["gateway"] = dict(pcfg.get("gateway") or {})
    gw["upstream_timeout"] = min(float(gw.get("upstream_timeout", SERVER_TIMEOUT)), SERVER_TIMEOUT)

    requests, down = [], []
    with tempfile.TemporaryDirectory(prefix="presidio-pii-verify-", ignore_cleanup_errors=True) as tmp, \
            contextlib.ExitStack() as stack:
        provider = _FakeProvider()
        _start(stack, provider.server)
        vault = Vault(Path(tmp) / "vault.json", key_path=Path(tmp) / "vault.key", ttl_days=None)
        proxy_port = _proxy(stack, pcfg, engine, vault, provider.base)
        down_vault = Vault(Path(tmp) / "down-vault.json", key_path=Path(tmp) / "down-vault.key", ttl_days=None)
        down_port = _proxy(stack, pcfg, _DownEngine(), down_vault, provider.base)
        provider_port = int(provider.base.rsplit(":", 1)[1])

        for api, (label, path, prefix, build, headers, _fields) in APIS.items():
            for stream in (False, True):
                rid = f"{api}-{'stream' if stream else 'json'}"
                body = build(stream)
                status_d, _ = _send(provider_port, path, body, {**headers, ID_HEADER: "direct-" + rid})
                status_p, raw_p = _send(proxy_port, prefix + path, body, {**headers, ID_HEADER: "proxied-" + rid})
                direct = {"status": status_d, **_inspect(api, provider.records.get("direct-" + rid))}
                proxied = {"status": status_p, **_inspect(api, provider.records.get("proxied-" + rid))}
                clean = [p for p in PLANTED if proxied["received"] and not proxied["leaked"][p["key"]]]
                proxied["restored"], proxied["restore_detail"] = _restore_check(api, stream, status_p, raw_p, clean)
                requests.append({"api": api, "label": label, "stream": stream, "direct": direct, "proxied": proxied})
                status_x, _ = _send(down_port, prefix + path, body, {**headers, ID_HEADER: "down-" + rid})
                down.append(status_x)
        counts = {k: provider.count(k + "-") for k in ("direct", "proxied", "down")}

    def all_fields(side, want):
        return all(r[side]["fields"].get(f) is not None and set(r[side]["fields"][f]) == want
                   for r in requests for f in APIS[r["api"]][5])

    every = {p["key"] for p in PLANTED}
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
         "detail": "With the tool no planted value may reach the provider."},
        {"name": "replies_restored",
         "ok": all(r["proxied"]["restored"] for r in requests),
         "detail": "Placeholders in replies must be turned back into the real values (streaming and not)."},
        {"name": "engine_down_blocks",
         "ok": counts["down"] == 0 and all(s == 503 for s in down),
         "detail": "With the detection engine down nothing may be forwarded."},
    ]
    describe = getattr(engine, "describe", None)
    return {
        "passed": all(c["ok"] for c in checks),
        "engine": describe() if callable(describe) else engine.__class__.__name__,
        "planted": [dict(p) for p in PLANTED],
        "requests": requests,
        "engine_down": {"requests": len(down), "refused": sum(s == 503 for s in down), "forwarded": counts["down"]},
        "provider_requests": counts,
        "checks": checks,
        "duration_s": round(time.monotonic() - t0, 2),
        "scope_note": SCOPE_NOTE.format(n=len(PLANTED)),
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

    w_api = max(len("Request"), *(len(k) for k in by_api))
    w_val = max(len("Planted value"), *(len(f"{p['label']}: {p['value']}") for p in planted))
    lines = ["presidio-pii leak test",
             "Fake AI provider and proxy on this computer only. No API key; nothing was sent to the internet.",
             f"Detection engine: {result['engine']}", "",
             "What the AI provider received:",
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
    d = result["engine_down"]
    lines += ["", f"Detection engine down: {d['refused']} of {d['requests']} requests refused, "
                  f"{d['forwarded']} reached the provider.", ""]
    failed = [c for c in result["checks"] if not c["ok"]]
    for c in failed:
        lines.append(f"FAILED: {c['detail']}")
    lines.append(f"RESULT: {'PASS' if result['passed'] else 'FAIL'}  ({result['duration_s']} s)")
    lines.append("Note: " + result["scope_note"])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":  # pragma: no cover - manual check; the CLI wires `presidio-pii verify`
    import sys

    from .config import load_config

    try:
        res = run(load_config())
    except PiiError as exc:
        sys.stderr.write(json.dumps(exc.to_dict()) + "\n")
        sys.exit(exc.exit_code)
    sys.stdout.write(format_report(res))
    sys.exit(0 if res["passed"] else 1)
