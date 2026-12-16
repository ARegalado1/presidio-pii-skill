"""Offline tests for the PII-scrubbing reverse proxy. All PII here is fictional.

A fake upstream (http.server on 127.0.0.1:0) records what it receives and returns canned replies;
the proxy runs with a regex FakeEngine, so the real spaCy model is never loaded.
"""

from __future__ import annotations

import http.client
import itertools
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from presidio_pii.core import restore_vault
from presidio_pii.errors import BlockedError
from presidio_pii.proxy import SSERestorer, StreamRestorer, make_server, restore_obj
from presidio_pii.service import Scrubber
from presidio_pii.vault import Vault

NAME = "Maria Gonzalez"
EMAIL = "maria@example.com"
QUOTED = 'Lena "Lee" Park'
PATTERNS = {
    "PERSON": r'Maria Gonzalez|Lena "Lee" Park',
    "EMAIL_ADDRESS": r"\bmaria@example\.com\b",
}
CFG = {"blocked_entity_types": [], "min_scores": {}, "allow_list": [], "gateway": {}}
AUTH = "Bearer sk-test-not-a-real-key"


class FakeEngine:
    def analyze(self, text, ad_hoc=None):
        return [{"entity_type": etype, "start": m.start(), "end": m.end(), "score": 0.99}
                for etype, rx in PATTERNS.items() for m in re.finditer(rx, text)]


class DeadEngine:
    def analyze(self, text, ad_hoc=None):
        raise BlockedError("analyzer down (test)")


class BuggyEngine:
    def analyze(self, text, ad_hoc=None):
        raise RuntimeError("unexpected failure")


# ---------------------------------------------------------------------------
# Fake upstream
# ---------------------------------------------------------------------------

class Upstream:
    def __init__(self):
        self.requests: list[dict] = []
        self.routes: dict[tuple[str, str], object] = {}
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _any(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(n) if n else b""
                outer.requests.append({"method": self.command, "path": self.path, "body": body,
                                       "headers": {k.lower(): v for k, v in self.headers.items()}})
                route = outer.routes.get((self.command, self.path.split("?")[0]))
                if route is None:
                    return self._reply(404, "application/json", b'{"error":{"message":"no route"}}')
                if callable(route):
                    return route(self)
                self._reply(*route)

            def _reply(self, status, ctype, body, headers=()):
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                for k, v in headers:
                    self.send_header(k, v)
                if isinstance(body, bytes):
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:  # SSE: one write per event, close-delimited (HTTP/1.0)
                    self.end_headers()
                    for chunk in body:
                        self.wfile.write(chunk)
                        self.wfile.flush()

            do_GET = do_POST = _any

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.server.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, args=(0.05,), daemon=True)
        self.thread.start()

    def stop(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def upstream():
    up = Upstream()
    yield up
    up.stop()


@pytest.fixture
def vault(tmp_path):
    return Vault(tmp_path / "vault.json")


@pytest.fixture
def start_proxy(tmp_path, monkeypatch, upstream, vault):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        monkeypatch.delenv(var, raising=False)
    servers = []

    def _start(engine=None, **kw):
        ups = {"openai": upstream.base, "anthropic": upstream.base, "openrouter": upstream.base + "/api"}
        if "scrubber" not in kw:
            kw["engine"] = engine or FakeEngine()
            kw["vault"] = vault
        srv = make_server(CFG, host="127.0.0.1", port=0, upstreams=ups, **kw)
        threading.Thread(target=srv.serve_forever, args=(0.05,), daemon=True).start()
        servers.append(srv)
        return srv.server_address[1]

    yield _start
    for srv in servers:
        srv.shutdown()
        srv.server_close()


def call(port, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    h = {"Authorization": AUTH}
    data = None
    if body is not None:
        data = json.dumps(body).encode() if isinstance(body, (dict, list)) else body
        h["Content-Type"] = "application/json"
    h.update(headers or {})
    conn.request(method, path, body=data, headers=h)
    resp = conn.getresponse()
    raw = resp.read()
    hdrs = {k.lower(): v for k, v in resp.getheaders()}
    conn.close()
    return resp.status, hdrs, raw


def sse(events):
    """Encode [(event_name|None, obj|'[DONE]'), ...] as a list of SSE byte chunks."""
    out = []
    for name, obj in events:
        data = obj if isinstance(obj, str) else json.dumps(obj, separators=(",", ":"))
        out.append((f"event: {name}\n" if name else "").encode() + f"data: {data}\n\n".encode())
    return out


def parse_sse(raw: bytes):
    out = []
    for block in raw.decode("utf-8").split("\n\n"):
        name, data = None, []
        for line in block.splitlines():
            if line.startswith("event:"):
                name = line[6:].strip()
            elif line.startswith("data:"):
                data.append(line[5:].lstrip())
        if data:
            d = "\n".join(data)
            out.append((name, d if d == "[DONE]" else json.loads(d)))
    return out


def toks(vault):
    return (vault.token_for("PERSON", NAME), vault.token_for("EMAIL_ADDRESS", EMAIL),
            vault.token_for("PERSON", QUOTED))


def assert_no_raw_pii(body: bytes):
    text = body.decode("utf-8")
    for raw in (NAME, EMAIL, "Lena", "Lee"):
        assert raw not in text


USER_MSG = f"Email {EMAIL} and {QUOTED} about {NAME}."


# ---------------------------------------------------------------------------
# (a) OpenAI chat, non-streaming
# ---------------------------------------------------------------------------

def test_openai_chat_nonstream_scrubs_and_restores(start_proxy, upstream, vault):
    tp, te, tl = toks(vault)
    args = json.dumps({"to": te, "name": tp, "cc_name": tl})
    reply = {"id": "chatcmpl-1", "object": "chat.completion", "choices": [{
        "index": 0, "finish_reason": "tool_calls",
        "message": {"role": "assistant", "content": f"Sure, emailing {tp} at {te}.",
                    "reasoning_content": f"thinking about {tp}",
                    "tool_calls": [{"id": "call_1", "type": "function",
                                    "function": {"name": "send_email", "arguments": args}}]}}]}
    upstream.routes[("POST", "/v1/chat/completions")] = (200, "application/json", json.dumps(reply).encode())
    port = start_proxy()
    req = {"model": "gpt-test", "messages": [{"role": "system", "content": f"You assist {NAME}."},
                                             {"role": "user", "content": USER_MSG}]}
    status, hdrs, raw = call(port, "POST", "/openai/v1/chat/completions", req)
    assert status == 200, raw

    sent = upstream.requests[0]
    assert sent["path"] == "/v1/chat/completions"
    assert_no_raw_pii(sent["body"])
    body = json.loads(sent["body"])
    assert body["messages"][1]["content"] == f"Email {te} and {tl} about {tp}."
    assert body["messages"][0]["content"] == f"You assist {tp}."  # include_system defaults to True
    assert sent["headers"]["authorization"] == AUTH
    assert sent["headers"]["accept-encoding"] == "identity"
    assert sent["headers"]["host"] == f"127.0.0.1:{upstream.port}"
    assert int(hdrs["x-pii-scrubbed"]) == 4

    msg = json.loads(raw)["choices"][0]["message"]
    assert msg["content"] == f"Sure, emailing {NAME} at {EMAIL}."
    assert msg["reasoning_content"] == f"thinking about {tp}"  # sent back verbatim next turn: never restored
    restored_args = msg["tool_calls"][0]["function"]["arguments"]
    assert json.loads(restored_args) == {"to": EMAIL, "name": NAME, "cc_name": QUOTED}


def test_shared_scrubber_and_openrouter_base_path(start_proxy, upstream, vault):
    tp, _, _ = toks(vault)
    upstream.routes[("POST", "/api/v1/chat/completions")] = (
        200, "application/json", json.dumps({"choices": [{"index": 0, "message": {"content": f"Hi {tp}"}}]}).encode())
    scrubber = Scrubber(CFG, lambda: FakeEngine(), vault)
    port = start_proxy(scrubber=scrubber)
    status, _, raw = call(port, "POST", "/openrouter/v1/chat/completions",
                          {"model": "m", "messages": [{"role": "user", "content": f"I am {NAME}"}]})
    assert status == 200
    assert upstream.requests[0]["path"] == "/api/v1/chat/completions"
    assert_no_raw_pii(upstream.requests[0]["body"])
    assert json.loads(raw)["choices"][0]["message"]["content"] == f"Hi {NAME}"
    assert scrubber.stats["entities"] == 1


def test_upstream_error_body_is_relayed_and_restored(start_proxy, upstream, vault):
    tp, _, _ = toks(vault)
    err = {"error": {"type": "invalid_request_error", "message": f"Unknown recipient {tp}"}}
    upstream.routes[("POST", "/v1/messages")] = (400, "application/json", json.dumps(err).encode())
    port = start_proxy()
    status, _, raw = call(port, "POST", "/anthropic/v1/messages",
                          {"model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": NAME}]})
    assert status == 400
    assert json.loads(raw)["error"]["message"] == f"Unknown recipient {NAME}"


# ---------------------------------------------------------------------------
# (b) OpenAI chat streaming
# ---------------------------------------------------------------------------

def test_openai_chat_stream_split_tokens(start_proxy, upstream, vault):
    tp, te, tl = toks(vault)
    args = json.dumps({"name": tl, "email": te})
    a1, a2, a3 = args[:12], args[12:19], args[19:]  # splits the [PERSON_...] token inside the JSON
    base = {"id": "chatcmpl-s", "object": "chat.completion.chunk", "created": 1, "model": "gpt-test"}

    def chunk(delta, finish=None):
        return (None, {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})

    def tool(arg, first=False):
        tc = {"index": 0, "function": {"arguments": arg}}
        if first:
            tc.update(id="call_1", type="function")
            tc["function"]["name"] = "lookup"
        return chunk({"tool_calls": [tc]})

    events = [chunk({"role": "assistant", "content": ""}),
              chunk({"content": "Hello " + tp[:4]}),
              chunk({"content": tp[4:11]}),
              chunk({"content": tp[11:] + ", your email is " + te[:6]}),
              chunk({"content": te[6:] + ". Bye NOW"}),
              tool(a1, first=True), tool(a2), tool(a3),
              chunk({}, finish="tool_calls"),
              (None, "[DONE]")]
    upstream.routes[("POST", "/v1/chat/completions")] = (200, "text/event-stream", sse(events))
    port = start_proxy()
    req = {"model": "gpt-test", "stream": True, "messages": [{"role": "user", "content": USER_MSG}]}
    status, hdrs, raw = call(port, "POST", "/openai/v1/chat/completions", req)
    assert status == 200 and hdrs["content-type"].startswith("text/event-stream")
    assert_no_raw_pii(upstream.requests[0]["body"])

    got = parse_sse(raw)
    assert got[-1] == (None, "[DONE]")
    chunks = [o for _, o in got if o != "[DONE]"]
    content = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c["choices"])
    assert content == f"Hello {NAME}, your email is {EMAIL}. Bye NOW"
    arguments = "".join(tc["function"].get("arguments", "") for c in chunks
                        for tc in c["choices"][0]["delta"].get("tool_calls") or [])
    assert json.loads(arguments) == {"name": QUOTED, "email": EMAIL}
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"
    assert all(c["id"] == "chatcmpl-s" for c in chunks)


def test_stream_is_relayed_incrementally(start_proxy, upstream, vault):
    release = threading.Event()
    timed_out = []
    first = (None, {"choices": [{"index": 0, "delta": {"content": "Hello there. "}, "finish_reason": None}]})
    rest = [(None, {"choices": [{"index": 0, "delta": {"content": "Done."}, "finish_reason": "stop"}]}),
            (None, "[DONE]")]

    def handler(h):
        h.send_response(200)
        h.send_header("Content-Type", "text/event-stream")
        h.end_headers()
        h.wfile.write(sse([first])[0])
        h.wfile.flush()
        timed_out.append(not release.wait(5))
        for c in sse(rest):
            h.wfile.write(c)

    upstream.routes[("POST", "/v1/chat/completions")] = handler
    port = start_proxy()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("POST", "/openai/v1/chat/completions",
                 body=json.dumps({"stream": True, "messages": [{"role": "user", "content": "hi"}]}),
                 headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    first_line = resp.readline()  # must arrive while the upstream is still holding the stream open
    release.set()
    tail = resp.read()
    conn.close()
    assert first_line.startswith(b"data: ") and b"Hello there." in first_line
    assert timed_out == [False]
    assert b"[DONE]" in tail


# ---------------------------------------------------------------------------
# (c) Anthropic messages streaming
# ---------------------------------------------------------------------------

def test_anthropic_stream_text_and_tool_json(start_proxy, upstream, vault):
    tp, te, tl = toks(vault)
    pj = json.dumps({"to": te, "name": tl})
    cut1, cut2 = pj.index(te) + 5, pj.index(tl) + 9
    events = [
        ("message_start", {"type": "message_start", "message": {"id": "msg_1", "role": "assistant", "content": []}}),
        ("content_block_start", {"type": "content_block_start", "index": 0,
                                 "content_block": {"type": "thinking", "thinking": ""}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                 "delta": {"type": "thinking_delta", "thinking": f"user is {tp}"}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                 "delta": {"type": "signature_delta", "signature": "c2lnbmF0dXJl"}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        ("content_block_start", {"type": "content_block_start", "index": 1,
                                 "content_block": {"type": "text", "text": ""}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 1,
                                 "delta": {"type": "text_delta", "text": "Hi " + tp[:3]}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 1,
                                 "delta": {"type": "text_delta", "text": tp[3:9]}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 1,
                                 "delta": {"type": "text_delta", "text": tp[9:] + "! Ping " + tl}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 1}),
        ("ping", {"type": "ping"}),
        ("content_block_start", {"type": "content_block_start", "index": 2,
                                 "content_block": {"type": "tool_use", "id": "toolu_1", "name": "send", "input": {}}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 2,
                                 "delta": {"type": "input_json_delta", "partial_json": pj[:cut1]}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 2,
                                 "delta": {"type": "input_json_delta", "partial_json": pj[cut1:cut2]}}),
        ("content_block_delta", {"type": "content_block_delta", "index": 2,
                                 "delta": {"type": "input_json_delta", "partial_json": pj[cut2:]}}),
        ("content_block_stop", {"type": "content_block_stop", "index": 2}),
        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "tool_use"}}),
        ("message_stop", {"type": "message_stop"}),
    ]
    upstream.routes[("POST", "/v1/messages")] = (200, "text/event-stream", sse(events))
    port = start_proxy()
    req = {"model": "claude-test", "max_tokens": 50, "stream": True,
           "messages": [{"role": "user", "content": [{"type": "text", "text": USER_MSG}]}]}
    status, _, raw = call(port, "POST", "/anthropic/v1/messages", req,
                          headers={"x-api-key": "sk-ant-test-fake", "anthropic-version": "2023-06-01"})
    assert status == 200
    sent = upstream.requests[0]
    assert_no_raw_pii(sent["body"])
    assert sent["headers"]["x-api-key"] == "sk-ant-test-fake"
    assert sent["headers"]["anthropic-version"] == "2023-06-01"

    got = parse_sse(raw)
    deltas = [o for n, o in got if n == "content_block_delta"]

    def joined(idx, field):
        return "".join(d["delta"].get(field, "") for d in deltas if d["index"] == idx)

    assert joined(0, "thinking") == f"user is {tp}"  # signed thinking is never touched
    assert joined(1, "text") == f"Hi {NAME}! Ping {QUOTED}"
    assert json.loads(joined(2, "partial_json")) == {"to": EMAIL, "name": QUOTED}
    names = [n for n, _ in got]
    assert names[-1] == "message_stop"
    # every delta for a block is emitted before that block's stop event
    for idx in (1, 2):
        stop_at = next(i for i, (n, o) in enumerate(got) if n == "content_block_stop" and o["index"] == idx)
        assert all(i < stop_at for i, (n, o) in enumerate(got) if n == "content_block_delta" and o["index"] == idx)


# ---------------------------------------------------------------------------
# (d) OpenAI Responses streaming
# ---------------------------------------------------------------------------

def test_responses_stream_split_token_and_sequence_numbers(start_proxy, upstream, vault):
    tp, te, _ = toks(vault)
    full = f"Contact {tp} via {te}. Thanks, OK"
    pieces = ["Contact " + tp[:6], tp[6:13], tp[13:] + " via " + te, ". Thanks, OK"]
    item = {"id": "msg_1", "type": "message", "role": "assistant",
            "content": [{"type": "output_text", "text": full, "annotations": []}]}
    reasoning = {"id": "rs_1", "type": "reasoning", "summary": [{"type": "summary_text", "text": f"about {tp}"}]}
    raw_events = [
        {"type": "response.created", "response": {"id": "resp_1", "output": []}},
        {"type": "response.output_item.added", "output_index": 0, "item": {**item, "content": []}},
        *[{"type": "response.output_text.delta", "item_id": "msg_1", "output_index": 0, "content_index": 0,
           "delta": p, "logprobs": []} for p in pieces],
        {"type": "response.output_text.done", "item_id": "msg_1", "output_index": 0, "content_index": 0,
         "text": full},
        {"type": "response.output_item.done", "output_index": 0, "item": item},
        {"type": "response.completed", "response": {"id": "resp_1", "output": [reasoning, item]}},
    ]
    for i, e in enumerate(raw_events):
        e["sequence_number"] = i
    upstream.routes[("POST", "/v1/responses")] = (200, "text/event-stream",
                                                  sse([(e["type"], e) for e in raw_events]))
    port = start_proxy()
    status, _, raw = call(port, "POST", "/openai/v1/responses",
                          {"model": "gpt-test", "stream": True, "input": USER_MSG})
    assert status == 200
    sent = json.loads(upstream.requests[0]["body"])
    assert_no_raw_pii(upstream.requests[0]["body"])
    assert tp in sent["input"]

    got = [o for _, o in parse_sse(raw)]
    expected = f"Contact {NAME} via {EMAIL}. Thanks, OK"
    deltas = [o["delta"] for o in got if o["type"] == "response.output_text.delta"]
    assert "".join(deltas) == expected
    assert next(o for o in got if o["type"] == "response.output_text.done")["text"] == expected
    done_item = next(o for o in got if o["type"] == "response.output_item.done")["item"]
    assert done_item["content"][0]["text"] == expected
    completed = got[-1]
    assert completed["type"] == "response.completed"
    assert completed["response"]["output"][1]["content"][0]["text"] == expected
    assert completed["response"]["output"][0]["summary"][0]["text"] == f"about {tp}"  # reasoning untouched
    assert [o["sequence_number"] for o in got] == list(range(len(got)))  # renumbered after the inserted delta
    assert len(got) == len(raw_events) + 1


# ---------------------------------------------------------------------------
# (e) fail closed
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("engine", [DeadEngine(), BuggyEngine()])
def test_fail_closed_never_contacts_upstream(start_proxy, upstream, engine):
    upstream.routes[("POST", "/v1/chat/completions")] = (200, "application/json", b"{}")
    port = start_proxy(engine=engine)
    status, hdrs, raw = call(port, "POST", "/openai/v1/chat/completions",
                             {"model": "m", "messages": [{"role": "user", "content": USER_MSG}]})
    assert status == 503
    payload = json.loads(raw)
    assert payload["error"]["type"] == "pii_protection_unavailable"
    assert payload["blocked"]["error"].startswith("BLOCKED")
    assert hdrs.get("x-should-retry") == "false"
    assert NAME not in raw.decode() and EMAIL not in raw.decode()
    assert upstream.requests == []


# ---------------------------------------------------------------------------
# (f)-(h) pass-through, guards, routing
# ---------------------------------------------------------------------------

def test_get_passthrough_untouched(start_proxy, upstream):
    body = b'{"object": "list",   "data": [{"id": "m1"}]}'
    upstream.routes[("GET", "/v1/models")] = (200, "application/json", body, [("x-request-id", "req_123")])
    port = start_proxy()
    status, hdrs, raw = call(port, "GET", "/openai/v1/models?limit=2&after=x",
                             headers={"OpenAI-Organization": "org-test"})
    assert status == 200
    assert raw == body
    assert hdrs["x-request-id"] == "req_123"
    sent = upstream.requests[0]
    assert sent["method"] == "GET" and sent["path"] == "/v1/models?limit=2&after=x"
    assert sent["headers"]["authorization"] == AUTH
    assert sent["headers"]["openai-organization"] == "org-test"
    assert sent["body"] == b""


def test_non_json_post_passthrough(start_proxy, upstream):
    upstream.routes[("POST", "/v1/files")] = (200, "application/json", b'{"id":"file_1"}')
    port = start_proxy()
    payload = b"--b\r\nContent-Disposition: form-data; name=purpose\r\n\r\nbatch\r\n--b--\r\n"
    status, _, _ = call(port, "POST", "/openai/v1/files", payload,
                        headers={"Content-Type": "multipart/form-data; boundary=b"})
    assert status == 200
    assert upstream.requests[0]["body"] == payload


@pytest.mark.parametrize("headers,etype", [({"Host": "evil.example.com"}, "forbidden_host"),
                                           ({"Host": "rebind.attacker.test:8787"}, "forbidden_host"),
                                           ({"Origin": "https://evil.example.com"}, "forbidden_origin")])
def test_host_and_origin_guards(start_proxy, upstream, headers, etype):
    port = start_proxy()
    status, _, raw = call(port, "POST", "/openai/v1/chat/completions",
                          {"messages": [{"role": "user", "content": "hi"}]}, headers=headers)
    assert status == 403
    assert json.loads(raw)["error"]["type"] == etype
    assert upstream.requests == []


def test_loopback_host_variants_allowed(start_proxy, upstream):
    upstream.routes[("GET", "/v1/models")] = (200, "application/json", b"{}")
    port = start_proxy()
    for host in (f"localhost:{port}", f"127.0.0.1:{port}", "[::1]:8787"):
        assert call(port, "GET", "/openai/v1/models", headers={"Host": host})[0] == 200


def test_keep_alive_after_stream_and_json(start_proxy, upstream, vault):
    tp, _, _ = toks(vault)
    events = [(None, {"choices": [{"index": 0, "delta": {"content": tp[:5]}, "finish_reason": None}]}),
              (None, {"choices": [{"index": 0, "delta": {"content": tp[5:]}, "finish_reason": "stop"}]}),
              (None, "[DONE]")]
    upstream.routes[("POST", "/v1/chat/completions")] = (200, "text/event-stream", sse(events))
    upstream.routes[("GET", "/v1/models")] = (200, "application/json", b'{"data":[]}')
    port = start_proxy()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("POST", "/openai/v1/chat/completions", body=json.dumps({"stream": True, "messages": []}),
                 headers={"Content-Type": "application/json"})
    r1 = conn.getresponse()
    body1 = r1.read()
    sock = conn.sock
    conn.request("GET", "/openai/v1/models")
    r2 = conn.getresponse()
    body2 = r2.read()
    assert conn.sock is sock  # same TCP connection reused: chunked framing was correct
    conn.close()
    text = "".join(o["choices"][0]["delta"]["content"] for _, o in parse_sse(body1) if o != "[DONE]")
    assert text == NAME
    assert r2.status == 200 and body2 == b'{"data":[]}'


def test_unknown_upstream_404(start_proxy, upstream):
    port = start_proxy()
    status, _, raw = call(port, "POST", "/nope/v1/chat/completions", {"messages": []})
    assert status == 404
    assert "openai" in json.loads(raw)["error"]["message"]
    assert upstream.requests == []


def test_health(start_proxy):
    port = start_proxy()
    status, _, raw = call(port, "GET", "/health")
    data = json.loads(raw)
    assert status == 200 and data["status"] == "ok" and "version" in data
    assert set(data["upstreams"]) == {"openai", "anthropic", "openrouter"}
    assert "engine_ready" in data


# ---------------------------------------------------------------------------
# Unit tests: stream restorer and object restore
# ---------------------------------------------------------------------------

def test_stream_restorer_any_split(vault):
    tp, te, tl = toks(vault)
    bare = tp.strip("[]")
    text = f"A {tp} b {bare} c [ {te.strip('[]').lower()} ] [x] d {tl} NOW"
    expected = restore_vault(text, vault)[0]
    assert NAME in expected and EMAIL in expected and expected.count(NAME) == 2

    def plain(s):
        return restore_vault(s, vault)[0]

    for i, j in itertools.combinations(range(1, len(text)), 2):
        r = StreamRestorer(plain)
        out = r.feed(text[:i]) + r.feed(text[i:j]) + r.feed(text[j:]) + r.flush()
        assert out == expected, (i, j)


def test_restore_obj_json_args_and_skips(vault):
    tp, _, tl = toks(vault)

    def plain(s):
        return restore_vault(s, vault)[0]

    obj = {"content": [{"type": "text", "text": f"Hi {tp}"},
                       {"type": "tool_use", "input": {"reasoning": tl, "nested": [tp]}},
                       {"type": "thinking", "thinking": tp, "signature": "x"}],
           "arguments": json.dumps({"who": tl})}
    out = restore_obj(obj, plain)
    assert out["content"][0]["text"] == f"Hi {NAME}"
    assert out["content"][1]["input"] == {"reasoning": QUOTED, "nested": [NAME]}
    assert out["content"][2]["thinking"] == tp
    assert json.loads(out["arguments"]) == {"who": QUOTED}


def test_sse_restorer_flushes_at_done_without_finish(vault):
    tp, _, _ = toks(vault)
    scrub = Scrubber(CFG, lambda: FakeEngine(), vault)
    r = SSERestorer(lambda s: scrub.restore_texts([s])[0][0],
                    lambda s: scrub.restore_texts([s], json_escape=True)[0][0])
    ev = {"choices": [{"index": 0, "delta": {"content": "x " + tp[:-1]}, "finish_reason": None}]}
    out = r.process([b"data: " + json.dumps(ev).encode() + b"\n", b"\n"])
    out += r.process([b"data: [DONE]\n", b"\n"])
    got = parse_sse(out)
    assert got[-1] == (None, "[DONE]")
    text = "".join(o["choices"][0]["delta"]["content"] for _, o in got[:-1])
    assert text == "x " + tp[:-1]  # incomplete token is released unchanged at end of stream
