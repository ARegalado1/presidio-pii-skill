"""Fake OpenAI-compatible model for end-to-end tests. Records every request body it receives.

Turn 1 (no tool result yet): calls the `terminal` tool with `echo CONTACT=<first PERSON token>`.
Turn 2+: answers "Done: <token> at <email token> is booked." so the client must restore tokens.
Usage: python fake_llm.py PORT RECORD_FILE
"""

import json
import os
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT, RECORD = int(sys.argv[1]), sys.argv[2]
TOKEN_RE = re.compile(r"\[(PERSON|EMAIL_ADDRESS|PHONE_NUMBER)_[0-9a-f]{8}\]")


def _texts(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _texts(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _texts(v)


def _command(person: str) -> str:
    marker = os.environ.get("PII_E2E_MARKER")  # tool writes what it actually received
    return f"echo CONTACT={person} | tee -a '{marker}'" if marker else f"echo CONTACT={person}"


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_GET(self):
        body = json.dumps({"object": "list", "data": [{"id": "fake-model", "object": "model"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        req = json.loads(raw or b"{}")
        with open(RECORD, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"path": self.path, "body": req}, ensure_ascii=False) + "\n")
        msgs = req.get("messages", [])
        user_text = " ".join(t for m in msgs if m.get("role") == "user" for t in _texts(m.get("content")))
        tokens = {m.group(1): m.group(0) for m in TOKEN_RE.finditer(user_text)}
        person = tokens.get("PERSON", "[NO_PERSON_TOKEN]")
        email = tokens.get("EMAIL_ADDRESS", "[NO_EMAIL_TOKEN]")
        has_tool_result = any(m.get("role") == "tool" for m in msgs)
        is_main = bool(req.get("tools"))
        if is_main and not has_tool_result:
            message = {"role": "assistant", "content": None, "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": {"name": "terminal", "arguments": json.dumps({"command": _command(person)})}}]}
            finish = "tool_calls"
        else:
            message = {"role": "assistant", "content": f"Done: {person} at {email} is booked."}
            finish = "stop"
        if req.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()

            def ev(delta, fin=None):
                chunk = {"id": "c", "object": "chat.completion.chunk", "created": int(time.time()), "model": "fake-model",
                         "choices": [{"index": 0, "delta": delta, "finish_reason": fin}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()

            if message.get("tool_calls"):
                tc = message["tool_calls"][0]
                ev({"role": "assistant", "tool_calls": [{"index": 0, "id": tc["id"], "type": "function",
                                                          "function": {"name": "terminal", "arguments": ""}}]})
                args = tc["function"]["arguments"]
                for i in range(0, len(args), 7):
                    ev({"tool_calls": [{"index": 0, "function": {"arguments": args[i:i + 7]}}]})
            else:
                text = message["content"]
                ev({"role": "assistant", "content": ""})
                for i in range(0, len(text), 5):  # split tokens across chunks
                    ev({"content": text[i:i + 5]})
            ev({}, finish)
            usage = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "fake-model", "choices": [],
                     "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}
            self.wfile.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())
            self.wfile.flush()
            self.close_connection = True
            return
        body = json.dumps({"id": "c", "object": "chat.completion", "created": int(time.time()), "model": "fake-model",
                           "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                           "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
