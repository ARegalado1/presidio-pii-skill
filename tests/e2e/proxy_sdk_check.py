"""Real OpenAI SDK -> presidio-pii proxy -> recording fake model. Streaming and non-streaming.

  <python with openai> -I proxy_sdk_check.py PROXY_BASE_URL RECORD_FILE
PROXY_BASE_URL is e.g. http://127.0.0.1:8787/fake/v1. Fictional PII only.
"""

import json
import sys

import openai

base, record = sys.argv[1], sys.argv[2]
PII = ["Maria Gonzalez", "maria.gonzalez@example.com", "305-555-0147"]
client = openai.OpenAI(base_url=base, api_key="sk-dummy-not-real")
messages = [{"role": "user", "content": "Book Maria Gonzalez (maria.gonzalez@example.com, 305-555-0147) and confirm."}]
tools = [{"type": "function", "function": {"name": "terminal", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}}}]

r1 = client.chat.completions.create(model="fake-model", messages=messages, tools=tools)
call = r1.choices[0].message.tool_calls[0]
args = json.loads(call.function.arguments)

stream = client.chat.completions.create(model="fake-model", stream=True, messages=messages + [
    {"role": "assistant", "content": None, "tool_calls": [call.model_dump()]},
    {"role": "tool", "tool_call_id": call.id, "content": "CONTACT=" + args["command"].split("=", 1)[1]}])
streamed = "".join((c.choices[0].delta.content or "") for c in stream if c.choices)

seen = [json.loads(line)["body"] for line in open(record, encoding="utf-8")]
leaks = [p for body in seen for p in PII if p in json.dumps(body, ensure_ascii=False)]
report = {
    "model_saw_user_message": seen[0]["messages"][0]["content"],
    "tool_args_client_got": args,
    "streamed_reply_client_got": streamed,
    "requests_seen_by_model": len(seen),
    "pii_leaks_to_model": leaks,
}
print(json.dumps(report, indent=2, ensure_ascii=False))
ok = (not leaks and len(seen) == 2 and "Maria Gonzalez" in args["command"]
      and "Maria Gonzalez" in streamed and "maria.gonzalez@example.com" in streamed)
print("PROXY SDK PASS" if ok else "PROXY SDK FAIL")
sys.exit(0 if ok else 1)
