"""Provider-neutral walker for LLM request payloads. Pure Python, no third-party imports.

Finds every user-visible text leaf in an OpenAI Chat Completions, OpenAI Responses or Anthropic
Messages request so it can be scrubbed in one batch, and writes the replacements back.

Skipped on purpose:
  * system / developer prompts, `system`, `instructions` (unless include_system=True)
  * thinking / redacted_thinking / reasoning blocks (signed or encrypted; editing breaks them)
  * images, audio, files and other binary parts (they cannot be scrubbed; see `binary_parts`)
"""

from __future__ import annotations

import json
from typing import Any, Callable

TEXT_PART_TYPES = {"text", "input_text", "output_text"}
SKIP_PART_TYPES = {"thinking", "redacted_thinking", "reasoning", "image", "image_url", "input_image", "input_audio",
                   "audio", "file", "input_file", "document", "refusal"}
BINARY_PART_TYPES = {"image", "image_url", "input_image", "input_audio", "audio", "file", "input_file", "document"}
SYSTEM_ROLES = {"system", "developer"}


class _Slot:
    __slots__ = ("container", "key")

    def __init__(self, container, key):
        self.container, self.key = container, key

    def get(self) -> str:
        return self.container[self.key]

    def set(self, value: str):
        self.container[self.key] = value


class _JsonSlot:
    """A JSON-encoded string (tool-call arguments) whose string leaves are scrubbed individually."""

    def __init__(self, container, key, parsed, leaves):
        self.container, self.key, self.parsed, self.leaves = container, key, parsed, leaves


class Collector:
    def __init__(self, include_system: bool = False):
        self.include_system = include_system
        self.slots: list[_Slot] = []
        self.json_slots: list[_JsonSlot] = []
        self.binary_parts = 0

    # ---- generic helpers ------------------------------------------
    def _str(self, container, key):
        value = container.get(key) if isinstance(container, dict) else container[key]
        if isinstance(value, str) and value.strip():
            self.slots.append(_Slot(container, key))

    def _obj(self, obj):
        """Every string leaf of a JSON-like object (tool inputs)."""
        if isinstance(obj, dict):
            for k in list(obj):
                if isinstance(obj[k], str):
                    self._str(obj, k)
                else:
                    self._obj(obj[k])
        elif isinstance(obj, list):
            for i in range(len(obj)):
                if isinstance(obj[i], str):
                    self._str(obj, i)
                else:
                    self._obj(obj[i])

    def _json_string(self, container, key):
        raw = container.get(key)
        if not isinstance(raw, str) or not raw.strip():
            return
        try:
            parsed = json.loads(raw)
        except ValueError:
            self._str(container, key)
            return
        sub = Collector(self.include_system)
        holder = {"v": parsed}
        sub._obj(holder)
        if sub.slots:
            self.json_slots.append(_JsonSlot(container, key, holder, sub.slots))

    def _content(self, container, key):
        content = container.get(key)
        if isinstance(content, str):
            self._str(container, key)
        elif isinstance(content, list):
            for part in content:
                self._part(part)
        elif isinstance(content, dict):
            self._part(content)

    def _part(self, part):
        if isinstance(part, str):
            return
        if not isinstance(part, dict):
            return
        ptype = part.get("type")
        if ptype in BINARY_PART_TYPES:
            self.binary_parts += 1
            return
        if ptype in SKIP_PART_TYPES:
            return
        if ptype in TEXT_PART_TYPES or (ptype is None and "text" in part):
            self._str(part, "text")
        elif ptype == "tool_use":  # Anthropic assistant tool call
            self._obj(part.get("input"))
        elif ptype == "tool_result":  # Anthropic tool result
            self._content(part, "content")
        elif ptype in ("function_call", "custom_tool_call"):
            self._json_string(part, "arguments") if ptype == "function_call" else self._str(part, "input")
        elif ptype in ("function_call_output", "custom_tool_call_output"):
            self._content(part, "output")
        elif ptype == "message":
            self._message(part)

    def _message(self, msg):
        if not isinstance(msg, dict):
            return
        role = msg.get("role")
        if role in SYSTEM_ROLES and not self.include_system:
            return
        self._content(msg, "content")
        for call in msg.get("tool_calls") or []:  # OpenAI assistant tool calls
            fn = call.get("function") if isinstance(call, dict) else None
            if isinstance(fn, dict):
                self._json_string(fn, "arguments")
        if isinstance(msg.get("function_call"), dict):  # legacy OpenAI
            self._json_string(msg["function_call"], "arguments")

    # ---- entry point ----------------------------------------------
    def collect(self, request: dict):
        msgs = request.get("messages")
        if isinstance(msgs, list):
            for m in msgs:
                self._message(m)
        inp = request.get("input")
        if isinstance(inp, str):
            self._str(request, "input")
        elif isinstance(inp, list):
            for item in inp:
                if isinstance(item, dict) and ("role" in item and item.get("type") in (None, "message")):
                    self._message(item)
                else:
                    self._part(item)
        if self.include_system:
            if isinstance(request.get("system"), str):
                self._str(request, "system")
            elif isinstance(request.get("system"), list):
                for part in request["system"]:
                    self._part(part)
            if isinstance(request.get("instructions"), str):
                self._str(request, "instructions")
        return self

    def texts(self) -> list[str]:
        out = [s.get() for s in self.slots]
        for js in self.json_slots:
            out.extend(s.get() for s in js.leaves)
        return out

    def apply(self, replacements: list[str]):
        it = iter(replacements)
        for s in self.slots:
            s.set(next(it))
        for js in self.json_slots:
            for s in js.leaves:
                s.set(next(it))
            js.container[js.key] = json.dumps(js.parsed["v"], ensure_ascii=False)


def transform_request(request: dict, batch_fn: Callable[[list[str]], list[str]], *, include_system: bool = False) -> tuple[dict, int, int]:
    """Rewrite text leaves of `request` IN PLACE via batch_fn. Returns (request, n_texts, n_binary_parts)."""
    col = Collector(include_system).collect(request)
    texts = col.texts()
    if texts:
        out = batch_fn(texts)
        if len(out) != len(texts):
            raise ValueError("batch_fn returned the wrong number of texts")
        col.apply(out)
    return request, len(texts), col.binary_parts


def map_strings(obj: Any, fn: Callable[[str], str]) -> Any:
    """Return a copy of a JSON-like object with fn applied to every string leaf (tool args)."""
    if isinstance(obj, str):
        return fn(obj)
    if isinstance(obj, dict):
        return {k: map_strings(v, fn) for k, v in obj.items()}
    if isinstance(obj, list):
        return [map_strings(v, fn) for v in obj]
    if isinstance(obj, tuple):
        return tuple(map_strings(v, fn) for v in obj)
    return obj
