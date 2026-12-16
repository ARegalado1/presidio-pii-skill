"""Gateway mode: vault tokens, payload walking, the /v2 service and the Hermes plugin. Offline, fake engine.
All PII here is fictional."""

import copy
import importlib
import json
import re
import threading
from http.server import ThreadingHTTPServer

import pytest

from presidio_pii.core import MappingStore, restore_vault, scrub_text_vault
from presidio_pii.errors import BlockedError
from presidio_pii.payload import Collector, transform_request
from presidio_pii.service import Scrubber
from presidio_pii.vault import Vault
from presidio_pii.web import AppState, _make_handler

PII = ["Maria Gonzalez", "maria@example.com", "305-555-0147", "Luis Ortega"]
PATTERNS = {"PERSON": r"Maria Gonzalez|Luis Ortega", "EMAIL_ADDRESS": r"maria@example\.com",
            "PHONE_NUMBER": r"305-555-0147", "DATE_TIME": r"Tuesday"}
CFG = {"blocked_entity_types": ["URL"], "min_scores": {}, "allow_list": [],
       "gateway": {"skip_entity_types": ["DATE_TIME"], "include_system": True}}


class FakeEngine:
    calls = 0

    def analyze(self, text, ad_hoc=None):
        FakeEngine.calls += 1
        return [{"entity_type": t, "start": m.start(), "end": m.end(), "score": 0.99}
                for t, rx in PATTERNS.items() for m in re.finditer(rx, text)]

    def health(self):
        return {"status": "healthy"}

    def describe(self):
        return "fake"


class DeadEngine(FakeEngine):
    def analyze(self, text, ad_hoc=None):
        raise BlockedError("down")


def leaks(obj) -> list[str]:
    blob = json.dumps(obj, ensure_ascii=False)
    return [p for p in PII if p in blob]


@pytest.fixture
def vault(tmp_path):
    return Vault(tmp_path / "vault.json")


# ---------------------------------------------------------------- vault + core
def test_vault_tokens_deterministic_and_persistent(tmp_path):
    v1 = Vault(tmp_path / "v.json")
    t = v1.token_for("PERSON", "Maria Gonzalez")
    assert re.fullmatch(r"\[PERSON_[0-9a-f]{8}\]", t)
    assert v1.token_for("PERSON", "Maria Gonzalez") == t
    assert v1.token_for("PERSON", "Luis Ortega") != t
    v1.save()
    v2 = Vault(tmp_path / "v.json")  # same key file -> same token, value restorable
    assert v2.token_for("PERSON", "Maria Gonzalez") == t
    assert v2.lookup_core(t[1:-1]) == "Maria Gonzalez"
    other = Vault(tmp_path / "other" / "v.json")  # different key -> different token
    assert other.token_for("PERSON", "Maria Gonzalez") != t


def test_vault_peer_process_merge(tmp_path):
    a, b = Vault(tmp_path / "v.json"), Vault(tmp_path / "v.json")
    ta = a.token_for("PERSON", "Maria Gonzalez")
    a.save()
    tb = b.token_for("PERSON", "Luis Ortega")
    b.save()  # must merge, not clobber a's entry
    c = Vault(tmp_path / "v.json")
    assert c.lookup_core(ta[1:-1]) == "Maria Gonzalez" and c.lookup_core(tb[1:-1]) == "Luis Ortega"
    assert b.lookup_core(ta[1:-1]) == "Maria Gonzalez"  # b re-reads the file on a miss


def test_scrub_restore_vault_and_existing_tokens(vault):
    gcfg = Scrubber(CFG, FakeEngine, vault).cfg
    out, spans = scrub_text_vault("Maria Gonzalez called Tuesday from 305-555-0147.", FakeEngine(), gcfg, vault)
    assert not leaks(out) and "Tuesday" in out and len(spans) == 2
    again, _ = scrub_text_vault(out + " Ask Maria Gonzalez.", FakeEngine(), gcfg, vault)
    assert again.startswith(out) and not leaks(again)  # already-tokenized text is left alone
    back, n, missing = restore_vault("Dear " + out.split(" called")[0].lower().strip("[]").upper() + ", hi", vault)
    assert "Maria Gonzalez" in back and n == 1 and missing == []
    _, _, missing = restore_vault("[PERSON_deadbeef]", vault)
    assert missing == ["[PERSON_deadbeef]"]


# ---------------------------------------------------------------- payload walker
OPENAI_CHAT = {
    "model": "gpt-5", "stream": True,
    "messages": [
        {"role": "system", "content": "Owner contact: maria@example.com"},
        {"role": "user", "content": [{"type": "text", "text": "Call Maria Gonzalez at 305-555-0147"},
                                     {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "send", "arguments": json.dumps({"to": "Luis Ortega", "n": 2})}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "Sent to Luis Ortega"},
    ],
    "tools": [{"type": "function", "function": {"name": "send", "description": "send", "parameters": {}}}],
}
ANTHROPIC = {
    "model": "claude-opus", "max_tokens": 100,
    "system": [{"type": "text", "text": "CRM owner Maria Gonzalez", "cache_control": {"type": "ephemeral"}}],
    "messages": [
        {"role": "user", "content": "Email maria@example.com"},
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "Maria Gonzalez thoughts", "signature": "sig"},
            {"type": "tool_use", "id": "t1", "name": "crm", "input": {"query": "Luis Ortega", "deep": {"k": ["Maria Gonzalez"]}}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "Luis Ortega 305-555-0147"}]}]},
    ],
}
RESPONSES = {
    "model": "gpt-5", "instructions": "Owner Maria Gonzalez",
    "input": [
        {"role": "user", "content": [{"type": "input_text", "text": "Who is Luis Ortega?"}]},
        {"type": "function_call", "call_id": "f1", "name": "lookup", "arguments": "{\"q\": \"Luis Ortega\"}"},
        {"type": "function_call_output", "call_id": "f1", "output": "Luis Ortega, maria@example.com"},
        {"type": "reasoning", "encrypted_content": "Maria Gonzalez-opaque"},
    ],
}


@pytest.mark.parametrize("req", [OPENAI_CHAT, ANTHROPIC, RESPONSES], ids=["openai", "anthropic", "responses"])
def test_transform_request_all_formats(req, vault):
    scrubber = Scrubber(CFG, FakeEngine, vault)
    r = copy.deepcopy(req)
    transform_request(r, lambda texts: scrubber.scrub_texts(texts)[0], include_system=True)
    remaining = leaks({k: v for k, v in r.items()})
    if req is ANTHROPIC:  # signed thinking blocks must stay byte-identical
        assert r["messages"][1]["content"][0]["thinking"] == "Maria Gonzalez thoughts"
        assert remaining == ["Maria Gonzalez"] and json.dumps(r).count("Maria Gonzalez") == 1
        assert r["system"][0]["cache_control"] == {"type": "ephemeral"}
    elif req is RESPONSES:  # encrypted reasoning untouched
        assert r["input"][3] == RESPONSES["input"][3]
        assert remaining == ["Maria Gonzalez"] and json.dumps(r).count("Maria Gonzalez") == 1
    else:
        assert remaining == [] and r["messages"][1]["content"][1] == OPENAI_CHAT["messages"][1]["content"][1]
        assert json.loads(r["messages"][2]["tool_calls"][0]["function"]["arguments"])["n"] == 2
    # idempotent: scrubbing again changes nothing
    again = copy.deepcopy(r)
    transform_request(again, lambda texts: scrubber.scrub_texts(texts)[0], include_system=True)
    assert again == r


def test_paragraph_cache_and_cross_paragraph_sweep(vault):
    FakeEngine.calls = 0
    s = Scrubber(CFG, FakeEngine, vault)
    a = "Maria Gonzalez called about the boat."
    b = "Second paragraph mentions 305-555-0147."
    s.scrub_texts([a, b])
    calls = FakeEngine.calls
    joined, _ = s.scrub_texts([f"USER: hello\n\n{a}\n\n{b}"])  # compression-style re-join
    assert FakeEngine.calls == calls + 1  # only the new 'USER: hello' paragraph is analyzed
    assert not leaks(joined[0])
    # a value only detectable in one paragraph is still replaced in the others
    only_first = Scrubber(dict(CFG), FakeEngine, vault)
    PATTERNS_BAK = dict(PATTERNS)
    try:
        PATTERNS["PERSON"] = r"Luis Ortega(?= called)"
        out, _ = only_first.scrub_texts(["Luis Ortega called.\n\nLater: Luis Ortega paid."])
        assert "Luis Ortega" not in out[0]
    finally:
        PATTERNS.clear()
        PATTERNS.update(PATTERNS_BAK)


def test_system_skipped_unless_requested():
    texts = Collector(include_system=False).collect(copy.deepcopy(OPENAI_CHAT)).texts()
    assert not any("Owner contact" in t for t in texts)


def test_scrubber_cache_and_fail_closed(vault):
    FakeEngine.calls = 0
    s = Scrubber(CFG, FakeEngine, vault)
    s.scrub_texts(["Maria Gonzalez", "Luis Ortega"])
    s.scrub_texts(["Maria Gonzalez", "Luis Ortega"])
    assert FakeEngine.calls == 2 and s.stats["cache_hits"] == 2
    dead = Scrubber(CFG, DeadEngine, vault)
    with pytest.raises(BlockedError):
        dead.scrub_texts(["Maria Gonzalez"])
    scrubbed = s.scrub_texts(['He said "Maria Gonzalez"'])[0]
    plain, _, _ = s.restore_texts(scrubbed)
    assert plain == ['He said "Maria Gonzalez"']
    vault.token_for("PERSON", 'Ana "Nena" Ruiz')
    tok = vault.token_for("PERSON", 'Ana "Nena" Ruiz')
    esc, _, _ = s.restore_texts(['{"to": "' + tok + '"}'], json_escape=True)
    assert json.loads(esc[0]) == {"to": 'Ana "Nena" Ruiz'}


# ---------------------------------------------------------------- service + Hermes plugin
def _serve(engine_cls, vault, tmp_path):
    state = AppState(CFG, MappingStore(tmp_path / "maps"), engine=engine_cls())
    state.ready.set()
    state.scrubber = Scrubber(CFG, state.get_engine, vault)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state, "serve"))
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


class FakeCtx:
    def __init__(self, settings):
        self.settings, self.middleware, self.hooks, self.commands = settings, {}, {}, {}

    def get_config(self, key, default=None):
        return self.settings.get(key, default)

    def set_config(self, key, value):
        self.settings[key] = value

    def register_middleware(self, kind, cb):
        self.middleware[kind] = cb

    def register_hook(self, name, cb, hold_stream=False):
        self.hooks[name] = (cb, hold_stream)

    def register_command(self, name, handler, **kw):
        self.commands[name] = handler


@pytest.fixture
def plugin():
    mod = importlib.import_module("presidio_pii.hermes_plugin")
    return importlib.reload(mod)


def test_plugin_end_to_end(plugin, vault, tmp_path):
    srv = _serve(FakeEngine, vault, tmp_path)
    try:
        ctx = FakeCtx({"service_url": f"http://127.0.0.1:{srv.server_address[1]}", "autostart": False})
        plugin.register(ctx)
        assert set(ctx.middleware) == {"llm_request", "tool_request"}
        assert ctx.hooks["transform_llm_output"][1] is True  # stream held until restored

        for req in (OPENAI_CHAT, ANTHROPIC, RESPONSES):
            out = ctx.middleware["llm_request"](request=copy.deepcopy(req), api_mode="x")["request"]
            assert set(leaks(out)) <= {"Maria Gonzalez"}  # only inside signed/encrypted blocks
        out = ctx.middleware["llm_request"](request=copy.deepcopy(OPENAI_CHAT))["request"]
        assert leaks(out) == []
        token = re.search(r"\[PERSON_[0-9a-f]{8}\]", out["messages"][1]["content"][0]["text"]).group(0)

        reply = f"I'll text {token} now. {token[1:-1]} confirmed."
        assert ctx.hooks["transform_llm_output"][0](response_text=reply) == \
            "I'll text Maria Gonzalez now. Maria Gonzalez confirmed."
        args = ctx.middleware["tool_request"](tool_name="send_message", args={"to": token, "meta": {"cc": [token]}, "n": 1})
        assert args == {"args": {"to": "Maria Gonzalez", "meta": {"cc": ["Maria Gonzalez"]}, "n": 1}}
        assert ctx.middleware["tool_request"](tool_name="x", args={"q": "nothing here"}) is None

        msgs = copy.deepcopy(OPENAI_CHAT["messages"])
        live = list(msgs)  # Hermes passes list(messages): same dicts
        ctx.hooks["pre_auxiliary_call"][0](request_messages=live, aux_task="compression")
        assert leaks(msgs) == []
        assert "PII Shield mode: enforce" in ctx.commands["pii"]("status")
    finally:
        srv.shutdown()


@pytest.mark.parametrize("engine_cls", [DeadEngine, None], ids=["engine-down", "service-down"])
def test_plugin_fails_closed(plugin, vault, tmp_path, engine_cls):
    srv = _serve(engine_cls, vault, tmp_path) if engine_cls else None
    url = f"http://127.0.0.1:{srv.server_address[1]}" if srv else "http://127.0.0.1:9"
    try:
        ctx = FakeCtx({"service_url": url, "autostart": False})
        plugin.register(ctx)
        for req in (OPENAI_CHAT, ANTHROPIC, RESPONSES):
            out = ctx.middleware["llm_request"](request=copy.deepcopy(req))["request"]
            assert set(leaks(out)) <= {"Maria Gonzalez"}
            visible = Collector(include_system=True).collect(copy.deepcopy(out)).texts()
            assert all(t.startswith("[withheld") or t.startswith("[Presidio PII Shield]") for t in visible)
            assert any(plugin.BLOCK_MESSAGE in t and "/pii off" in t for t in visible)
        msgs = copy.deepcopy(OPENAI_CHAT["messages"])
        ctx.hooks["pre_auxiliary_call"][0](request_messages=list(msgs), aux_task="title")
        assert leaks(msgs) == []
        # restores fail safe: tokens stay, nothing raises
        assert ctx.hooks["transform_llm_output"][0](response_text="Hi [PERSON_12345678]") is None
        assert ctx.middleware["tool_request"](tool_name="t", args={"to": "[PERSON_12345678]"}) is None
    finally:
        if srv:
            srv.shutdown()


def test_plugin_off_mode_and_garbage(plugin):
    ctx = FakeCtx({"mode": "off", "autostart": False})
    plugin.register(ctx)
    assert ctx.middleware["llm_request"](request=copy.deepcopy(OPENAI_CHAT)) is None
    ctx.settings["mode"] = "enforce"
    ctx.settings["service_url"] = "http://127.0.0.1:9"
    weird = {"messages": [{"role": "user", "content": object()}], "model": "m"}
    assert "messages" in ctx.middleware["llm_request"](request=weird)["request"]
    assert ctx.commands["pii"]("on").startswith("PII Shield is ON")


def test_gateway_config_deep_merges(tmp_path, monkeypatch):
    from presidio_pii.config import load_config

    monkeypatch.setenv("PRESIDIO_PII_HOME", str(tmp_path))
    user = tmp_path / "c.json"
    user.write_text(json.dumps({"gateway": {"upstreams": {"lab": "http://127.0.0.1:9"}}}), encoding="utf-8")
    cfg = load_config(user)
    assert cfg["gateway"]["upstreams"] == {"lab": "http://127.0.0.1:9"}
    assert "DATE_TIME" in cfg["gateway"]["skip_entity_types"] and cfg["gateway"]["port"] == 5002


def test_ner_spans_trimmed_at_json_escapes():
    from presidio_pii.core import _trim_ner_spans

    name = "Zed" + " Q" + "uill"  # fictional; built up so no tooling rewrites it
    text = '{"to": "' + name + '\\",\\n  \\"next\\": 1}\\nE2E PASS\\ngame'
    a = text.index(name)
    end = text.index("\\n", a) + 2  # span that swallowed the closing \", and \n escapes
    swallowed = [{"entity_type": "PERSON", "start": a, "end": end, "score": 0.9},
                 {"entity_type": "EMAIL_ADDRESS", "start": 0, "end": 3, "score": 1.0}]
    out = _trim_ner_spans(text, swallowed)
    assert text[out[0]["start"]:out[0]["end"]] == name
    assert out[1] == swallowed[1]  # pattern entities untouched
    line = "Sent.\n" + name
    assert _trim_ner_spans(line, [{"entity_type": "PERSON", "start": 0, "end": len(line), "score": 0.9}])[0]["start"] == 6
