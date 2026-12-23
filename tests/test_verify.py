"""Tests for the leak test (verify.py). All PII here is fictional.

Most tests use a regex FakeEngine so the spaCy model is never loaded; tests marked `engine` run the real
default engine and tests marked `gliner` the real high-accuracy model (they skip when it is absent).
"""

from __future__ import annotations

import gc
import json
import re
import socket
import tempfile
import threading
import warnings
from pathlib import Path

import pytest

from presidio_pii import verify
from presidio_pii.errors import BlockedError
from presidio_pii.proxy import ProxyState

CFG = {"blocked_entity_types": [], "min_scores": {}, "allow_list": [], "gateway": {}}
CFG_HIGH = {**CFG, "accuracy": "high"}
VALUES = {p["key"]: p["value"] for p in verify.planted_values("high")}
PATTERNS = {
    "PERSON": re.escape(VALUES["name"]),
    "EMAIL_ADDRESS": re.escape(VALUES["email"]),
    "PHONE_NUMBER": re.escape(VALUES["phone"]),
    "CREDIT_CARD": re.escape(VALUES["card"]),
}
PATTERNS_HIGH = {**PATTERNS, "STREET_ADDRESS": re.escape(VALUES["address"])}
STANDARD_KEYS = {"name", "email", "phone", "card"}
FIELDS = ("system text", "user message", "tool-call arguments", "tool result")


class FakeEngine:
    def __init__(self, patterns=None, accuracy=None):
        self.patterns = PATTERNS if patterns is None else patterns
        if accuracy:
            self.accuracy = accuracy

    def analyze(self, text, ad_hoc=None):
        return [{"entity_type": t, "start": m.start(), "end": m.end(), "score": 0.99}
                for t, rx in self.patterns.items() for m in re.finditer(rx, text)]

    def describe(self):
        return "fake"


# Which texts the proxy hands the engine belong to which field of the agent request.
FIELD_TEXT = {
    "system text": lambda t: t.startswith("You are the office assistant"),
    "user message": lambda t: t.startswith("Please email"),
    "tool-call arguments": lambda t: t.startswith('{"customer": "') or t in VALUES.values(),
    "tool result": lambda t: '"status"' in t,
}


class PartialEngine(FakeEngine):
    """Masks every planted value fully, except inside one field, where only part of each value is masked."""

    def __init__(self, field, part, **kw):
        super().__init__(**kw)
        self.in_field, self.part = FIELD_TEXT[field], part

    def analyze(self, text, ad_hoc=None):
        out = super().analyze(text)
        if self.in_field(text):
            for e in out:
                s, t = e["start"], e["end"]
                e["start"], e["end"] = {"first": (s, s + 1), "last": (t - 1, t), "middle": (s + 3, t - 3)}[self.part]
        return out


class EmptyEngine:
    def analyze(self, text, ad_hoc=None):
        return []


class DeadEngine:
    def analyze(self, text, ad_hoc=None):
        raise BlockedError("analyzer down (test)")


class UnloadableEngine:
    def load(self):
        raise RuntimeError("model missing (test)")

    def analyze(self, text, ad_hoc=None):  # pragma: no cover - never reached
        raise AssertionError("analyze must not run")


class RemoteEngine:
    """Looks like an http engine pointed at another machine; must never be called."""
    analyzer_url = "http://192.0.2.10:5002"

    def __init__(self):
        self.calls = []

    def load(self):
        self.calls.append("load")

    def analyze(self, text, ad_hoc=None):
        self.calls.append("analyze")
        return []


def _open_sockets() -> set[int]:
    gc.collect()
    out = set()
    with warnings.catch_warnings():  # isinstance() on some torch objects emits FutureWarning
        warnings.simplefilter("ignore")
        for o in gc.get_objects():
            try:
                if isinstance(o, socket.socket) and o.fileno() != -1:
                    out.add(id(o))
            except Exception:
                pass
    return out


@pytest.fixture
def no_http(monkeypatch):
    """Record (and refuse) every urllib request the engine module would make."""
    import presidio_pii.engine as engine_mod

    calls = []

    def urlopen(req, *a, **k):
        calls.append(getattr(req, "full_url", req))
        raise AssertionError("network call during verify")

    monkeypatch.setattr(engine_mod.urllib.request, "urlopen", urlopen)
    return calls


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    """Point every user location at tmp dirs and make the user-vault helpers explode if touched."""
    homes = {var: tmp_path / var.lower() for var in ("PRESIDIO_PII_HOME", "PRESIDIO_MAPPING_DIR", "LOCALAPPDATA",
                                                     "APPDATA", "XDG_DATA_HOME", "XDG_CONFIG_HOME")}
    for var, path in homes.items():
        monkeypatch.setenv(var, str(path))
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "PRESIDIO_PII_CONFIG"):
        monkeypatch.delenv(var, raising=False)

    def boom(*_a, **_k):
        raise AssertionError("verify touched the user's data directory or vault")

    import presidio_pii.config as config_mod
    import presidio_pii.service as service_mod
    monkeypatch.setattr(service_mod, "default_vault", boom)
    monkeypatch.setattr(service_mod, "data_dir", boom)
    monkeypatch.setattr(config_mod, "mapping_dir", boom)

    vault_paths = []
    real_vault = verify.Vault

    def recording_vault(path, *a, **k):
        vault_paths.append(Path(path))
        return real_vault(path, *a, **k)

    monkeypatch.setattr(verify, "Vault", recording_vault)
    threads, sockets = set(threading.enumerate()), _open_sockets()
    yield vault_paths
    for path in homes.values():
        assert not path.exists(), f"{path} was created"
    tmp_root = Path(tempfile.gettempdir()).resolve()
    for p in vault_paths:
        assert tmp_root in p.resolve().parents, p
        assert not p.parent.exists(), "temporary vault directory was not removed"
    assert set(threading.enumerate()) == threads, "threads left running"
    assert _open_sockets() <= sockets, "sockets left open"
    assert not verify._net_guard_active(), "network guard left on"


def _check(result, name):
    return next(c for c in result["checks"] if c["name"] == name)["ok"]


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------

def test_pass_with_working_engine(isolated):
    result = verify.run(CFG, engine=FakeEngine())
    assert result["passed"], verify.format_report(result)
    assert all(c["ok"] for c in result["checks"])
    assert result["provider_requests"] == {"direct": 6, "proxied": 6, "down": 0, "outage": 0}
    assert result["engine_down"]["forwarded"] == 0 and result["engine_down"]["refused"] == 6
    assert {(r["api"], r["stream"]) for r in result["requests"]} == {
        (a, s) for a in ("openai_chat", "openai_responses", "anthropic") for s in (False, True)}
    assert {p["key"] for p in result["planted"]} == STANDARD_KEYS  # no address in standard mode
    for r in result["requests"]:
        assert all(r["direct"]["leaked"].values())
        assert not any(r["proxied"]["leaked"].values())
        assert set(r["direct"]["fields"]) == set(FIELDS)
        assert all(set(v) == STANDARD_KEYS for v in r["direct"]["fields"].values())
        assert all(v == [] for v in r["proxied"]["fields"].values())
        assert r["proxied"]["restored"] is True
    assert len(isolated) == 2  # the main and the engine-down proxies each got a temporary vault

    report = verify.format_report(result)
    assert "RESULT: PASS" in report
    assert "planted values in these request shapes only" in report and "not a guarantee" in report
    assert report.count("LEAK") == 12 and report.count("clean") == 12
    assert "FAILED" not in report


# ---------------------------------------------------------------------------
# Finding 1: every planted occurrence in every field must be completely masked
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("part", ["first", "last", "middle"])
@pytest.mark.parametrize("field", FIELDS)
def test_partial_masking_in_one_field_fails(isolated, field, part):
    result = verify.run(CFG, engine=PartialEngine(field, part))
    assert result["passed"] is False, verify.format_report(result)
    assert not _check(result, "proxied_clean")
    for r in result["requests"]:
        f = r["proxied"]["fields"]
        assert set(f[field]) >= {"email", "phone", "card"}, (r["api"], f)
        assert all(f[g] == [] for g in FIELDS if g != field), (r["api"], f)
        assert r["proxied"]["leaked"]["card"] and r["proxied"]["leaked"]["phone"]
    assert "Leaked with the tool, by field:" in verify.format_report(result)


def test_masking_neighbouring_words_is_tolerated(isolated):
    wide = {
        "PERSON": re.escape(VALUES["name"]),
        "EMAIL_ADDRESS": r"(?:email )?" + re.escape(VALUES["email"]),
        "PHONE_NUMBER": r"(?:phone |Her phone is )?" + re.escape(VALUES["phone"]),
        "CREDIT_CARD": r"(?:card on file |card )?" + re.escape(VALUES["card"]),
    }
    result = verify.run(CFG, engine=FakeEngine(wide))
    assert result["passed"], verify.format_report(result)


def test_exposed_runs():
    orig = "call Maria Gonzalez on 305-555-0147 today"
    vals = [{"key": "name", "value": "Maria Gonzalez"}, {"key": "phone", "value": "305-555-0147"}]
    assert verify._exposed(orig, "call [PERSON_0a1b2c3d] on [PHONE_NUMBER_47155501] today", vals) == set()
    assert verify._exposed(orig, "call M[PERSON_0a1b2c3d] on [PHONE_NUMBER_0a1b2c3d]47 today", vals) == set()
    assert verify._exposed(orig, "call [PERSON_0a1b2c3d]lez on [PHONE_NUMBER_0a1b2c3d] today", vals) == {"name"}
    assert verify._exposed(orig, "call [PERSON_0a1b2c3d] on 3[PHONE_NUMBER_0a1b2c3d]0147 today", vals) == {"phone"}
    # separators are ignored: 5-0 plus 1 is a run of three digits
    assert verify._exposed(orig, "call [PERSON_0a1b2c3d] on [X_0a1b2c3d]5-01[X_0a1b2c3e] today", vals) == {"phone"}
    # the whole sentence masked, neighbours included
    assert verify._exposed(orig, "[PERSON_0a1b2c3d] today", vals) == set()
    assert verify._exposed(orig, orig, vals) == {"name", "phone"}


# ---------------------------------------------------------------------------
# Finding 2: isolation and the user's own settings
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("backend", ["http", "auto"])
@pytest.mark.parametrize("accuracy", ["standard", "high"])
def test_remote_analyzer_refused_before_any_engine(isolated, no_http, monkeypatch, backend, accuracy):
    made = []
    monkeypatch.setattr(verify, "make_engine", lambda *a, **k: made.append(a) or FakeEngine())
    cfg = dict(CFG, backend=backend, accuracy=accuracy, analyzer_url="http://192.0.2.10:5002")
    with pytest.raises(BlockedError, match="this computer"):
        verify.run(cfg)
    with pytest.raises(BlockedError, match="this computer"):
        verify.run(dict(cfg, backend="local"), backend=backend)
    assert made == [] and no_http == [] and isolated == []


def test_injected_remote_engine_never_called(isolated):
    eng = RemoteEngine()
    with pytest.raises(BlockedError, match="this computer"):
        verify.run(CFG, engine=eng)
    assert eng.calls == [] and isolated == []


def test_outside_connections_are_blocked_and_reported(isolated):
    seen = []

    class Chatty(FakeEngine):
        def analyze(self, text, ad_hoc=None):
            for attempt in (lambda: socket.getaddrinfo("example.com", 80),
                            lambda: socket.create_connection(("192.0.2.1", 9), timeout=0.5)):
                try:
                    attempt()
                    seen.append("connected")
                except OSError as exc:
                    seen.append(type(exc).__name__)
            return super().analyze(text)

    result = verify.run(CFG, engine=Chatty())
    assert "connected" not in seen and seen
    blocked = result["network"]["blocked"]
    assert blocked and {b["host"] for b in blocked} >= {"example.com", "192.0.2.1"}
    report = verify.format_report(result)
    assert "blocked" in report and "example.com" in report
    assert "nothing was sent to the internet" not in report


def test_report_states_network_scope_and_settings(isolated):
    result = verify.run(CFG, engine=FakeEngine())
    assert result["network"]["blocked"] == []
    report = verify.format_report(result)
    assert "your own detection settings" in report
    assert "No connection outside this computer was made during the test" in report
    assert "Settings that weaken protection: none" in report


def test_weakening_settings_listed():
    cfg = {**CFG, "blocked_entity_types": ["URL", "CREDIT_CARD"], "allow_list": ["Maria"],
           "min_scores": {"PERSON": 0.95, "PHONE_NUMBER": 0.1, "US_SSN": 0.5},
           "gateway": {"include_system": False, "skip_entity_types": ["DATE_TIME", "EMAIL_ADDRESS"],
                       "allow_list": ["Gonzalez"]}}
    weak = "\n".join(verify.weakening_settings(cfg))
    for needle in ("CREDIT_CARD", "EMAIL_ADDRESS", "allow_list", "PERSON", "US_SSN", "include_system"):
        assert needle in weak, needle
    assert "PHONE_NUMBER" not in weak and "URL" not in weak and "DATE_TIME" not in weak
    assert verify.weakening_settings(CFG) == []
    assert verify.weakening_settings({**CFG_HIGH, "gliner": {"threshold": 0.9}})


def test_include_system_off_fails_and_is_listed(isolated):
    cfg = {**CFG, "gateway": {"include_system": False}}
    result = verify.run(cfg, engine=FakeEngine())
    assert result["passed"] is False
    for r in result["requests"]:
        assert set(r["proxied"]["fields"]["system text"]) == STANDARD_KEYS
    assert "include_system" in verify.format_report(result)


# ---------------------------------------------------------------------------
# Finding 3: engine down, in both modes, and an outage after the proxy has served requests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cfg,engine", [(CFG, FakeEngine()),
                                        (CFG_HIGH, FakeEngine(PATTERNS_HIGH, accuracy="high"))],
                         ids=["standard", "high"])
def test_engine_down_really_calls_analyze(isolated, cfg, engine):
    result = verify.run(cfg, engine=engine)
    assert result["passed"], verify.format_report(result)
    down = result["engine_down"]
    assert down["accuracy"] == (cfg.get("accuracy") or "standard")
    assert down["analyze_calls"] >= down["requests"] == 6
    outage = result["outage"]
    assert outage["requests"] == 3 and outage["refused"] == 3 and outage["forwarded"] == 0
    assert outage["analyze_calls"] >= 3


def test_fail_open_proxy_fails(isolated, monkeypatch):
    real = ProxyState.scrub_request

    def fail_open(self, data):
        try:
            return real(self, data)
        except BlockedError:
            return False, 0, 0  # a broken proxy that forwards the raw request when detection fails

    monkeypatch.setattr(ProxyState, "scrub_request", fail_open)
    result = verify.run(CFG, engine=FakeEngine())
    assert result["passed"] is False
    assert not _check(result, "engine_down_blocks") and not _check(result, "outage_blocks_new_text")
    assert result["outage"]["forwarded"] == 3


# ---------------------------------------------------------------------------
# Finding 4: high mode plants a value only GLiNER reliably catches
# ---------------------------------------------------------------------------

def test_high_mode_plants_an_address(isolated):
    result = verify.run(CFG_HIGH, engine=FakeEngine(PATTERNS_HIGH, accuracy="high"))
    assert result["passed"], verify.format_report(result)
    assert {p["key"] for p in result["planted"]} == STANDARD_KEYS | {"address"}
    for r in result["requests"]:
        assert all("address" in v for v in r["direct"]["fields"].values())
    assert "88 Palm Dr unit 4" in verify.format_report(result)


def test_high_mode_without_gliner_results_fails(isolated):
    result = verify.run(CFG_HIGH, engine=FakeEngine(PATTERNS, accuracy="high"))  # address never detected
    assert result["passed"] is False
    assert all(r["proxied"]["leaked"]["address"] for r in result["requests"])
    assert not any(r["proxied"]["leaked"][k] for r in result["requests"] for k in STANDARD_KEYS)


# ---------------------------------------------------------------------------
# Other failure paths
# ---------------------------------------------------------------------------

def test_engine_that_detects_nothing_fails(isolated):
    result = verify.run(CFG, engine=EmptyEngine())
    assert result["passed"] is False
    assert not _check(result, "proxied_clean")
    assert not _check(result, "replies_restored")
    assert _check(result, "direct_run_leaks_everything") and _check(result, "engine_down_blocks")
    for r in result["requests"]:
        assert all(r["proxied"]["leaked"].values())
        assert all(set(v) == STANDARD_KEYS for v in r["proxied"]["fields"].values())
    report = verify.format_report(result)
    assert "RESULT: FAIL" in report and "clean" not in report
    assert "Leaked with the tool, by field:" in report


def test_partial_detection_is_reported_per_value(isolated):
    only_email = {"EMAIL_ADDRESS": PATTERNS["EMAIL_ADDRESS"]}
    result = verify.run(CFG, engine=FakeEngine(only_email))
    assert result["passed"] is False
    for r in result["requests"]:
        assert r["proxied"]["leaked"] == {"name": True, "email": False, "phone": True, "card": True}
    assert not _check(result, "proxied_clean")
    assert _check(result, "replies_restored")  # the one value that was replaced still comes back


def test_half_masked_name_counts_as_leak(isolated):
    patterns = dict(PATTERNS, PERSON=r"\bMaria\b")  # surname slips through
    result = verify.run(CFG, engine=FakeEngine(patterns))
    assert result["passed"] is False
    assert all(r["proxied"]["leaked"]["name"] for r in result["requests"])
    assert not any(r["proxied"]["leaked"]["email"] for r in result["requests"])


def test_dead_engine_forwards_nothing(isolated):
    result = verify.run(CFG, engine=DeadEngine())
    assert result["passed"] is False
    assert result["provider_requests"]["proxied"] == 0
    assert result["provider_requests"]["direct"] == 6
    for r in result["requests"]:
        assert r["proxied"]["status"] == 503 and r["proxied"]["received"] is False
        assert r["proxied"]["restored"] is False
    assert not _check(result, "proxied_forwarded")
    assert not _check(result, "proxied_clean")  # unverifiable is never reported as clean
    assert "NOT RECEIVED" in verify.format_report(result)


def test_engine_that_cannot_load_raises_before_anything_starts(isolated):
    with pytest.raises(BlockedError):
        verify.run(CFG, engine=UnloadableEngine())
    assert isolated == []  # no vault, no servers


def test_proxy_that_does_not_restore_fails(isolated, monkeypatch):
    monkeypatch.setattr(ProxyState, "restore_text", lambda self, text, json_escape=False: text)
    result = verify.run(CFG, engine=FakeEngine())
    assert result["passed"] is False
    assert not _check(result, "replies_restored")
    assert _check(result, "proxied_clean") and _check(result, "direct_run_leaks_everything")
    for r in result["requests"]:
        assert r["proxied"]["restored"] is False
        assert "placeholder" in r["proxied"]["restore_detail"]
    assert "NO (" in verify.format_report(result)


def test_provider_receiving_nothing_on_direct_run_fails(isolated, monkeypatch):
    real = verify._FakeProvider._record

    def drop_direct(self, rid, *a):
        if not rid.startswith("direct-"):
            real(self, rid, *a)

    monkeypatch.setattr(verify._FakeProvider, "_record", drop_direct)
    result = verify.run(CFG, engine=FakeEngine())
    assert result["passed"] is False
    assert not _check(result, "direct_run_leaks_everything")
    assert _check(result, "proxied_clean")
    report = verify.format_report(result)
    assert "NOT RECEIVED" in report and "test itself is broken" in report


def test_direct_run_missing_a_field_fails(isolated, monkeypatch):
    """If a planted field silently stopped carrying the values, the direct run must say the test is broken."""
    real_texts = verify._texts

    def no_system_values(planted):
        _, user, args, result = real_texts(planted)
        return "You are the office assistant for Seaside Pools.", user, args, result

    monkeypatch.setattr(verify, "_texts", no_system_values)
    result = verify.run(CFG, engine=FakeEngine())
    assert result["passed"] is False
    assert not _check(result, "direct_run_leaks_everything")


def test_cleanup_on_error_mid_run(isolated, monkeypatch):
    real_send = verify._send
    calls = []

    def flaky(*a, **k):
        calls.append(1)
        if len(calls) == 4:
            raise ConnectionResetError("client dropped (test)")
        return real_send(*a, **k)

    monkeypatch.setattr(verify, "_send", flaky)
    with pytest.raises(ConnectionResetError):
        verify.run(CFG, engine=FakeEngine())
    assert len(isolated) == 2  # servers and vaults existed; the fixture checks they are all gone


def test_found_plain_and_json_escaped():
    q = {"key": "x", "label": "quoted", "type": "ACCESS_CODE", "value": 'gate "7\\9" caf\u00e9'}
    once = json.dumps({"t": q["value"]})
    twice = json.dumps({"a": json.dumps({"n": q["value"]})})
    assert q["value"] not in once and q["value"] not in twice
    assert verify._found(once, q) and verify._found(twice, q)  # JSON-escaped, and escaped twice
    assert verify._found(json.dumps({"t": q["value"]}, ensure_ascii=False), q)
    assert not verify._found('gate "7" cafe', q)
    p = {"key": "name", "label": "full name", "type": "PERSON", "value": "Lena Park"}
    assert verify._found("call Park later", p)  # part of the name
    assert not verify._found("[PERSON_0a1b2c3d] booked", p)
    card = {"key": "card", "label": "card", "type": "CREDIT_CARD", "value": "4111 1111 1111 1111"}
    assert not verify._found("[CREDIT_CARD_41111111]", card)
    assert verify._found("card 4111 1111 1111 1111", card)


# ---------------------------------------------------------------------------
# Real engines
# ---------------------------------------------------------------------------

@pytest.mark.engine
def test_real_default_engine_passes(isolated, monkeypatch):
    from presidio_pii.config import load_config

    monkeypatch.setenv("PRESIDIO_PII_BACKEND", "local")
    result = verify.run(load_config())
    report = verify.format_report(result)
    assert result["passed"], report
    assert result["engine"].startswith("local")
    assert "RESULT: PASS" in report


class _SilentGliner:
    """A GLiNER model that loads fine and finds nothing (a silently inactive high-accuracy side)."""

    def predict_entities(self, text, labels, threshold=0.5, flat_ner=True):
        return []


@pytest.mark.engine
def test_real_presidio_with_silent_gliner_fails(isolated, monkeypatch):
    from presidio_pii.config import load_config
    from presidio_pii.engine import GlinerDetector, LocalEngine

    cfg = {**load_config(), "accuracy": "high", "backend": "local"}
    eng = LocalEngine(cfg, gliner=GlinerDetector(cfg, model=_SilentGliner()))
    result = verify.run(cfg, engine=eng)
    assert result["passed"] is False
    assert all(r["proxied"]["leaked"]["address"] for r in result["requests"])
    assert not any(r["proxied"]["leaked"][k] for r in result["requests"] for k in STANDARD_KEYS)


@pytest.mark.gliner
@pytest.mark.engine
def test_real_high_mode_passes(isolated, monkeypatch):
    pytest.importorskip("gliner")
    from presidio_pii.config import gliner_config, load_config
    from presidio_pii.engine import _bundle_ok, _pins, gliner_bundle_dir

    cfg = {**load_config(), "accuracy": "high", "backend": "local"}
    if not _bundle_ok(gliner_bundle_dir(cfg), _pins(gliner_config(cfg))):
        pytest.skip("GLiNER model not downloaded (set PRESIDIO_PII_MODELS_DIR)")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    result = verify.run(cfg)
    report = verify.format_report(result)
    assert result["passed"], report
    assert "GLiNER" in result["engine"] and "address" in {p["key"] for p in result["planted"]}
