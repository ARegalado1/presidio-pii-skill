"""Tests for the leak test (verify.py). All PII here is fictional.

Most tests use a regex FakeEngine so the spaCy model is never loaded; one test (marked `engine`) runs the
real default engine end to end.
"""

from __future__ import annotations

import gc
import json
import re
import socket
import tempfile
import threading
from pathlib import Path

import pytest

from presidio_pii import verify
from presidio_pii.errors import BlockedError
from presidio_pii.proxy import ProxyState

CFG = {"blocked_entity_types": [], "min_scores": {}, "allow_list": [], "gateway": {}}
VALUES = {p["key"]: p["value"] for p in verify.PLANTED}
PATTERNS = {
    "PERSON": re.escape(VALUES["name"]),
    "EMAIL_ADDRESS": re.escape(VALUES["email"]),
    "PHONE_NUMBER": re.escape(VALUES["phone"]),
    "CREDIT_CARD": re.escape(VALUES["card"]),
}


class FakeEngine:
    def __init__(self, patterns=None):
        self.patterns = PATTERNS if patterns is None else patterns

    def analyze(self, text, ad_hoc=None):
        return [{"entity_type": t, "start": m.start(), "end": m.end(), "score": 0.99}
                for t, rx in self.patterns.items() for m in re.finditer(rx, text)]

    def describe(self):
        return "fake"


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


def _open_sockets() -> set[int]:
    gc.collect()
    out = set()
    for o in gc.get_objects():
        try:
            if isinstance(o, socket.socket) and o.fileno() != -1:
                out.add(id(o))
        except Exception:
            pass
    return out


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
    monkeypatch.setattr(config_mod, "data_dir", boom)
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


def _check(result, name):
    return next(c for c in result["checks"] if c["name"] == name)["ok"]


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------

def test_pass_with_working_engine(isolated):
    result = verify.run(CFG, engine=FakeEngine())
    assert result["passed"], verify.format_report(result)
    assert all(c["ok"] for c in result["checks"])
    assert result["provider_requests"] == {"direct": 6, "proxied": 6, "down": 0}
    assert result["engine_down"] == {"requests": 6, "refused": 6, "forwarded": 0}
    assert {(r["api"], r["stream"]) for r in result["requests"]} == {
        (a, s) for a in ("openai_chat", "openai_responses", "anthropic") for s in (False, True)}
    for r in result["requests"]:
        assert all(r["direct"]["leaked"].values())
        assert not any(r["proxied"]["leaked"].values())
        assert set(r["direct"]["fields"]) == {"system text", "user message", "tool-call arguments", "tool result"}
        assert all(set(v) == set(VALUES) for v in r["direct"]["fields"].values())
        assert all(v == [] for v in r["proxied"]["fields"].values())
        assert r["proxied"]["restored"] is True
    assert len(isolated) == 2  # the main and the engine-down proxies each got a temporary vault

    report = verify.format_report(result)
    assert "RESULT: PASS" in report
    assert "planted values in these request shapes only" in report and "not a guarantee" in report
    assert report.count("LEAK") == 12 and report.count("clean") == 12
    assert "FAILED" not in report


# ---------------------------------------------------------------------------
# Failure paths
# ---------------------------------------------------------------------------

def test_engine_that_detects_nothing_fails(isolated):
    result = verify.run(CFG, engine=EmptyEngine())
    assert result["passed"] is False
    assert not _check(result, "proxied_clean")
    assert not _check(result, "replies_restored")
    assert _check(result, "direct_run_leaks_everything") and _check(result, "engine_down_blocks")
    for r in result["requests"]:
        assert all(r["proxied"]["leaked"].values())
        assert all(set(v) == set(VALUES) for v in r["proxied"]["fields"].values())
    report = verify.format_report(result)
    assert "RESULT: FAIL" in report and "clean" not in report
    assert "Leaked with the tool, by field:" in report


def test_partial_detection_is_reported_per_value(isolated):
    only_email = {"EMAIL_ADDRESS": PATTERNS["EMAIL_ADDRESS"]}
    result = verify.run(CFG, engine=FakeEngine(only_email))
    assert result["passed"] is False
    for r in result["requests"]:
        leaked = r["proxied"]["leaked"]
        assert leaked == {"name": True, "email": False, "phone": True, "card": True}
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

    def no_system_values():
        _, user, args, result = real_texts()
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


def test_remote_analyzer_is_refused(isolated):
    cfg = dict(CFG, backend="http", analyzer_url="http://192.0.2.10:5002")
    with pytest.raises(BlockedError):
        verify.run(cfg)
    assert isolated == []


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
# Real engine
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
