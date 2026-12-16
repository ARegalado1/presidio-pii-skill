"""End-to-end tests against the real Presidio engine (spaCy model required). All PII is fictional."""

import json
import os
import subprocess
import sys
import time
import urllib.request

import pytest

from presidio_pii.config import load_config
from presidio_pii.core import MappingStore, restore, scrub
from presidio_pii.engine import LocalEngine

pytestmark = pytest.mark.engine

SAMPLE = ("Customer Maria Gonzalez (maria.gonzalez@example.com, 305-555-0147) wants a quote for "
          "MY \"Sea Breeze\" 85' Sunseeker docked in Fort Lauderdale. Project 24117 RES Gonzalez Residence. "
          "Card 4111 1111 1111 1111. Follow up with Maria Gonzalez on Friday.")


PRESET = ["sea-cool"]  # the sample uses vessel names and project IDs from the bundled preset


@pytest.fixture(scope="module")
def engine():
    eng = LocalEngine(load_config(presets=PRESET))
    eng.load()
    return eng


def test_real_engine_scrub_restore(engine, tmp_path):
    cfg = load_config(presets=PRESET)
    store = MappingStore(tmp_path)
    r = scrub(SAMPLE, engine, cfg, store, "e2e")
    for secret in ["Maria Gonzalez", "maria.gonzalez@example.com", "305-555-0147", "Sea Breeze",
                   "Fort Lauderdale", "4111 1111 1111 1111"]:
        assert secret not in r["text"], f"leaked: {secret}\n{r['text']}"
    assert "PERSON" in r["entity_types"] and "EMAIL_ADDRESS" in r["entity_types"]
    reply = r["text"].replace("wants a quote", "approved the quote")
    back = restore(reply, store, "e2e")
    assert back["text"] == SAMPLE.replace("wants a quote", "approved the quote")
    assert back["unresolved_tokens"] == []


def _cli(*args, stdin=None, env=None):
    return subprocess.run([sys.executable, "-m", "presidio_pii", *args], input=stdin, capture_output=True,
                          text=True, encoding="utf-8", env=env, timeout=300)


def test_cli_roundtrip_and_health(tmp_path):
    env = dict(os.environ, PRESIDIO_MAPPING_DIR=str(tmp_path), PRESIDIO_PII_BACKEND="local",
               PRESIDIO_PII_PRESET="sea-cool")
    h = _cli("health", env=env)
    assert h.returncode == 0, h.stdout + h.stderr
    assert json.loads(h.stdout)["status"] == "healthy"

    s = _cli("scrub", "cli1", stdin=SAMPLE, env=env)
    assert s.returncode == 0, s.stdout + s.stderr
    out = json.loads(s.stdout)
    assert "Maria Gonzalez" not in out["text"] and out["session_id"] == "cli1"

    r = _cli("restore", "cli1", stdin=out["text"], env=env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert json.loads(r.stdout)["text"] == SAMPLE
    assert not (tmp_path / "cli1.json").exists()


def test_cli_blocks_when_http_backend_down(tmp_path):
    env = dict(os.environ, PRESIDIO_MAPPING_DIR=str(tmp_path), PRESIDIO_PII_BACKEND="http",
               PRESIDIO_ANALYZER_URL="http://127.0.0.1:59998", PRESIDIO_ANONYMIZER_URL="http://127.0.0.1:59999")
    s = _cli("scrub", "blocked", "Maria Gonzalez", env=env)
    assert s.returncode == 2
    assert json.loads(s.stdout)["error"].startswith("BLOCKED")
    assert not list(tmp_path.iterdir())


def _post(url, body, ctype="application/json"):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": ctype}, method="POST")
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.status, json.loads(resp.read().decode())


def test_ui_server_api(tmp_path):
    env = dict(os.environ, PRESIDIO_MAPPING_DIR=str(tmp_path), PRESIDIO_PII_BACKEND="local",
               PRESIDIO_PII_PRESET="sea-cool")
    port = 18765
    proc = subprocess.Popen([sys.executable, "-m", "presidio_pii", "ui", "--no-browser", "--port", str(port)],
                            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(240):
            try:
                with urllib.request.urlopen(base + "/api/status", timeout=1) as resp:
                    st = json.loads(resp.read())
                if st["ready"]:
                    break
            except Exception:
                pass
            time.sleep(0.5)
        assert st["ready"], st
        with urllib.request.urlopen(base + "/", timeout=5) as resp:
            assert b"PII Scrubber" in resp.read()
        _, r = _post(base + "/api/scrub", {"text": SAMPLE})
        assert "Maria Gonzalez" not in r["text"]
        assert any(d.get("original") == "Maria Gonzalez" for d in r["detections"])
        _, back = _post(base + "/api/restore", {"text": r["text"], "session_id": r["session_id"], "keep": True})
        assert back["text"] == SAMPLE
        with pytest.raises(urllib.error.HTTPError) as exc:  # non-JSON posts are refused (CSRF guard)
            _post(base + "/api/scrub", {"text": "x"}, ctype="text/plain")
        assert exc.value.code == 415
        req = urllib.request.Request(base + "/api/status", headers={"Host": "evil.example"})
        with pytest.raises(urllib.error.HTTPError) as exc:  # DNS-rebinding guard
            urllib.request.urlopen(req, timeout=5)
        assert exc.value.code == 403
        _, a = _post(base + "/analyze", {"text": "Email maria.gonzalez@example.com", "language": "en"})
        assert any(x["entity_type"] == "EMAIL_ADDRESS" for x in a)
        _post(base + "/api/quit", {})
        proc.wait(timeout=15)
    finally:
        if proc.poll() is None:
            proc.kill()


def test_generic_defaults_without_preset(tmp_path):
    """No preset: generic Presidio still removes names, emails, phones and cards."""
    eng = LocalEngine(load_config())
    eng.load()
    text = "Ana Ruiz (ana.ruiz@example.com, 305-555-0112) paid with 4111 1111 1111 1111."
    r = scrub(text, eng, load_config(), MappingStore(tmp_path), "generic")
    for secret in ["Ana Ruiz", "ana.ruiz@example.com", "305-555-0112", "4111 1111 1111 1111"]:
        assert secret not in r["text"], r["text"]
