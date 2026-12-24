"""Tests for the leak test (verify.py). All PII here is fictional.

Most tests use a regex FakeEngine so the spaCy model is never loaded; tests marked `engine` run the real
default engine and tests marked `gliner` the real high-accuracy model (they skip when it is absent).
"""

from __future__ import annotations

import gc
import json
import os
import re
import socket
import subprocess
import sys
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
FIELDS = verify.FIELDS
ALL_CLEAN = {k: "clean" for k in STANDARD_KEYS}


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


def _cut(part, s, e, value):
    """Sub-spans (relative to the value start s) that a faulty detector masks instead of the whole value."""
    n = e - s
    if part == "first":
        return [(0, 1)]
    if part == "last":
        return [(n - 1, n)]
    if part == "middle":
        return [(3, n - 3)]
    if part == "every_third":  # leaves the value visible in two-character fragments
        return [(i, i + 1) for i in range(2, n, 3)]
    if part == "nza":  # everything but "nza" of the email
        i = value.index("nza")
        return [(0, i), (i + 3, n)]
    raise ValueError(part)


class PartialEngine(FakeEngine):
    """Masks every planted value fully, except inside one field, where only parts of some values are masked."""

    def __init__(self, field, part, types=None, **kw):
        super().__init__(**kw)
        self.in_field, self.part, self.types = FIELD_TEXT[field], part, types

    def analyze(self, text, ad_hoc=None):
        out = super().analyze(text)
        if not self.in_field(text):
            return out
        cut = []
        for e in out:
            if self.types and e["entity_type"] not in self.types:
                cut.append(e)
                continue
            value = text[e["start"]:e["end"]]
            cut += [{**e, "start": e["start"] + a, "end": e["start"] + b}
                    for a, b in _cut(self.part, e["start"], e["end"], value)]
        return cut


class SpanEngine(FakeEngine):
    """Masks the given literal strings (as one entity each) inside one field, and everything fully elsewhere."""

    def __init__(self, field, spans):
        super().__init__()
        self.in_field, self.spans = FIELD_TEXT[field], spans

    def analyze(self, text, ad_hoc=None):
        if not self.in_field(text):
            return super().analyze(text)
        out = []
        for literal in self.spans:
            for m in re.finditer(re.escape(literal), text):
                out.append({"entity_type": "PERSON", "start": m.start(), "end": m.end(), "score": 0.99})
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


def _field_status(result, field):
    return [r["proxied"]["fields"][field] for r in result["requests"]]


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
        assert r["direct"]["exact"] and all(r["direct"]["fields"].values()) and set(r["direct"]["fields"]) == set(FIELDS)
        assert all(r["direct"]["values"].values())
        assert r["proxied"]["values"] == ALL_CLEAN
        assert all(v == ALL_CLEAN for v in r["proxied"]["fields"].values())
        assert r["proxied"]["restored"] is True
    assert len(isolated) == 2  # the main and the engine-down proxies each got a temporary vault

    report = verify.format_report(result)
    assert "RESULT: PASS" in report
    assert "planted values in these request shapes only" in report and "not a guarantee" in report
    assert report.count("LEAK") == 12 and report.count("clean") == 12
    assert "FAILED" not in report


# ---------------------------------------------------------------------------
# Finding 1: every planted occurrence in every field must be masked completely
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("keys", [STANDARD_KEYS, STANDARD_KEYS | {"address"}], ids=["standard", "high"])
def test_template_anchors_are_unambiguous(keys):
    value_words = {w.lower() for v in VALUES.values() for w in re.findall(r"[^\W_]+", v)}
    for name, template in verify.templates(sorted(keys)).items():
        parts = verify.SLOT_RE.split(template)
        lits, slots = parts[0::2], parts[1::2]
        assert set(slots) == keys, name
        middle = lits[1:-1]
        assert all(middle) and len(set(middle)) == len(middle), name
        for i, lit in enumerate(middle):  # no anchor can be found inside another anchor
            assert not any(lit in other for j, other in enumerate(lits) if j != i + 1), (name, lit)
        words = {w.lower() for lit in lits for w in re.findall(r"[^\W_]+", lit)}
        assert not words & value_words, (name, words & value_words)


def _value_fragments():
    vals = ["".join(c for c in v.lower() if c.isalnum()) for v in VALUES.values()]
    return vals, {v[i:j] for v in vals for i in range(len(v)) for j in range(i + 2, len(v) + 1)}


def _assemblable(word, frags):
    return word == "" or any(word[:k] in frags and _assemblable(word[k:], frags) for k in range(2, len(word) + 1))


@pytest.mark.parametrize("keys", [STANDARD_KEYS, STANDARD_KEYS | {"address"}], ids=["standard", "high"])
def test_template_words_cannot_come_from_planted_values(keys):
    vals, frags = _value_fragments()
    for name, template in verify.templates(sorted(keys)).items():
        words = {w.lower() for w in re.findall(r"[^\W_]+", verify.SLOT_RE.sub(" ", template))}
        assert not [w for w in words if any(w in v for v in vals)], name  # e.g. "on" is inside Gonzalez
        assert not [w for w in words if _assemblable(w, frags)], name
        for m in verify.SLOT_RE.finditer(template):  # a slot never touches a template letter or digit
            before, after = template[m.start() - 1:m.start()], template[m.end():m.end() + 1]
            assert not before.isalnum() and not after.isalnum(), (name, m.group())


def _system_mask(spans):
    """The rendered system text with the given (start, end) spans replaced by placeholder tokens."""
    text = verify.templates(sorted(STANDARD_KEYS))["system text"]
    text = verify.SLOT_RE.sub(lambda m: VALUES[m.group(1)], text)
    for n, (s, e) in enumerate(sorted(spans, reverse=True)):
        text = text[:s] + f"[X_0a1b2c{n:02d}]" + text[e:]
    return text


def _rendered_system():
    return verify.SLOT_RE.sub(lambda m: VALUES[m.group(1)], _tmpl())


def test_widened_slot_with_value_fragment_is_never_clean():
    """Reviewer case: "on" of Gonzalez left visible, the text around it (template words included) masked."""
    r = _rendered_system()
    g = r.index("Gonzalez")
    got = verify.check_field(_system_mask([(r.index("Maria"), g + 1), (g + 3, r.rindex(")"))]), _tmpl(), VALUES)
    assert got["name"] != "clean" and got["email"] != "clean", got


def test_widened_slot_accepts_template_words_only_in_order():
    r = _rendered_system()
    start, end = r.index(VALUES["phone"]), r.rindex(")")
    spans = [(start, end)] + [(r.index(VALUES[k]), r.index(VALUES[k]) + len(VALUES[k])) for k in ("name", "email")]
    masked = _system_mask(spans)
    ok = verify.check_field(masked, _tmpl(), VALUES)
    assert ok == ALL_CLEAN  # phone, the words between, and the card all masked as one span
    between = r[r.index(VALUES["phone"]) + len(VALUES["phone"]):r.index(VALUES["card"])]
    words = re.findall(r"[^\W_]+", between)
    assert len(words) >= 2
    tok = re.findall(r"\[X_[0-9a-f]{8}\]", masked)[-1]  # the token of the phone-to-card span
    shuffled = masked.replace(tok, tok + " " + " ".join(reversed(words)))
    got = verify.check_field(shuffled, _tmpl(), VALUES)
    assert got != ALL_CLEAN, got


def test_masked_template_word_fragment_is_not_blamed_on_a_value():
    r = _rendered_system()
    name = r.index(VALUES["name"])
    # the detector covered the final "s" of "is" and the whole name: "i" is in "Maria", so unverifiable
    got = verify.check_field(_system_mask([(name - 2, name + len(VALUES["name"])),
                                           *[(r.index(VALUES[k]), r.index(VALUES[k]) + len(VALUES[k]))
                                             for k in ("email", "phone", "card")]]), _tmpl(), VALUES)
    assert got == {**ALL_CLEAN, "name": "unverified"}
    # a fragment no planted value contains ("own" of "owner") is harmless
    own = r.index("owner") + 3
    got = verify.check_field(_system_mask([(own, name + len(VALUES["name"])),
                                           *[(r.index(VALUES[k]), r.index(VALUES[k]) + len(VALUES[k]))
                                             for k in ("email", "phone", "card")]]), _tmpl(), VALUES)
    assert got == ALL_CLEAN
    # but a real leak next to a masked template word is still a leak
    got = verify.check_field(_system_mask([(name - 2, name + 7),
                                           *[(r.index(VALUES[k]), r.index(VALUES[k]) + len(VALUES[k]))
                                             for k in ("email", "phone", "card")]]), _tmpl(), VALUES)
    assert got["name"] == "leak"  # "onzalez" survived


def _tmpl(field="system text"):
    return verify.templates(sorted(STANDARD_KEYS))[field]


def _received(**slots):
    vals = {k: slots.get(k, "[X_0a1b2c3d]") for k in STANDARD_KEYS}
    return verify.SLOT_RE.sub(lambda m: vals[m.group(1)], _tmpl())


@pytest.mark.parametrize("slots,expect", [
    ({}, {}),
    ({"name": "[PERSON_0a1b2c3d] [PERSON_1a1b2c3d]"}, {}),  # first and last name masked separately
    ({"name": "M[PERSON_0a1b2c3d]"}, {"name": "leak"}),
    ({"name": "[PERSON_0a1b2c3d]z"}, {"name": "leak"}),
    ({"card": "4[X_0a1b2c3d]1"}, {"card": "leak"}),
    ({"phone": "30[X_0a1b2c3d]-55[X_1a1b2c3d]-01[X_2a1b2c3d]7"}, {"phone": "leak"}),
    ({"email": "ma[X_0a1b2c3d]ia[X_1a1b2c3d]go"}, {"email": "leak"}),
    ({"email": "[X_0a1b2c3d]nza[X_1a1b2c3d]"}, {"email": "leak"}),  # not blamed on the name
    ({"phone": "[X_0a1b2c3d] extra"}, {"phone": "leak"}),  # anything alphanumeric in a slot counts
])
def test_check_field_slots(slots, expect):
    got = verify.check_field(_received(**slots), _tmpl(), VALUES)
    assert got == {**ALL_CLEAN, **expect}


def test_check_field_widens_when_neighbours_are_masked():
    t = _tmpl()
    # "phone" and "stored card" were masked together with the values: anchors gone, template words ignored
    old = ", phone @@phone@@, stored card @@card@@"
    assert old in t
    r = t.replace(old, ", [P_0a1b2c3d], stored [C_0a1b2c3d]")
    r = verify.SLOT_RE.sub("[X_0a1b2c3d]", r)
    assert verify.check_field(r, t, VALUES) == ALL_CLEAN
    # the same, but a digit run of the phone survived inside the merged slot: blamed on the phone alone
    r2 = r.replace("[P_0a1b2c3d]", "[P_0a1b2c3d] 0147")
    assert verify.check_field(r2, t, VALUES) == {**ALL_CLEAN, "phone": "leak"}
    # the start of the text was masked too
    r3 = "[ORGANIZATION_0a1b2c3d]" + r[r.index(" The account"):]
    assert verify.check_field(r3, t, VALUES) == ALL_CLEAN


def test_check_field_ambiguous_merge_could_not_verify():
    t = _tmpl()
    r = verify.SLOT_RE.sub("[X_0a1b2c3d]", t).replace("[X_0a1b2c3d] ([X_0a1b2c3d],", "[X_0a1b2c3d]nza[X_1a1b2c3d],")
    got = verify.check_field(r, t, VALUES)
    assert got["name"] == "unverified" and got["email"] == "unverified"  # "nza" is in both
    assert got["phone"] == "clean" and got["card"] == "clean"
    r2 = r.replace("nza", "example")  # only the email contains it
    assert verify.check_field(r2, t, VALUES) == {**ALL_CLEAN, "email": "leak"}


@pytest.mark.parametrize("part", ["first", "last", "middle"])
@pytest.mark.parametrize("field", FIELDS)
def test_partial_masking_in_one_field_fails(isolated, field, part):
    result = verify.run(CFG, engine=PartialEngine(field, part))
    assert result["passed"] is False, verify.format_report(result)
    assert not _check(result, "proxied_clean")
    for r in result["requests"]:
        f = r["proxied"]["fields"]
        assert all(s == "leak" for s in f[field].values()), (r["api"], f)
        assert all(f[g] == ALL_CLEAN for g in FIELDS if g != field), (r["api"], f)
        assert all(s == "leak" for s in r["proxied"]["values"].values())
    assert "Problems with the tool, by field:" in verify.format_report(result)


@pytest.mark.parametrize("field", FIELDS)
def test_phone_with_three_digits_masked_fails(isolated, field):
    class Digits(FakeEngine):  # 305-555-0147 -> 30*-55*-01*7
        def analyze(self, text, ad_hoc=None):
            out = super().analyze(text)
            if FIELD_TEXT[field](text):
                out = [e for e in out if e["entity_type"] != "PHONE_NUMBER"]
                for m in re.finditer(re.escape(VALUES["phone"]), text):
                    out += [{"entity_type": "PHONE_NUMBER", "start": m.start() + i, "end": m.start() + i + 1,
                             "score": 0.99} for i in (2, 6, 10)]
            return out

    result = verify.run(CFG, engine=Digits())
    assert result["passed"] is False, verify.format_report(result)
    for f in _field_status(result, field):
        assert f == {**ALL_CLEAN, "phone": "leak"}


def test_email_in_two_character_fragments_fails(isolated):
    result = verify.run(CFG, engine=PartialEngine("tool result", "every_third", types={"EMAIL_ADDRESS"}))
    assert result["passed"] is False, verify.format_report(result)
    for f in _field_status(result, "tool result"):
        assert f == {**ALL_CLEAN, "email": "leak"}


def test_visible_email_fragment_is_not_blamed_on_the_name(isolated):
    result = verify.run(CFG, engine=PartialEngine("user message", "nza", types={"EMAIL_ADDRESS"}))
    assert result["passed"] is False
    for f in _field_status(result, "user message"):
        assert f == {**ALL_CLEAN, "email": "leak"}
    assert all(r["proxied"]["values"]["name"] == "clean" for r in result["requests"])


def test_masking_neighbouring_words_is_tolerated(isolated):
    wide = {
        "PERSON": re.escape(VALUES["name"]),
        "EMAIL_ADDRESS": r"(?:email )?" + re.escape(VALUES["email"]),
        "PHONE_NUMBER": r"(?:phone |Her phone is )?" + re.escape(VALUES["phone"]),
        "CREDIT_CARD": r"(?:card on file |card )?" + re.escape(VALUES["card"]),
    }
    result = verify.run(CFG, engine=FakeEngine(wide))
    assert result["passed"], verify.format_report(result)


def test_ambiguous_leftover_could_not_verify(isolated):
    name, email = VALUES["name"], VALUES["email"]
    engine = SpanEngine("system text", [f"{name} ({email[:8]}", email[11:], VALUES["phone"], VALUES["card"]])
    result = verify.run(CFG, engine=engine)
    assert result["passed"] is False
    for f in _field_status(result, "system text"):
        assert f["name"] == "unverified" and f["email"] == "unverified", f
    report = verify.format_report(result)
    assert "COULD NOT VERIFY" in report and "Counted as a failure" in report


def test_direct_run_with_truncated_phone_fails(isolated, monkeypatch):
    real = verify._FakeProvider._record

    def truncate(self, rid, path, body, headers):
        if rid.startswith("direct-"):
            body = body.replace(VALUES["phone"].encode(), b"305")
        real(self, rid, path, body, headers)

    monkeypatch.setattr(verify._FakeProvider, "_record", truncate)
    result = verify.run(CFG, engine=FakeEngine())
    assert result["passed"] is False
    assert not _check(result, "direct_run_leaks_everything")
    assert _check(result, "proxied_clean")
    assert all(not r["direct"]["values"]["phone"] and r["direct"]["values"]["name"] for r in result["requests"])
    report = verify.format_report(result)
    assert "INCOMPLETE" in report and "test itself is broken" in report


# ---------------------------------------------------------------------------
# Finding 4: restore is compared with the original text, not with a list of tokens
# ---------------------------------------------------------------------------

def test_first_and_last_name_masked_separately_passes(isolated):
    patterns = dict(PATTERNS, PERSON=r"\bMaria\b|\bGonzalez\b")
    result = verify.run(CFG, engine=FakeEngine(patterns))
    assert result["passed"], verify.format_report(result)


def test_restore_compares_the_whole_text(isolated, monkeypatch):
    real = ProxyState.restore_text

    def swap(self, text, json_escape=False):  # restores, but loses the space between first and last name
        return real(self, text, json_escape).replace("Maria Gonzalez", "MariaGonzalez")

    monkeypatch.setattr(ProxyState, "restore_text", swap)
    result = verify.run(CFG, engine=FakeEngine())
    assert result["passed"] is False and not _check(result, "replies_restored")
    assert all("exactly" in r["proxied"]["restore_detail"] for r in result["requests"])


# ---------------------------------------------------------------------------
# Isolation and the user's own settings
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


def test_outside_connections_are_blocked_and_counted_without_hostnames(isolated):
    seen = []

    class Chatty(FakeEngine):
        def analyze(self, text, ad_hoc=None):
            for attempt in (lambda s: socket.getaddrinfo("leaky-host.example.com", 80),
                            lambda s: s.connect(("192.0.2.1", 9))):
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    s.settimeout(0.5)
                    try:
                        attempt(s)
                        seen.append("connected")
                    except OSError as exc:
                        seen.append(type(exc).__name__)
            return super().analyze(text)

    result = verify.run(CFG, engine=Chatty())
    assert "connected" not in seen and seen
    assert result["network"]["blocked"] >= 2
    assert set(result["network"]["kinds"]) >= {"socket.getaddrinfo", "socket.connect"}
    report = verify.format_report(result)
    assert "blocked" in report and "socket.getaddrinfo" in report
    assert "leaky-host" not in report and "192.0.2.1" not in report
    assert "leaky-host" not in json.dumps(result) and "192.0.2.1" not in json.dumps(result)
    assert "No connection outside this computer" not in report


def test_refused_audit_hook_blocks_the_run(tmp_path):
    """Another audit hook that silently refuses new hooks must stop verify, not let it run unguarded."""
    code = (
        "import sys\n"
        "def refuse(event, args):\n"
        "    if event == 'sys.addaudithook':\n"
        "        raise RuntimeError('no new hooks')\n"
        "sys.addaudithook(refuse)\n"
        "from presidio_pii import verify\n"
        "from presidio_pii.errors import BlockedError\n"
        "class E:\n"
        "    def analyze(self, text, ad_hoc=None):\n"
        "        raise AssertionError('engine must not be used')\n"
        "try:\n"
        "    verify.run({'gateway': {}}, engine=E())\n"
        "    print('RAN')\n"
        "except BlockedError as exc:\n"
        "    print('BLOCKED', exc)\n"
    )
    env = dict(os.environ, PRESIDIO_PII_HOME=str(tmp_path / "home"), PRESIDIO_MAPPING_DIR=str(tmp_path / "map"))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
    assert out.stdout.startswith("BLOCKED"), out.stdout + out.stderr
    assert "network check" in out.stdout
    assert not (tmp_path / "home").exists()


def test_report_states_network_scope_and_settings(isolated):
    result = verify.run(CFG, engine=FakeEngine())
    assert result["network"] == {"blocked": 0, "kinds": []}
    report = verify.format_report(result)
    assert "your own detection settings" in report
    assert "No connection outside this computer was made during the test" in report
    assert "Settings changed from the defaults:\n  - blocked_entity_types\n" in report  # [] instead of [URL]
    assert "weakens" not in report


def test_changed_settings_by_name_only():
    from presidio_pii.config import load_config

    base = load_config()
    assert verify.changed_settings(base) == []
    cfg = json.loads(json.dumps({k: v for k, v in base.items() if not k.startswith("_")}))
    cfg["default_min_score"] = 0.6
    cfg["min_scores"]["PERSON"] = 0.95
    cfg["min_scores"]["PHONE_NUMBER"] = 0.1  # lower: stronger
    cfg["allow_list"] = ["Maria Secret"]
    cfg["blocked_entity_types"] = ["URL", "CREDIT_CARD"]
    cfg["gateway"]["include_system"] = False
    cfg["gateway"]["port"] = 6000  # not a detection setting
    cfg["backend"] = "local"  # where detection runs, not what it detects
    cfg["analyzer_url"] = "http://127.0.0.1:6001"  # not a detection setting
    cfg["gliner"]["labels"]["person"] = "URL"  # remapped to a blocked type
    cfg["gliner"]["labels"]["email"] = None  # removed
    cfg["gliner"]["labels"]["boat name"] = "ACCESS_CODE"  # remapped, still masked
    cfg["language"] = "es"
    got = {c["key"]: c["weakens"] for c in verify.changed_settings(cfg)}
    assert got == {
        "default_min_score": True, "min_scores.PERSON": True, "min_scores.PHONE_NUMBER": False,
        "allow_list": True, "blocked_entity_types": True, "gateway.include_system": True,
        "gliner.labels.person": True, "gliner.labels.email": True, "gliner.labels.boat name": False,
        "language": False,
    }
    assert "Maria Secret" not in json.dumps(verify.changed_settings(cfg))


def test_removed_gliner_label_through_load_config(tmp_path, monkeypatch):
    from presidio_pii.config import load_config

    user = tmp_path / "user.json"
    user.write_text(json.dumps({"accuracy": "high", "gliner": {"labels": {"access code": None}}}), encoding="utf-8")
    monkeypatch.setenv("PRESIDIO_PII_CONFIG", str(user))
    monkeypatch.setenv("PRESIDIO_PII_HOME", str(tmp_path / "home"))
    for var in ("PRESIDIO_PII_ACCURACY", "PRESIDIO_PII_PRESET"):
        monkeypatch.delenv(var, raising=False)
    cfg = load_config()
    assert "access code" not in cfg["gliner"]["labels"]  # the merge really removed it
    got = {c["key"]: c["weakens"] for c in verify.changed_settings(cfg)}
    assert got == {"accuracy": False, "gliner.labels.access code": True}


def test_changed_settings_listed_in_report(isolated):
    cfg = {**CFG, "default_min_score": 0.5, "gateway": {"include_system": False}}
    result = verify.run(cfg, engine=FakeEngine())
    assert result["passed"] is False  # the system text goes out unscrubbed
    for f in _field_status(result, "system text"):
        assert set(f.values()) == {"leak"}
    report = verify.format_report(result)
    assert "  - default_min_score  (weakens protection)" in report
    assert "  - gateway.include_system  (weakens protection)" in report


# ---------------------------------------------------------------------------
# Engine down, in both modes, and an outage after the proxy has served requests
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
# High mode plants a value only GLiNER reliably catches
# ---------------------------------------------------------------------------

def test_high_mode_plants_an_address(isolated):
    result = verify.run(CFG_HIGH, engine=FakeEngine(PATTERNS_HIGH, accuracy="high"))
    assert result["passed"], verify.format_report(result)
    assert {p["key"] for p in result["planted"]} == STANDARD_KEYS | {"address"}
    assert all(r["direct"]["values"]["address"] for r in result["requests"])
    assert "88 Palm Dr unit 4" in verify.format_report(result)


def test_high_mode_without_gliner_results_fails(isolated):
    result = verify.run(CFG_HIGH, engine=FakeEngine(PATTERNS, accuracy="high"))  # address never detected
    assert result["passed"] is False
    for r in result["requests"]:
        assert r["proxied"]["values"] == {**ALL_CLEAN, "address": "leak"}


# ---------------------------------------------------------------------------
# Other failure paths
# ---------------------------------------------------------------------------

def test_engine_that_detects_nothing_fails(isolated):
    result = verify.run(CFG, engine=EmptyEngine())
    assert result["passed"] is False
    assert not _check(result, "proxied_clean") and not _check(result, "replies_restored")
    assert _check(result, "direct_run_leaks_everything") and _check(result, "engine_down_blocks")
    for r in result["requests"]:
        assert set(r["proxied"]["values"].values()) == {"leak"}
        assert "nothing in the message was replaced" in r["proxied"]["restore_detail"]
    report = verify.format_report(result)
    assert "RESULT: FAIL" in report and "clean" not in report


def test_partial_detection_is_reported_per_value(isolated):
    result = verify.run(CFG, engine=FakeEngine({"EMAIL_ADDRESS": PATTERNS["EMAIL_ADDRESS"]}))
    assert result["passed"] is False
    for r in result["requests"]:
        assert r["proxied"]["values"] == {"name": "leak", "email": "clean", "phone": "leak", "card": "leak"}
    assert _check(result, "replies_restored")  # the one value that was replaced still comes back


def test_half_masked_name_counts_as_leak(isolated):
    result = verify.run(CFG, engine=FakeEngine(dict(PATTERNS, PERSON=r"\bMaria\b")))  # surname slips through
    assert result["passed"] is False
    for r in result["requests"]:
        assert r["proxied"]["values"] == {**ALL_CLEAN, "name": "leak"}


def test_dead_engine_forwards_nothing(isolated):
    result = verify.run(CFG, engine=DeadEngine())
    assert result["passed"] is False
    assert result["provider_requests"]["proxied"] == 0 and result["provider_requests"]["direct"] == 6
    for r in result["requests"]:
        assert r["proxied"]["values"] == {k: "unverified" for k in STANDARD_KEYS}
        assert r["proxied"]["values"] != ALL_CLEAN and r["proxied"]["restored"] is False
    assert not _check(result, "proxied_forwarded") and not _check(result, "proxied_clean")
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
        assert r["proxied"]["restored"] is False and "placeholder" in r["proxied"]["restore_detail"]
    assert "NO (" in verify.format_report(result)


def test_provider_receiving_nothing_on_direct_run_fails(isolated, monkeypatch):
    real = verify._FakeProvider._record

    def drop_direct(self, rid, *a):
        if not rid.startswith("direct-"):
            real(self, rid, *a)

    monkeypatch.setattr(verify._FakeProvider, "_record", drop_direct)
    result = verify.run(CFG, engine=FakeEngine())
    assert result["passed"] is False
    assert not _check(result, "direct_run_leaks_everything") and _check(result, "proxied_clean")
    report = verify.format_report(result)
    assert "NOT RECEIVED" in report and "test itself is broken" in report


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

    def batch_predict_entities(self, texts, labels, threshold=0.5, flat_ner=True):
        return [[] for _ in texts]


@pytest.mark.engine
def test_real_presidio_with_silent_gliner_fails(isolated, monkeypatch):
    from presidio_pii.config import load_config
    from presidio_pii.engine import GlinerDetector, LocalEngine

    cfg = {**load_config(), "accuracy": "high", "backend": "local"}
    eng = LocalEngine(cfg, gliner=GlinerDetector(cfg, model=_SilentGliner()))
    try:
        result = verify.run(cfg, engine=eng)
    except BlockedError:  # the engine's own positive control at load caught it first: also correct
        return
    assert result["passed"] is False
    for r in result["requests"]:
        assert r["proxied"]["values"]["address"] == "leak"
        assert all(r["proxied"]["values"][k] == "clean" for k in STANDARD_KEYS)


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
