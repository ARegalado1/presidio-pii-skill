"""High-accuracy mode (Presidio + GLiNER). Unit tests use a fake GLiNER; tests marked `gliner` use the
real model and skip when the extra or the downloaded model is absent. All PII here is fictional."""

import json
import os
import re
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from presidio_pii.config import accuracy_mode, gliner_config, load_config
from presidio_pii.core import MappingStore, detect, merge_union, resolve_overlaps, scrub
from presidio_pii.engine import (DOWNLOAD_HINT, EXTRA_HINT, GlinerDetector, HttpEngine, LocalEngine, _pins,
                                 _WORD_RE, download_models, gliner_bundle_dir, make_engine, plan_windows)
from presidio_pii.errors import BlockedError, PiiError
from presidio_pii.service import Scrubber
from presidio_pii.vault import Vault
from presidio_pii.web import AppState, _make_handler

HIGH = {"accuracy": "high", "blocked_entity_types": ["URL"], "min_scores": {"PERSON": 0.8, "LOCATION": 0.8},
        "allow_list": [], "gliner": {"window_words": 30, "overlap_words": 10}}
STD = {**HIGH, "accuracy": "standard"}

GL_PATTERNS = {
    "person": r"\b(?:Jane Roe|Kofi Mensah|Ana Ruiz|John Smith)\b",
    "email": r"\b[a-z][\w.]*@example\.com\b",
    "credit card number": r"\b4111(?:[ -]?1111){3}\b",
    "phone number": r"\b305-555-01\d\d\b",
    "company name": r"\bJane Roe Plumbing\b",
}


class FakeGliner:
    """Behaves like GLiNER: sees only the first max_len words (silent truncation), char offsets back."""

    def __init__(self, patterns=GL_PATTERNS, score=0.45, max_len=40):
        self.patterns, self.score = patterns, score
        self.config = SimpleNamespace(max_len=max_len)
        self.calls = 0

    def predict_entities(self, text, labels, threshold=0.5, flat_ner=True):
        self.calls += 1
        words = list(_WORD_RE.finditer(text))
        seen = text[:words[self.config.max_len - 1].end()] if len(words) > self.config.max_len else text
        out = []
        for label, rx in self.patterns.items():
            if label in labels and self.score >= threshold:
                out += [{"start": m.start(), "end": m.end(), "text": m.group(), "label": label, "score": self.score}
                        for m in re.finditer(rx, seen)]
        return out


class BatchFakeGliner(FakeGliner):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.batches = 0

    def inference(self, texts, labels, threshold=0.5, flat_ner=True, batch_size=8):
        self.batches += 1
        return [self.predict_entities(t, labels, threshold, flat_ner) for t in texts]


class FakeEngine:
    """Presidio stand-in returning fixed detections (dicts with entity_type/start/end/score[/detector])."""

    def __init__(self, fn, accuracy="high"):
        self.fn, self.accuracy = fn, accuracy

    def analyze(self, text, ad_hoc=None):
        return self.fn(text)

    def health(self):
        return {"status": "healthy", "accuracy": self.accuracy}

    def describe(self):
        return f"fake ({self.accuracy})"


def at(text, value, etype, score, detector=None, nth=0):
    start = [m.start() for m in re.finditer(re.escape(value), text)][nth]
    ent = {"entity_type": etype, "start": start, "end": start + len(value), "score": score}
    if detector:
        ent["detector"] = detector
    return ent


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    """No user config, models or data from this machine."""
    for var in ("PRESIDIO_PII_ACCURACY", "PRESIDIO_PII_CONFIG", "PRESIDIO_PII_PRESET", "PRESIDIO_PII_BACKEND"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("PRESIDIO_PII_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PRESIDIO_PII_MODELS_DIR", str(tmp_path / "models"))
    return tmp_path


def user_config(tmp_path, data):
    for p in (tmp_path / "appdata" / "presidio-pii", tmp_path / "xdg" / "presidio-pii"):
        p.mkdir(parents=True, exist_ok=True)
        (p / "config.json").write_text(json.dumps(data), encoding="utf-8")


# ---------------------------------------------------------------------------- config
def test_accuracy_default_env_and_invalid(isolated, monkeypatch):
    assert load_config()["accuracy"] == "standard"
    monkeypatch.setenv("PRESIDIO_PII_ACCURACY", "HIGH")
    assert load_config()["accuracy"] == "high"
    monkeypatch.setenv("PRESIDIO_PII_ACCURACY", "turbo")
    with pytest.raises(PiiError):
        load_config()
    monkeypatch.delenv("PRESIDIO_PII_ACCURACY")
    user_config(isolated, {"accuracy": "max"})
    with pytest.raises(PiiError):
        load_config()
    assert accuracy_mode({}) == "standard"
    for bad in ("", "medium", 1):
        with pytest.raises(PiiError):
            accuracy_mode({"accuracy": bad})
    with pytest.raises(PiiError):
        make_engine({"accuracy": "fast"}, "local")


def test_gliner_block_merges_key_by_key(isolated):
    defaults = gliner_config({})
    assert defaults["model"] == "urchade/gliner_multi_pii-v1"
    assert defaults["revision"] == "1fcf13e85f4eef5394e1fcd406cf2ca9ea82351d"
    assert set(defaults["labels"].values()) == {"PERSON", "PHONE_NUMBER", "EMAIL_ADDRESS", "STREET_ADDRESS",
                                                "LOCATION", "ORGANIZATION", "VESSEL_NAME", "ACCESS_CODE",
                                                "CREDIT_CARD", "US_SSN"}
    user_config(isolated, {"accuracy": "high", "gliner": {"threshold": 0.55, "labels": {"vin": "VIN", "city": None}}})
    cfg = load_config()
    g = cfg["gliner"]
    assert g["threshold"] == 0.55 and g["model"] == defaults["model"] and g["revision"] == defaults["revision"]
    assert g["labels"]["vin"] == "VIN" and "city" not in g["labels"] and g["labels"]["person"] == "PERSON"
    # A hand-built cfg (no load_config) still gets the pinned defaults.
    assert gliner_config({"gliner": {"threshold": 0.7}})["model"] == defaults["model"]


def test_pins_are_required():
    g = gliner_config({})
    with pytest.raises(PiiError):
        _pins({**g, "revision": "main"})
    with pytest.raises(PiiError):
        _pins({**g, "model": "../../etc"})


# ---------------------------------------------------------------------------- windows
FILLER = "the crew checked the pump and logged the readings before lunch"


def _long_text(n_words, inserts):
    words = (FILLER.split() * (n_words // 10 + 2))[:n_words]
    for idx, value in sorted(inserts, reverse=True):
        words.insert(idx, value)
    return " ".join(words)


def _gliner(model, **g):
    cfg = {**HIGH, "gliner": {**HIGH["gliner"], **g}}
    return GlinerDetector(cfg, model=model)


def test_fake_truncates_so_windows_matter():
    text = _long_text(300, [(290, "Kofi Mensah")])
    assert FakeGliner().predict_entities(text, list(GL_PATTERNS)) == []


@pytest.mark.parametrize("model_cls", [FakeGliner, BatchFakeGliner])
def test_windows_find_start_middle_end_with_exact_offsets(model_cls):
    values = ["Jane Roe", "kofi@example.com", "4111 1111 1111 1111", "Ana Ruiz"]
    text = _long_text(400, [(0, values[0]), (150, values[1]), (260, values[2]), (400, values[3])])
    model = model_cls()
    ents = _gliner(model).predict(text)
    for v in values:
        hits = [e for e in ents if text[e["start"]:e["end"]] == v]
        assert hits and all(e["detector"] == "gliner" for e in hits), v
    assert all(text[e["start"]:e["end"]] in values for e in ents)
    if model_cls is BatchFakeGliner:
        assert model.batches == 1


def test_entities_straddling_every_window_boundary():
    det = _gliner(FakeGliner())
    max_words, fits = det._limits(det.load())
    base = _long_text(120, [])
    cuts = {b for _, b in plan_windows(base, fits, max_words, det.overlap_words)}
    assert len(cuts) > 3
    for idx in range(15, 100):  # the value sits on, before and after each cut in turn
        text = _long_text(120, [(idx, "Kofi Mensah")])
        ents = det.predict(text)
        start = text.index("Kofi Mensah")
        assert any(e["start"] == start and e["end"] == start + len("Kofi Mensah") for e in ents), idx


def test_long_text_without_whitespace():
    text = ("ab12" * 700) + "Card:4111111111111111;" + ("zz" * 900) + "Mail:jane.roe@example.com;" + ("q7" * 1100)
    assert " " not in text
    det = _gliner(FakeGliner())
    max_words, fits = det._limits(det.load())
    windows = plan_windows(text, fits, max_words, det.overlap_words)
    covered = set()
    for a, b in windows:
        assert fits(text[a:b])
        covered.update(range(a, b))
    assert covered == set(range(len(text)))
    found = {text[e["start"]:e["end"]] for e in det.predict(text)}
    assert {"4111111111111111", "jane.roe@example.com"} <= found


def test_offsets_that_do_not_map_back_fail_closed():
    class Liar(FakeGliner):
        def predict_entities(self, text, labels, threshold=0.5, flat_ner=True):
            return [{"start": 0, "end": 4, "text": "nope", "label": "person", "score": 0.9}]

    with pytest.raises(BlockedError):
        _gliner(Liar()).predict("Jane Roe called")


# ---------------------------------------------------------------------------- combining
def test_gliner_not_subject_to_min_scores():
    text = "Ana met Jane Roe today"
    eng = FakeEngine(lambda t: [at(t, "Ana", "PERSON", 0.5), at(t, "Jane Roe", "PERSON", 0.45, "gliner")])
    spans = [text[e["start"]:e["end"]] for e in detect(text, eng, HIGH)]
    assert spans == ["Jane Roe"]


def test_union_merge_and_standard_unchanged():
    text = "card 4111 1111 1111 1111 exp soon"
    ents = [at(text, "4111 1111", "CREDIT_CARD", 0.9), at(text, "card 4111 1111 1111 1111", "CREDIT_CARD", 0.4, "gliner"),
            at(text, "1111 1111 exp", "DATE_TIME", 0.6)]
    eng = FakeEngine(lambda t: [dict(e) for e in ents])
    high = detect(text, eng, HIGH)
    assert len(high) == 1 and text[high[0]["start"]:high[0]["end"]] == "card 4111 1111 1111 1111 exp"
    assert high[0]["entity_type"] == "CREDIT_CARD" and high[0]["detector"] == "gliner+presidio"
    std = detect(text, FakeEngine(lambda t: [dict(e) for e in ents], accuracy="standard"), STD)
    assert std == resolve_overlaps([dict(e) for e in ents])
    assert [text[e["start"]:e["end"]] for e in std] == ["4111 1111", "1111 1111 exp"]  # higher score wins
    # chains merge; touching spans do not
    assert [(e["start"], e["end"]) for e in merge_union([
        {"entity_type": "A", "start": 0, "end": 5, "score": 0.1}, {"entity_type": "B", "start": 3, "end": 9, "score": 0.9},
        {"entity_type": "C", "start": 8, "end": 12, "score": 0.2}, {"entity_type": "D", "start": 12, "end": 14, "score": 0.2},
    ])] == [(0, 12), (12, 14)]


def test_high_mode_needs_a_high_engine():
    with pytest.raises(BlockedError):
        detect("Jane Roe", FakeEngine(lambda t: [], accuracy="standard"), HIGH)

    class Legacy:  # engines without an accuracy attribute are standard
        def analyze(self, text, ad_hoc=None):
            return []

    with pytest.raises(BlockedError):
        detect("Jane Roe", Legacy(), HIGH)


def test_merge_never_swallows_existing_tokens(tmp_path):
    text = "Ask [PERSON_1] Jane Roe about it"
    eng = FakeEngine(lambda t: [at(t, "[PERSON_1] Jane Roe", "PERSON", 0.5, "gliner"), at(t, "Jane", "PERSON", 0.9)])
    r = scrub(text, eng, HIGH, MappingStore(tmp_path / "m"), "s1")
    assert "[PERSON_1]" in r["text"] and "Jane" not in r["text"] and "Roe" not in r["text"]
    # standard mode keeps its rule (drop detections touching a token)
    std = scrub(text, FakeEngine(eng.fn, accuracy="standard"), STD, MappingStore(tmp_path / "m2"), "s2")
    assert "[PERSON_1]" in std["text"]


def test_merge_does_not_bridge_allow_list_matches():
    text = "Jane Hermes Roe and Hermes"
    cfg = {**HIGH, "allow_list": [r"\bHermes\b"]}
    eng = FakeEngine(lambda t: [at(t, "Jane", "PERSON", 0.9), at(t, "Roe", "PERSON", 0.9),
                                at(t, "Hermes", "ORGANIZATION", 0.9, "gliner"),
                                at(t, "Hermes", "ORGANIZATION", 0.9, "gliner", nth=1)])
    spans = [text[e["start"]:e["end"]] for e in detect(text, eng, cfg)]
    assert spans == ["Jane", "Roe"]


def test_gateway_skip_never_hides_a_merged_sensitive_span(tmp_path):
    text = "Jane Roe Plumbing, call 305-555-0142 Tuesday"

    def fn(t):
        return [at(t, "Jane Roe Plumbing", "ORGANIZATION", 0.95, "gliner"), at(t, "Jane Roe", "PERSON", 0.85),
                at(t, "305-555-0142 Tuesday", "DATE_TIME", 0.9), at(t, "305-555-0142", "PHONE_NUMBER", 0.35, "gliner")]

    cfg = {**HIGH, "gateway": {"skip_entity_types": ["DATE_TIME", "ORGANIZATION"]}}
    sc = Scrubber(cfg, lambda: FakeEngine(fn), vault=Vault(tmp_path / "v.json"))
    (out,), found = sc.scrub_texts([text])
    assert "Jane" not in out and "Roe" not in out and "305-555-0142" not in out
    assert "Plumbing" in out and "Tuesday" in out  # skipped types still skipped
    assert sc.status()["accuracy"] == "high"


# ---------------------------------------------------------------------------- engine
class FakeAnalyzer:
    def analyze(self, text, language, ad_hoc_recognizers=None):
        return [SimpleNamespace(entity_type="PHONE_NUMBER", start=m.start(), end=m.end(), score=0.75)
                for m in re.finditer(r"305-555-01\d\d", text)]


def _local(cfg, model=None):
    eng = LocalEngine(cfg, gliner=GlinerDetector(cfg, model=model or FakeGliner()) if accuracy_mode(cfg) == "high" else None)
    eng._analyzer = FakeAnalyzer()
    return eng


def test_local_engine_reports_accuracy():
    high = _local(HIGH)
    ents = high.analyze("Jane Roe at 305-555-0142")
    assert {e.get("detector") for e in ents} == {None, "gliner"}
    h = high.health()
    assert h["accuracy"] == "high" and h["gliner"].startswith("urchade/gliner_multi_pii-v1@")
    assert "accuracy high" in high.describe() and "GLiNER" in high.describe()
    std = _local(STD)
    assert std.gliner is None and std.health()["accuracy"] == "standard"
    assert "accuracy standard" in std.describe()
    assert all("detector" not in e for e in std.analyze("Jane Roe at 305-555-0142"))


def test_missing_model_and_missing_extra_block(isolated, monkeypatch):
    det = GlinerDetector(HIGH)
    with pytest.raises(BlockedError) as exc:
        det.load()
    assert DOWNLOAD_HINT in exc.value.message and "presidio-pii models download" in exc.value.message
    with pytest.raises(BlockedError):
        LocalEngine(HIGH).gliner.load()

    # A complete-looking bundle but no gliner package -> install hint, still blocked.
    bundle = gliner_bundle_dir(HIGH)
    (bundle / "encoder").mkdir(parents=True)
    files = {"model.safetensors": b"x" * 10, "encoder/config.json": b"{}", "gliner_config.source.json": b"{}"}
    for rel, data in files.items():
        (bundle / rel).write_bytes(data)
    g = gliner_config(HIGH)
    (bundle / "manifest.json").write_text(json.dumps({
        "model": g["model"], "revision": g["revision"], "encoder": g["encoder"], "encoder_revision": g["encoder_revision"],
        "files": {k: len(v) for k, v in files.items()}}), encoding="utf-8")
    monkeypatch.setitem(sys.modules, "gliner", None)
    with pytest.raises(BlockedError) as exc:
        GlinerDetector(HIGH).load()
    assert EXTRA_HINT in exc.value.message
    # a stray pickle next to the weights invalidates the bundle
    (bundle / "pytorch_model.bin").write_bytes(b"x")
    with pytest.raises(BlockedError) as exc:
        GlinerDetector(HIGH).load()
    assert DOWNLOAD_HINT in exc.value.message


def test_download_without_extra_blocks(isolated, monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with pytest.raises(BlockedError) as exc:
        download_models(HIGH)
    assert EXTRA_HINT in exc.value.message


# ---------------------------------------------------------------------------- http backend
@pytest.fixture
def serve(tmp_path):
    servers = []

    def _start(cfg, engine):
        state = AppState(cfg, MappingStore(tmp_path / "maps"), engine=engine)
        state.scrubber = Scrubber(cfg, state.get_engine, vault=Vault(tmp_path / "vault.json"))
        state.ready.set()
        srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state, "serve"))
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        return f"http://127.0.0.1:{srv.server_address[1]}"

    yield _start
    for srv in servers:
        srv.shutdown()
        srv.server_close()


def _get(url, accept=None):
    import urllib.request

    req = urllib.request.Request(url, headers={"Accept": accept} if accept else {})
    with urllib.request.urlopen(req, timeout=5) as resp:
        return resp.status, resp.headers, resp.read().decode("utf-8")


def test_server_reports_accuracy(serve):
    url = serve(HIGH, _local(HIGH))
    status, headers, body = _get(f"{url}/health")
    assert status == 200 and body == "Presidio Analyzer service is up"  # Docker-compatible by default
    assert headers["X-Presidio-PII-Accuracy"] == "high"
    assert json.loads(_get(f"{url}/health", "application/json")[2])["accuracy"] == "high"
    assert json.loads(_get(f"{url}/v2/status")[2])["accuracy"] == "high"
    std = serve(STD, _local(STD))
    assert json.loads(_get(f"{std}/health", "application/json")[2])["accuracy"] == "standard"
    assert json.loads(_get(f"{std}/v2/status")[2])["accuracy"] == "standard"


def test_http_backend_never_downgrades(serve):
    high_url = serve(HIGH, _local(HIGH))
    std_url = serve(STD, _local(STD))
    dead_url = "http://127.0.0.1:9"

    eng = make_engine({**HIGH, "analyzer_url": high_url}, "auto")
    assert isinstance(eng, HttpEngine)
    ents = eng.analyze("Jane Roe at 305-555-0142")
    assert any(e.get("detector") == "gliner" for e in ents)  # kept, so min_scores skip them client-side
    assert eng.health()["accuracy"] == "high"
    assert isinstance(make_engine({**HIGH, "analyzer_url": std_url}, "auto"), LocalEngine)
    assert isinstance(make_engine({**HIGH, "analyzer_url": dead_url}, "auto"), LocalEngine)
    assert isinstance(make_engine({**STD, "analyzer_url": std_url}, "auto"), HttpEngine)
    with pytest.raises(BlockedError):
        make_engine({**HIGH, "analyzer_url": std_url}, "http")
    with pytest.raises(BlockedError):
        make_engine({**HIGH, "analyzer_url": dead_url}, "http")
    # Checked on every response, not only at creation (server swapped underneath).
    direct = HttpEngine({**HIGH, "analyzer_url": std_url})
    with pytest.raises(BlockedError):
        direct.analyze("Jane Roe")
    with pytest.raises(BlockedError):
        direct.health()
    assert HttpEngine({**STD, "analyzer_url": std_url}).health()["accuracy"] == "standard"


def test_http_scrub_end_to_end_high(serve, tmp_path):
    url = serve(HIGH, _local(HIGH))
    eng = make_engine({**HIGH, "analyzer_url": url}, "http")
    r = scrub("Jane Roe at 305-555-0142", eng, HIGH, MappingStore(tmp_path / "m"), "h1")
    assert "Jane Roe" not in r["text"] and "305-555-0142" not in r["text"]


# ---------------------------------------------------------------------------- real model
def _real_model_or_skip():
    pytest.importorskip("gliner")
    cfg = load_config()
    cfg["accuracy"] = "high"
    from presidio_pii.engine import _bundle_ok

    if not _bundle_ok(gliner_bundle_dir(cfg), _pins(gliner_config(cfg))):
        pytest.skip("GLiNER model not downloaded (presidio-pii models download)")
    return cfg


@pytest.fixture(scope="module")
def real_detector():
    cfg = _real_model_or_skip()
    old = {k: os.environ.get(k) for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}
    os.environ.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    try:
        det = GlinerDetector(cfg)
        det.load()
        yield cfg, det
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@pytest.mark.gliner
def test_real_gliner_short_messages(real_detector):
    _, det = real_detector
    text = "Invoice for Marcus Oyelaran, card 4111 1111 1111 1111, call 305-555-0142 or marcus@example.com"
    found = [text[e["start"]:e["end"]] for e in det.predict(text)]
    for v in ("Marcus Oyelaran", "4111 1111 1111 1111", "305-555-0142", "marcus@example.com"):
        assert any(v in f for f in found), v


@pytest.mark.gliner
def test_real_gliner_long_text_windows(real_detector):
    _, det = real_detector
    text = _long_text(1500, [(0, "Jane Roe called."), (700, "Email kofi.mensah@example.com today."),
                             (1500, "Card 4111 1111 1111 1111.")])
    found = [(e["start"], e["end"]) for e in det.predict(text)]
    for v in ("Jane Roe", "kofi.mensah@example.com", "4111 1111 1111 1111"):
        i = text.index(v)
        assert any(s <= i and i + len(v) <= e for s, e in found), v


@pytest.mark.gliner
@pytest.mark.engine
def test_real_high_mode_end_to_end(real_detector, tmp_path):
    cfg, det = real_detector
    eng = LocalEngine(cfg, gliner=det)
    assert eng.health()["accuracy"] == "high"
    text = "hey its Dana Whitfield, boat Sea Lark at slip 14, gate code 4471. card 4111 1111 1111 1111"
    r = scrub(text, eng, cfg, MappingStore(tmp_path / "m"), "real1")
    for v in ("Dana Whitfield", "Sea Lark", "4111 1111 1111 1111"):
        assert v not in r["text"], v


# ---------------------------------------------------------------------------- review fixes
def _spans(text, ents):
    return [text[e["start"]:e["end"]] for e in ents]


def test_high_trim_keeps_every_piece_and_single_char_names():
    text = "Ask Jane\nRoe or Jane\tSmith or 李 today"

    def fn(t):
        return [at(t, "Jane\nRoe", "PERSON", 0.9), at(t, "Jane\tSmith", "PERSON", 0.5, "gliner"),
                at(t, "李", "PERSON", 0.9), at(t, "李", "PERSON", 0.6, "gliner")]

    got = _spans(text, detect(text, FakeEngine(fn), HIGH))
    assert got == ["Jane", "Roe", "Jane", "Smith", "李"]
    # standard mode unchanged: best piece only, one-character names dropped
    std = _spans(text, detect(text, FakeEngine(lambda t: [e for e in fn(t) if "detector" not in e], "standard"), STD))
    assert std == ["Jane"]


class RegexEngine:
    """Presidio stand-in: phones and test cards by regex; records each call's length."""
    RX = {"PHONE_NUMBER": r"\b305-555-01\d\d\b", "CREDIT_CARD": r"\b4111(?: 1111){3}\b"}

    def __init__(self, accuracy):
        self.accuracy, self.calls = accuracy, []

    def analyze(self, text, ad_hoc=None):
        self.calls.append(len(text))
        return [{"entity_type": k, "start": m.start(), "end": m.end(), "score": 0.9}
                for k, rx in self.RX.items() for m in re.finditer(rx, text)]


@pytest.mark.parametrize("cfg", [HIGH, STD], ids=["high", "standard"])
def test_outer_chunks_overlap(cfg):
    from presidio_pii.core import CHUNK

    filler = "lorem ipsum dolor sit amet "
    for value, offset in (("305-555-0147", 6), ("4111 1111 1111 1111", 9)):
        head = (filler * (CHUNK // len(filler) + 1))[:CHUNK - offset - 1] + " "
        inside = (filler * 40)[:1000]
        text = head[:CHUNK - 1500] + " 305-555-0122 " + head[CHUNK - 1486:] + value + " " + inside * 30
        assert text.index(value) < CHUNK < text.index(value) + len(value)
        eng = RegexEngine(cfg["accuracy"])
        got = _spans(text, detect(text, eng, cfg))
        assert got.count(value) == 1 and got.count("305-555-0122") == 1, got
        assert len(eng.calls) >= 2
    short = "x " * 1000 + "305-555-0147"
    eng = RegexEngine(cfg["accuracy"])
    assert _spans(short, detect(short, eng, cfg)) == ["305-555-0147"] and eng.calls == [len(short)]


@pytest.mark.parametrize("bad", ["NaN", float("nan"), float("inf"), 0, -0.1, 1, 1.0, 1.5, "0.5", True, None])
def test_bad_gliner_threshold_rejected(bad):
    with pytest.raises(PiiError):
        GlinerDetector({**HIGH, "gliner": {"threshold": bad}}, model=FakeGliner())


@pytest.mark.parametrize("bad", [{"window_words": "x"}, {"window_words": 0}, {"window_words": 1.5},
                                 {"window_words": True}, {"overlap_words": 0}, {"overlap_words": 30},
                                 {"overlap_words": -1}, {"labels": []}, {"labels": {"": "PERSON"}},
                                 {"labels": {"person": 5}}, {"labels": {"person": "a person"}}])
def test_bad_gliner_settings_rejected(bad):
    g = {"window_words": 30, "overlap_words": 10, **bad}
    if "labels" in bad:  # replace, not merge, so the bad labels are what remains
        with pytest.raises(PiiError):
            from presidio_pii.config import validate_gliner

            validate_gliner({**gliner_config({}), "labels": bad["labels"]})
        return
    with pytest.raises(PiiError):
        GlinerDetector({**HIGH, "gliner": g}, model=FakeGliner())


def test_load_config_rejects_bad_gliner_settings_in_high_mode(isolated):
    user_config(isolated, {"accuracy": "high", "gliner": {"threshold": "NaN"}})
    with pytest.raises(PiiError):
        load_config()
    user_config(isolated, {"gliner": {"threshold": "NaN"}})  # standard mode never uses the block
    assert load_config()["accuracy"] == "standard"
    assert GlinerDetector({**HIGH, "gliner": {"threshold": 0.99}}, model=FakeGliner()).threshold == 0.99


def test_health_proves_gliner_detects(loadable):
    loadable(Counting(patterns={}))
    eng = LocalEngine(HIGH)
    eng._analyzer = FakeAnalyzer()
    with pytest.raises(BlockedError) as exc:
        eng.health()
    assert "GLiNER" in exc.value.message
    loadable(Counting())
    eng = LocalEngine(HIGH)
    eng._analyzer = FakeAnalyzer()
    assert eng.health()["status"] == "healthy"


def test_missing_spacy_model_blocks_without_download(monkeypatch):
    import spacy.cli

    calls = []
    monkeypatch.setattr(spacy.cli, "download", lambda *a, **k: calls.append(a))
    with pytest.raises(BlockedError) as exc:
        LocalEngine({**STD, "spacy_model": "xx_presidio_pii_missing_model"}).load()
    assert calls == [] and "xx_presidio_pii_missing_model" in exc.value.message


@pytest.mark.engine
def test_detection_is_fully_offline(monkeypatch, tmp_path):
    import socket

    import tldextract.tldextract as tld

    attempts = []
    real_connect = socket.socket.connect

    def guard(self, addr):
        host = addr[0] if isinstance(addr, tuple) else str(addr)
        if host not in ("127.0.0.1", "::1", "localhost"):
            attempts.append(host)
            raise OSError("network blocked by test")
        return real_connect(self, addr)

    monkeypatch.setattr(socket.socket, "connect", guard)
    monkeypatch.setenv("TLDEXTRACT_CACHE", str(tmp_path / "tld"))
    monkeypatch.setattr(tld, "TLD_EXTRACTOR", tld.TLDExtract(cache_dir=str(tmp_path / "tld")))  # fresh, empty
    cfg = {**load_config(), "accuracy": "standard"}
    eng = LocalEngine(cfg)
    ents = eng.analyze("Write to jane.roe@example.com or visit shop.example.co.uk today")
    assert "EMAIL_ADDRESS" in {e["entity_type"] for e in ents}
    assert attempts == []


def test_scrub_reserves_tokens_already_in_input(tmp_path):
    text = "Ask [person_1] and [PERSON_2] about Jane Roe"
    eng = FakeEngine(lambda t: [at(t, "Jane Roe", "PERSON", 0.95)], accuracy="standard")
    store = MappingStore(tmp_path / "m")
    r = scrub(text, eng, STD, store, "fresh1")
    assert r["detections"][0]["token"] == "[PERSON_3]"
    from presidio_pii.core import restore

    assert restore(r["text"], store, "fresh1")["text"] == text


def test_analysis_errors_do_not_echo_text():
    secret = "Jane Roe 305-555-0142"

    class Boom:
        def analyze(self, **kw):
            raise ValueError(f"cannot parse {kw['text']}")

    eng = LocalEngine(STD)
    eng._analyzer = Boom()
    with pytest.raises(BlockedError) as exc:
        eng.analyze(secret)
    assert "Jane" not in json.dumps(exc.value.to_dict()) and "ValueError" in exc.value.message

    http = HttpEngine(STD)

    def bad_request(url, data, timeout=30):
        raise ValueError(f"echo {data['text']}")

    http._request = bad_request
    with pytest.raises(BlockedError) as exc:
        http.analyze(secret)
    assert "Jane" not in json.dumps(exc.value.to_dict()) and "ValueError" in exc.value.message
    http._request = lambda url, data, timeout=30: ([{"start": 0, "end": 4, "oops": data["text"]}], "standard")
    with pytest.raises(BlockedError) as exc:
        http.analyze(secret)
    assert "Jane" not in json.dumps(exc.value.to_dict())


@pytest.fixture
def docker_like():
    """A plain Presidio analyzer (no accuracy header, plain-text /health)."""
    from http.server import BaseHTTPRequestHandler

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            body = b"Presidio Analyzer service is up"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            body = b"[]"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def test_backend_accuracy_must_match(serve, docker_like):
    high_url = serve(HIGH, _local(HIGH))
    assert isinstance(make_engine({**STD, "analyzer_url": high_url}, "auto"), LocalEngine)
    with pytest.raises(BlockedError):
        make_engine({**STD, "analyzer_url": high_url}, "http")
    with pytest.raises(BlockedError):
        HttpEngine({**STD, "analyzer_url": high_url}).analyze("Jane Roe")
    # headerless servers count as standard and keep working for standard clients
    eng = make_engine({**STD, "analyzer_url": docker_like}, "auto")
    assert isinstance(eng, HttpEngine) and eng.analyze("Jane Roe") == []
    assert isinstance(make_engine({**STD, "analyzer_url": docker_like}, "http"), HttpEngine)
    assert isinstance(make_engine({**HIGH, "analyzer_url": docker_like}, "auto"), LocalEngine)
    with pytest.raises(BlockedError):
        make_engine({**HIGH, "analyzer_url": docker_like}, "http")


def test_accuracy_null_rejected_and_null_label_stays_removed(isolated):
    with pytest.raises(PiiError):
        accuracy_mode({"accuracy": None})
    user_config(isolated, {"accuracy": None})
    with pytest.raises(PiiError):
        load_config()
    user_config(isolated, {"accuracy": "high", "gliner": {"labels": {"city": None}}})
    cfg = load_config()
    assert "city" not in cfg["gliner"]["labels"]
    assert "city" not in GlinerDetector(cfg, model=FakeGliner()).labels
    assert "city" not in gliner_config(cfg)["labels"]


def test_clip_keeps_symbol_only_fragments():
    text = "pin [PERSON_1] ####* ok"
    eng = FakeEngine(lambda t: [at(t, "[PERSON_1] ####*", "ACCESS_CODE", 0.6, "gliner")])
    assert _spans(text, detect(text, eng, HIGH)) == ["####*"]


def test_cached_results_served_but_uncached_blocked_while_engine_down(tmp_path):
    state = {"up": True}

    def getter():
        if not state["up"]:
            raise BlockedError("engine down")
        return FakeEngine(lambda t: [at(t, "Jane Roe", "PERSON", 0.95)] if "Jane Roe" in t else [], "standard")

    sc = Scrubber(STD, getter, vault=Vault(tmp_path / "v.json"))
    (first,), _ = sc.scrub_texts(["Call Jane Roe"])
    state["up"] = False
    assert sc.scrub_texts(["Call Jane Roe"])[0] == [first]  # already scrubbed: safe to serve
    with pytest.raises(BlockedError):
        sc.scrub_texts(["Call Kofi Mensah"])


def test_non_bmp_offsets(tmp_path):
    values = ["Jane Roe", "kofi@example.com", "4111 1111 1111 1111"]
    text = "🙂🚤 " + " 𝔘𝔫𝔦 ".join(f"{v} 👍🏽" for v in values) + " 🏁" + " 🙂 a" * 80 + " Ana Ruiz 𝄞"
    det = _gliner(FakeGliner())
    found = _spans(text, det.predict(text))
    assert set(values + ["Ana Ruiz"]) <= set(found)
    r = scrub(text, FakeEngine(lambda t: det.predict(t)), HIGH, MappingStore(tmp_path / "m"), "emoji")
    from presidio_pii.core import restore

    assert all(v not in r["text"] for v in values) and "🙂🚤" in r["text"] and "𝄞" in r["text"]
    assert restore(r["text"], MappingStore(tmp_path / "m"), "emoji")["text"] == text


@pytest.mark.gliner
def test_real_gliner_non_bmp_offsets(real_detector):
    _, det = real_detector
    text = "🙂🚤 Contact Marcus Oyelaran 👍🏽 at marcus.oyelaran@example.com 𝄞 thanks"
    found = _spans(text, det.predict(text))
    assert any("marcus.oyelaran@example.com" in f for f in found), found
    assert any("Marcus Oyelaran" in f for f in found), found


def _start_instance(cfg, mode, tmp_path):
    state = AppState(cfg, MappingStore(tmp_path / f"maps-{mode}"), engine=_local(cfg))
    if mode == "serve":
        state.scrubber = Scrubber(cfg, state.get_engine, vault=Vault(tmp_path / f"v-{mode}.json"))
    state.ready.set()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state, mode))
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_running_instance_with_other_accuracy_is_not_reused(tmp_path):
    from presidio_pii.web import run_gateway, run_ui

    store = MappingStore(tmp_path / "s")
    ui = _start_instance(STD, "ui", tmp_path)
    gw = _start_instance(STD, "serve", tmp_path)
    try:
        ui_port, gw_port = ui.server_address[1], gw.server_address[1]
        with pytest.raises(BlockedError) as exc:
            run_ui(HIGH, store, port=ui_port, open_browser=False, log=lambda *a: None)
        assert "standard" in exc.value.message and "high" in exc.value.message and "Stop it" in exc.value.message
        with pytest.raises(BlockedError) as exc:
            run_gateway(HIGH, store, port=gw_port, proxy_port=0, log=lambda *a: None)
        assert "standard" in exc.value.message
        # same accuracy: reused as before, and nothing was stopped
        assert run_ui(STD, store, port=ui_port, open_browser=False, log=lambda *a: None) == 0
        assert run_gateway(STD, store, port=gw_port, proxy_port=0, log=lambda *a: None) == 0
        assert _get(f"http://127.0.0.1:{gw_port}/v2/status")[0] == 200
    finally:
        for srv in (ui, gw):
            srv.shutdown()
            srv.server_close()


def test_running_instance_without_accuracy_is_not_reused(tmp_path):
    from http.server import BaseHTTPRequestHandler

    from presidio_pii import APP_ID
    from presidio_pii.web import run_gateway

    class Old(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            body = json.dumps({"app": APP_ID, "version": "1.0"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Old)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with pytest.raises(BlockedError) as exc:
            run_gateway(STD, MappingStore(tmp_path / "s"), port=srv.server_address[1], proxy_port=0, log=lambda *a: None)
        assert "unknown" in exc.value.message
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------- second review
class EdgeEngine:
    """Adversarial Presidio stand-in: also matches cut fragments, and scores a match touching the edge of
    the text it was given (a likely fragment) HIGHER than a complete value."""
    RX = {"PERSON": r"\bAna(?: Ruiz)?\b", "EMAIL_ADDRESS": r"[\w.]+@[\w-]+(?:\.[\w-]+)+",
          "PHONE_NUMBER": r"\b\d{3}-\d{3}-\d{2,4}\b", "CREDIT_CARD": r"\b4111(?: \d{4}){1,3}\b",
          "STREET_ADDRESS": r"\b\d+ Coral(?: Way)?\b"}

    def __init__(self, accuracy):
        self.accuracy = accuracy

    def analyze(self, text, ad_hoc=None):
        return [{"entity_type": k, "start": m.start(), "end": m.end(),
                 "score": 0.99 if m.start() == 0 or m.end() == len(text) else 0.85}
                for k, rx in self.RX.items() for m in re.finditer(rx, text)]


def _covered(ents, start, end):
    return any(e["start"] <= start and end <= e["end"] for e in ents)


@pytest.mark.parametrize("cfg", [HIGH, STD], ids=["high", "standard"])
def test_value_sliding_across_the_chunk_cut_stays_masked(cfg):
    from presidio_pii.core import CHUNK

    filler = "lorem ipsum dolor sit amet "
    pad = filler * (CHUNK // len(filler) + 2)
    eng = EdgeEngine(cfg["accuracy"])
    for value in ("Ana Ruiz", "ana.ruiz@example.com", "305-555-0147", "4111 1111 1111 1111", "1180 Coral Way"):
        short = f"Contact {value} today."
        if not _covered(detect(short, eng, cfg), 8, 8 + len(value)):
            continue
        for start in range(CHUNK - len(value) - 2, CHUNK + 3):
            text = pad[:start - 1] + " " + value + " " + pad[:3000]
            ents = detect(text, eng, cfg)
            assert _covered(ents, start, start + len(value)), (value, start - CHUNK)


def test_identical_spans_from_two_chunks_keep_the_highest_score():
    from presidio_pii.core import CHUNK, _analyze

    text = "word " * (CHUNK // 5 + 1000)

    class Two:
        accuracy = "standard"
        calls = 0

        def analyze(self, chunk, ad_hoc=None):
            Two.calls += 1
            s = CHUNK - 1500 - (0 if Two.calls == 1 else (len(text) - len(chunk)))
            return [{"entity_type": "PERSON", "start": s, "end": s + 4, "score": 0.5 if Two.calls == 1 else 0.95}]

    got = _analyze(text, Two())
    assert [(e["start"], e["score"]) for e in got] == [(CHUNK - 1500, 0.95)]


@pytest.mark.parametrize("cfg", [HIGH, STD], ids=["high", "standard"])
def test_detection_ending_at_the_cut_is_kept(cfg):
    """The next chunk sees more context and may not re-find the value (here: "Ana Ruiz LLC")."""
    from presidio_pii.core import CHUNK

    class Context:
        accuracy = cfg["accuracy"]

        def analyze(self, text, ad_hoc=None):
            return [{"entity_type": "PERSON", "start": m.start(), "end": m.end(), "score": 0.85}
                    for m in re.finditer(r"\bAna Ruiz\b(?! LLC)", text)]

    head = ("lorem ipsum " * (CHUNK // 12 + 1))[:CHUNK - len("Contact Ana Ruiz")] + "Contact Ana Ruiz"
    text = head + " LLC for repairs. " + "lorem ipsum " * 300
    assert _covered(detect(text, Context(), cfg), CHUNK - 8, CHUNK)


@pytest.mark.engine
def test_real_engine_values_on_the_chunk_cut(tmp_path):
    from presidio_pii.core import CHUNK

    cfg = {**load_config(), "accuracy": "standard"}
    eng = LocalEngine(cfg)
    filler = "the crew checked the pump and logged the readings before lunch. "
    pad = filler * (CHUNK // len(filler) + 2)
    cases = [("Contact Ana Ruiz", " LLC for repairs.", "Ana Ruiz", CHUNK),
             ("Write to ", " today.", "maria.gonzalez.billing.department@example.com", None)]
    for before, after, value, end in cases:
        short = before + (value if end else value) + after if end else before + value + after
        sv = short.index(value)
        assert _covered(detect(short, eng, cfg), sv, sv + len(value)), f"control: {value} not masked in short text"
        if end:  # value ends exactly at the cut
            head = pad[:CHUNK - len(before)] + before
        else:  # value straddles the cut
            head = pad[:CHUNK - len(before) - len(value) // 2] + before + value[:len(value) // 2]
            value_rest = value[len(value) // 2:]
        text = head + (value_rest if not end else "") + after + pad[:3000]
        start = text.index(value)
        assert _covered(detect(text, eng, cfg), start, start + len(value)), value


@pytest.fixture
def loadable(monkeypatch):
    """Make GlinerDetector.load() take its real path with a stub `gliner` module returning `model`."""
    import sys
    import types

    import presidio_pii.engine as engine_mod

    def use(model):
        stub = types.ModuleType("gliner")
        stub.GLiNER = types.SimpleNamespace(from_pretrained=lambda *a, **k: model)
        monkeypatch.setitem(sys.modules, "gliner", stub)
        monkeypatch.setattr(engine_mod, "_bundle_ok", lambda *a: True)
        monkeypatch.setattr(engine_mod, "_write_runtime_config", lambda *a: None)
    return use


class Counting(FakeGliner):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.texts = []

    def eval(self):
        return self

    def predict_entities(self, text, labels, threshold=0.5, flat_ner=True):
        self.texts.append(text)
        return super().predict_entities(text, labels, threshold, flat_ner)


def test_scrub_blocks_when_gliner_detects_nothing(tmp_path, loadable):
    loadable(Counting(patterns={}))
    eng = LocalEngine(HIGH)
    eng._analyzer = FakeAnalyzer()
    with pytest.raises(BlockedError) as exc:
        scrub("Call Jane Roe", eng, HIGH, MappingStore(tmp_path / "m"), "g0")
    assert "self-test" in exc.value.message and "Jane" not in exc.value.message


def test_positive_control_accepts_custom_labels(tmp_path, loadable):
    from presidio_pii.engine import CONTROL_SAMPLE

    model = Counting()
    loadable(model)
    labels = {k: None for k in gliner_config({})["labels"] if k != "boat name"}
    cfg = {**HIGH, "gliner": {**HIGH["gliner"], "labels": {**labels, "boat name": "VESSEL_NAME"}}}
    eng = LocalEngine(cfg)
    eng._analyzer = FakeAnalyzer()
    assert list(eng.gliner.labels) == ["boat name"]  # does not cover the control sample
    scrub("Call Jane Roe", eng, cfg, MappingStore(tmp_path / "m"), "g1")
    scrub("Call Kofi Mensah", eng, cfg, MappingStore(tmp_path / "m"), "g1")
    assert model.texts.count(CONTROL_SAMPLE) == 1  # the control ran once, at load


def test_reserved_ids_survive_later_scrubs_in_the_session(tmp_path):
    from presidio_pii.core import restore

    def fn(t):
        return [at(t, v, "PERSON", 0.95) for v in ("Maria Gonzalez", "Jane Roe", "Kofi Mensah") if v in t]

    eng = FakeEngine(fn, accuracy="standard")
    store = MappingStore(tmp_path / "m")
    first = "Ask [PERSON_2] Maria Gonzalez about it"
    r1 = scrub(first, eng, STD, store, "s1")
    scrub("Jane Roe", eng, STD, store, "s1")
    assert restore(r1["text"], store, "s1", keep=True)["text"] == first
    # nothing detected: the reservation is still saved
    r2 = scrub("Ask [person_1] about it", eng, STD, store, "s2")
    assert r2["mapping_file"]
    scrub("Jane Roe", eng, STD, store, "s2")
    assert restore(r2["text"], store, "s2", keep=True)["text"] == "Ask [person_1] about it"
    # bare forms that lenient restore accepts are reserved too
    bare = "Ask PERSON_1 and person_2 about Jane Roe"
    r3 = scrub(bare, eng, STD, store, "s3")
    assert restore(r3["text"], store, "s3", keep=True)["text"] == bare
    # no tokens and no detections: no mapping file
    r4 = scrub("nothing to see here", eng, STD, store, "s4")
    assert r4["mapping_file"] is None and not store.path("s4").exists()


def test_old_mapping_files_without_reserved_key(tmp_path):
    from presidio_pii.core import restore

    store = MappingStore(tmp_path / "m")
    store.save("old", {"session_id": "old", "created": 1, "updated": 1, "reverse_map": {"[PERSON_1]": "Kofi Mensah"},
                       "entity_count": 1, "entity_types": ["PERSON"]})
    eng = FakeEngine(lambda t: [at(t, "Jane Roe", "PERSON", 0.95)] if "Jane Roe" in t else [], accuracy="standard")
    r = scrub("Jane Roe met [PERSON_1]", eng, STD, store, "old")
    assert r["detections"][0]["token"] == "[PERSON_2]"
    assert restore(r["text"], store, "old")["text"] == "Jane Roe met Kofi Mensah"


def test_tracebacks_do_not_contain_input():
    import traceback

    secret = "Jane Roe 305-555-0142"

    def tb(exc_info):
        return "".join(traceback.format_exception(exc_info.value))

    class Boom:
        def analyze(self, **kw):
            raise ValueError(f"cannot parse {kw['text']}")

    eng = LocalEngine(STD)
    eng._analyzer = Boom()
    with pytest.raises(BlockedError) as exc:
        eng.analyze(secret)
    assert "Jane" not in tb(exc)

    http = HttpEngine(STD)

    def bad_request(url, data, timeout=30):
        raise ValueError(f"echo {data['text']}")

    http._request = bad_request
    with pytest.raises(BlockedError) as exc:
        http.analyze(secret)
    assert "Jane" not in tb(exc)
    http._request = lambda url, data, timeout=30: ([{"start": 0, "end": 4, "oops": data["text"]}], "standard")
    with pytest.raises(BlockedError) as exc:
        http.analyze(secret)
    assert "Jane" not in tb(exc)

    class Echo(FakeGliner):
        def predict_entities(self, text, labels, threshold=0.5, flat_ner=True):
            if "Jane" in text:
                raise ValueError(f"echo {text}")
            return super().predict_entities(text, labels, threshold, flat_ner)

    with pytest.raises(BlockedError) as exc:
        _gliner(Echo()).predict(secret)
    assert "Jane" not in tb(exc)


# ---------------------------------------------------------------------------- third review
def _long_text_with_cut():
    """A text over CHUNK with a phone sitting in the region both chunks see; returns (text, zone)."""
    from presidio_pii.core import CHUNK, _chunk_bounds

    filler = "lorem ipsum dolor sit amet "
    text = (filler * (CHUNK // len(filler) + 200))[:CHUNK + 5000]
    (a0, b0), (a1, b1) = _chunk_bounds(text)[:2]
    mid = (a1 + b0) // 2
    mid = text.index(" ", mid) + 1
    text = text[:mid] + "305-555-0147 [PERSON_1] " + text[mid:]
    (a0, b0), (a1, b1) = _chunk_bounds(text)[:2]
    assert a1 < mid and mid + 30 < b0
    return text, mid, (a1, b0)


class ChunkEngine:
    """Calls `fn(chunk_index, chunk_text, chunk_start)` for each chunk, in order."""

    def __init__(self, text, fn, accuracy):
        from presidio_pii.core import _chunk_bounds

        self.bounds, self.fn, self.accuracy, self.i = _chunk_bounds(text), fn, accuracy, 0

    def analyze(self, chunk, ad_hoc=None):
        i, self.i = self.i, self.i + 1
        return self.fn(i, chunk, self.bounds[i][0])


@pytest.mark.parametrize("cfg", [HIGH, STD], ids=["high", "standard"])
def test_weak_cross_chunk_span_over_a_token_does_not_expose_the_phone(cfg):
    text, p, _ = _long_text_with_cut()
    phone = (p, p + 12)
    with_token = (p, p + len("305-555-0147 [PERSON_1]"))

    def fn(i, chunk, off):
        s, e = phone if i == 0 else with_token
        return [{"entity_type": "PHONE_NUMBER", "start": s - off, "end": e - off, "score": 0.95 if i == 0 else 0.2}]

    ents = detect(text, ChunkEngine(text, fn, cfg["accuracy"]), cfg)
    assert _covered(ents, *phone)
    assert not any(e["start"] < p + 23 and e["end"] > p + 13 for e in ents)  # token untouched


@pytest.mark.parametrize("cfg", [HIGH, STD], ids=["high", "standard"])
def test_fragments_and_whole_value_from_two_chunks_join(cfg, tmp_path):
    text, p, _ = _long_text_with_cut()

    def fn(i, chunk, off):
        spans = [(p, p + 7, 0.9), (p + 8, p + 12, 0.95)] if i == 0 else [(p, p + 12, 0.6)]
        return [{"entity_type": "PHONE_NUMBER", "start": s - off, "end": e - off, "score": sc} for s, e, sc in spans]

    r = scrub(text, ChunkEngine(text, fn, cfg["accuracy"]), cfg, MappingStore(tmp_path / "m"), "j")
    assert "305-555" not in r["text"] and "0147" not in r["text"]
    assert "[PHONE_NUMBER_1] [PERSON_1]" in r["text"]


def _survivors(text, raw, cfg, high):
    """Detections that survive filtering and existing-token handling on their own (the reference)."""
    from presidio_pii.core import _clip_existing_tokens, _protect_existing_tokens, filter_entities

    out = []
    for e in raw:
        ents = filter_entities(text, [e], cfg)
        out += _clip_existing_tokens(text, ents) if high else _protect_existing_tokens(text, ents)
    return out


@pytest.mark.parametrize("cfg,types", [(HIGH, ["PHONE_NUMBER", "CREDIT_CARD", "URL", "US_SSN"]),
                                       (STD, ["PHONE_NUMBER"]), (STD, ["CREDIT_CARD", "URL"])],
                         ids=["high-mixed", "standard-one-type", "standard-type+blocked"])
def test_randomised_cross_chunk_detections_stay_masked(cfg, types):
    """Invariant: every character of a detection that survives on its own and lies in the region both
    chunks see is masked, and no final span touches an existing token."""
    import random

    from presidio_pii.core import TOKEN_ANY_RE

    text, p, (za, zb) = _long_text_with_cut()
    from presidio_pii.core import _chunk_bounds

    text = text[:p - 200] + " [EMAIL_ADDRESS_4] " + text[p - 200:]
    (_, zb), (za, _) = _chunk_bounds(text)[:2]
    tokens = [m.span() for m in TOKEN_ANY_RE.finditer(text)]
    high = cfg["accuracy"] == "high"
    for seed in range(150):
        rng = random.Random(seed)
        raw = []

        def fn(i, chunk, off, rng=rng, raw=raw):
            out = []
            for _ in range(rng.randint(0, 6)):
                s = rng.randint(max(za, off), min(zb, off + len(chunk)) - 40)
                e = s + rng.randint(1, 35)
                ent = {"entity_type": rng.choice(types), "start": s, "end": e, "score": rng.choice([0.2, 0.6, 0.95])}
                raw.append(ent)
                out.append({**ent, "start": s - off, "end": e - off})
            return out

        ents = detect(text, ChunkEngine(text, fn, cfg["accuracy"]), cfg)
        masked = set()
        for e in ents:
            masked.update(range(e["start"], e["end"]))
            assert not any(e["start"] < b and e["end"] > a for a, b in tokens), seed
        for s in _survivors(text, raw, cfg, high):
            missing = set(range(s["start"], s["end"])) - masked
            assert not missing, (seed, s)


def test_short_text_standard_results_unchanged():
    import random

    from presidio_pii.core import _protect_existing_tokens, filter_entities

    text = "Call [PERSON_1] Jane Roe at 305-555-0147, card 4111 1111 1111 1111, site www.example.com ok " * 20
    for seed in range(200):
        rng = random.Random(seed)
        raw = []
        for _ in range(rng.randint(0, 12)):
            s = rng.randrange(0, len(text) - 40)
            raw.append({"entity_type": rng.choice(["PHONE_NUMBER", "URL", "CREDIT_CARD", "US_SSN"]), "start": s,
                        "end": s + rng.randint(1, 35), "score": rng.choice([0.2, 0.6, 0.95])})
        expected = resolve_overlaps(_protect_existing_tokens(text, filter_entities(text, raw, STD)))
        assert detect(text, FakeEngine(lambda t, raw=raw: raw, "standard"), STD) == expected, seed


def _slow_load(monkeypatch, delay=0.15):
    real = MappingStore.load

    def slow(self, sid):
        data = real(self, sid)
        time.sleep(delay)
        return data

    monkeypatch.setattr(MappingStore, "load", slow)


def test_concurrent_scrubs_in_one_session_threads(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from presidio_pii.core import restore

    _slow_load(monkeypatch)
    eng = FakeEngine(lambda t: [at(t, "Jane Roe", "PERSON", 0.95)] if "Jane Roe" in t else [], accuracy="standard")
    store = MappingStore(tmp_path / "m")
    texts = ["Reference [PERSON_1]", "Jane Roe"]

    def run(i):
        time.sleep(0.05 * i)  # the reference starts its transaction first; Jane arrives mid-transaction
        return scrub(texts[i], eng, STD, store, "par")["text"]

    with ThreadPoolExecutor(2) as pool:
        outs = list(pool.map(run, range(2)))
    for original, out in zip(texts, outs):
        assert restore(out, store, "par", keep=True)["text"] == original
    assert sorted(p.name for p in store.dir.iterdir() if not p.name.startswith(".")) == ["par.json"]


_CHILD = r'''
import re, sys, time
from presidio_pii.core import MappingStore, scrub
store_dir, sid, text, out = sys.argv[1:5]
class E:
    accuracy = "standard"
    def analyze(self, t, ad_hoc=None):
        return [{"entity_type": "PERSON", "start": m.start(), "end": m.end(), "score": 0.95}
                for m in re.finditer(r"(?:Jane Roe|Kofi Mensah|Ana Ruiz|Maria Gonzalez)", t)]
real = MappingStore.load
def slow(self, s):
    d = real(self, s); time.sleep(0.3); return d
MappingStore.load = slow
cfg = {"min_scores": {}, "blocked_entity_types": [], "allow_list": []}
open(out, "w", encoding="utf-8").write(scrub(text, E(), cfg, MappingStore(store_dir), sid)["text"])
'''


def _child(args, **kw):
    import subprocess
    import sys

    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    return subprocess.Popen([sys.executable, "-c", _CHILD if not kw else kw["code"], *args], env=env)


def test_concurrent_scrubs_in_one_session_processes(tmp_path):
    from presidio_pii.core import restore

    store = MappingStore(tmp_path / "m")
    # ids above what the four names can get, so the order the processes run in does not matter
    texts = ["Reference [PERSON_9] and PERSON_8", "Jane Roe", "Kofi Mensah", "Ana Ruiz", "Maria Gonzalez"]
    procs = [_child([str(store.dir), "proc", t, str(tmp_path / f"out{i}.txt")]) for i, t in enumerate(texts)]
    assert [p.wait(timeout=120) for p in procs] == [0] * len(texts)
    for i, original in enumerate(texts):
        out = (tmp_path / f"out{i}.txt").read_text(encoding="utf-8")
        assert restore(out, store, "proc", keep=True)["text"] == original
    assert [r["session_id"] for r in store.list()] == ["proc"]
    assert sorted(p.name for p in store.dir.iterdir() if not p.name.startswith(".")) == ["proc.json"]


_HOLDER = r'''
import sys, time
from presidio_pii.core import MappingStore
with MappingStore(sys.argv[1]).locked():
    open(sys.argv[2], "w").write("held")
    time.sleep(60)
'''


def test_session_lock_is_bounded_and_released_when_the_holder_dies(tmp_path):
    store = MappingStore(tmp_path / "m")
    flag = tmp_path / "held"
    holder = _child([str(store.dir), str(flag)], code=_HOLDER)
    try:
        deadline = time.time() + 60
        while not flag.exists():
            assert time.time() < deadline and holder.poll() is None
            time.sleep(0.05)
        store.lock_timeout = 0.5
        eng = FakeEngine(lambda t: [at(t, "Jane Roe", "PERSON", 0.95)], accuracy="standard")
        with pytest.raises(BlockedError):
            scrub("Jane Roe", eng, STD, store, "busy")
        holder.kill()
        holder.wait(timeout=30)
        store.lock_timeout = 10
        assert scrub("Jane Roe", eng, STD, store, "busy")["text"] == "[PERSON_1]"
    finally:
        if holder.poll() is None:
            holder.kill()
            holder.wait(timeout=30)


def test_restore_delete_and_purge_take_the_lock(tmp_path):
    from presidio_pii.core import restore

    store = MappingStore(tmp_path / "m")
    eng = FakeEngine(lambda t: [at(t, "Jane Roe", "PERSON", 0.95)], accuracy="standard")
    out = scrub("Jane Roe", eng, STD, store, "l1")["text"]
    store.lock_timeout = 0.3
    with store.locked():
        errors = []

        def attempt(fn):
            try:
                fn()
            except BlockedError:
                errors.append(fn)

        for fn in (lambda: restore(out, store, "l1"), lambda: store.purge(session_ids=["l1"]), store.list,
                   lambda: store.delete("l1")):
            t = threading.Thread(target=attempt, args=(fn,))
            t.start()
            t.join()
    assert len(errors) == 4 and store.path("l1").exists()
    assert restore(out, store, "l1")["text"] == "Jane Roe" and not store.path("l1").exists()
    assert store.list() == []


def test_reservation_and_restore_use_ascii_case_only(tmp_path):
    from presidio_pii.core import restore

    eng = FakeEngine(lambda t: [at(t, "Jane Roe", "PERSON", 0.95)] if "Jane Roe" in t else [], accuracy="standard")
    store = MappingStore(tmp_path / "m")
    for i, text in enumerate(("Ref [PERſON_1] and Jane Roe", "Ref PERſON_1 and Jane Roe", "Ref [PERSON_1] and Jane Roe")):
        r = scrub(text, eng, STD, store, f"u{i}")
        assert restore(r["text"], store, r["session_id"], keep=True)["text"] == text


def test_reservations_are_stored_compactly(tmp_path):
    from presidio_pii.core import restore

    eng = FakeEngine(lambda t: [at(t, "Jane Roe", "PERSON", 0.95)] if "Jane Roe" in t else [], accuracy="standard")
    store = MappingStore(tmp_path / "m")
    text = " ".join(f"WORD_{i}" for i in range(60_000)) + " PERSON_7 person_3"
    r = scrub(text, eng, STD, store, "big")
    assert store.path("big").stat().st_size < 2_000
    r2 = scrub("Jane Roe", eng, STD, store, "big")
    assert r2["detections"][0]["token"] == "[PERSON_8]"
    assert restore(r["text"], store, "big", keep=True)["text"] == text


def test_lenient_restore_accepts_unicode_padding(tmp_path):
    from presidio_pii.core import restore

    store = MappingStore(tmp_path / "m")
    scrub("Jane Roe", FakeEngine(lambda t: [at(t, "Jane Roe", "PERSON", 0.95)], accuracy="standard"), STD, store, "p1")
    for pad in (" ", "\u00a0", "\u2009"):
        assert restore(f"Hi [{pad}person_1{pad}]", store, "p1", keep=True)["text"] == "Hi Jane Roe"


def test_absurdly_long_token_number_does_not_crash(tmp_path):
    from presidio_pii.core import restore

    store = MappingStore(tmp_path / "m")
    text = "Ref WORD_" + "9" * 5000 + " for Jane Roe"
    eng = FakeEngine(lambda t: [at(t, "Jane Roe", "PERSON", 0.95)], accuracy="standard")
    out = scrub(text, eng, STD, store, "n1")["text"]
    assert "Jane Roe" not in out and restore(out, store, "n1")["text"] == text


def test_never_allocates_a_token_number_too_long_to_reserve(tmp_path):
    store = MappingStore(tmp_path / "m")
    eng = FakeEngine(lambda t: [at(t, "Jane Roe", "PERSON", 0.95)], accuracy="standard")
    text = "[PERSON_" + "9" * 100 + "] [PERSON_1" + "0" * 100 + "] Jane Roe"
    with pytest.raises(PiiError) as err:
        scrub(text, eng, STD, store, "n2")
    assert "Jane Roe" not in str(err.value) and not store.path("n2").exists()
