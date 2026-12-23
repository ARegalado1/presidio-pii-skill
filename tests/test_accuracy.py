"""High-accuracy mode (Presidio + GLiNER). Unit tests use a fake GLiNER; tests marked `gliner` use the
real model and skip when the extra or the downloaded model is absent. All PII here is fictional."""

import json
import os
import re
import sys
import threading
from http.server import ThreadingHTTPServer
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
    "person": r"\b(?:Jane Roe|Kofi Mensah|Ana Ruiz)\b",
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
    max_words, fits = det._limits(det._model)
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
    max_words, fits = det._limits(det._model)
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
