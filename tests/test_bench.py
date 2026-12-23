"""Benchmark data validation and scorer tests. The data is synthetic; all PII is fictional."""

import json
import re
from pathlib import Path

import pytest

from presidio_pii import bench
from presidio_pii.errors import BlockedError, PiiError

DATA = {split: bench.load_split(split) for split in bench.SPLITS}
CFG = {"blocked_entity_types": ["URL"], "min_scores": {"PERSON": 0.8, "LOCATION": 0.8}, "allow_list": []}

TEST_CARDS = {  # standard public test numbers
    "4242424242424242", "378282246310005", "5555555555554444", "6011111111111117", "4111111111111111",
    "371449635398431", "5105105105105100", "6011000990139424", "4012888888881881", "5200828282828210",
    "4000056655665556", "30569309025904", "2223003122003222",
}
SAMPLE_SSNS = {"078051120", "219099999", "123456789", "666402871", "900583317"} | {f"98765432{i}" for i in range(10)}
WORDS = {"zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
         "seven": "7", "eight": "8", "nine": "9"}


def _digits(value: str) -> str:
    out = "".join(ch for ch in value if ch.isdigit())
    if not out:
        out = "".join(WORDS.get(w, "") for w in re.findall(r"[a-z]+", value.lower()))
    return out


def _norm(etype: str, value: str) -> str:
    if etype in ("PHONE_NUMBER", "CREDIT_CARD", "US_SSN"):
        d = _digits(value)
        return d[-10:] if etype == "PHONE_NUMBER" else d
    return re.sub(r"\W", "", value.casefold())


def _luhn(number: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(number)):
        n = int(ch) * (2 if i % 2 else 1)
        total += n - 9 if n > 9 else n
    return total % 10 == 0


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def test_split_sizes_and_clean_share():
    assert len(DATA["dev"]) >= 100
    assert len(DATA["test"]) >= 200
    for split, docs in DATA.items():
        clean = [d for d in docs if not d["entities"]]
        assert len(clean) / len(docs) >= 0.20, split
        present = {e["type"] for d in docs for e in d["entities"]}
        assert present == set(bench.ENTITY_TYPES), (split, set(bench.ENTITY_TYPES) - present)


@pytest.mark.parametrize("split", bench.SPLITS)
def test_records_are_valid(split):
    docs = DATA[split]
    ids = [d["id"] for d in docs]
    assert len(ids) == len(set(ids))
    for doc in docs:
        assert doc["id"].startswith(split + "-")
        assert set(doc) == {"id", "kind", "trade", "lang", "text", "entities"}
        assert doc["kind"] and doc["trade"] and doc["lang"] in ("en", "es-en")
        assert "{{" not in doc["text"] or not re.search(r"\{\{[A-Z_]+\|", doc["text"])
        if doc["kind"] == "json":
            json.loads(doc["text"])
        prev_end = 0
        for ent in doc["entities"]:
            assert ent["type"] in bench.ENTITY_TYPES
            assert 0 <= ent["start"] < ent["end"] <= len(doc["text"])
            assert ent["start"] >= prev_end, f"{doc['id']}: overlapping or unsorted spans"
            prev_end = ent["end"]
            value = doc["text"][ent["start"]:ent["end"]]
            assert value == ent["text"] and value == value.strip(), doc["id"]


@pytest.mark.parametrize("split", bench.SPLITS)
def test_values_are_fictional(split):
    for doc in DATA[split]:
        for ent in doc["entities"]:
            v = ent["text"]
            if ent["type"] == "EMAIL_ADDRESS":
                assert v.lower().endswith("@example.com"), doc["id"]
            elif ent["type"] == "PHONE_NUMBER":
                assert re.fullmatch(r"1?\d{3}55501\d\d", _digits(v)), doc["id"]
            elif ent["type"] == "CREDIT_CARD":
                d = _digits(v)
                assert d in TEST_CARDS and _luhn(d), doc["id"]
            elif ent["type"] == "US_SSN":
                assert _digits(v) in SAMPLE_SSNS, doc["id"]


def test_jsonl_matches_sources():
    for split in bench.SPLITS:
        assert bench.compile_split(split) == DATA[split], f"{split}.jsonl is stale: run python -m presidio_pii.bench compile"


def test_dev_and_test_share_no_entity_values():
    seen = {split: {_norm(e["type"], e["text"]): (d["id"], e["text"]) for d in docs for e in d["entities"]}
            for split, docs in DATA.items()}
    shared = set(seen["dev"]) & set(seen["test"])
    assert not shared, [(seen["dev"][k], seen["test"][k]) for k in sorted(shared)]


def _frames(doc: dict) -> set[str]:
    text, parts, pos = doc["text"], [], 0
    for ent in doc["entities"]:
        parts += [text[pos:ent["start"]], f" <{ent['type'].lower()}> "]
        pos = ent["end"]
    parts.append(text[pos:])
    out = set()
    for sentence in re.split(r"[.!?\n]+", "".join(parts)):
        words = re.findall(r"<[a-z_]+>|[^\W_]+", re.sub(r"\d", "0", sentence.casefold()))
        if len(words) >= 6:
            out.add(" ".join(words))
    return out


def test_dev_and_test_share_no_sentence_frames():
    frames = {split: {f: d["id"] for d in docs for f in _frames(d)} for split, docs in DATA.items()}
    shared = set(frames["dev"]) & set(frames["test"])
    assert not shared, sorted(shared)[:5]


def test_data_ships_inside_the_package():
    pkg = Path(bench.__file__).parent
    for split in bench.SPLITS:
        assert (pkg / "bench_data" / f"{split}.jsonl").is_file()


# ---------------------------------------------------------------------------
# Markup
# ---------------------------------------------------------------------------

def test_parse_markup_offsets():
    text, ents = bench.parse_markup('Call {{PERSON|Ana Ruiz}} at {{PHONE_NUMBER|(512) 555-0100}}. {"a": {"b": 1}}')
    assert text == 'Call Ana Ruiz at (512) 555-0100. {"a": {"b": 1}}'
    assert [(e["type"], text[e["start"]:e["end"]]) for e in ents] == [("PERSON", "Ana Ruiz"),
                                                                       ("PHONE_NUMBER", "(512) 555-0100")]


@pytest.mark.parametrize("bad", ["{{NAME|Ana}}", "{{PERSON| Ana}}", "{{PERSON|Ana", "{{PERSON|}}"])
def test_parse_markup_rejects_bad_marks(bad):
    with pytest.raises(PiiError):
        bench.parse_markup(bad)


def test_parse_source_headers_and_blank_lines():
    src = "@@@ id=x-1 kind=sms trade=pool lang=es-en\n\nhola {{PERSON|Rosa}}\n\n@@@ id=x-2 kind=email trade=hvac\nno pii\n"
    docs = bench.parse_source(src.replace("\n", "\r\n"))
    assert [(d["id"], d["lang"], d["text"]) for d in docs] == [("x-1", "es-en", "hola Rosa"), ("x-2", "en", "no pii")]
    with pytest.raises(PiiError):
        bench.parse_source("stray text\n@@@ id=x-3\nhi\n")


# ---------------------------------------------------------------------------
# Scorer, with fake engines whose right answer is known
# ---------------------------------------------------------------------------

DOC = {"id": "t-1", "text": "Call Ana Ruiz at 512 555 0100 today.",
       "entities": [{"type": "PERSON", "start": 5, "end": 13, "text": "Ana Ruiz"},
                    {"type": "PHONE_NUMBER", "start": 17, "end": 29, "text": "512 555 0100"}]}
CLEAN = {"id": "t-2", "text": "Invoice 4471 due June 3.", "entities": []}


def _det(etype, start, end):
    return {"entity_type": etype, "start": start, "end": end, "score": 1.0}


def test_score_by_hand():
    # PERSON fully masked by two overlapping partial spans of the wrong type; phone only "512 555" masked.
    dets = [_det("LOCATION", 5, 9), _det("PERSON", 7, 13), _det("PHONE_NUMBER", 17, 24)]
    s = bench.summarize([bench.score_document(DOC, dets), bench.score_document(CLEAN, [_det("DATE_TIME", 17, 23)])])
    person, phone = s["per_type"]["PERSON"], s["per_type"]["PHONE_NUMBER"]
    assert (person["masked"], person["typed"], person["chars"], person["masked_chars"]) == (1, 0, 7, 7)
    assert (phone["masked"], phone["partial"], phone["chars"], phone["masked_chars"]) == (0, 1, 10, 6)
    o = s["overall"]
    assert o["recall"] == 0.5 and o["partial"] == 1
    assert o["char_recall"] == round(13 / 17, 4)
    # masked non-space characters: 7 (name) + 6 (phone) + 5 ("June 3" in the clean doc)
    assert o["char_precision"] == round(13 / (13 + 5), 4)
    assert o["fp_per_clean_doc"] == 1.0 and o["clean_docs_with_fp"] == 1
    assert o["fp_types"] == {"DATE_TIME": 1}


class OracleEngine:
    """Returns the labelled spans of whichever benchmark document it is asked about."""

    def __init__(self, docs, mode="perfect"):
        self.gold = {d["text"]: d["entities"] for d in docs}
        self.mode = mode

    def analyze(self, text, ad_hoc=None):
        if self.mode == "overmask":
            return [_det("ACCESS_CODE", 0, len(text))]
        out = []
        for e in self.gold.get(text, []):
            start, end = e["start"], e["end"]
            etype = e["type"]
            if self.mode == "partial":
                end = start + max(1, (end - start) // 2)
            elif self.mode == "wrong_type":
                etype = "CREDIT_CARD" if etype == "US_SSN" else "US_SSN"
            out.append(_det(etype, start, end))
        return out

    def describe(self):
        return f"oracle-{self.mode}"


class EmptyEngine:
    def analyze(self, text, ad_hoc=None):
        return []


class DeadEngine:
    def analyze(self, text, ad_hoc=None):
        raise BlockedError("down")


def _nonspace(text, spans=None):
    idx = range(len(text)) if spans is None else {i for s, e in spans for i in range(s, e)}
    return sum(1 for i in idx if not text[i].isspace())


def test_run_perfect():
    r = bench.run(CFG, OracleEngine(DATA["dev"]), split="dev")
    o = r["overall"]
    assert o["recall"] == 1.0 and o["typed_rate"] == 1.0 and o["char_precision"] == 1.0
    assert o["partial"] == 0 and o["fp_per_clean_doc"] == 0
    assert all(t["recall"] == 1.0 for t in r["per_type"].values())
    assert r["documents"] == len(DATA["dev"])
    assert r["clean_documents"] == sum(1 for d in DATA["dev"] if not d["entities"])
    assert r["per_type"]["PERSON"]["entities"] == sum(e["type"] == "PERSON" for d in DATA["dev"] for e in d["entities"])
    assert set(r["latency_ms"]) == {"p50", "p95"} and r["latency_ms"]["p50"] <= r["latency_ms"]["p95"]
    assert r["versions"]["engine"] == "oracle-perfect" and r["split"] == "dev"


def test_run_empty():
    r = bench.run(CFG, EmptyEngine(), split="dev", limit=30)
    o = r["overall"]
    assert r["documents"] == 30
    assert o["recall"] == 0.0 and o["masked_chars"] == 0 and o["partial"] == 0
    assert o["char_precision"] is None and o["fp_per_clean_doc"] == 0


def test_run_partial():
    docs = DATA["dev"]
    r = bench.run(CFG, OracleEngine(docs, "partial"), split="dev")
    o = r["overall"]
    multi = sum(1 for d in docs for e in d["entities"] if _nonspace(e["text"]) > 1)
    assert o["masked"] == o["entities"] - multi  # only one-character values can be fully masked by half a span
    assert o["partial"] >= 0.9 * multi  # the rest lose their half-span to core.detect's trimming of tiny NER spans
    assert 0.3 < o["char_recall"] < 0.7
    assert o["char_precision"] == 1.0


def test_run_overmask():
    docs = DATA["dev"]
    r = bench.run(CFG, OracleEngine(docs, "overmask"), split="dev")
    o = r["overall"]
    gold = sum(_nonspace(d["text"], [(e["start"], e["end"]) for e in d["entities"]]) for d in docs)
    total = sum(_nonspace(d["text"]) for d in docs)
    assert o["recall"] == 1.0 and o["typed_rate"] < 0.2
    assert o["char_precision"] == round(gold / total, 4)
    assert o["fp_per_clean_doc"] == 1.0
    assert o["clean_docs_with_fp"] == r["clean_documents"]


def test_run_wrong_type_still_counts_as_masked():
    r = bench.run(CFG, OracleEngine(DATA["dev"], "wrong_type"), split="dev")
    o = r["overall"]
    assert o["recall"] == 1.0 and o["typed_rate"] == 0.0 and o["char_precision"] == 1.0


def test_run_scores_through_core_detect():
    # A detection below the configured min score is dropped by core.detect, so it must not count.
    cfg = {**CFG, "min_scores": {"PERSON": 2.0}}
    r = bench.run(cfg, OracleEngine(DATA["dev"]), split="dev")
    assert r["per_type"]["PERSON"]["recall"] == 0.0
    assert r["per_type"]["EMAIL_ADDRESS"]["recall"] == 1.0


def test_run_errors():
    with pytest.raises(BlockedError):
        bench.run(CFG, DeadEngine(), split="dev")
    with pytest.raises(PiiError):
        bench.run(CFG, EmptyEngine(), split="train")
    with pytest.raises(PiiError):
        bench.run(CFG, EmptyEngine(), split="dev", limit=0)


def test_format_report():
    runs = [bench.run(CFG, OracleEngine(DATA["dev"]), split="dev"),
            bench.run(CFG, EmptyEngine(), split="dev", limit=10)]
    report = bench.format_report(runs)
    lines = report.strip().splitlines()
    table = [line for line in lines if line.startswith("|")]
    assert lines[0] == "| metric | standard | standard #2 |"
    assert all(line.count("|") == 4 for line in table)
    assert any("PERSON" in line and "100.0%" in line for line in table)
    assert "character precision" in report and "latency" in report
    details = lines[len(table):]
    assert any(line.startswith("- standard:") and "oracle-perfect" in line and "dev split" in line for line in details)
    assert any(line.startswith("- standard #2:") and "EmptyEngine" in line for line in details)
    assert bench.format_report([]).strip()


class FakeGliner:
    threshold = 0.42

    def describe(self):
        return "acme/gliner-test@0123456789ab"


class HighOracle(OracleEngine):
    """Looks like a local high-accuracy engine to bench (name, accuracy, gliner, cfg)."""
    name = "local"
    accuracy = "high"

    def __init__(self, docs):
        super().__init__(docs)
        self.gliner = FakeGliner()
        self.cfg = {"spacy_model": "en_core_web_test"}

    def describe(self):
        return "local (fake; accuracy high)"


def test_run_records_engine_details_from_the_engine():
    r = bench.run({**CFG, "accuracy": "high"}, HighOracle(DATA["dev"]), split="dev", limit=5)
    assert r["engine_info"] == {"backend": "local", "accuracy": "high", "spacy_model": "en_core_web_test",
                                "gliner_model": "acme/gliner-test@0123456789ab", "gliner_threshold": 0.42}
    assert r["versions"]["accuracy"] == "high"
    plain = bench.run(CFG, OracleEngine(DATA["dev"]), split="dev", limit=5)
    assert plain["engine_info"] == {"backend": "OracleEngine", "accuracy": "standard", "spacy_model": None,
                                    "gliner_model": None, "gliner_threshold": None}


class RemoteOracle(OracleEngine):
    """Looks like the http backend: carries the LOCAL config, which says nothing about the server."""
    name = "http"
    analyzer_url = "http://127.0.0.1:5002"

    def __init__(self, docs, accuracy="standard", server_info=None):
        super().__init__(docs)
        self.accuracy = accuracy
        self.cfg = {"spacy_model": "en_core_web_local_only", "gliner": {"threshold": 0.3}}
        if server_info is not None:
            self.server_info = server_info

    def describe(self):
        return f"http ({self.analyzer_url}; accuracy {self.accuracy})"


def test_http_backend_details_are_unknown_unless_the_server_says():
    r = bench.run({**CFG, "accuracy": "high"}, RemoteOracle(DATA["dev"], "high"), split="dev", limit=5)
    unknown = bench.UNKNOWN_REMOTE
    assert unknown == "unknown (remote)"
    assert r["engine_info"] == {"backend": "http", "accuracy": "high", "spacy_model": unknown,
                                "gliner_model": unknown, "gliner_threshold": unknown}
    v = r["versions"]
    assert v["spacy_model"] == v["spacy_model_version"] == v["presidio_analyzer"] == v["spacy"] == unknown
    line = next(x for x in bench.format_report([r]).splitlines() if x.startswith("- high:"))
    assert "en_core_web_local_only" not in line
    assert "spaCy unknown (remote)" in line and "GLiNER unknown (remote)" in line
    assert "presidio-analyzer unknown (remote)" in line

    told = {"spacy_model": "en_core_web_lg", "presidio_analyzer": "2.2.355",
            "gliner_model": "urchade/gliner_multi_pii-v1@1fcf13e85f4e", "gliner_threshold": 0.3}
    r2 = bench.run({**CFG, "accuracy": "high"}, RemoteOracle(DATA["dev"], "high", told), split="dev", limit=5)
    assert r2["engine_info"]["spacy_model"] == "en_core_web_lg"
    assert r2["engine_info"]["gliner_model"] == told["gliner_model"]
    assert r2["versions"]["presidio_analyzer"] == "2.2.355"
    std = bench.run(CFG, RemoteOracle(DATA["dev"]), split="dev", limit=5)
    assert std["engine_info"]["gliner_model"] is None  # standard mode has no GLiNER, remote or not


def test_run_refuses_engine_with_different_accuracy():
    with pytest.raises(PiiError, match="accuracy"):
        bench.run(CFG, HighOracle(DATA["dev"]), split="dev", limit=5)  # asked standard, engine runs high
    with pytest.raises(PiiError, match="accuracy"):
        bench.run({**CFG, "accuracy": "high"}, OracleEngine(DATA["dev"]), split="dev", limit=5)


def test_format_report_compares_standard_and_high():
    runs = [bench.run(CFG, OracleEngine(DATA["dev"]), split="dev", limit=20),
            bench.run({**CFG, "accuracy": "high"}, HighOracle(DATA["dev"]), split="dev", limit=20)]
    lines = bench.format_report(runs).strip().splitlines()
    assert lines[0] == "| metric | standard | high |"
    high = next(line for line in lines if line.startswith("- high:"))
    assert "local" in high and "GLiNER acme/gliner-test@0123456789ab" in high and "threshold 0.42" in high
    assert "en_core_web_test" in high
    assert "GLiNER" not in next(line for line in lines if line.startswith("- standard:"))


@pytest.mark.engine
def test_real_engine_smoke():
    from presidio_pii.config import load_config
    from presidio_pii.engine import LocalEngine

    cfg = load_config()
    r = bench.run(cfg, LocalEngine(cfg), split="dev", limit=15)
    assert r["documents"] == 15 and r["overall"]["entities"] > 0
    assert 0 < r["overall"]["recall"] <= 1


def test_benchmark_doc_headings_and_scope():
    doc = (Path(__file__).resolve().parents[1] / "docs" / "BENCHMARK.md").read_text(encoding="utf-8")
    headings = [line for line in doc.splitlines() if line.startswith("| metric |")]
    assert headings and all(h == "| metric | standard (dev) | standard (test) |" or
                            set(h.strip("| ").split(" | ")[1:]) <= {"standard", "high"} for h in headings)
    assert "| metric | standard | high |" in headings and "<!-- held-out results -->" not in doc
    assert "command-line and app settings" in doc and "`ORGANIZATION` row does not apply" in doc
