"""Fast tests with a fake regex engine. All PII here is fictional."""

import json
import re

import pytest

from presidio_pii.core import MappingStore, filter_entities, resolve_overlaps, restore, scrub
from presidio_pii.errors import BlockedError, PiiError

PATTERNS = {
    "PERSON": r"\b(?:Jane Doe|John Q\. Sample|Doe)\b",
    "PHONE_NUMBER": r"\b305-555-01\d\d\b",
    "EMAIL_ADDRESS": r"\b[\w.]+@example\.com\b",
    "URL": r"https?://\S+",
}


class FakeEngine:
    def __init__(self, patterns=PATTERNS, score=0.95):
        self.patterns, self.score = patterns, score

    def analyze(self, text, ad_hoc=None):
        out = []
        for etype, rx in self.patterns.items():
            for m in re.finditer(rx, text):
                out.append({"entity_type": etype, "start": m.start(), "end": m.end(), "score": self.score})
        return out


class DeadEngine:
    def analyze(self, text, ad_hoc=None):
        raise BlockedError("down")


CFG = {"blocked_entity_types": ["URL"], "min_scores": {"PERSON": 0.8}, "allow_list": []}


@pytest.fixture
def store(tmp_path):
    return MappingStore(tmp_path / "maps")


def test_scrub_restore_roundtrip(store):
    text = "Call Jane Doe at 305-555-0100 or jane.doe@example.com. Jane Doe owns the boat."
    r = scrub(text, FakeEngine(), CFG, store, "s1")
    assert "Jane Doe" not in r["text"] and "305-555-0100" not in r["text"]
    assert r["text"].count("[PERSON_1]") == 2
    assert r["entity_types"] == ["PERSON", "PHONE_NUMBER", "EMAIL_ADDRESS"]
    back = restore(r["text"], store, "s1")
    assert back["text"] == text
    assert back["mapping_deleted"] is True
    assert store.load("s1") is None


def test_blocked_types_and_thresholds(store):
    text = "See https://example.com/x for Jane Doe"
    r = scrub(text, FakeEngine(), CFG, store, "s2")
    assert "https://example.com/x" in r["text"]
    low = scrub("Jane Doe", FakeEngine(score=0.5), CFG, store, "s3")
    assert low["pii_found"] == 0 and low["mapping_file"] is None


def test_session_reuse_keeps_tokens_consistent(store):
    a = scrub("Jane Doe called.", FakeEngine(), CFG, store, "conv")
    b = scrub("Later John Q. Sample and Jane Doe met.", FakeEngine(), CFG, store, "conv")
    assert "[PERSON_1]" in a["text"]
    assert "[PERSON_1]" in b["text"] and "[PERSON_2]" in b["text"]
    mapping = store.load("conv")["reverse_map"]
    assert mapping == {"[PERSON_1]": "Jane Doe", "[PERSON_2]": "John Q. Sample"}


def test_repeat_sweep_catches_missed_occurrences(store):
    engine = FakeEngine({"PERSON": r"Jane Doe(?= called)"})
    r = scrub("Jane Doe called. Notes: Jane Doe prefers mornings.", engine, CFG, store, "sw")
    assert "Jane Doe" not in r["text"]
    assert r["text"].count("[PERSON_1]") == 2
    assert {d["source"] for d in r["detections"]} == {"analyzer", "repeat"}


def test_overlaps_keep_best_and_no_double_brackets(store):
    ents = [{"entity_type": "PERSON", "start": 0, "end": 8, "score": 0.85},
            {"entity_type": "VESSEL_NAME", "start": 0, "end": 14, "score": 0.9},
            {"entity_type": "LOCATION", "start": 4, "end": 8, "score": 0.85}]
    kept = resolve_overlaps(ents)
    assert len(kept) == 1 and kept[0]["entity_type"] == "VESSEL_NAME"


def test_allow_list_skips_matches():
    cfg = dict(CFG, allow_list=[r"\b\d+@s\.whatsapp\.net\b"])
    text = "jid 15555550100@s.whatsapp.net"
    ents = [{"entity_type": "EMAIL_ADDRESS", "start": 4, "end": len(text), "score": 1.0}]
    assert filter_entities(text, ents, cfg) == []


def test_lenient_restore_and_unresolved(store):
    scrub("Jane Doe and John Q. Sample", FakeEngine(), CFG, store, "len")
    reply = "Hi PERSON_1, cc [person_2] and [PERSON_9]. [PERSON_1]!"
    r = restore(reply, store, "len", keep=True)
    assert r["text"] == "Hi Jane Doe, cc John Q. Sample and [PERSON_9]. Jane Doe!"
    assert r["unresolved_tokens"] == ["[PERSON_9]"]
    strict = restore(reply, store, "len", keep=True, lenient=False)
    assert "PERSON_1," in strict["text"] and strict["text"].endswith("Jane Doe!")


def test_restore_does_not_chain_replace(store):
    store.save("chain", {"reverse_map": {"[PERSON_1]": "[PERSON_2]", "[PERSON_2]": "Jane"}})
    assert restore("[PERSON_1] [PERSON_2]", store, "chain")["text"] == "[PERSON_2] Jane"


def test_token_10_vs_1(store):
    store.save("ten", {"reverse_map": {f"[PERSON_{i}]": f"P{i}" for i in range(1, 12)}})
    assert restore("[PERSON_1] [PERSON_10] PERSON_11", store, "ten")["text"] == "P1 P10 P11"


def test_reads_v1_mapping_format(store):
    store.dir.mkdir(parents=True)
    (store.dir / "1772508593.json").write_text(json.dumps(
        {"session_id": "1772508593", "created": 1, "reverse_map": {"[PERSON_1]": "Jane Doe"}, "entity_count": 1}))
    assert restore("Hello [PERSON_1]", store, "1772508593")["text"] == "Hello Jane Doe"


@pytest.mark.parametrize("bad", ["../x", "a/b", "..", "a b", "x" * 200, "C:\\x", "-lead"])
def test_session_id_validation(store, bad):
    with pytest.raises(PiiError):
        scrub("Jane Doe", FakeEngine(), CFG, store, bad)


def test_fail_closed_when_engine_down(store):
    with pytest.raises(BlockedError):
        scrub("Jane Doe", DeadEngine(), CFG, store, "down")
    assert store.load("down") is None


def test_missing_mapping_errors(store):
    with pytest.raises(PiiError, match="No mapping"):
        restore("[PERSON_1]", store, "nope")


def test_purge_and_list(store):
    scrub("Jane Doe", FakeEngine(), CFG, store, "old")
    scrub("Jane Doe", FakeEngine(), CFG, store, "new")
    data = store.load("old")
    data["updated"] = data["created"] = 1
    store.save("old", data)
    assert {s["session_id"] for s in store.list()} == {"old", "new"}
    assert store.purge(older_than=3600) == ["old"]
    assert [s["session_id"] for s in store.list()] == ["new"]


def test_presets(tmp_path, monkeypatch):
    import json as _json

    from presidio_pii.config import available_presets, load_config
    from presidio_pii.errors import PiiError

    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.delenv("PRESIDIO_PII_PRESET", raising=False)
    assert "sea-cool" in available_presets()
    base = load_config()
    assert base["recognizers"] == [] and base["presets"] == []
    sea = load_config(presets=["sea-cool"])
    assert {r["name"] for r in sea["recognizers"]} >= {"VesselName", "SeaCoolProjectID"}
    assert "_about" not in sea and sea["presets"] == ["sea-cool"]
    mine = tmp_path / "mine.json"
    mine.write_text(_json.dumps({"extra_recognizers": [{"name": "OrderId", "supported_entity": "ORDER_ID",
                                                        "patterns": [{"name": "o", "regex": "ORD-\\d+", "score": 0.9}]}]}))
    both = load_config(presets=["sea-cool", str(mine)])
    assert "OrderId" in {r["name"] for r in both["recognizers"]}
    monkeypatch.setenv("PRESIDIO_PII_PRESET", "sea-cool")
    assert load_config()["presets"] == ["sea-cool"]
    with pytest.raises(PiiError):
        load_config(presets=["nope"])


def test_example_config_loads(tmp_path, monkeypatch):
    from pathlib import Path

    from presidio_pii.config import load_config

    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    cfg = load_config(Path(__file__).resolve().parents[1] / "examples" / "config.json")
    assert {r["name"] for r in cfg["recognizers"]} == {"OrderId", "CodeNames"}
    assert "NRP" in cfg["blocked_entity_types"] and "_about" not in cfg
    assert {"groq", "ollama"} <= set(cfg["gateway"]["upstreams"])
