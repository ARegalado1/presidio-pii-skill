"""Labelled benchmark: how much of each PII value actually ends up masked.

The data in bench_data/ is synthetic, written by this project. Documents are authored as inline markup
({{PERSON|Maria Lopez}}) in bench_data/source/*.txt and compiled to JSONL with exact offsets:

    python -m presidio_pii.bench compile

Scoring is per character because detectors return partial and overlapping spans.
"""

from __future__ import annotations

import json
import platform
import re
import statistics
import sys
import time
from collections import Counter
from importlib import metadata
from pathlib import Path

from .errors import PiiError

DATA_DIR = Path(__file__).with_name("bench_data")
SOURCE_DIR = DATA_DIR / "source"
SPLITS = ("dev", "test")
ENTITY_TYPES = ("PERSON", "PHONE_NUMBER", "EMAIL_ADDRESS", "STREET_ADDRESS", "LOCATION", "ORGANIZATION",
                "VESSEL_NAME", "ACCESS_CODE", "CREDIT_CARD", "US_SSN")

_HEADER_RE = re.compile(r"^@@@\s+(.*)$")
_MARK_RE = re.compile(r"\{\{([A-Z_]+)\|(.*?)\}\}")


# ---------------------------------------------------------------------------
# Authoring: inline markup -> JSONL records
# ---------------------------------------------------------------------------

def parse_markup(markup: str) -> tuple[str, list[dict]]:
    """Strip {{TYPE|value}} marks from one document; return (text, entities with offsets)."""
    parts, entities, pos, out_len = [], [], 0, 0
    for m in _MARK_RE.finditer(markup):
        etype, value = m.group(1), m.group(2)
        if etype not in ENTITY_TYPES:
            raise PiiError(f"Unknown entity type {etype!r} in markup")
        if not value.strip() or value != value.strip():
            raise PiiError(f"Empty or space-padded {etype} span in markup")
        before = markup[pos:m.start()]
        parts.append(before)
        out_len += len(before)
        entities.append({"type": etype, "start": out_len, "end": out_len + len(value), "text": value})
        parts.append(value)
        out_len += len(value)
        pos = m.end()
    parts.append(markup[pos:])
    text = "".join(parts)
    if re.search(r"\{\{\s*[A-Za-z_]+\s*\|", text):
        raise PiiError("Unclosed or malformed {{TYPE|value}} mark")
    return text, entities


def parse_source(source: str) -> list[dict]:
    """Parse a source file: documents start with '@@@ id=... kind=... trade=... lang=...'."""
    docs, header, lines = [], None, []

    def flush():
        if header is None:
            if any(line.strip() for line in lines):
                raise PiiError("Text before the first @@@ header")
            return
        body = "\n".join(lines).strip("\n")
        body = "\n".join(line.rstrip() for line in body.split("\n"))
        if not body.strip():
            raise PiiError(f"Document {header.get('id')} is empty")
        text, entities = parse_markup(body)
        docs.append({"id": header["id"], "kind": header.get("kind", ""), "trade": header.get("trade", ""),
                     "lang": header.get("lang", "en"), "text": text, "entities": entities})

    for raw in source.replace("\r\n", "\n").split("\n"):
        m = _HEADER_RE.match(raw)
        if m:
            flush()
            header = dict(kv.split("=", 1) for kv in m.group(1).split() if "=" in kv)
            if "id" not in header:
                raise PiiError(f"Header without id: {raw[:60]!r}")
            lines = []
        else:
            lines.append(raw)
    flush()
    return docs


def compile_split(split: str, source_dir: Path = SOURCE_DIR) -> list[dict]:
    """All documents of a split, from source/<split>*.txt in name order."""
    docs = []
    for path in sorted(source_dir.glob(f"{split}*.txt")):
        docs.extend(parse_source(path.read_text(encoding="utf-8")))
    return docs


def write_jsonl(docs: list[dict], path: Path) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for doc in docs:
            fh.write(json.dumps(doc, ensure_ascii=False) + "\n")


def compile_all(source_dir: Path = SOURCE_DIR, out_dir: Path = DATA_DIR) -> dict:
    counts = {}
    for split in SPLITS:
        docs = compile_split(split, source_dir)
        write_jsonl(docs, out_dir / f"{split}.jsonl")
        counts[split] = len(docs)
    return counts


def load_split(split: str) -> list[dict]:
    if split not in SPLITS:
        raise PiiError(f"Unknown benchmark split {split!r} (use {' or '.join(SPLITS)})")
    path = DATA_DIR / f"{split}.jsonl"
    if not path.is_file():
        raise PiiError(f"Benchmark data missing: {path.name}")
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _mask(length: int, spans) -> bytearray:
    mask = bytearray(length)
    for start, end in spans:
        for i in range(max(0, start), min(length, end)):
            mask[i] = 1
    return mask


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    k = (len(ordered) - 1) * pct / 100
    lo, hi = int(k), min(int(k) + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def _ratio(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def score_document(doc: dict, detections: list[dict]) -> dict:
    """Per-character scoring of one document against its detections (any type counts as masking)."""
    text = doc["text"]
    masked = _mask(len(text), ((d["start"], d["end"]) for d in detections))
    gold = _mask(len(text), ((e["start"], e["end"]) for e in doc["entities"]))
    nonspace = [not ch.isspace() for ch in text]
    rows = []
    for ent in doc["entities"]:
        idx = [i for i in range(ent["start"], ent["end"]) if nonspace[i]]
        hit = sum(masked[i] for i in idx)
        typed = all(any(d["start"] <= i < d["end"] and d.get("entity_type") == ent["type"] for d in detections)
                    for i in idx)
        rows.append({"type": ent["type"], "chars": len(idx), "masked_chars": hit,
                     "full": hit == len(idx), "partial": 0 < hit < len(idx), "typed": hit == len(idx) and typed})
    masked_ns = sum(1 for i in range(len(text)) if masked[i] and nonspace[i])
    masked_gold = sum(1 for i in range(len(text)) if masked[i] and gold[i] and nonspace[i])
    return {"entities": rows, "masked_chars": masked_ns, "masked_gold_chars": masked_gold,
            "detections": len(detections), "clean": not doc["entities"],
            "detected_types": [str(d.get("entity_type")) for d in detections]}


def summarize(scored: list[dict]) -> dict:
    """Aggregate score_document() results into per-type and overall figures."""
    per_type: dict[str, dict] = {}
    for doc in scored:
        for row in doc["entities"]:
            t = per_type.setdefault(row["type"], {"entities": 0, "masked": 0, "partial": 0, "typed": 0,
                                                  "chars": 0, "masked_chars": 0})
            t["entities"] += 1
            t["masked"] += row["full"]
            t["partial"] += row["partial"]
            t["typed"] += row["typed"]
            t["chars"] += row["chars"]
            t["masked_chars"] += row["masked_chars"]
    for t in per_type.values():
        t["recall"] = _ratio(t["masked"], t["entities"])
        t["typed_rate"] = _ratio(t["typed"], t["entities"])
        t["char_recall"] = _ratio(t["masked_chars"], t["chars"])
    total = {k: sum(t[k] for t in per_type.values()) for k in ("entities", "masked", "partial", "typed",
                                                              "chars", "masked_chars")}
    clean = [d for d in scored if d["clean"]]
    masked_all = sum(d["masked_chars"] for d in scored)
    masked_gold = sum(d["masked_gold_chars"] for d in scored)
    overall = {
        **total,
        "recall": _ratio(total["masked"], total["entities"]),
        "typed_rate": _ratio(total["typed"], total["entities"]),
        "char_recall": _ratio(total["masked_chars"], total["chars"]),
        "char_precision": _ratio(masked_gold, masked_all),
        "fp_per_clean_doc": _ratio(sum(d["detections"] for d in clean), len(clean)),
        "clean_docs_with_fp": sum(1 for d in clean if d["detections"]),
        "fp_types": dict(Counter(t for d in clean for t in d.get("detected_types", [])).most_common()),
    }
    return {"per_type": {k: per_type[k] for k in ENTITY_TYPES if k in per_type}, "overall": overall,
            "documents": len(scored), "clean_documents": len(clean)}


def _version(dist: str) -> str | None:
    if not dist:
        return None
    try:
        return metadata.version(dist)
    except (metadata.PackageNotFoundError, ValueError):
        return None


UNKNOWN_REMOTE = "unknown (remote)"


def _remote(engine) -> bool:
    return bool(getattr(engine, "analyzer_url", None)) or getattr(engine, "name", None) == "http"


def engine_info(engine) -> dict:
    """What the engine itself reports it runs (not what the config asked for). For an engine on a server
    (http backend) the local config says nothing about the server's models: those are "unknown (remote)"
    unless the engine carries `server_info` supplied by the server."""
    accuracy = str(getattr(engine, "accuracy", "standard"))  # same default as core.detect
    info = {"backend": getattr(engine, "name", None) or type(engine).__name__, "accuracy": accuracy}
    if _remote(engine):
        told = getattr(engine, "server_info", None) or {}
        info["spacy_model"] = told.get("spacy_model") or UNKNOWN_REMOTE
        high = accuracy == "high"
        info["gliner_model"] = told.get("gliner_model") or (UNKNOWN_REMOTE if high else None)
        info["gliner_threshold"] = told.get("gliner_threshold") or (UNKNOWN_REMOTE if high else None)
        return info
    gliner = getattr(engine, "gliner", None)
    describe = getattr(gliner, "describe", None)
    ecfg = getattr(engine, "cfg", None)
    info["spacy_model"] = ecfg.get("spacy_model") if isinstance(ecfg, dict) else None
    info["gliner_model"] = describe() if callable(describe) else None
    info["gliner_threshold"] = getattr(gliner, "threshold", None)
    return info


def versions(cfg: dict, engine, info: dict | None = None) -> dict:
    from . import __version__

    info = info or engine_info(engine)
    describe = getattr(engine, "describe", None)
    out = {
        "presidio_pii": __version__,
        "presidio_analyzer": _version("presidio-analyzer"),
        "spacy": _version("spacy"),
        "spacy_model": info["spacy_model"] or cfg.get("spacy_model"),
        "engine": describe() if callable(describe) else type(engine).__name__,
        "accuracy": info["accuracy"],
        "presets": list(cfg.get("presets") or []),
        "python": platform.python_version(),
        "platform": sys.platform,
    }
    out["spacy_model_version"] = _version(str(out["spacy_model"] or "").replace("-", "_"))
    if _remote(engine):  # the local packages are not what the server runs
        told = getattr(engine, "server_info", None) or {}
        for key in ("presidio_analyzer", "spacy", "spacy_model_version"):
            out[key] = told.get(key) or UNKNOWN_REMOTE
    return out


def run(cfg: dict, engine, split: str = "test", limit: int | None = None) -> dict:
    """Score `engine` on a split through core.detect. Engine errors (BlockedError) propagate.
    Raises PiiError if the engine does not run the accuracy the config asks for."""
    from .config import accuracy_mode
    from .core import detect

    info = engine_info(engine)
    wanted = accuracy_mode(cfg)
    if info["accuracy"] != wanted:
        raise PiiError(f"The engine runs accuracy {info['accuracy']!r} but the benchmark asked for {wanted!r}",
                       extra={"accuracy": wanted, "engine_accuracy": info["accuracy"]})
    docs = load_split(split)
    if limit is not None:
        if int(limit) < 1:
            raise PiiError("limit must be a positive number")
        docs = docs[:int(limit)]
    detect("Warm-up call for Jordan Example at 555-0100.", engine, cfg)
    scored, latencies = [], []
    for doc in docs:
        t0 = time.perf_counter()
        found = detect(doc["text"], engine, cfg)
        latencies.append((time.perf_counter() - t0) * 1000)
        scored.append(score_document(doc, found))
    result = summarize(scored)
    result.update({
        "split": split,
        "latency_ms": {"p50": round(_percentile(latencies, 50), 2) if latencies else None,
                       "p95": round(_percentile(latencies, 95), 2) if latencies else None},
        "engine_info": info,
        "versions": versions(cfg, engine, info),
    })
    return result


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _pct(value) -> str:
    return "-" if value is None else f"{value * 100:.1f}%"


def _run_labels(results: list[dict]) -> list[str]:
    """Short column headings: the accuracy mode, plus the split if runs differ, #n for repeats."""
    splits = {r.get("split") for r in results}
    labels, seen = [], Counter()
    for r in results:
        base = (r.get("engine_info") or {}).get("accuracy") or r.get("versions", {}).get("accuracy", "standard")
        if len(splits) > 1:
            base += f" ({r.get('split', '?')})"
        seen[base] += 1
        labels.append(base if seen[base] == 1 else f"{base} #{seen[base]}")
    return labels


def _details(label: str, r: dict) -> str:
    v, e = r.get("versions", {}), r.get("engine_info") or {}
    parts = [f"{v.get('engine', '?')}", f"backend {e.get('backend', '?')}"]
    model = e.get("spacy_model") or v.get("spacy_model")
    if model == UNKNOWN_REMOTE:
        parts.append(f"spaCy {UNKNOWN_REMOTE}")
    elif model:
        parts.append(f"spaCy {model} {v.get('spacy_model_version') or ''}".strip())
    if e.get("gliner_model"):
        parts.append(f"GLiNER {UNKNOWN_REMOTE}" if e["gliner_model"] == UNKNOWN_REMOTE
                     else f"GLiNER {e['gliner_model']} threshold {e.get('gliner_threshold')}")
    parts.append(f"presidio-pii {v.get('presidio_pii')}, presidio-analyzer {v.get('presidio_analyzer')}")
    parts.append(f"{r.get('split', '?')} split")
    if v.get("presets"):
        parts.append("presets " + ",".join(v["presets"]))
    return f"- {label}: " + "; ".join(parts)


def format_report(results: list[dict]) -> str:
    """Markdown table comparing benchmark runs, one column per run; engine details under the table."""
    if not results:
        return "No benchmark results.\n"
    cols = _run_labels(results)
    lines = ["| metric | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]

    def row(name, fn):
        lines.append(f"| {name} | " + " | ".join(fn(r) for r in results) + " |")

    def type_cell(r, etype):
        t = r["per_type"].get(etype)
        return "-" if not t else f"{_pct(t['recall'])} ({t['masked']}/{t['entities']})"

    row("documents (clean)", lambda r: f"{r['documents']} ({r['clean_documents']})")
    row("**entities fully masked**", lambda r: f"**{_pct(r['overall']['recall'])}** "
                                               f"({r['overall']['masked']}/{r['overall']['entities']})")
    for etype in ENTITY_TYPES:
        if any(etype in r["per_type"] for r in results):
            row(f"&nbsp;&nbsp;{etype}", lambda r, e=etype: type_cell(r, e))
    row("masked with right type", lambda r: _pct(r["overall"]["typed_rate"]))
    row("partially masked", lambda r: str(r["overall"]["partial"]))
    row("character recall", lambda r: _pct(r["overall"]["char_recall"]))
    row("character precision", lambda r: _pct(r["overall"]["char_precision"]))
    row("false positives per clean doc", lambda r: "-" if r["overall"]["fp_per_clean_doc"] is None
        else f"{r['overall']['fp_per_clean_doc']:.2f}")
    row("top false-positive types", lambda r: ", ".join(f"{k} {v}" for k, v in
                                                       list(r["overall"].get("fp_types", {}).items())[:3]) or "-")
    row("latency p50 / p95 (ms)", lambda r: f"{r['latency_ms']['p50']} / {r['latency_ms']['p95']}")
    lines.append("")
    lines += [_details(label, r) for label, r in zip(cols, results)]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["compile"]:
        counts = compile_all()
        print(json.dumps(counts))
        return 0
    print("usage: python -m presidio_pii.bench compile", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
