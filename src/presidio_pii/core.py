"""Scrub / restore logic and the on-disk mapping store.

Token format is [ENTITY_TYPE_N], compatible with v1 mapping files.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from .config import accuracy_mode
from .errors import BlockedError, PiiError

SESSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
TOKEN_ANY_RE = re.compile(r"\[\s*([A-Za-z][A-Za-z0-9_]*_(?:\d+|[0-9a-fA-F]{8}))\s*\]")
VAULT_BRACKET_RE = re.compile(r"\[\s*([A-Za-z][A-Za-z0-9_]*_[0-9a-fA-F]{8})\s*\]")
VAULT_BARE_RE = re.compile(r"(?<![A-Za-z0-9_\[])([A-Z][A-Z0-9_]*_[0-9a-fA-F]{8})(?![A-Za-z0-9_\]])")
RESERVE_RE = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z][A-Za-z0-9_]*)_(\d+)(?![A-Za-z0-9_])")  # what restore accepts
MAX_TOKEN_DIGITS = 100
SWEEP_MIN_LEN = 3


def new_session_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)


def validate_session_id(session_id: str) -> str:
    if not isinstance(session_id, str) or not SESSION_RE.match(session_id) or ".." in session_id:
        raise PiiError(f"Invalid session id {session_id!r}: use letters, digits, '.', '_' or '-' (max 128)")
    return session_id


def _ascii_upper(s: str) -> str:
    """Upper-case ASCII letters only, so e.g. "ſ" never becomes "S" (restore and reservation agree)."""
    return s.translate(_ASCII_UPPER)


_ASCII_UPPER = str.maketrans("abcdefghijklmnopqrstuvwxyz", "ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def _token_type(token: str) -> str:
    return token.strip("[]").rsplit("_", 1)[0]


class MappingStore:
    LOCK_NAME = ".lock"  # one lock file for the store; never listed as a session (not *.json)
    lock_timeout = 10.0

    def __init__(self, directory: str | os.PathLike):
        self.dir = Path(directory)

    @contextmanager
    def locked(self):
        """Serialise mapping-file transactions across threads and processes. An OS file lock
        (fcntl.flock / msvcrt.locking) on a fresh handle, so the OS releases it if the process dies.
        Waits at most lock_timeout seconds, then raises BlockedError."""
        self.dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.dir / self.LOCK_NAME, os.O_RDWR | os.O_CREAT, 0o600)
        deadline = time.monotonic() + self.lock_timeout
        try:
            while True:
                try:
                    if sys.platform == "win32":
                        import msvcrt

                        os.lseek(fd, 0, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise BlockedError(f"Mapping store {self.dir} is busy (lock not released within "
                                           f"{self.lock_timeout:g} s); try again") from None
                    time.sleep(0.02)
            try:
                yield
            finally:
                if sys.platform == "win32":
                    import msvcrt

                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def path(self, session_id: str) -> Path:
        return self.dir / f"{validate_session_id(session_id)}.json"

    def load(self, session_id: str) -> dict | None:
        p = self.path(session_id)
        if not p.is_file():
            return None
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)

    def save(self, session_id: str, data: dict) -> Path:
        p = self.path(session_id)
        self.dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.dir, 0o700)
        except OSError:
            pass
        fd, tmp = tempfile.mkstemp(dir=self.dir, prefix=p.name + ".", suffix=".tmp")  # unique, 0600
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2, ensure_ascii=False)
            os.replace(tmp, p)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        try:
            os.chmod(p, 0o600)
        except OSError:
            pass
        return p

    def delete(self, session_id: str) -> bool:
        if not self.path(session_id).is_file():
            return False
        with self.locked():
            return self._delete(session_id)

    def _delete(self, session_id: str) -> bool:
        p = self.path(session_id)
        try:
            p.unlink()
            return True
        except FileNotFoundError:
            return False

    def _has_files(self) -> bool:
        return self.dir.is_dir() and any(self.dir.glob("*.json"))

    def _iter(self):
        if not self.dir.is_dir():
            return
        for p in self.dir.glob("*.json"):
            sid = p.stem
            if not SESSION_RE.match(sid):
                continue
            try:
                with open(p, encoding="utf-8") as fh:
                    data = json.load(fh)
            except (OSError, ValueError):
                data = {}
            yield sid, p, data

    def list(self) -> list[dict]:
        rows = []
        if not self._has_files():  # nothing stored: create nothing, not even the lock file
            return rows
        with self.locked():
            found = list(self._iter())
        for sid, p, data in found:
            created = data.get("created") or int(p.stat().st_mtime)
            rows.append({
                "session_id": sid,
                "created": created,
                "updated": data.get("updated", created),
                "entity_count": len(data.get("reverse_map", {})),
                "entity_types": data.get("entity_types", []),
            })
        rows.sort(key=lambda r: r["updated"], reverse=True)
        return rows

    def purge(self, older_than: float | None = None, session_ids: list[str] | None = None) -> list[str]:
        removed = []
        now = time.time()
        wanted = set(session_ids or [])
        if not self._has_files():
            return removed
        with self.locked():
            return self._purge(now, wanted, older_than, removed)

    def _purge(self, now, wanted, older_than, removed):
        for sid, p, data in list(self._iter()):
            if wanted and sid not in wanted:
                continue
            if older_than is not None and not wanted:
                stamp = data.get("updated") or data.get("created") or p.stat().st_mtime
                if now - float(stamp) < older_than:
                    continue
            try:
                p.unlink()
                removed.append(sid)
            except OSError:
                pass
        return removed


def filter_entities(text: str, entities: list[dict], cfg: dict) -> list[dict]:
    blocked = set(cfg.get("blocked_entity_types", []))
    min_scores = cfg.get("min_scores", {})
    default_min = float(cfg.get("default_min_score", 0.0))
    allow_spans = []
    for pattern in cfg.get("allow_list", []):
        allow_spans.extend((m.start(), m.end()) for m in re.finditer(pattern, text))
    out = []
    for ent in entities:
        etype, score = ent.get("entity_type"), float(ent.get("score", 0))
        if etype in blocked:
            continue
        # min_scores are tuned for spaCy/Presidio; GLiNER results already passed gliner.threshold.
        if ent.get("detector") != "gliner" and score < float(min_scores.get(etype, default_min)):
            continue
        if any(s <= ent["start"] and ent["end"] <= e for s, e in allow_spans):
            continue
        if ent["end"] <= ent["start"]:
            continue
        out.append(dict(ent))
    return out


def resolve_overlaps(entities: list[dict]) -> list[dict]:
    """Keep the highest-scoring, then longest, of any overlapping detections."""
    kept: list[dict] = []
    for ent in sorted(entities, key=lambda e: (-e.get("score", 0), -(e["end"] - e["start"]))):
        if not any(ent["start"] < k["end"] and ent["end"] > k["start"] for k in kept):
            kept.append(ent)
    return sorted(kept, key=lambda e: e["start"])


def merge_union(entities: list[dict]) -> list[dict]:
    """High accuracy: overlapping detections become one span covering all of them, so no character
    flagged by any detector stays exposed. The label comes from the highest-scoring (then longest) member."""
    merged: list[dict] = []
    group: list[dict] = []
    end = -1

    def _flush():
        if group:
            best = max(group, key=lambda e: (float(e.get("score", 0)), e["end"] - e["start"]))
            ent = {**best, "start": min(e["start"] for e in group), "end": max(e["end"] for e in group),
                   "score": max(float(e.get("score", 0)) for e in group)}
            ent["detector"] = "+".join(sorted({e.get("detector", "presidio") for e in group}))
            merged.append(ent)

    for ent in sorted(entities, key=lambda e: (e["start"], -e["end"])):
        if group and ent["start"] < end:
            group.append(ent)
            end = max(end, ent["end"])
            continue
        _flush()
        group, end = [ent], ent["end"]
    _flush()
    return merged


def _clip_existing_tokens(text: str, entities: list[dict]) -> list[dict]:
    """High accuracy: cut existing [TYPE_N] tokens out of detections (instead of dropping the whole
    detection, which could expose a value next to a token), so a merge never swallows a token.
    Allow-list matches are NOT cut: a broad allow pattern must never expose part of a detected value;
    filter_entities already drops detections lying wholly inside one, as in standard mode, and a union
    only ever covers characters that some detector flagged."""
    spans = [m.span() for m in TOKEN_ANY_RE.finditer(text)]
    if not spans:
        return entities
    out = []
    for ent in entities:
        pieces = [(ent["start"], ent["end"])]
        for a, b in spans:
            nxt = []
            for s, e in pieces:
                if a < e and b > s:
                    nxt.extend(p for p in ((s, a), (b, e)) if p[1] > p[0])
                else:
                    nxt.append((s, e))
            pieces = nxt
        for s, e in pieces:
            while s < e and text[s].isspace():
                s += 1
            while e > s and text[e - 1].isspace():
                e -= 1
            if e > s:  # any non-space character may be part of the value (e.g. "####*")
                out.append({**ent, "start": s, "end": e})
    return out


def _sweep(text: str, spans: list[dict], forward: dict[str, str]) -> list[dict]:
    """Catch repeats of already-tokenized values that the analyzer missed elsewhere in the text."""
    taken = [(e["start"], e["end"]) for e in spans]
    extra = []
    for original, token in sorted(forward.items(), key=lambda kv: -len(kv[0])):
        if len(original.strip()) < SWEEP_MIN_LEN:
            continue
        for m in re.finditer(r"(?<!\w)" + re.escape(original) + r"(?!\w)", text):
            if any(m.start() < e and m.end() > s for s, e in taken):
                continue
            taken.append((m.start(), m.end()))
            extra.append({"entity_type": _token_type(token), "start": m.start(), "end": m.end(),
                          "score": 1.0, "token": token, "source": "repeat"})
    return extra


CHUNK = 100_000


def _protect_existing_tokens(text: str, entities: list[dict]) -> list[dict]:
    """Never re-scrub inside a token that is already present (history replays, tool-call args)."""
    spans = [m.span() for m in TOKEN_ANY_RE.finditer(text)]
    if not spans:
        return entities
    return [e for e in entities if not any(e["start"] < b and e["end"] > a for a, b in spans)]


CHUNK_OVERLAP = 2_000


def _chunk_bounds(text: str) -> list[tuple[int, int]]:
    """(start, end) of each analysed piece: CHUNK long at most, cut after a newline when there is one in
    the second half, and overlapping the previous piece by 1,000 to 2,000 characters (word boundary)."""
    chunks, start = [], 0
    while True:
        end = min(len(text), start + CHUNK)
        if end < len(text):
            cut = text.rfind("\n", start + CHUNK // 2, end)
            end = cut + 1 if cut > 0 else end
        chunks.append((start, end))
        if end >= len(text):
            return chunks
        nxt = end - CHUNK_OVERLAP
        m = re.search(r"\s", text[nxt:nxt + CHUNK_OVERLAP // 2])  # start on a word boundary
        start = nxt + m.end() if m else nxt


def _analyze(text: str, engine) -> list[dict]:
    """Analyze in overlapping pieces (see _chunk_bounds) so a value on a cut is seen whole. Every
    detection from every piece is kept; identical ones keep the highest score."""
    if len(text) <= CHUNK:
        return engine.analyze(text)
    best: dict[tuple, dict] = {}
    for a, b in _chunk_bounds(text):
        for ent in engine.analyze(text[a:b]):
            ent = {**ent, "start": ent["start"] + a, "end": ent["end"] + a}
            key = (ent["entity_type"], ent["start"], ent["end"], ent.get("detector"))
            if key not in best or float(ent.get("score", 0)) > float(best[key].get("score", 0)):
                best[key] = ent
    return sorted(best.values(), key=lambda e: (e["start"], e["end"]))


def _join_across_cuts(text: str, entities: list[dict]) -> list[dict]:
    """Long text only: join each connected group of overlapping same-type detections that reaches into
    a region two pieces both analysed, so a fragment seen by one piece can never beat (and expose part
    of) the whole value seen by the other. Runs AFTER filtering and existing-token handling: every
    member already stands on its own and avoids tokens, so the union covers no token either."""
    if len(text) <= CHUNK:
        return entities
    bounds = _chunk_bounds(text)
    zones = [(bounds[k + 1][0], bounds[k][1]) for k in range(len(bounds) - 1)]
    out: list[dict] = []
    for etype in {e["entity_type"] for e in entities}:
        group: list[dict] = []
        end = -1

        def _flush():
            if len(group) > 1 and any(e["start"] < b and e["end"] > a for e in group for a, b in zones):
                top = max(group, key=lambda e: (float(e.get("score", 0)), e["end"] - e["start"]))
                out.append({**top, "start": min(e["start"] for e in group), "end": max(e["end"] for e in group)})
            else:
                out.extend(group)

        for ent in sorted((e for e in entities if e["entity_type"] == etype), key=lambda e: (e["start"], -e["end"])):
            if group and ent["start"] < end:
                group.append(ent)
                end = max(end, ent["end"])
                continue
            _flush()
            group, end = [ent], ent["end"]
        _flush()
    return sorted(out, key=lambda e: (e["start"], e["end"]))


# Free-text (NER) entity types: a name never spans a line break, a quote or a JSON escape.
# spaCy on JSON-encoded tool output sometimes swallows `\",\n` around a name; that would hide the
# structure from the model, so such spans are cut back to their best piece.
NER_TYPES = frozenset({"PERSON", "LOCATION", "NRP", "ORGANIZATION", "GPE"})
_BREAK_RE = re.compile(r"\\[nrt]|\\u000[aAdD9]|[\r\n\t{}<>|`]")  # never inside a name
_EDGE = " \t.,;:!?'\"\\()-*_#=+~"  # stripped from span edges only (keeps Lena "Jo" Park whole)


def _trim_ner_spans(text: str, entities: list[dict], high: bool = False) -> list[dict]:
    """Standard: keep the best piece between breaks (min 2 chars). High accuracy: keep every non-empty
    piece, so no detected character is given back (a name may be one CJK character)."""
    out = []
    for ent in entities:
        if ent.get("entity_type") not in NER_TYPES:
            out.append(ent)
            continue
        frag = text[ent["start"]:ent["end"]]
        pieces, pos = [], 0
        for m in _BREAK_RE.finditer(frag):
            pieces.append((pos, m.start()))
            pos = m.end()
        pieces.append((pos, len(frag)))
        if not high:
            pieces = [max(pieces, key=lambda p: sum(ch.isalpha() for ch in frag[p[0]:p[1]]))]
        for p0, p1 in pieces:
            a, b = ent["start"] + p0, ent["start"] + p1
            while a < b and text[a] in _EDGE:
                a += 1
            while b > a and text[b - 1] in _EDGE:
                b -= 1
            if high:
                if b > a:
                    out.append({**ent, "start": a, "end": b})
            elif b - a >= 2 and any(ch.isalpha() for ch in text[a:b]):
                out.append({**ent, "start": a, "end": b})
    return out


def detect(text: str, engine, cfg: dict) -> list[dict]:
    """Detections to mask. Filtering (blocked/skipped types, min_scores, allow_list) happens BEFORE any
    merge, so a merged span's label can never get a sensitive value skipped."""
    high = accuracy_mode(cfg) == "high"
    if high and getattr(engine, "accuracy", "standard") != "high":
        raise BlockedError("High accuracy was requested but the detection engine does not provide it",
                           extra={"accuracy": "high"})
    ents = filter_entities(text, _trim_ner_spans(text, _analyze(text, engine), high), cfg)
    ents = _join_across_cuts(text, _clip_existing_tokens(text, ents) if high else _protect_existing_tokens(text, ents))
    return merge_union(ents) if high else resolve_overlaps(ents)


def scrub(text: str, engine, cfg: dict, store: MappingStore, session_id: str | None = None,
          *, include_originals: bool = False) -> dict:
    if text is None or not text.strip():
        raise PiiError("No input text")
    sid = validate_session_id(session_id) if session_id else new_session_id()

    entities = detect(text, engine, cfg)  # outside the lock: detection is slow
    with store.locked():  # load, allocate and save as one transaction per session
        return _scrub_locked(text, entities, store, sid, include_originals)


def _scrub_locked(text: str, entities: list[dict], store: MappingStore, sid: str, include_originals: bool) -> dict:
    existing = store.load(sid) or {}
    reverse_map: dict[str, str] = dict(existing.get("reverse_map", {}))
    forward = {orig: tok for tok, orig in reverse_map.items()}
    counters: dict[str, int] = {}
    for tok in reverse_map:
        etype, _, num = tok.strip("[]").rpartition("_")
        if num.isdigit():
            counters[etype] = max(counters.get(etype, 0), int(num))
    # Token-shaped text in the input must never collide with a new token, now or in a later scrub of this
    # session, or restore would turn it into someone else's value. Every form restore accepts (bracketed
    # or bare, ASCII case-insensitive) is covered by keeping the highest number seen per prefix in the
    # session file; new tokens are numbered above it.
    old_reserved = {str(k): int(v) for k, v in (existing.get("reserved_max") or {}).items()}
    reserved = dict(old_reserved)
    for m in RESERVE_RE.finditer(text):
        if len(m.group(2)) > MAX_TOKEN_DIGITS:  # never issued (see below); int() rejects huge ones
            continue
        prefix, num = _ascii_upper(m.group(1)), int(m.group(2))
        if num > reserved.get(prefix, 0):
            reserved[prefix] = num

    changed = False
    for ent in entities:
        original = text[ent["start"]:ent["end"]]
        ent["source"] = "analyzer"
        if original in forward:
            ent["token"] = forward[original]
            continue
        etype = ent["entity_type"]
        counters[etype] = max(counters.get(etype, 0), reserved.get(_ascii_upper(etype), 0)) + 1
        if counters[etype] >= 10 ** MAX_TOKEN_DIGITS:  # longer numbers are not reserved, so never issue one
            raise PiiError(f"A {etype} placeholder number in this session is too large; use a new session "
                           "or remove it from the text")
        token = f"[{etype}_{counters[etype]}]"
        forward[original], reverse_map[token] = token, original
        ent["token"] = token
        changed = True

    spans = sorted(entities + _sweep(text, entities, forward), key=lambda e: e["start"])

    parts, pos = [], 0
    for ent in spans:
        parts.append(text[pos:ent["start"]])
        parts.append(ent["token"])
        pos = ent["end"]
    parts.append(text[pos:])
    anonymized = "".join(parts)

    mapping_file = None
    if reverse_map or reserved:
        if changed or not existing or reserved != old_reserved:
            now = int(time.time())
            types = sorted({_token_type(t) for t in reverse_map})
            data = {"session_id": sid, "created": existing.get("created", now), "updated": now,
                    "reverse_map": reverse_map, "entity_count": len(reverse_map), "entity_types": types}
            if reserved:
                data["reserved_max"] = dict(sorted(reserved.items()))
            store.save(sid, data)
        mapping_file = str(store.path(sid))

    seen_types: list[str] = []
    for ent in spans:
        if ent["entity_type"] not in seen_types:
            seen_types.append(ent["entity_type"])

    detections = []
    for ent in spans:
        row = {"token": ent["token"], "entity_type": ent["entity_type"], "score": round(float(ent["score"]), 2),
               "source": ent.get("source", "analyzer")}
        if include_originals:
            row["original"] = text[ent["start"]:ent["end"]]
        detections.append(row)

    return {"text": anonymized, "pii_found": len(spans), "entity_types": seen_types,
            "mapping_file": mapping_file, "session_id": sid, "detections": detections}


def restore(text: str, store: MappingStore, session_id: str, *, keep: bool = False, lenient: bool = True) -> dict:
    sid = validate_session_id(session_id)
    if text is None or not text.strip():
        raise PiiError("No input text")
    with store.locked():  # a concurrent scrub must not save between our read and the delete
        return _restore_locked(text, store, sid, keep, lenient)


def _restore_locked(text: str, store: MappingStore, sid: str, keep: bool, lenient: bool) -> dict:
    mapping = store.load(sid)
    if mapping is None:
        raise PiiError(f"No mapping for session {sid}", extra={"text": text})

    cores = {_ascii_upper(tok.strip("[]")): orig for tok, orig in mapping.get("reverse_map", {}).items()}
    used: set[str] = set()
    count = 0
    restored = text
    if cores:
        alt = "|".join(re.escape(c) for c in sorted(cores, key=len, reverse=True))
        if lenient:
            core_rx = r"((?ai:" + alt + r"))"  # ASCII-only case matching, as in reservation; \s stays Unicode
            rx = re.compile(r"\[\s*" + core_rx + r"\s*\]|(?<![A-Za-z0-9_])" + core_rx + r"(?![A-Za-z0-9_])")
        else:
            rx = re.compile(r"\[(" + alt + r")\]")

        def _sub(m: re.Match) -> str:
            nonlocal count
            core = _ascii_upper(m.group(1) or m.group(m.lastindex))
            used.add(core)
            count += 1
            return cores[core]

        restored = rx.sub(_sub, text)

    unresolved = sorted({f"[{m.group(1)}]" for m in TOKEN_ANY_RE.finditer(text) if _ascii_upper(m.group(1)) not in cores})

    deleted = False
    if not keep:
        deleted = store._delete(sid)  # the caller holds the lock

    return {"text": restored, "restored": len(used), "replacements": count, "unresolved_tokens": unresolved,
            "session_id": sid, "mapping_deleted": deleted}


# ---------------------------------------------------------------------------
# Gateway mode: deterministic vault tokens shared across sessions and processes.
# ---------------------------------------------------------------------------

def scrub_text_vault(text: str, engine, cfg: dict, vault) -> tuple[str, list[dict]]:
    """Scrub one text with vault tokens. Raises BlockedError if detection is unavailable."""
    if not text or not any(ch.isalnum() for ch in text):
        return text, []
    entities = detect(text, engine, cfg)
    forward: dict[str, str] = {}
    for ent in entities:
        original = text[ent["start"]:ent["end"]]
        token = forward.get(original) or vault.token_for(ent["entity_type"], original)
        forward[original] = token
        ent["token"] = token
        ent["source"] = "analyzer"
    spans = sorted(entities + _sweep(text, entities, forward), key=lambda e: e["start"])
    parts, pos = [], 0
    for ent in spans:
        parts.append(text[pos:ent["start"]])
        parts.append(ent["token"])
        pos = ent["end"]
    parts.append(text[pos:])
    return "".join(parts), spans


def restore_vault(text: str, vault, *, lenient: bool = True) -> tuple[str, int, list[str]]:
    """Replace vault tokens with original values. Unknown tokens are left untouched and reported."""
    if not text or "_" not in text:
        return text, 0, []
    count = 0
    unresolved: set[str] = set()

    def _sub(m: re.Match) -> str:
        nonlocal count
        value = vault.lookup_core(m.group(1))
        if value is None:
            unresolved.add(m.group(0).strip())
            return m.group(0)
        count += 1
        return value

    out = VAULT_BRACKET_RE.sub(_sub, text)
    if lenient:
        out = VAULT_BARE_RE.sub(lambda m: _sub(m) if vault.lookup_core(m.group(1)) is not None else m.group(0), out)
    return out, count, sorted(unresolved)
