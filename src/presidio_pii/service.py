"""Gateway scrubbing service: one warm engine, one token vault, shared by every client.

Clients (the Hermes plugin, the LLM proxy, OpenClaw, scripts) call:
  POST /v2/scrub    {"texts": [...]}                    -> {"texts": [...], "entities": n}
  POST /v2/restore  {"texts": [...], "json_escape": b}  -> {"texts": [...], "replacements": n, "unresolved": [...]}
  GET  /v2/status                                       -> engine/vault status
Scrub failures raise BlockedError (HTTP 503): callers must withhold the data, never send it raw.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import threading
from collections import OrderedDict

from . import __version__
from .config import accuracy_mode, data_dir
from .core import restore_vault, scrub_text_vault
from .errors import PiiError
from .vault import Vault

MAX_TEXTS = 5000
CACHE_ENTRIES = 200_000
SEGMENT_MAX = 4000
SWEEP_MIN = 3
_PARA_RE = re.compile(r"(\n[ \t]*\n\s*)")


def segments(text: str) -> list[str]:
    """Split on blank lines (keeping separators) so paragraphs cache independently: a compression
    request that re-joins earlier messages then mostly hits the cache. Long paragraphs split on lines."""
    out: list[str] = []
    for i, part in enumerate(_PARA_RE.split(text)):
        if i % 2 == 1 or len(part) <= SEGMENT_MAX:
            if part:
                out.append(part)
            continue
        buf = ""
        for line in part.splitlines(keepends=True):
            if buf and len(buf) + len(line) > SEGMENT_MAX:
                out.append(buf)
                buf = ""
            buf += line
        if buf:
            out.append(buf)
    return out


def gateway_config(cfg: dict) -> dict:
    """Effective detection config for gateway mode (adds gateway.skip_entity_types to the blocked list)."""
    gcfg = copy.deepcopy(cfg)
    gw = cfg.get("gateway") or {}
    skip = list(gw.get("skip_entity_types") or [])
    gcfg["blocked_entity_types"] = sorted(set(gcfg.get("blocked_entity_types") or []) | set(skip))
    if gw.get("allow_list"):
        gcfg["allow_list"] = list(gcfg.get("allow_list") or []) + list(gw["allow_list"])
    return gcfg


def default_vault(cfg: dict) -> Vault:
    gw = cfg.get("gateway") or {}
    return Vault(data_dir() / "gateway" / "vault.json", ttl_days=gw.get("vault_ttl_days", 90))


class Scrubber:
    def __init__(self, cfg: dict, engine_getter, vault: Vault | None = None):
        self.cfg = gateway_config(cfg)
        self._engine_getter = engine_getter
        self.vault = vault if vault is not None else default_vault(cfg)
        self._cache: OrderedDict[str, tuple[str, tuple]] = OrderedDict()
        self._cache_lock = threading.Lock()
        self.stats = {"scrub_calls": 0, "texts": 0, "cache_hits": 0, "entities": 0, "restores": 0}

    @staticmethod
    def _key(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()

    def _scrub_segment(self, seg: str, engine_box: list) -> tuple[str, tuple, int]:
        key = self._key(seg)
        with self._cache_lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
        if hit is not None:
            # Served even while the engine is down: the cached value is already scrubbed. Uncached text
            # still goes to the engine below and is blocked (BlockedError) if it is unavailable.
            self.stats["cache_hits"] += 1
            return hit[0], hit[1], 0
        if not engine_box:
            engine_box.append(self._engine_getter())  # raises BlockedError when unavailable
        scrubbed, spans = scrub_text_vault(seg, engine_box[0], self.cfg, self.vault)
        pairs = tuple(sorted({(seg[e["start"]:e["end"]], e["token"]) for e in spans}))
        with self._cache_lock:
            self._cache[key] = (scrubbed, pairs)
            while len(self._cache) > CACHE_ENTRIES:
                self._cache.popitem(last=False)
        return scrubbed, pairs, len(spans)

    def scrub_text(self, text: str, engine_box: list | None = None) -> tuple[str, int]:
        engine_box = [] if engine_box is None else engine_box
        parts, pairs, found = [], {}, 0
        for seg in segments(text):
            out, seg_pairs, n = self._scrub_segment(seg, engine_box)
            parts.append(out)
            pairs.update(seg_pairs)
            found += n
        if len(parts) > 1 and pairs:  # a value detected in one paragraph is replaced in all of them
            values = sorted((v for v in pairs if len(v) >= SWEEP_MIN and v.strip()), key=len, reverse=True)
            if values:
                rx = re.compile("|".join(rf"(?<!\w){re.escape(v)}(?!\w)" for v in values))
                swept = [rx.sub(lambda m: pairs[m.group(0)], part) for part in parts]
                found += sum(a != b for a, b in zip(parts, swept))
                parts = swept
        return "".join(parts), found

    def scrub_texts(self, texts: list[str]) -> tuple[list[str], int]:
        if not isinstance(texts, list) or len(texts) > MAX_TEXTS or not all(isinstance(t, str) for t in texts):
            raise PiiError(f"texts must be a list of at most {MAX_TEXTS} strings")
        out: list[str] = []
        found = 0
        engine_box: list = []
        for text in texts:
            scrubbed, n = self.scrub_text(text, engine_box)
            out.append(scrubbed)
            found += n
        if found:
            self.vault.save()
        self.stats["scrub_calls"] += 1
        self.stats["texts"] += len(texts)
        self.stats["entities"] += found
        return out, found

    def restore_texts(self, texts: list[str], *, json_escape: bool = False) -> tuple[list[str], int, list[str]]:
        if not isinstance(texts, list) or len(texts) > MAX_TEXTS or not all(isinstance(t, str) for t in texts):
            raise PiiError(f"texts must be a list of at most {MAX_TEXTS} strings")
        out, total, unresolved = [], 0, set()
        lookup = self.vault.lookup_core
        if json_escape:  # values land inside a JSON string literal (streamed tool-call arguments)
            class _Esc:
                def lookup_core(_, core):
                    v = lookup(core)
                    return None if v is None else json.dumps(v, ensure_ascii=False)[1:-1]
            vault = _Esc()
        else:
            vault = self.vault
        for text in texts:
            restored, n, missing = restore_vault(text, vault)
            out.append(restored)
            total += n
            unresolved.update(missing)
        self.stats["restores"] += total
        return out, total, sorted(unresolved)

    def status(self) -> dict:
        return {"app": "presidio-pii", "version": __version__, "accuracy": accuracy_mode(self.cfg),
                "vault_entries": len(self.vault),
                "skip_entity_types": (self.cfg.get("gateway") or {}).get("skip_entity_types", []),
                **self.stats}
