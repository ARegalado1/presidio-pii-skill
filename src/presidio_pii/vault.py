"""Gateway-mode token vault.

Tokens are derived from a keyed hash of (entity type, value): the same value always gets the same
token across sessions, processes, context compression and subagents, and a token can never be
reassigned to a different value. The key never leaves this machine, so tokens can't be reversed
by guessing. The vault file maps token -> value so replies and tool calls can be restored.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from pathlib import Path

TOKEN_HEX = 8


class Vault:
    def __init__(self, path: str | os.PathLike, key_path: str | os.PathLike | None = None, ttl_days: float | None = 90):
        self.path = Path(path)
        self.key_path = Path(key_path) if key_path else self.path.with_name("vault.key")
        self.ttl = float(ttl_days) * 86400 if ttl_days else None
        self._lock = threading.RLock()
        self._entries: dict[str, dict] = {}
        self._dirty = False
        self._key = self._load_key()
        self._load()

    # ---- persistence -------------------------------------------------
    def _load_key(self) -> bytes:
        if self.key_path.is_file():
            return bytes.fromhex(self.key_path.read_text(encoding="ascii").strip())
        self.key_path.parent.mkdir(parents=True, exist_ok=True)
        key = secrets.token_bytes(32)
        fd = os.open(self.key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="ascii") as fh:
            fh.write(key.hex())
        return key

    def _read_file(self) -> dict:
        try:
            with open(self.path, encoding="utf-8") as fh:
                data = json.load(fh)
            return data.get("entries", {}) if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _load(self):
        with self._lock:
            self._entries = self._read_file()
            self._expire()

    def _expire(self):
        if not self.ttl:
            return
        cutoff = time.time() - self.ttl
        stale = [t for t, e in self._entries.items() if float(e.get("seen", 0)) < cutoff]
        for t in stale:
            del self._entries[t]
        if stale:
            self._dirty = True

    def save(self):
        """Merge with whatever another process wrote, then replace atomically."""
        with self._lock:
            if not self._dirty:
                return
            on_disk = self._read_file()
            for tok, entry in on_disk.items():
                mine = self._entries.get(tok)
                if mine is None or float(entry.get("seen", 0)) > float(mine.get("seen", 0)):
                    self._entries[tok] = entry
            self._expire()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump({"version": 1, "entries": self._entries}, fh, ensure_ascii=False)
            os.replace(tmp, self.path)
            self._dirty = False

    # ---- tokens ------------------------------------------------------
    def token_for(self, entity_type: str, value: str) -> str:
        digest = hmac.new(self._key, f"{entity_type}\x00{value}".encode("utf-8"), hashlib.sha256).hexdigest()
        token = f"[{entity_type}_{digest[:TOKEN_HEX]}]"
        now = int(time.time())
        with self._lock:
            entry = self._entries.get(token)
            if entry is None or entry.get("value") != value:
                self._entries[token] = {"value": value, "type": entity_type, "seen": now}
                self._dirty = True
            elif now - int(entry.get("seen", 0)) > 3600:
                entry["seen"] = now
                self._dirty = True
        return token

    def lookup_core(self, core: str) -> str | None:
        """core = token without brackets; type is case-insensitive."""
        head, _, tail = core.rpartition("_")
        key = f"[{head.upper()}_{tail.lower()}]"
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:  # a peer process (gateway vs desktop backend) may have added it
                entry = self._read_file().get(key)
                if entry is not None:
                    self._entries[key] = entry
            return entry.get("value") if entry else None

    def __len__(self):
        return len(self._entries)
