"""Error types. Every error maps to a JSON payload and an exit code."""

from __future__ import annotations


class PiiError(Exception):
    exit_code = 1

    def __init__(self, message: str, *, extra: dict | None = None):
        super().__init__(message)
        self.message = message
        self.extra = extra or {}

    def to_dict(self) -> dict:
        return {"error": self.message, **self.extra}


class BlockedError(PiiError):
    """Presidio is unavailable. Callers must not process the data unprotected."""

    exit_code = 2

    def to_dict(self) -> dict:
        return {
            "error": "BLOCKED: Presidio is not healthy.",
            "message": "Customer data cannot be processed unprotected.",
            "detail": self.message,
            **self.extra,
        }
