"""Detection backends.

local: Presidio AnalyzerEngine in this process (no Docker).
http:  a Presidio REST analyzer (the v1 Docker containers, or `presidio-pii serve`).
auto:  use a reachable REST analyzer if one is already running, else local.

Every failure surfaces as BlockedError so callers fail closed.
"""

from __future__ import annotations

import json
import logging
import threading
import urllib.error
import urllib.request
import warnings

from .errors import BlockedError


def _quiet_libraries() -> None:
    warnings.filterwarnings("ignore")
    for name in ("presidio-analyzer", "presidio_analyzer", "presidio-anonymizer", "spacy"):
        logging.getLogger(name).setLevel(logging.ERROR)


def recognizer_from_dict(spec: dict):
    from presidio_analyzer import Pattern, PatternRecognizer

    return PatternRecognizer(
        supported_entity=spec["supported_entity"],
        name=spec.get("name"),
        supported_language=spec.get("supported_language", "en"),
        patterns=[Pattern(p.get("name", "pattern"), p["regex"], float(p.get("score", 0.5))) for p in spec.get("patterns", [])] or None,
        deny_list=spec.get("deny_list"),
        context=spec.get("context"),
    )


class LocalEngine:
    name = "local"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._analyzer = None
        self._lock = threading.Lock()
        self.registered_names: set[str] = set()

    def load(self):
        if self._analyzer is not None:
            return self._analyzer
        with self._lock:
            if self._analyzer is not None:
                return self._analyzer
            _quiet_libraries()
            try:
                from presidio_analyzer import AnalyzerEngine
                from presidio_analyzer.nlp_engine import NlpEngineProvider

                lang = self.cfg.get("language", "en")
                provider = NlpEngineProvider(nlp_configuration={
                    "nlp_engine_name": "spacy",
                    "models": [{"lang_code": lang, "model_name": self.cfg.get("spacy_model", "en_core_web_lg")}],
                })
                analyzer = AnalyzerEngine(nlp_engine=provider.create_engine(), supported_languages=[lang])
                for spec in self.cfg.get("recognizers", []):
                    analyzer.registry.add_recognizer(recognizer_from_dict(spec))
                    if spec.get("name"):
                        self.registered_names.add(spec["name"])
            except Exception as exc:  # missing model, broken install, etc.
                raise BlockedError(f"Local Presidio engine failed to load: {exc.__class__.__name__}: {exc}",
                                   extra={"analyzer": "DOWN", "anonymizer": "DOWN", "backend": self.name}) from exc
            self._analyzer = analyzer
            return analyzer

    def analyze(self, text: str, ad_hoc: list | None = None) -> list[dict]:
        analyzer = self.load()
        extra = [recognizer_from_dict(s) for s in (ad_hoc or []) if s.get("name") not in self.registered_names]
        try:
            with self._lock:  # spaCy pipelines are not guaranteed thread-safe
                results = analyzer.analyze(text=text, language=self.cfg.get("language", "en"),
                                           ad_hoc_recognizers=extra or None)
        except Exception as exc:
            raise BlockedError(f"Presidio analysis failed: {exc}", extra={"backend": self.name}) from exc
        return [{"entity_type": r.entity_type, "start": r.start, "end": r.end, "score": float(r.score)} for r in results]

    def health(self) -> dict:
        self.analyze("Health check for John Smith at 305-555-0100.")
        return {"status": "healthy", "backend": self.name, "analyzer": "up", "anonymizer": "built-in",
                "model": self.cfg.get("spacy_model")}

    def describe(self) -> str:
        return f"local ({self.cfg.get('spacy_model')})"


class HttpEngine:
    name = "http"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.analyzer_url = cfg.get("analyzer_url", "http://127.0.0.1:5002").rstrip("/")
        self.anonymizer_url = cfg.get("anonymizer_url", "http://127.0.0.1:5001").rstrip("/")

    def _post(self, url: str, data: dict, timeout: float = 30):
        req = urllib.request.Request(url, data=json.dumps(data).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def reachable(self, timeout: float = 0.6) -> bool:
        try:
            with urllib.request.urlopen(f"{self.analyzer_url}/health", timeout=timeout) as resp:
                return resp.status == 200
        except Exception:
            return False

    def analyze(self, text: str, ad_hoc: list | None = None) -> list[dict]:
        payload = {"text": text, "language": self.cfg.get("language", "en")}
        recognizers = list(self.cfg.get("recognizers", [])) + list(ad_hoc or [])
        if recognizers:
            payload["ad_hoc_recognizers"] = recognizers
        try:
            results = self._post(f"{self.analyzer_url}/analyze", payload)
        except Exception as exc:
            raise BlockedError(f"Presidio analyzer at {self.analyzer_url} is not responding: {exc}",
                               extra={"analyzer": "DOWN", "backend": self.name}) from exc
        if not isinstance(results, list):
            raise BlockedError("Presidio analyzer returned an unexpected response", extra={"backend": self.name})
        return [{"entity_type": r["entity_type"], "start": int(r["start"]), "end": int(r["end"]),
                 "score": float(r.get("score", 0))} for r in results]

    def health(self) -> dict:
        a_ok = b_ok = True
        try:
            self._post(f"{self.analyzer_url}/analyze", {"text": "health check", "language": "en"}, timeout=5)
        except Exception:
            a_ok = False
        try:
            self._post(f"{self.anonymizer_url}/anonymize", {"text": "h", "anonymizers": {"DEFAULT": {"type": "replace", "new_value": "x"}},
                                                             "analyzer_results": []}, timeout=5)
        except Exception:
            b_ok = False
        # Scrubbing only needs the analyzer (tokens are applied locally); the anonymizer is informational.
        status = {"status": "healthy" if a_ok else "unhealthy", "backend": self.name,
                  "analyzer": "up" if a_ok else "DOWN", "anonymizer": "up" if b_ok else "not running (not needed)",
                  "analyzer_url": self.analyzer_url}
        if not a_ok:
            raise BlockedError("BLOCKED: Presidio is not healthy.", extra=status)
        return status

    def describe(self) -> str:
        return f"http ({self.analyzer_url})"


def make_engine(cfg: dict, backend: str | None = None):
    choice = (backend or cfg.get("backend") or "auto").lower()
    if choice == "local":
        return LocalEngine(cfg)
    if choice == "http":
        return HttpEngine(cfg)
    if choice != "auto":
        raise ValueError(f"Unknown backend '{choice}' (use auto, local or http)")
    http = HttpEngine(cfg)
    if http.reachable():
        return http
    return LocalEngine(cfg)
