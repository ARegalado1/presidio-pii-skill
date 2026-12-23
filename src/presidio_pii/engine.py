"""Detection backends.

local: Presidio AnalyzerEngine in this process (no Docker).
http:  a Presidio REST analyzer (the v1 Docker containers, or `presidio-pii serve`).
auto:  use a reachable REST analyzer if one is already running, else local.

accuracy "high" adds GLiNER (optional extra `accurate`) next to Presidio in the local engine; the http
backend then only talks to a server that reports high accuracy, so nothing silently downgrades.

Every failure surfaces as BlockedError so callers fail closed.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import threading
import time
import urllib.error
import urllib.request
import warnings
from pathlib import Path

from .config import accuracy_mode, gliner_config, models_dir, validate_gliner
from .errors import BlockedError, PiiError

ACCURACY_HEADER = "X-Presidio-PII-Accuracy"
EXTRA_HINT = ('High accuracy needs the optional extra: pip install '
              '"presidio-pii[accurate] @ git+https://github.com/ARegalado1/presidio-pii-skill"')
DOWNLOAD_HINT = "Run `presidio-pii models download` first."


def _quiet_libraries() -> None:
    warnings.filterwarnings("ignore")
    for name in ("presidio-analyzer", "presidio_analyzer", "presidio-anonymizer", "spacy", "gliner", "transformers"):
        logging.getLogger(name).setLevel(logging.ERROR)
    logging.getLogger("tldextract").setLevel(logging.CRITICAL)


def _offline_suffix_list() -> None:
    """Presidio's email recognizer calls tldextract, which by default downloads the public suffix list
    (publicsuffix.org, raw.githubusercontent.com). Use the snapshot bundled with tldextract instead."""
    try:
        import tldextract.tldextract as tld
    except ImportError:
        return
    if not getattr(tld.TLD_EXTRACTOR, "_presidio_pii_offline", False):
        extractor = tld.TLDExtract(suffix_list_urls=(), cache_dir=None, fallback_to_snapshot=True)
        extractor._presidio_pii_offline = True
        tld.TLD_EXTRACTOR = extractor


def _require_spacy_model(name: str) -> None:
    """Presidio downloads a missing spaCy model on its own; never let it reach the network."""
    import spacy.util

    if not (spacy.util.is_package(name) or Path(name).exists()):
        raise BlockedError(f"spaCy model {name!r} is not installed. Install it with: python -m spacy download {name}",
                           extra={"analyzer": "DOWN", "anonymizer": "DOWN", "backend": "local"})


def _safe_error(exc: Exception) -> str:
    """Exception class plus diagnostics that cannot contain user text (messages can quote input)."""
    detail = exc.__class__.__name__
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        detail += f" (HTTP {code})"
    elif isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, BaseException):
        detail += f" ({exc.reason.__class__.__name__})"
    return detail


# ---------------------------------------------------------------------------
# GLiNER (high accuracy). Models live in a self-contained bundle under models_dir():
#   <models_dir>/gliner/<org>--<name>@<rev12>/
#     model.safetensors   weights (converted from the pinned .bin with torch.load(weights_only=True))
#     encoder/            pinned tokenizer + config of the backbone (e.g. microsoft/mdeberta-v3-base)
#     gliner_config.json  the pinned config, model_name pointed at ./encoder
#     manifest.json       pins and file sizes
# Loading reads only that directory (local_files_only), so it works with no network.
# ---------------------------------------------------------------------------

_REPO_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")
_SHA_RE = re.compile(r"[0-9a-f]{40}")
_WORD_RE = re.compile(r"\w+(?:[-_]\w+)*|\S")  # GLiNER's default word splitter
_ENCODER_FILES = {"config.json", "tokenizer_config.json", "tokenizer.json", "spm.model", "sentencepiece.bpe.model",
                  "special_tokens_map.json", "added_tokens.json", "vocab.txt", "vocab.json", "merges.txt"}
PIECE_CHARS = 64          # longest unbroken run a window may not cut inside
FALLBACK_MAX_CHARS = 1000  # window cap when the model exposes no tokenizer to measure with
BATCH_SIZE = 8
# Positive control, run once at load with the BUNDLED labels (custom labels may not cover it) and the
# configured threshold: if the model finds nothing here, it is broken or the threshold disables it.
CONTROL_SAMPLE = "Please call John Smith at 305-555-0100 or email john.smith@example.com."


def _pins(g: dict) -> tuple[str, str, str, str]:
    model, rev = str(g.get("model") or ""), str(g.get("revision") or "")
    enc, enc_rev = str(g.get("encoder") or ""), str(g.get("encoder_revision") or "")
    for repo in (model, enc):
        if not _REPO_RE.fullmatch(repo):
            raise PiiError(f"gliner: {repo!r} is not a Hugging Face repo id (org/name)")
    for sha in (rev, enc_rev):
        if not _SHA_RE.fullmatch(sha):
            raise PiiError(f"gliner: revision {sha!r} must be a full 40-character commit hash (pinned)")
    return model, rev, enc, enc_rev


def gliner_bundle_dir(cfg: dict) -> Path:
    model, rev, _, _ = _pins(gliner_config(cfg))
    return models_dir() / "gliner" / f"{model.replace('/', '--')}@{rev[:12]}"


def _bundle_ok(bundle: Path, pins: tuple) -> bool:
    try:
        with open(bundle / "manifest.json", encoding="utf-8") as fh:
            man = json.load(fh)
    except (OSError, ValueError):
        return False
    if (man.get("model"), man.get("revision"), man.get("encoder"), man.get("encoder_revision")) != pins:
        return False
    if (bundle / "pytorch_model.bin").exists():
        return False  # never leave a pickle where a loader could pick it up
    files = man.get("files") or {}
    if "model.safetensors" not in files or "encoder/config.json" not in files:
        return False
    for rel, size in files.items():
        p = bundle / rel
        if not p.is_file() or p.stat().st_size != size:
            return False
    return True


def _write_runtime_config(bundle: Path) -> None:
    """gliner_config.json = the pinned config with model_name pointing at the bundled encoder."""
    with open(bundle / "gliner_config.source.json", encoding="utf-8") as fh:
        conf = json.load(fh)
    conf["model_name"] = str((bundle / "encoder").resolve())
    target = bundle / "gliner_config.json"
    try:
        with open(target, encoding="utf-8") as fh:
            if json.load(fh) == conf:
                return
    except (OSError, ValueError):
        pass
    with open(target, "w", encoding="utf-8") as fh:
        json.dump(conf, fh, indent=2)


def _save_safetensors(state: dict, path: Path) -> None:
    import torch
    from safetensors.torch import save_file

    out, seen = {}, set()
    for key, value in state.items():
        if not torch.is_tensor(value):
            raise PiiError(f"Unexpected non-tensor entry {key!r} in model weights")
        value = value.contiguous()
        ptr = value.untyped_storage().data_ptr()
        if ptr in seen:  # safetensors refuses shared storage
            value = value.clone()
        seen.add(ptr)
        out[key] = value
    save_file(out, str(path), metadata={"format": "pt"})


def download_models(cfg: dict) -> dict:
    """Fetch the pinned GLiNER model and its encoder's tokenizer/config into the local bundle.
    Idempotent. Raises BlockedError if the extra is missing or the download fails."""
    g = gliner_config(cfg)
    pins = _pins(g)
    model, rev, enc, enc_rev = pins
    bundle = gliner_bundle_dir(cfg)
    info = {"model": model, "revision": rev, "encoder": enc, "encoder_revision": enc_rev, "path": str(bundle)}
    if _bundle_ok(bundle, pins):
        return {"status": "present", **info}
    try:
        import torch
        from huggingface_hub import hf_hub_download, list_repo_files
        import safetensors  # noqa: F401
    except ImportError as exc:
        raise BlockedError(f"{EXTRA_HINT} ({exc.name} is missing)") from exc

    work = bundle.with_name(bundle.name + ".partial")
    shutil.rmtree(work, ignore_errors=True)
    try:
        src = work / "_src"
        repo_files = set(list_repo_files(model, revision=rev))
        with open(hf_hub_download(model, "gliner_config.json", revision=rev, local_dir=src), encoding="utf-8") as fh:
            conf = json.load(fh)
        if conf.get("model_name") != enc:
            raise PiiError(f"{model} uses encoder {conf.get('model_name')!r}; set gliner.encoder and "
                           "gliner.encoder_revision to match it")
        if "model.safetensors" in repo_files:
            shutil.move(hf_hub_download(model, "model.safetensors", revision=rev, local_dir=src),
                        work / "model.safetensors")
        elif "pytorch_model.bin" in repo_files:
            weights = hf_hub_download(model, "pytorch_model.bin", revision=rev, local_dir=src)
            state = torch.load(weights, map_location="cpu", weights_only=True)  # tensors only, no pickled code
            _save_safetensors(state, work / "model.safetensors")
            del state
        else:
            raise PiiError(f"{model}@{rev[:12]} has no model.safetensors or pytorch_model.bin")
        enc_files = sorted(set(list_repo_files(enc, revision=enc_rev)) & _ENCODER_FILES)
        if "config.json" not in enc_files:
            raise PiiError(f"{enc}@{enc_rev[:12]} has no config.json")
        for name in enc_files:
            hf_hub_download(enc, name, revision=enc_rev, local_dir=work / "encoder")
        shutil.rmtree(src)
        shutil.rmtree(work / "encoder" / ".cache", ignore_errors=True)
        with open(work / "gliner_config.source.json", "w", encoding="utf-8") as fh:
            json.dump(conf, fh, indent=2)
        files = {p.relative_to(work).as_posix(): p.stat().st_size for p in work.rglob("*") if p.is_file()}
        with open(work / "manifest.json", "w", encoding="utf-8") as fh:
            json.dump({"model": model, "revision": rev, "encoder": enc, "encoder_revision": enc_rev,
                       "created": int(time.time()), "files": files}, fh, indent=2)
        if bundle.exists():
            shutil.rmtree(bundle)
        os.replace(work, bundle)
        _write_runtime_config(bundle)
    except PiiError:
        shutil.rmtree(work, ignore_errors=True)
        raise
    except Exception as exc:
        shutil.rmtree(work, ignore_errors=True)
        raise BlockedError(f"Model download failed: {exc.__class__.__name__}: {exc}") from exc
    return {"status": "downloaded", **info, "bytes": sum(files.values())}


def plan_windows(text: str, fits, max_words: int, overlap_words: int) -> list[tuple[int, int]]:
    """Cover text with overlapping windows the model can read whole (GLiNER truncates silently).
    Windows end on word boundaries (or every PIECE_CHARS inside an unbroken run); any run of at most
    overlap_words words lies entirely inside one window, unless fits() forced a window smaller than that."""
    pieces = []
    for m in _WORD_RE.finditer(text):
        a, b = m.span()
        while b - a > PIECE_CHARS:
            pieces.append((a, a + PIECE_CHARS))
            a += PIECE_CHARS
        pieces.append((a, b))
    windows: list[tuple[int, int]] = []
    i, n = 0, len(pieces)
    while i < n:
        j = min(n, i + max_words)
        while j > i + 1 and not fits(text[pieces[i][0]:pieces[j - 1][1]]):
            j = i + max(1, (j - i) * 3 // 4)
        windows.append((pieces[i][0], pieces[j - 1][1]))
        if j >= n:
            break
        i = max(i + 1, j - min(overlap_words, (j - i) // 2))
    return windows


class GlinerDetector:
    """GLiNER zero-shot NER over overlapping windows; results carry detector="gliner"."""

    def __init__(self, cfg: dict, model=None):
        self.g = validate_gliner(gliner_config(cfg))
        self.labels = dict(self.g["labels"])
        self.threshold = float(self.g["threshold"])
        self.window_words = self.g["window_words"]
        self.overlap_words = self.g["overlap_words"]
        self.cfg = cfg
        self._model = model  # a model passed in (tests) is used as is; the self-test runs on real loads
        self._fits = None
        self._lock = threading.Lock()

    def describe(self) -> str:
        return f"{self.g.get('model')}@{str(self.g.get('revision'))[:12]}"

    def load(self):
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            pins = _pins(self.g)
            bundle = gliner_bundle_dir(self.cfg)
            down = {"analyzer": "DOWN", "backend": "local", "accuracy": "high"}
            if not _bundle_ok(bundle, pins):
                raise BlockedError(f"GLiNER model {self.describe()} is not downloaded. {DOWNLOAD_HINT}", extra=down)
            _quiet_libraries()
            try:
                from gliner import GLiNER
            except ImportError as exc:
                raise BlockedError(f"{EXTRA_HINT} ({exc.name} is missing)", extra=down) from exc
            _quiet_libraries()  # importing transformers resets its log level
            try:
                _write_runtime_config(bundle)
                # low_cpu_mem_usage: build on the meta device and assign the loaded tensors (no fp32
                # random-init copy), roughly halving peak memory while loading.
                model = GLiNER.from_pretrained(str(bundle), local_files_only=True, map_location="cpu",
                                               low_cpu_mem_usage=True)
                model.eval()
            except Exception as exc:
                raise BlockedError(f"GLiNER failed to load: {exc.__class__.__name__}: {exc}", extra=down) from exc
            self._control(model, down)
            self._model = model
            return model

    def _control(self, model, down: dict) -> None:
        labels = list(gliner_config({})["labels"])
        try:
            found = model.predict_entities(CONTROL_SAMPLE, labels, threshold=self.threshold, flat_ner=True)
        except Exception as exc:
            raise BlockedError(f"GLiNER self-test failed: {exc.__class__.__name__}", extra=down) from None
        if not found:
            raise BlockedError(f"GLiNER found nothing in its self-test at threshold {self.threshold}; high accuracy "
                               "would not work. Lower gliner.threshold or run `presidio-pii models download` again.",
                               extra=down)

    def _limits(self, model):
        """(max_words, fits) for this model: exact sub-word counting when the tokenizer is reachable."""
        if self._fits is not None:
            return self._fits
        max_len = getattr(getattr(model, "config", None), "max_len", None)
        max_words = min(self.window_words, int(max_len)) if max_len else self.window_words
        tok = getattr(getattr(model, "data_processor", None), "transformer_tokenizer", None)
        if tok is None or not callable(tok):
            def fits(chunk: str) -> bool:
                return len(chunk) <= FALLBACK_MAX_CHARS and len(_WORD_RE.findall(chunk)) <= max_words
        else:
            limit = int(getattr(tok, "model_max_length", 512) or 512)
            limit = limit if limit < 100_000 else 512
            prompt = [w for label in self.labels for w in ("<<ENT>>", label)] + ["<<SEP>>"]
            budget = limit - len(tok(prompt, is_split_into_words=True, add_special_tokens=False)["input_ids"]) - 8

            def fits(chunk: str) -> bool:
                words = _WORD_RE.findall(chunk)
                if len(words) > max_words:
                    return False
                return len(tok(words, is_split_into_words=True, truncation=False)["input_ids"]) <= budget
        self._fits = (max_words, fits)
        return self._fits

    def predict(self, text: str) -> list[dict]:
        model = self.load()
        labels = list(self.labels)
        try:
            with self._lock:  # torch inference is not shared between threads here
                max_words, fits = self._limits(model)
                windows = plan_windows(text, fits, max_words, self.overlap_words)
                chunks = [text[a:b] for a, b in windows]
                infer = getattr(model, "inference", None)
                if len(chunks) > 1 and callable(infer):  # batched: ~2x faster on CPU for long text
                    batches = infer(chunks, labels, threshold=self.threshold, flat_ner=True, batch_size=BATCH_SIZE)
                else:
                    batches = [model.predict_entities(c, labels, threshold=self.threshold, flat_ner=True)
                               for c in chunks]
                if len(batches) != len(windows):
                    raise RuntimeError("GLiNER returned a result count that does not match its input")
                found = [(a, b, ent) for (a, b), ents in zip(windows, batches) for ent in ents]
        except Exception as exc:  # never echo text: exception messages can quote input
            raise BlockedError(f"GLiNER analysis failed: {exc.__class__.__name__}",
                               extra={"backend": "local", "accuracy": "high"}) from None
        out = []
        for a, b, ent in found:
            etype = self.labels.get(ent.get("label"))
            start, end = int(ent["start"]) + a, int(ent["end"]) + a
            if not (a <= start < end <= b) or ("text" in ent and text[start:end] != ent["text"]):
                raise BlockedError("GLiNER returned offsets that do not map back to the input",
                                   extra={"backend": "local", "accuracy": "high"})
            if etype is None:
                continue
            out.append({"entity_type": etype, "start": start, "end": end, "score": float(ent["score"]),
                        "detector": "gliner"})
        return out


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

    def __init__(self, cfg: dict, gliner: GlinerDetector | None = None):
        self.cfg = cfg
        self.accuracy = accuracy_mode(cfg)
        if gliner is None and self.accuracy == "high":
            gliner = GlinerDetector(cfg)
        self.gliner = gliner if self.accuracy == "high" else None
        self._analyzer = None
        self._lock = threading.Lock()
        self.registered_names: set[str] = set()

    def load(self):
        analyzer = self._load_presidio()
        if self.gliner is not None:
            self.gliner.load()
        return analyzer

    def _load_presidio(self):
        if self._analyzer is not None:
            return self._analyzer
        with self._lock:
            if self._analyzer is not None:
                return self._analyzer
            _quiet_libraries()
            _offline_suffix_list()
            try:
                from presidio_analyzer import AnalyzerEngine
                from presidio_analyzer.nlp_engine import NlpEngineProvider

                lang = self.cfg.get("language", "en")
                _require_spacy_model(self.cfg.get("spacy_model", "en_core_web_lg"))
                provider = NlpEngineProvider(nlp_configuration={
                    "nlp_engine_name": "spacy",
                    "models": [{"lang_code": lang, "model_name": self.cfg.get("spacy_model", "en_core_web_lg")}],
                })
                analyzer = AnalyzerEngine(nlp_engine=provider.create_engine(), supported_languages=[lang])
                for spec in self.cfg.get("recognizers", []):
                    analyzer.registry.add_recognizer(recognizer_from_dict(spec))
                    if spec.get("name"):
                        self.registered_names.add(spec["name"])
            except BlockedError:
                raise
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
            raise BlockedError(f"Presidio analysis failed: {_safe_error(exc)}", extra={"backend": self.name}) from None
        out = [{"entity_type": r.entity_type, "start": r.start, "end": r.end, "score": float(r.score)} for r in results]
        if self.gliner is not None:
            out.extend(self.gliner.predict(text))
        return out

    HEALTH_SAMPLE = "Health check for John Smith at 305-555-0100."

    def health(self) -> dict:
        self.analyze(self.HEALTH_SAMPLE)  # in high accuracy, loading ran GLiNER's self-test
        status = {"status": "healthy", "backend": self.name, "analyzer": "up", "anonymizer": "built-in",
                  "model": self.cfg.get("spacy_model"), "accuracy": self.accuracy}
        if self.gliner is not None:
            status["gliner"] = self.gliner.describe()
        return status

    def describe(self) -> str:
        models = self.cfg.get("spacy_model")
        if self.gliner is not None:
            models = f"{models} + GLiNER {self.gliner.describe()}"
        return f"local ({models}; accuracy {self.accuracy})"


class HttpEngine:
    name = "http"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.analyzer_url = cfg.get("analyzer_url", "http://127.0.0.1:5002").rstrip("/")
        self.anonymizer_url = cfg.get("anonymizer_url", "http://127.0.0.1:5001").rstrip("/")
        self.accuracy = accuracy_mode(cfg)  # what we require of the server

    def _request(self, url: str, data: dict, timeout: float = 30) -> tuple:
        """POST JSON; returns (body, accuracy the server stamped on this very response)."""
        req = urllib.request.Request(url, data=json.dumps(data).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            seen = (resp.headers.get(ACCURACY_HEADER) or "standard").strip().lower()
            return json.loads(resp.read().decode("utf-8")), seen

    def _post(self, url: str, data: dict, timeout: float = 30):
        return self._request(url, data, timeout)[0]

    def server_accuracy(self, timeout: float = 1.5) -> str | None:
        """The server's accuracy from /health: "high", "standard" (incl. plain Presidio), or None if unreachable."""
        req = urllib.request.Request(f"{self.analyzer_url}/health", headers={"Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                header = resp.headers.get(ACCURACY_HEADER)
                body = resp.read(65536).decode("utf-8", "replace")
        except Exception:
            return None
        try:
            data = json.loads(body)
            value = data.get("accuracy") if isinstance(data, dict) else None
        except ValueError:
            value = None
        return str(value or header or "standard").strip().lower()

    def _mismatch_error(self, seen: str | None) -> BlockedError:
        return BlockedError(f"Analyzer at {self.analyzer_url} runs accuracy {seen or 'unknown (unreachable)'}, but "
                            f"{self.accuracy} was requested. Start it with accuracy={self.accuracy} or use the local backend.",
                            extra={"backend": self.name, "accuracy": self.accuracy, "server_accuracy": seen})

    def require_accuracy(self) -> None:
        """Raise BlockedError unless the server runs exactly the accuracy this config asks for
        (servers without the accuracy header, e.g. Docker Presidio, count as standard)."""
        seen = self.server_accuracy()
        if seen != self.accuracy:
            raise self._mismatch_error(seen)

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
            results, seen = self._request(f"{self.analyzer_url}/analyze", payload)
        except Exception as exc:
            raise BlockedError(f"Presidio analyzer at {self.analyzer_url} is not responding: {_safe_error(exc)}",
                               extra={"analyzer": "DOWN", "backend": self.name}) from None
        if seen != self.accuracy:  # checked on every response, not once
            raise self._mismatch_error(seen)
        if not isinstance(results, list):
            raise BlockedError("Presidio analyzer returned an unexpected response", extra={"backend": self.name})
        out = []
        try:
            for r in results:
                ent = {"entity_type": str(r["entity_type"]), "start": int(r["start"]), "end": int(r["end"]),
                       "score": float(r.get("score", 0))}
                if r.get("detector"):
                    ent["detector"] = str(r["detector"])
                out.append(ent)
        except Exception as exc:
            raise BlockedError(f"Presidio analyzer returned an unexpected response: {_safe_error(exc)}",
                               extra={"backend": self.name}) from None
        return out

    def health(self) -> dict:
        a_ok = b_ok = True
        seen = None
        try:
            _, seen = self._request(f"{self.analyzer_url}/analyze", {"text": "health check", "language": "en"}, timeout=5)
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
                  "analyzer_url": self.analyzer_url, "accuracy": seen}
        if not a_ok:
            raise BlockedError("BLOCKED: Presidio is not healthy.", extra=status)
        if seen != self.accuracy:
            raise self._mismatch_error(seen)
        return status

    def describe(self) -> str:
        return f"http ({self.analyzer_url}; accuracy {self.accuracy})"


def make_engine(cfg: dict, backend: str | None = None):
    """http is used only if the server reports the requested accuracy (no header = standard):
    on a mismatch `auto` falls back to local and explicit `http` raises BlockedError."""
    choice = (backend or cfg.get("backend") or "auto").lower()
    mode = accuracy_mode(cfg)
    if choice == "local":
        return LocalEngine(cfg)
    if choice == "http":
        http = HttpEngine(cfg)
        http.require_accuracy()
        return http
    if choice != "auto":
        raise ValueError(f"Unknown backend '{choice}' (use auto, local or http)")
    http = HttpEngine(cfg)
    if http.server_accuracy() == mode:
        return http
    return LocalEngine(cfg)
