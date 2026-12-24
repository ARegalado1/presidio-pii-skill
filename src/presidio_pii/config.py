"""Configuration and filesystem locations."""

from __future__ import annotations

import copy
import json
import math
import os
import re
import sys
from pathlib import Path

_DEFAULT_FILE = Path(__file__).with_name("default_config.json")
PRESET_DIR = Path(__file__).with_name("presets")


def _is_windows() -> bool:
    return sys.platform.startswith("win")


def data_dir() -> Path:
    """Per-user private data directory (logs, mappings, gateway vault). PRESIDIO_PII_HOME overrides."""
    if os.environ.get("PRESIDIO_PII_HOME"):
        return Path(os.environ["PRESIDIO_PII_HOME"]).expanduser()
    if _is_windows():
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "presidio-pii"
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "presidio-pii"


def user_config_path() -> Path:
    if _is_windows():
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        return Path(base) / "presidio-pii" / "config.json"
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "presidio-pii" / "config.json"


def mapping_dir() -> Path:
    """Where reversible token mappings live. These files contain raw PII."""
    env = os.environ.get("PRESIDIO_MAPPING_DIR")
    if env:
        return Path(env).expanduser()
    legacy = Path.home() / ".openclaw" / "presidio" / "mappings"
    if not _is_windows() and legacy.is_dir():
        return legacy  # keep v1 OpenClaw installs working unchanged
    return data_dir() / "mappings"


def models_dir() -> Path:
    """Where downloaded detection models live. PRESIDIO_PII_MODELS_DIR overrides."""
    env = os.environ.get("PRESIDIO_PII_MODELS_DIR")
    if env:
        return Path(env).expanduser()
    return data_dir() / "models"


ACCURACY_MODES = ("standard", "high")


def accuracy_mode(cfg: dict) -> str:
    """The configured accuracy mode: "standard" (Presidio only, default) or "high" (Presidio + GLiNER).
    A missing key means standard; an explicit null or any other value is an error."""
    if "accuracy" not in cfg:
        return "standard"
    value = cfg["accuracy"]
    mode = value.strip().lower() if isinstance(value, str) else None
    if mode not in ACCURACY_MODES:
        from .errors import PiiError

        raise PiiError(f"Unknown accuracy {value!r} (use standard or high)")
    return mode


_MERGED = "_merged"  # marks a gliner block that already contains the bundled defaults


def gliner_config(cfg: dict) -> dict:
    """The effective `gliner` block. load_config merges the bundled defaults once and marks the block;
    a hand-built block (no mark) is merged with the defaults here. Labels set to null stay removed."""
    block = cfg.get("gliner") or {}
    if block.get(_MERGED):
        return copy.deepcopy(block)
    with open(_DEFAULT_FILE, encoding="utf-8") as fh:
        base = {"gliner": json.load(fh).get("gliner", {})}
    return _merge(base, {"gliner": block})["gliner"]


_ENTITY_TYPE_RE = re.compile(r"[A-Z][A-Z0-9_]*")


def validate_gliner(g: dict) -> dict:
    """Raise PiiError unless threshold is a finite number in (0, 1), the window settings are integers
    with 0 < overlap_words < window_words, and labels map non-empty names to ENTITY_TYPE names."""
    from .errors import PiiError

    def _number(key):
        v = g.get(key)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise PiiError(f"gliner.{key} must be a number, got {v!r}")
        return v

    def _int(key):
        v = g.get(key)
        if isinstance(v, bool) or not isinstance(v, int):
            raise PiiError(f"gliner.{key} must be a whole number, got {v!r}")
        return v

    if not 0 < _number("threshold") < 1:  # 1 would silently disable GLiNER
        raise PiiError(f"gliner.threshold must be above 0 and below 1, got {g.get('threshold')!r}")
    window, overlap = _int("window_words"), _int("overlap_words")
    if not 0 < overlap < window:
        raise PiiError("gliner.overlap_words must be positive and smaller than gliner.window_words")
    labels = g.get("labels")
    if not isinstance(labels, dict) or not labels:
        raise PiiError("gliner.labels must be a non-empty map of label -> entity type")
    for label, etype in labels.items():
        if not isinstance(label, str) or not label.strip():
            raise PiiError(f"gliner.labels has an empty label: {label!r}")
        if not isinstance(etype, str) or not _ENTITY_TYPE_RE.fullmatch(etype):
            raise PiiError(f"gliner.labels[{label!r}] must be an entity type such as PERSON, got {etype!r}")
    return g


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if key == "gliner" and isinstance(value, dict):
            target = out.setdefault(key, {})
            for k, v in value.items():  # gliner.labels merges too; a null label removes it
                if k == "labels" and isinstance(v, dict):
                    labels = target.setdefault("labels", {})
                    for label, etype in v.items():
                        if etype is None:
                            labels.pop(label, None)
                        else:
                            labels[label] = etype
                elif not k.startswith("_"):
                    target[k] = copy.deepcopy(v)
        elif key in ("min_scores", "gateway") and isinstance(value, dict):
            target = out.setdefault(key, {})
            for k, v in value.items():  # gateway.upstreams merges too; other gateway keys replace
                if k == "upstreams" and isinstance(v, dict):
                    target.setdefault("upstreams", {}).update(copy.deepcopy(v))
                else:
                    target[k] = copy.deepcopy(v)
        elif key == "extra_recognizers":
            out.setdefault("recognizers", []).extend(value)
        elif key == "extra_allow_list":
            out.setdefault("allow_list", []).extend(value)
        elif key == "extra_blocked_entity_types":
            out.setdefault("blocked_entity_types", []).extend(value)
        elif key == "presets":
            out["presets"] = list(dict.fromkeys([*out.get("presets", []), *value]))
        elif key.startswith("_"):
            continue  # comments / metadata such as "_about"
        else:
            out[key] = copy.deepcopy(value)
    return out


def available_presets() -> list[str]:
    return sorted(p.stem for p in PRESET_DIR.glob("*.json"))


def _preset_path(name: str) -> Path:
    """A bundled preset name (e.g. "sea-cool") or a path to your own preset JSON file."""
    cand = Path(name).expanduser()
    if cand.suffix == ".json" and cand.is_file():
        return cand
    bundled = PRESET_DIR / f"{name}.json"
    if bundled.is_file():
        return bundled
    from .errors import PiiError

    raise PiiError(f"Unknown preset {name!r}. Bundled presets: {', '.join(available_presets()) or 'none'}; "
                   "or pass a path to a .json file.")


def load_config(path: str | os.PathLike | None = None, presets: list[str] | None = None) -> dict:
    """Default config, then the user config file, then $PRESIDIO_PII_CONFIG, then an explicit --config file,
    then presets (from any of those files' "presets" key, $PRESIDIO_PII_PRESET and --preset), then env vars."""
    with open(_DEFAULT_FILE, encoding="utf-8") as fh:
        cfg = json.load(fh)
    sources = [str(_DEFAULT_FILE)]

    candidates = [user_config_path()]
    env_cfg = os.environ.get("PRESIDIO_PII_CONFIG")
    if env_cfg:
        candidates.append(Path(env_cfg).expanduser())
    if path:
        candidates.append(Path(path).expanduser())

    for cand in candidates:
        if cand.is_file():
            with open(cand, encoding="utf-8") as fh:
                data = json.load(fh)
            # Accept the v1 recognizers.json shape directly.
            if "ad_hoc_recognizers" in data and "recognizers" not in data:
                data = {"recognizers": data.pop("ad_hoc_recognizers"), **data}
            cfg = _merge(cfg, data)
            sources.append(str(cand))

    wanted = list(cfg.get("presets") or [])
    wanted += [p.strip() for p in os.environ.get("PRESIDIO_PII_PRESET", "").split(",") if p.strip()]
    wanted += list(presets or [])
    applied = []
    for name in dict.fromkeys(wanted):
        ppath = _preset_path(name)
        with open(ppath, encoding="utf-8") as fh:
            data = json.load(fh)
        data.pop("presets", None)  # presets do not chain
        cfg = _merge(cfg, data)
        sources.append(str(ppath))
        applied.append(name)
    cfg["presets"] = applied

    if os.environ.get("PRESIDIO_ANALYZER_URL"):
        cfg["analyzer_url"] = os.environ["PRESIDIO_ANALYZER_URL"]
    if os.environ.get("PRESIDIO_ANONYMIZER_URL"):
        cfg["anonymizer_url"] = os.environ["PRESIDIO_ANONYMIZER_URL"]
    if os.environ.get("PRESIDIO_PII_BACKEND"):
        cfg["backend"] = os.environ["PRESIDIO_PII_BACKEND"]
    if os.environ.get("PRESIDIO_PII_MODEL"):
        cfg["spacy_model"] = os.environ["PRESIDIO_PII_MODEL"]
    if os.environ.get("PRESIDIO_PII_ACCURACY"):
        cfg["accuracy"] = os.environ["PRESIDIO_PII_ACCURACY"]
    cfg["accuracy"] = accuracy_mode(cfg)  # raises PiiError on anything but standard/high (null too)
    # cfg started from the bundled defaults, so its gliner block is already merged: mark it, never re-merge
    # (re-merging would bring back labels the user removed with null).
    block = cfg.get("gliner") if isinstance(cfg.get("gliner"), dict) else gliner_config({})
    cfg["gliner"] = {**block, _MERGED: True}
    if cfg["accuracy"] == "high":
        validate_gliner(cfg["gliner"])

    cfg["_sources"] = sources
    return cfg
