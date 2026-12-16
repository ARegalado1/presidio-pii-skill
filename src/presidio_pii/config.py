"""Configuration and filesystem locations."""

from __future__ import annotations

import copy
import json
import os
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


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if key in ("min_scores", "gateway") and isinstance(value, dict):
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

    cfg["_sources"] = sources
    return cfg
