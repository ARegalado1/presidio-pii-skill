"""Install helpers: Hermes plugin copy and login autostart for the gateway service."""

from __future__ import annotations

import json
import os
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path

from . import __version__
from .config import data_dir
from .errors import PiiError

PLUGIN_NAME = "presidio-pii"
PLUGIN_SRC = Path(__file__).with_name("hermes_plugin")
RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
RUN_VALUE = "presidio-pii-gateway"
LAUNCHD_LABEL = "com.presidio-pii.gateway"


# ---------------------------------------------------------------------------- service command
def gateway_command() -> list[str]:
    """Absolute command that starts the gateway without a console window."""
    scripts = Path(sys.executable).parent
    names = ["presidio-pii-gateway.exe", "presidio-pii-gateway"] if os.name == "nt" else ["presidio-pii-gateway"]
    for folder in (scripts, scripts / "Scripts", scripts / "bin"):
        for name in names:
            if (folder / name).is_file():
                return [str(folder / name)]
    exe = Path(sys.executable)
    pythonw = exe.with_name("pythonw.exe")
    return [str(pythonw if pythonw.is_file() else exe), "-c", "from presidio_pii.cli import gateway_main; gateway_main()"]


# ---------------------------------------------------------------------------- Hermes plugin
def hermes_home(explicit: str | None = None) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    if os.environ.get("HERMES_HOME"):
        return Path(os.environ["HERMES_HOME"]).expanduser()
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "hermes"
    return Path.home() / ".hermes"


def _plugin_dir(home: str | None, profile: str) -> Path:
    root = hermes_home(home)
    if not root.is_dir():
        raise PiiError(f"Hermes home not found: {root}")
    base = root if profile in ("", "default") else root / "profiles" / profile
    if not base.is_dir():
        raise PiiError(f"Hermes profile '{profile}' not found under {root}")
    return base / "plugins" / PLUGIN_NAME


def hermes_install(home: str | None = None, profile: str = "default") -> dict:
    dest = _plugin_dir(home, profile)
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(PLUGIN_SRC / "plugin.yaml", dest / "plugin.yaml")
    shutil.copy2(PLUGIN_SRC / "__init__.py", dest / "__init__.py")
    shutil.copy2(Path(__file__).with_name("payload.py"), dest / "_payload.py")
    (dest / "service.json").write_text(json.dumps({"command": gateway_command(), "version": __version__}, indent=2),
                                       encoding="utf-8")
    cache = dest / "__pycache__"
    if cache.is_dir():
        shutil.rmtree(cache, ignore_errors=True)
    enable = f"hermes{'' if profile in ('', 'default') else f' -p {profile}'} plugins enable {PLUGIN_NAME}"
    return {"installed": str(dest), "version": __version__, "service_command": gateway_command(),
            "next": f"Enable it with: {enable}  (then restart Hermes / the gateway)"}


def hermes_uninstall(home: str | None = None, profile: str = "default") -> dict:
    dest = _plugin_dir(home, profile)
    existed = dest.is_dir()
    if existed:
        shutil.rmtree(dest)
    return {"removed": str(dest) if existed else None,
            "note": "Also remove presidio-pii from plugins.enabled in that profile's config.yaml."}


def hermes_status(home: str | None = None, profile: str = "default") -> dict:
    dest = _plugin_dir(home, profile)
    info: dict = {"plugin_dir": str(dest), "installed": (dest / "__init__.py").is_file()}
    if info["installed"]:
        try:
            info["service"] = json.loads((dest / "service.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            info["service"] = None
    from .web import gateway_running

    info["gateway_running"] = gateway_running(5002)
    return info


# ---------------------------------------------------------------------------- autostart
def _launch_agent_path() -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"{LAUNCHD_LABEL}.plist"


def _systemd_path() -> Path:
    return Path.home() / ".config" / "systemd" / "user" / "presidio-pii-gateway.service"


def autostart_enable() -> dict:
    cmd = gateway_command()
    if os.name == "nt":
        import winreg

        line = subprocess.list2cmdline(cmd)
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_SET_VALUE) as key:
            winreg.SetValueEx(key, RUN_VALUE, 0, winreg.REG_SZ, line)
        return {"autostart": "enabled", "method": f"HKCU\\{RUN_KEY}\\{RUN_VALUE}", "command": line}
    if sys.platform == "darwin":
        path = _launch_agent_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        log = str(data_dir() / "gateway.launchd.log")
        with open(path, "wb") as fh:
            plistlib.dump({"Label": LAUNCHD_LABEL, "ProgramArguments": cmd, "RunAtLoad": True, "KeepAlive": True,
                           "StandardOutPath": log, "StandardErrorPath": log}, fh)
        uid = os.getuid()
        subprocess.run(["launchctl", "bootout", f"gui/{uid}", str(path)], capture_output=True)
        res = subprocess.run(["launchctl", "bootstrap", f"gui/{uid}", str(path)], capture_output=True, text=True)
        return {"autostart": "enabled", "method": str(path), "launchctl": res.returncode}
    path = _systemd_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("[Unit]\nDescription=presidio-pii gateway\n\n[Service]\nExecStart="
                    + " ".join(f'"{c}"' for c in cmd) + "\nRestart=on-failure\n\n[Install]\nWantedBy=default.target\n",
                    encoding="utf-8")
    res = subprocess.run(["systemctl", "--user", "enable", "--now", "presidio-pii-gateway.service"],
                         capture_output=True, text=True)
    return {"autostart": "enabled", "method": str(path), "systemctl": res.returncode}


def autostart_disable() -> dict:
    if os.name == "nt":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_SET_VALUE) as key:
                winreg.DeleteValue(key, RUN_VALUE)
            return {"autostart": "disabled"}
        except FileNotFoundError:
            return {"autostart": "was not enabled"}
    if sys.platform == "darwin":
        path = _launch_agent_path()
        subprocess.run(["launchctl", "bootout", f"gui/{os.getuid()}", str(path)], capture_output=True)
        path.unlink(missing_ok=True)
        return {"autostart": "disabled"}
    subprocess.run(["systemctl", "--user", "disable", "--now", "presidio-pii-gateway.service"], capture_output=True)
    _systemd_path().unlink(missing_ok=True)
    return {"autostart": "disabled"}


def autostart_status() -> dict:
    from .web import gateway_running

    enabled, detail = False, None
    if os.name == "nt":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as key:
                detail, _ = winreg.QueryValueEx(key, RUN_VALUE)
                enabled = True
        except FileNotFoundError:
            pass
    elif sys.platform == "darwin":
        enabled, detail = _launch_agent_path().is_file(), str(_launch_agent_path())
    else:
        enabled, detail = _systemd_path().is_file(), str(_systemd_path())
    return {"autostart": "enabled" if enabled else "disabled", "detail": detail, "gateway_running": gateway_running(5002)}
