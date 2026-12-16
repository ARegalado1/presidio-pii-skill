"""End-to-end: a real Hermes process with the plugin enabled, talking to a fake model that records requests.

Usage: python run_hermes_e2e.py HERMES_EXE WORKDIR [PROFILE]
Hermes runs one host gateway that serves every profile, so the test creates a throwaway profile
(default name pii-e2e), points it at the fake model, and deletes it afterwards.
Passes when no request that reached the "model" contains raw PII, the tool ran with the real value,
and the reply the user sees has the real values back. All PII is fictional.
"""

import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PII = ["Maria Gonzalez", "maria.gonzalez@example.com", "305-555-0147"]
PROMPT = "Please book Maria Gonzalez (maria.gonzalez@example.com, 305-555-0147) for Tuesday and confirm."


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def wait_ready(url, timeout=180):
    end = time.time() + timeout
    while time.time() < end:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                data = json.loads(r.read())
                if data.get("ready", True):
                    return data
        except Exception:
            pass
        time.sleep(0.5)
    raise SystemExit(f"not ready: {url}")


def main():
    hermes_exe, work = sys.argv[1], Path(sys.argv[2])
    profile = sys.argv[3] if len(sys.argv) > 3 else "pii-e2e"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    gw_port, llm_port = free_port(), free_port()
    record = work / "requests.jsonl"
    marker = work / "tool_received.txt"
    env = dict(os.environ, PRESIDIO_PII_HOME=str(work / "pii"), PYTHONIOENCODING="utf-8",
               PII_E2E_MARKER=marker.as_posix())
    subprocess.run([hermes_exe, "profile", "create", profile, "--no-alias", "--no-credentials", "--no-skills"],
                   check=True, env=env, capture_output=True, text=True, encoding="utf-8")
    from presidio_pii.install import hermes_home
    pdir = hermes_home() / "profiles" / profile
    created = (pdir / "config.yaml").read_text(encoding="utf-8") if (pdir / "config.yaml").exists() else ""
    version = next((ln for ln in created.splitlines() if ln.startswith("_config_version:")), "_config_version: 59")
    (pdir / "config.yaml").write_text(version + "\n" + f"""model:
  default: fake-model
  provider: custom
  base_url: http://127.0.0.1:{llm_port}/v1
  api_mode: chat_completions
plugins:
  enabled:
    - presidio-pii
  entries:
    presidio-pii:
      settings:
        service_url: http://127.0.0.1:{gw_port}
        autostart: false
""", encoding="utf-8")
    py = sys.executable
    subprocess.run([py, "-m", "presidio_pii", "hermes", "install", "--profile", profile],
                   check=True, env=env, capture_output=True)
    procs = []
    try:
        procs.append(subprocess.Popen([py, "-m", "presidio_pii", "gateway", "--port", str(gw_port), "--proxy-port", "0"],
                                      env=env, stdout=open(work / "gateway.log", "w"), stderr=subprocess.STDOUT))
        procs.append(subprocess.Popen([py, str(HERE / "fake_llm.py"), str(llm_port), str(record)], env=env))
        wait_ready(f"http://127.0.0.1:{gw_port}/v2/status")
        t0 = time.time()
        res = subprocess.run([hermes_exe, "-p", profile, "chat", "-q", PROMPT, "--oneshot", "-t", "terminal", "--yolo",
                              "--provider", "custom", "--base-url", f"http://127.0.0.1:{llm_port}/v1",
                              "--api-key", "sk-dummy", "-m", "fake-model"],
                             env=env, capture_output=True, text=True, encoding="utf-8", timeout=600)
        elapsed = time.time() - t0
        status = wait_ready(f"http://127.0.0.1:{gw_port}/v2/status", 5)
    finally:
        for p in procs:
            p.kill()
            p.wait(timeout=10)
        subprocess.run([hermes_exe, "profile", "delete", profile, "-y"], env=env, capture_output=True)

    rows = [json.loads(line) for line in record.read_text(encoding="utf-8").splitlines()] if record.exists() else []
    leaks = [(i, p) for i, row in enumerate(rows) for p in PII if p in json.dumps(row["body"], ensure_ascii=False)]
    tool_results = [m.get("content") for row in rows for m in row["body"].get("messages", []) if m.get("role") == "tool"]
    out = res.stdout.split("and confirm.", 1)[-1]  # ignore the echoed prompt
    report = {
        "hermes_exit": res.returncode, "seconds": round(elapsed, 1), "requests_to_model": len(rows),
        "main_requests": sum(1 for r in rows if r["body"].get("tools")),
        "aux_requests": sum(1 for r in rows if not r["body"].get("tools")),
        "pii_leaks": leaks,
        "tool_result_seen_by_model": [str(t)[:160] for t in tool_results][:2],
        "first_user_message_seen_by_model": next((str(m.get("content"))[:240] for r in rows
                                                  for m in r["body"].get("messages", []) if m.get("role") == "user"), None),
        "reply_to_user": out.strip()[-300:],
        "reply_restored": "Maria Gonzalez" in out and "maria.gonzalez@example.com" in out,
        "tool_received": marker.read_text(encoding="utf-8").strip() if marker.exists() else None,
        "service_stats": {k: status.get(k) for k in ("texts", "cache_hits", "entities", "restores", "vault_entries")},
        "stderr_tail": res.stderr.strip()[-600:] if res.returncode else "",
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    ok = (res.returncode == 0 and rows and not leaks and report["reply_restored"]
          and report["tool_received"] == "CONTACT=Maria Gonzalez"  # tool got the real value
          and any("[PERSON_" in str(t) for t in tool_results))  # model saw it re-scrubbed
    print("E2E PASS" if ok else "E2E FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
