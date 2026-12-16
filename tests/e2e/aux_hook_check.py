"""Prove the plugin scrubs Hermes auxiliary calls through Hermes's REAL aux hook code path.

Run with the Hermes runtime interpreter:
  <hermes python> -I aux_hook_check.py HERMES_AGENT_DIR PLUGIN_DIR SERVICE_URL
pre_auxiliary_call is an observer hook; the plugin relies on Hermes handing it the live message
dicts (list(messages) is a shallow copy). If Hermes ever deep-copies, this check fails loudly.
"""

import importlib.util
import json
import sys

agent_dir, plugin_dir, service_url = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, agent_dir)
import hermes_bootstrap  # noqa: E402,F401  (Hermes's own dependency path setup)

spec = importlib.util.spec_from_file_location("pii_plugin_check", f"{plugin_dir}/__init__.py",
                                              submodule_search_locations=[plugin_dir])
plugin = importlib.util.module_from_spec(spec)
sys.modules["pii_plugin_check"] = plugin
spec.loader.exec_module(plugin)


class Ctx:
    def get_config(self, key, default=None):
        return {"service_url": service_url, "autostart": False}.get(key, default)

    def __getattr__(self, name):
        return lambda *a, **k: None


plugin.register(Ctx())

import agent.auxiliary_hooks as aux  # noqa: E402
import hermes_cli.lifecycle as lifecycle  # noqa: E402

aux._has_hook = lambda name: True
lifecycle.invoke_hook = lambda name, **kw: plugin.on_pre_auxiliary_call(**kw) if name == aux.PRE_AUXILIARY_CALL else None

PII = ["Maria Gonzalez", "maria.gonzalez@example.com", "305-555-0147"]
seen = {}
for api_mode in ("chat_completions", "anthropic_messages"):
    kwargs = {"model": "m", "messages": [
        {"role": "system", "content": "Summarize the conversation."},
        {"role": "user", "content": "Maria Gonzalez (maria.gonzalez@example.com) asked for a quote."},
        {"role": "assistant", "content": [{"type": "text", "text": "Calling 305-555-0147 for Maria Gonzalez."}]},
    ]}
    aux.run_with_aux_hooks(lambda: seen.__setitem__(api_mode, json.dumps(kwargs, ensure_ascii=False)),
                           aux_task="compression", metadata={}, client=None, kwargs=kwargs,
                           provider="x", model="m", api_mode=api_mode)
leaks = {mode: [p for p in PII if p in body] for mode, body in seen.items()}
print(json.dumps({"sent_bodies": {k: v[:260] for k, v in seen.items()}, "leaks": leaks}, indent=2))
ok = all(not v for v in leaks.values()) and all("[PERSON_" in v for v in seen.values())
print("AUX PASS" if ok else "AUX FAIL")
sys.exit(0 if ok else 1)
