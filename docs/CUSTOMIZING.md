# Customizing presidio-pii

This guide is for forks. It shows where things live and how to make the usual changes without breaking the safety guarantees.

## Project map

| Path | What it does |
|---|---|
| `src/presidio_pii/cli.py` | Every `presidio-pii` subcommand, plus the `presidio-pii-app` and `presidio-pii-gateway` launchers |
| `src/presidio_pii/config.py` | Config loading order, presets, data and config directories |
| `src/presidio_pii/default_config.json` | Built-in defaults (thresholds, blocked types, gateway settings) |
| `src/presidio_pii/presets/*.json` | Bundled recognizer packs, enabled with `--preset NAME` |
| `src/presidio_pii/engine.py` | Detection backends: `LocalEngine` (in-process Presidio + spaCy) and `HttpEngine` (Presidio containers) |
| `src/presidio_pii/core.py` | Detection pipeline (`detect`), session-mode `scrub`/`restore` with `[TYPE_N]` tokens, gateway-mode `scrub_text_vault`/`restore_vault` |
| `src/presidio_pii/vault.py` | Gateway-mode token vault: deterministic `[TYPE_8hex]` tokens from a local HMAC key |
| `src/presidio_pii/service.py` | `Scrubber`: batch scrub/restore with a paragraph cache, shared by the API, the proxy and the plugin |
| `src/presidio_pii/payload.py` | Walks OpenAI Chat, OpenAI Responses and Anthropic Messages request bodies and finds every text to scrub |
| `src/presidio_pii/proxy.py` | Reverse proxy for LLM APIs, including streaming (SSE) restore. Standard library only |
| `src/presidio_pii/web.py` | HTTP servers: desktop UI API, Presidio-compatible REST (`serve`), gateway `/v2` API |
| `src/presidio_pii/static/index.html` | The desktop UI page |
| `src/presidio_pii/bench.py`, `bench_data/` | Fictional labelled benchmark and scorer |
| `src/presidio_pii/verify.py` | Leak test against a fake provider |
| `src/presidio_pii/extract.py` | Text extraction from PDF, DOCX and plain-text files |
| `src/presidio_pii/install.py` | Hermes plugin install and login autostart |
| `src/presidio_pii/hermes_plugin/` | Optional Hermes Agent plugin. Standard library only; talks to the gateway API |
| `SKILL.md`, `skill.json` | Agent-skill wrapper (OpenClaw / Hermes skill format) around the CLI |
| `tests/` | Fast tests with fake engines, plus `test_engine_e2e.py`, which loads the real model |

## Detection pipeline

```
text -> engine.analyze -> _trim_ner_spans -> filter_entities -> _protect_existing_tokens -> resolve_overlaps -> tokens
```

- **`filter_entities`** applies `blocked_entity_types`, `min_scores` and `allow_list`.
- **`_trim_ner_spans`** cuts name spans back at line breaks and escape sequences, so a name next to JSON punctuation does not swallow it.
- **`_protect_existing_tokens`** keeps text that is already a token from being scrubbed again.
- **`resolve_overlaps`** keeps the highest-scoring, then longest, detection.

After detection, a sweep replaces any other occurrences of a value that was detected once.

## Common changes

### Detect your own identifiers

Add a recognizer to your config (`extra_recognizers`) or to a preset file:

```json
{"extra_recognizers": [
  {"name": "EmployeeId", "supported_language": "en", "supported_entity": "EMPLOYEE_ID",
   "patterns": [{"name": "emp", "regex": "\\bEMP-\\d{5}\\b", "score": 0.9}],
   "context": ["employee", "staff"]}
]}
```

The fields follow Presidio's `PatternRecognizer`. Alternatively, use `"deny_list": ["Project Falcon", ...]` instead of `patterns`.

To ship a pack with your fork, drop it into `src/presidio_pii/presets/<name>.json`. It is then available as `--preset <name>`.

Add a test in `tests/test_engine_e2e.py` with fictional sample data.

### Tune what counts as PII

| Key | Use it for |
|---|---|
| `min_scores` | Raise or lower per-type thresholds |
| `blocked_entity_types` | Never scrub a type |
| `allow_list` | Never scrub specific strings or regexes (product names, your own company) |
| `gateway.skip_entity_types` | Types left alone in proxy and API mode only |

### Tune high accuracy

These keys live under `gliner` in your config and apply only with `"accuracy": "high"`:

| Key | Use it for |
|---|---|
| `threshold` | Above 0 and below 1. Raise it to cut false positives |
| `labels` | Map of GLiNER label to entity type. Add your own, or set one to `null` to remove it |
| `window_words`, `overlap_words` | How long text is split. The model silently ignores text past its limit, so keep the overlap |
| `model`, `revision` | A Hugging Face model ID and full commit hash. Run `presidio-pii models download` after changing them |

`min_scores` does not apply to GLiNER results. In high accuracy, overlapping detections merge into one span. `PRESIDIO_PII_MODELS_DIR` changes where models are stored.

Measure every change with `presidio-pii bench --split dev`. Keep the `test` split for final numbers. See [BENCHMARK.md](BENCHMARK.md).

### Another language or model

Set `"language"` and `"spacy_model"`, for example `"es"` and `"es_core_news_lg"`. Then swap the model wheel in `pyproject.toml`'s dependencies. Presidio's pattern recognizers are language-tagged, so give your own recognizers the same `supported_language`.

### Change the token format

- **Session mode (`[TYPE_N]`):** tokens are built in `core.scrub`.
- **Gateway mode (`[TYPE_8hex]`):** tokens are built in `vault.Vault.token_for`.

If you change either format, update all four of these together:

- `TOKEN_ANY_RE`, `VAULT_BRACKET_RE` and `VAULT_BARE_RE` in `core.py`. They find tokens to restore and protect existing tokens from being scrubbed again.
- `MAX_HOLD` and `_BARE_TAIL` in `proxy.py`. They hold back a possibly incomplete token at the end of a streamed chunk.
- The token assertions in the tests.

Keep tokens short, bracketed and unlikely to occur in normal text. Models copy them more reliably that way.

### Add an LLM provider

If the provider speaks the OpenAI or Anthropic wire format, adding it is config only:

```json
{"gateway": {"upstreams": {"groq": "https://api.groq.com/openai", "local": "http://127.0.0.1:11434"}}}
```

For a new wire format:

1. Teach `payload.Collector` where its texts live.
2. Teach `proxy.SSERestorer` its streaming event shapes.
3. Add a fake-upstream test to `tests/test_proxy.py`. The existing tests show the pattern.

### Use it from another agent framework

Run `presidio-pii gateway` and call `POST /v2/scrub` before the model and `POST /v2/restore` after it. Or embed it:

```python
from presidio_pii.config import load_config
from presidio_pii.engine import LocalEngine
from presidio_pii.service import Scrubber

cfg = load_config(presets=["sea-cool"])
engine = LocalEngine(cfg)
scrubber = Scrubber(cfg, lambda: engine)
texts, n = scrubber.scrub_texts(["Call Maria Gonzalez at 305-555-0147"])
restored, _, _ = scrubber.restore_texts(["[PERSON_...] said yes"])
```

`src/presidio_pii/hermes_plugin/__init__.py` is a complete, small example of a framework integration.

### Rename it for your fork

Change these:

- `name` and `[project.urls]` in `pyproject.toml`
- the script names under `[project.scripts]` and `[project.gui-scripts]`
- `APP_ID` in `web.py`

The import package (`presidio_pii`) can stay as it is. If you rename it, move `src/presidio_pii` and update the `packages` setting in `pyproject.toml`.

## Rules worth keeping

- **Fail closed.** If detection fails, raise `BlockedError` (exit code 2 or HTTP 503). Never fall back to sending the original text.
- **Never log PII.** Don't log request bodies, mapping contents or auth headers. Error messages carry types and counts, not values.
- **Loopback only.** The servers reject non-loopback `Host` headers, which blocks DNS rebinding. The proxy also rejects browser requests from non-loopback `Origin`s. Keep those checks, and add authentication before you bind to anything but `127.0.0.1`.
- **Mappings and the vault are secrets.** They hold raw values and are created with user-only permissions.
- **Test data is fictional.** Use `example.com` addresses, `555` phone numbers and test card numbers.
