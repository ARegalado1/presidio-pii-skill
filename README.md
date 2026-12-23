# presidio-pii

Local, fail-closed PII scrubbing for AI workflows, built on [Microsoft Presidio](https://github.com/microsoft/presidio).

Names, emails, phone numbers, card numbers and ID numbers are replaced with tokens such as `[PERSON_1]` or `[PERSON_3f9a21bc]` before text reaches Claude, ChatGPT or any other model. The real values are put back in the reply afterwards. Detection runs on your machine. If detection is unavailable, the data is blocked, never sent raw:

> Cannot query or process customer data because Presidio PII protection is offline. Customer data will not be sent unprotected.

It began as an agent skill (v1: shell scripts plus two Presidio Docker containers). Version 2 is a single installable Python tool that runs the Presidio engine in-process, so Docker is not needed.

## Install

```bash
uv tool install git+https://github.com/ARegalado1/presidio-pii-skill    # or: pipx install git+https://...
presidio-pii health                                                     # first run loads the model, ~5 s
```

You need Python 3.10 to 3.13. The spaCy model `en_core_web_lg` (about 400 MB) is installed as a dependency.

## Quick start

```bash
echo "Call Maria Gonzalez at 305-555-0147" | presidio-pii scrub demo --text-only
# Call [PERSON_1] at [PHONE_NUMBER_1]

echo "[PERSON_1] confirmed the booking" | presidio-pii restore demo --text-only
# Maria Gonzalez confirmed the booking

presidio-pii scrub demo --file customer-notes.pdf -o scrubbed.txt   # also .docx .txt .md .csv .json .eml
presidio-pii-app                                                    # desktop window: paste, scrub, copy, restore
```

Each session ID keeps its own token map, so tokens stay consistent within one job. By default, `restore` deletes the map. Exit code `2` always means blocked (the engine is unavailable).

## See what leaks

```bash
presidio-pii verify      # no API key needed
```

This starts a fake AI provider on your computer, sends it the same requests directly and through the proxy, and shows which planted values it received each way. It exits `0` on a pass and `1` on a leak. A pass covers those planted values only. It does not prove that everything in your own text will be caught. It uses your own settings and lists any that weaken protection.

## High accuracy (optional)

Standard mode is fast, but it often misses street addresses, company names, boat names and access codes. High accuracy runs the [GLiNER](https://huggingface.co/urchade/gliner_multi_pii-v1) model next to Presidio and hides anything either one finds, except detections of types your settings ignore. By default, company-name (`ORGANIZATION`) and date (`DATE_TIME`) detections are ignored in proxy and API mode (`gateway.skip_entity_types`), and URL detections are ignored everywhere (`blocked_entity_types`). So the proxy does not hide company names unless you change `gateway.skip_entity_types`. Ignored text can still be hidden when a detection of another type, such as a person or an email address, overlaps it.

```bash
uv tool install "presidio-pii[accurate] @ git+https://github.com/ARegalado1/presidio-pii-skill"
presidio-pii models download                       # about 1.2 GB, once; works offline afterwards
presidio-pii --accuracy high scrub demo --file estimate.pdf --text-only
```

To make it the default, set `"accuracy": "high"` in your config or `PRESIDIO_PII_ACCURACY=high`. If the model is missing, the data is blocked. It never falls back to standard mode silently.

Results on our 232 held-out fictional small-business documents, using command-line settings:

| Fully hidden | Standard | High accuracy |
|---|---|---|
| All labelled details | 71.0% | 93.5% |
| People | 82.0% | 95.4% |
| Street addresses | 11.9% | 96.3% |
| Company names | 61.3% | 83.9% |
| Access codes | 40.0% | 74.3% |
| Typical time per document | 0.02 s | 0.37 s |

We wrote this test data ourselves, so treat the numbers as a guide, not a guarantee. High accuracy also hides more ordinary words, and used about 3 GB of memory on a 10,000-character document. Full results and limits are in [docs/BENCHMARK.md](docs/BENCHMARK.md).

## Ways to use it

| Use | Command | Fits |
|---|---|---|
| CLI | `presidio-pii scrub` / `restore` / `sessions` / `purge` | scripts, agent skills, one-off jobs |
| Desktop app | `presidio-pii-app` (or `presidio-pii ui`) | people who paste text by hand |
| LLM proxy | `presidio-pii gateway` and point a client's base URL at it | any OpenAI- or Anthropic-compatible client or gateway |
| Scrub API | `presidio-pii gateway` then `POST /v2/scrub` and `/v2/restore` | your own agent framework or app |
| Presidio REST | `presidio-pii serve` | drop-in replacement for the Presidio Docker containers |
| Python | `from presidio_pii.service import Scrubber` | embedding it in your code |
| Hermes Agent | `presidio-pii hermes install` (optional plugin) | Hermes users |

### LLM proxy

```bash
presidio-pii gateway     # scrub API on 127.0.0.1:5002, LLM proxy on 127.0.0.1:8787
```

| Client | Base URL |
|---|---|
| OpenAI SDK, or anything ChatGPT-compatible | `http://127.0.0.1:8787/openai/v1` |
| Anthropic SDK (Claude) | `http://127.0.0.1:8787/anthropic` |
| OpenRouter | `http://127.0.0.1:8787/openrouter/v1` |
| Any other provider | add it under `gateway.upstreams` in the config, then use `/<name>/...` |

The proxy handles Chat Completions, Responses and Anthropic Messages, both streaming and non-streaming.

- **Requests:** your API key header is passed through untouched. The proxy scrubs user, assistant and system text, tool results and tool-call arguments.
- **Replies:** tokens are restored, including tokens split across streamed chunks and tokens inside streamed tool-call arguments.
- **Untouched:** signed thinking and reasoning blocks pass through as they are, because editing them breaks the provider's signature.
- **Detection down:** the proxy answers `503` and never contacts the upstream.
- **Network and logging:** the proxy binds to loopback only and never logs request bodies or auth headers.

In this mode, tokens are deterministic per value (`[PERSON_3f9a21bc]`), so the same person gets the same token across requests, processes and long conversations. They are derived from a keyed hash whose key (`vault.key`) never leaves the machine.

### Scrub API

```bash
curl -s localhost:5002/v2/scrub   -H 'Content-Type: application/json' -d '{"texts": ["Email maria@example.com"]}'
curl -s localhost:5002/v2/restore -H 'Content-Type: application/json' -d '{"texts": ["Reply to [EMAIL_ADDRESS_1a2b3c4d]"]}'
curl -s localhost:5002/v2/status
```

To start the gateway at login, run `presidio-pii autostart enable`. This uses the Windows Run key, a macOS LaunchAgent, or a systemd user unit.

## Configuration

`presidio-pii config` prints the effective settings and the path of your config file. Create that file and add only the keys you want to change:

```json
{
  "min_scores": {"PERSON": 0.85},
  "allow_list": ["Acme Corp"],
  "extra_recognizers": [
    {"name": "OrderId", "supported_language": "en", "supported_entity": "ORDER_ID",
     "patterns": [{"name": "order", "regex": "\\bORD-\\d{6}\\b", "score": 0.9}]}
  ],
  "gateway": {"upstreams": {"groq": "https://api.groq.com/openai"}}
}
```

**Presets** are bundled recognizer packs. Turn one on with `--preset NAME`, `PRESIDIO_PII_PRESET=NAME`, or `"presets": ["NAME"]` in the config. `--preset` also accepts a path to your own `.json` file. Bundled: `sea-cool`, which adds South Florida and Houston place names, vessel names and Sea Cool project IDs. A fuller annotated example is in [`examples/config.json`](examples/config.json).

| Key | Default | Meaning |
|---|---|---|
| `backend` | `auto` | `local` = in-process engine. `http` = Presidio containers at `analyzer_url`. `auto` = containers if they answer, otherwise local. |
| `accuracy` | `standard` | `high` adds GLiNER (see above) |
| `gliner.threshold` | `0.3` | Lower catches more and hides more ordinary words |
| `min_scores` | PERSON 0.80, LOCATION 0.80, PHONE 0.40, EMAIL 0.70 | Per-type confidence thresholds |
| `blocked_entity_types` | `["URL"]` | Types that are never scrubbed |
| `allow_list` | `[]` | Exact strings or regexes that are never scrubbed |
| `mapping_ttl_hours` | `168` | Session maps older than this are purged |
| `gateway.skip_entity_types` | `DATE_TIME`, `ORGANIZATION` | Extra types left alone in proxy/API mode |
| `gateway.upstreams` | openai, anthropic, openrouter | Proxy routes, as `name -> base URL` |
| `spacy_model`, `language` | `en_core_web_lg`, `en` | NLP model; see the customizing guide for other languages |

## Fork it and make it yours

[`docs/CUSTOMIZING.md`](docs/CUSTOMIZING.md) maps every module and walks through the common changes:

- your own entity types
- another language
- a different token format
- a new LLM provider or wire format
- hooking it into another agent framework
- renaming the package

The code is plain Python with no framework. The proxy and the Hermes plugin use only the standard library.

## Known limits

- Presidio is statistical. It misses some names and flags some non-names. Tune it with `min_scores`, `allow_list` and recognizers.
- Hidden text is not anonymous. The surrounding text can still identify someone.
- Text inside images, audio and file attachments is not scrubbed.
- Only what leaves the machine is scrubbed. Your local history and files keep the real values.
- Session maps and the gateway vault contain raw PII. They stay in your user data directory (`presidio-pii config` shows where). Never commit or share them.

## Development

```bash
git clone https://github.com/ARegalado1/presidio-pii-skill && cd presidio-pii-skill
uv venv --python 3.12 && uv pip install -e ".[test]"
pytest -q                      # full suite; -m "not engine" skips the tests that load the spaCy model
```

CI runs the suite on Linux, macOS and Windows (`.github/workflows/tests.yml`). `tests/e2e/` holds manual end-to-end scripts for a real Hermes instance and a real OpenAI SDK client.

## License

MIT. See [LICENSE](LICENSE).
