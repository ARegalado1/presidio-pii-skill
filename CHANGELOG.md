# Changelog

## 2.1.0 (2026-12-24)

### Added

- Optional high-accuracy mode (`--accuracy high`, `[accurate]` extra, `presidio-pii models download`): Presidio plus GLiNER, pinned and offline after download.
- `presidio-pii verify`: a leak test that shows what an AI provider receives with and without the proxy.
- `presidio-pii bench`: a labelled fictional small-business benchmark. See `docs/BENCHMARK.md`.

### Fixed

- In text longer than 100,000 characters, a value on the boundary between two analysed pieces could be only partly hidden or missed. The pieces now overlap, every detection from every piece is kept, and where the pieces overlap, overlapping detections of the same type are joined into one.
- Text that already contained a token such as `[PERSON_1]` or `PERSON_1` could be restored with the wrong value. Token numbers found in the input are no longer handed out in that session, including in later scrubs; the highest number per token type is saved in the session's mapping file.
- Scrubs running at the same time under one session name could overwrite each other's records, so a restore could return the wrong value. They now take turns.
- Detection no longer tries to download the public suffix list or a missing spaCy model.
- Analysis errors and their tracebacks no longer include the underlying exception text, which could contain input. They name the exception type only, plus the HTTP status or network error type for a remote analyzer.

### Changed

- The app and gateway refuse to reuse a running instance that has a different accuracy or does not report one. Stop an older version before starting this one.

## 2.0.0 (2026-12-15)

v1 was an agent skill made of shell scripts plus two Presidio Docker containers. 2.0 replaces it with an installable Python tool.

### Added

- `presidio-pii` CLI: `scrub`, `restore`, `sessions`, `purge`, `health`, `config`, `serve`, `gateway`, `ui`, `hermes` and `autostart`.
- The Presidio engine runs in-process (spaCy `en_core_web_lg`), so Docker is not needed. If Presidio containers are reachable, `backend: auto` still uses them.
- Desktop app (`presidio-pii-app`) for pasting text and files (PDF, DOCX, TXT and others) and scrubbing or restoring them.
- `serve`: a Presidio-compatible REST server, a drop-in for the v1 containers on ports 5002 and 5001.
- `gateway`: a single local service that provides:
  - the `/v2/scrub` and `/v2/restore` API;
  - an LLM reverse proxy for OpenAI Chat, OpenAI Responses and Anthropic Messages, with or without streaming. Any compatible provider can be added through `gateway.upstreams`.
- Gateway-mode tokens such as `[PERSON_3f9a21bc]`: deterministic per value, keyed by a local secret, and stable across requests and processes.
- Optional Hermes Agent plugin that scrubs every model call and restores tool arguments and replies.
- Presets: optional recognizer packs (`--preset sea-cool`). Your own preset files are also supported.
- Login autostart for the gateway on Windows, macOS and Linux.
- Test suite and CI on Linux, macOS and Windows.

### Changed

- Sea Cool-specific recognizers (South Florida and Houston place names, vessel names, project IDs) moved from the defaults into the `sea-cool` preset.
- Mapping files are written with user-only permissions and expire after `mapping_ttl_hours`, which defaults to 168.

### Migrating from v1

| v1 | 2.0 |
|---|---|
| `scripts/presidio-health.sh` | `presidio-pii health` |
| `echo TEXT \| python3 scripts/presidio-scrub.py SESSION` | `echo TEXT \| presidio-pii scrub SESSION` |
| `echo TEXT \| python3 scripts/presidio-restore.py SESSION` | `echo TEXT \| presidio-pii restore SESSION` |
| `configs/recognizers.json` | `extra_recognizers` in your config, or a preset |

The v1 token format (`[PERSON_1]`) and the mapping files are unchanged. On macOS and Linux, an existing `~/.openclaw/presidio/mappings` directory is still used. The v1 code remains available at the `v1.0.2` tag.

## 1.0.2

The last script-based release. See the `v1.0.2` tag.
