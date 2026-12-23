# Contract: high-accuracy mode, benchmark, leak test

Three lanes, each in its own git worktree. Edit only the files your lane owns. Commit on your lane branch. Never push.

## Rules for every lane
- Fail closed: if anything needed for the requested mode is missing or errors, raise `BlockedError`. Never silently fall back to a weaker mode.
- Fictional data only: example.com addresses, 555-01xx phone numbers, standard test card numbers, invalid or well-known sample SSNs.
- Never log or print real user text in errors.
- Python 3.10 to 3.13; Windows, macOS, Linux. Standard mode gains no new dependencies.
- Keep each existing file's line endings. Keep the diff small and match the existing style.
- `cli.py`, README.md, CHANGELOG.md, CUSTOMIZING.md belong to the integrator. Put proposed text in your final summary.
- Stop every process you start.

## Lane A: detector (branch lane/detector)
Owns: engine.py, core.py, config.py, default_config.json, service.py, web.py, pyproject.toml, tests/test_accuracy.py.
- Config key `accuracy`: `standard` (default) or `high`; env `PRESIDIO_PII_ACCURACY`. Any other value raises PiiError.
- Config block `gliner`: `model` (urchade/gliner_multi_pii-v1), `revision` (1fcf13e85f4eef5394e1fcd406cf2ca9ea82351d), `threshold`, `labels` (label -> entity type). Must merge key by key with user config.
- Types: PERSON, PHONE_NUMBER, EMAIL_ADDRESS, STREET_ADDRESS, LOCATION, ORGANIZATION, VESSEL_NAME, ACCESS_CODE, CREDIT_CARD, US_SSN.
- High mode runs Presidio AND GLiNER and combines them. GLiNER has its own threshold; the spaCy-tuned `min_scores` must not discard its results.
- Overlapping detections in high mode merge to their UNION, so no character flagged by either detector is left exposed. Standard-mode behaviour is unchanged.
- GLiNER truncates long input silently. Window the text with overlap and map offsets back exactly. Test entities at the start, middle, end and window boundaries of a long text, and a long text without whitespace.
- Optional extra `accurate` in pyproject with tested version bounds. Seen: the newest torch breaks transformers 4.x (`torch.jit.script` missing); torch<2.9, transformers<5, protobuf, sentencepiece and tiktoken worked.
- `engine.download_models(cfg) -> dict` fetches the pinned model and any separately hosted tokenizer/encoder files. After that, loading and detection must work with no network (HF offline mode). Missing model -> BlockedError that says to run `presidio-pii models download`. Pin and safely load weights (no arbitrary pickle execution).
- The http backend must not downgrade: expose the server's accuracy in `/health` and `/v2/status`. With `accuracy=high`, `auto` uses a server only if it reports high, else local; explicit `http` to a non-high server raises BlockedError.
- `health()` and `describe()` report the accuracy mode.
- Unit tests use a fake GLiNER; real-model tests are marked `gliner` and skip when the extra or model is absent.

## Lane B: benchmark (branch lane/bench)
Owns: src/presidio_pii/bench.py, src/presidio_pii/bench_data/, tests/test_bench.py, docs/BENCHMARK.md.
- Labelled fictional small-business text: customer texts, emails, invoices, estimates, CRM notes, call notes, JSON tool output. Mix of trades, lowercase and typo-ridden text, diverse names, some Spanish-English. JSONL with exact spans, validated by a test.
- `dev.jsonl` at least 100 documents, `test.jsonl` at least 200, written from different templates with no shared entity values or sentence frames. At least 20% of each has no PII but includes tempting look-alikes (invoice numbers, model numbers, "Bill to", product and month names).
- `bench.run(cfg, engine, split="test", limit=None) -> dict`: per type and overall, the share of entities with EVERY non-space character masked; character precision; false positives per clean document; p50 and p95 latency; counts; versions. Score through `core.detect`, not raw engine output. Type mismatches still count as masked. `bench.format_report(results: list[dict]) -> str` gives a Markdown table comparing runs.
- Do not tune the data to any detector. Do not run high mode. State plainly that the data is synthetic and written by the project.

## Lane C: leak test (branch lane/verify)
Owns: src/presidio_pii/verify.py, tests/test_verify.py.
- `verify.run(cfg, engine=None) -> dict` starts a throwaway fake provider and the real proxy on random loopback ports, sends the same agent-shaped requests (OpenAI Chat, OpenAI Responses, Anthropic Messages; message text, system text, tool-call arguments, tool results) directly and through the proxy, and records what the provider received.
- Report each planted value as LEAK or clean for direct and proxied, whether the reply was restored (streaming and not), and that nothing is forwarded when the engine is down. `passed` is true only if every check holds. The direct run must show every value leaking, otherwise the test itself is broken and must fail.
- `verify.format_report(result) -> str` plain table. Must use a temporary vault: never read or write the user's vault, config or mappings. No outside network. Everything stops on exit, including on error.

## Integrator
cli.py (`--accuracy`, `models download`, `bench`, `verify`), docs, merge, held-out benchmark run, review.
