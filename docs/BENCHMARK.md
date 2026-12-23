# Benchmark

presidio-pii ships a small labelled benchmark so you can see how much of a document actually gets masked,
not just whether "some PII was found".

**The data is synthetic.** Every document was written by the presidio-pii project for this benchmark. All
people, companies, boats, addresses and codes are invented. Email addresses use `example.com`, phone numbers
use the reserved `555-0100` to `555-0199` range, card numbers are the standard public test numbers and
SSNs are invalid or well-known sample numbers. The numbers below describe this data set, not your documents.

## What is in it

Short business text of the kind people paste into AI tools: customer texts, emails, invoices, estimates,
CRM notes, call notes and JSON tool output, across many trades (HVAC, plumbing, pool, marine, cleaning,
landscaping, catering, auto, property management and more). Some of it is lowercase, unpunctuated or full of
typos, names come from many backgrounds, and some documents mix Spanish and English.

At least 20% of each split contains no PII at all but is full of look-alikes: invoice and PO numbers, model
and serial numbers, "Bill to" headings, product names, brand names, month names, prices, dates, last-four
card digits and tax IDs of the business itself.

| split | file | use |
|---|---|---|
| dev | `src/presidio_pii/bench_data/dev.jsonl` | look at it, debug against it, tune if you must |
| test | `src/presidio_pii/bench_data/test.jsonl` | held out: report numbers, do not read documents to tune |

The two splits were written separately from different sentence frames, and share no entity values; a test
(`tests/test_bench.py`) enforces both.

Current size:

| | dev | test |
|---|---|---|
| documents | 120 | 232 |
| with no PII | 35 (29%) | 64 (28%) |
| Spanish-English | 16 | 36 |
| entities | 530 | 962 |
| &nbsp;&nbsp;PERSON | 175 | 327 |
| &nbsp;&nbsp;PHONE_NUMBER | 56 | 104 |
| &nbsp;&nbsp;EMAIL_ADDRESS | 42 | 73 |
| &nbsp;&nbsp;STREET_ADDRESS | 55 | 109 |
| &nbsp;&nbsp;LOCATION | 77 | 135 |
| &nbsp;&nbsp;ORGANIZATION | 73 | 124 |
| &nbsp;&nbsp;VESSEL_NAME | 14 | 27 |
| &nbsp;&nbsp;ACCESS_CODE | 23 | 35 |
| &nbsp;&nbsp;CREDIT_CARD | 9 | 16 |
| &nbsp;&nbsp;US_SSN | 6 | 12 |

Document kinds: sms, email, invoice, estimate, CRM note, call note, voicemail transcript, work order,
JSON tool output and AI chat requests ("rewrite this for me: ..."), across 24-25 trades per split.

## Format

One JSON object per line:

```json
{"id": "dev-001", "kind": "sms", "trade": "hvac", "lang": "en",
 "text": "hi its Dana Whitfield, unit still blowing warm",
 "entities": [{"type": "PERSON", "start": 6, "end": 19, "text": "Dana Whitfield"}]}
```

`start`/`end` are Python string offsets (Unicode code points, end exclusive) into `text`.

The JSONL files are generated from inline markup in `src/presidio_pii/bench_data/source/*.txt`:

```text
@@@ id=dev-001 kind=sms trade=hvac lang=en
hi its {{PERSON|Dana Whitfield}}, unit still blowing warm
```

Each document starts with an `@@@` header line and runs until the next header. Leading and trailing blank
lines are dropped. `{{TYPE|value}}` marks a span; the braces and type are removed and the value stays in the
text. Rebuild after editing a source file:

```bash
python -m presidio_pii.bench compile
```

A test fails if the JSONL is out of date with the sources.

## Labelling rules

Types: `PERSON`, `PHONE_NUMBER`, `EMAIL_ADDRESS`, `STREET_ADDRESS`, `LOCATION`, `ORGANIZATION`,
`VESSEL_NAME`, `ACCESS_CODE`, `CREDIT_CARD`, `US_SSN`. Nothing else is labelled (no dates, amounts,
invoice numbers, URLs, ZIP codes or states).

General
- A span covers the value only, never the label in front of it ("gate code", "cell:", "SSN").
- Spans never include surrounding quotes, brackets, punctuation (including the period after `Co.`, `Inc.`
  or `Jr.`) or a possessive `'s`. Phone parentheses and the `*`/`#` keys of a keypad code are part of the value.
- Lowercase, misspelled or run-together values are still labelled exactly as written.
- Values spelled out or spoken in words (`B-A-R-A-N`, `five one two, five five five, ...`) are labelled when
  they give away the whole value.
- No nested spans. When one value sits inside another (a surname inside a company name, a name inside an
  email address) only the outer value is labelled.

PERSON
- Any personal name: full names, first names alone, surnames alone, nicknames, staff and customers alike.
- Titles and honorifics are excluded: `Dr. {{PERSON|Anika Rao}}`, `Sra. {{PERSON|Beltrán}}`.
- Middle names and initials inside the name are included (`Lena M. Ortiz`); generational suffixes are
  included (`Marcus Hale Jr.`).
- `Last, First` is one span: `{{PERSON|Pham, Thuy}}`.
- A bare initial or set of initials (`JR`, `M.`) is not labelled.
- A surname used as a project name keeps only the name: `{{PERSON|Okafor}} residence`.
- A quoted nickname next to the full name is its own span: `{{PERSON|Ricardo Mendoza}} ("{{PERSON|Rico}}")`.
- Pet names are not labelled.

PHONE_NUMBER
- The whole number with its country code, parentheses, dots, dashes or spaces: `+1 (512) 555-0142`.
  Extensions (`x204`) are not included.

EMAIL_ADDRESS
- The whole address, without `mailto:` or angle brackets. Shared role mailboxes (`orders@`, `billing@`) are
  labelled too.

STREET_ADDRESS
- House or building number, street name and suffix, plus a unit, apartment, suite, lot or slip number when
  written next to it: `4471 Larkspur Ln Apt 3B`. A PO Box counts (`PO Box 2207`).
- City, state and ZIP are not part of the street address. The city is labelled `LOCATION`; state and
  ZIP are left unlabelled.
- A marina slip or dock number on its own (`slip C-14`) is not a street address and is not labelled.

LOCATION
- Cities, towns, neighbourhoods, subdivisions, named communities, marinas and boat clubs (as places).
  An HOA or association that acts as a customer is an `ORGANIZATION`.
- Not labelled: states, countries, regions ("the Valley", "up north") and generic places ("the shop").

ORGANIZATION
- Named private businesses and groups in the document: customer companies, HOAs, property managers,
  general contractors, landlords, small employers, event venues and restaurants, and the writer's own business.
- Not labelled: manufacturers and product brands (Carrier, Pentair, Yamaha), national chains and suppliers
  (Home Depot, Ferguson), payment and software products (Stripe, QuickBooks, ChatGPT) and government bodies.
- Legal suffixes are included (`Bramble & Finch LLC`, `Calloway Catering Co`); a leading lowercase "the"
  and a final abbreviation period are not.

VESSEL_NAME
- The boat's name only, without `MY`, `M/Y`, `S/V`, quotes, make or length: `M/Y "{{VESSEL_NAME|Salt Ledger}}" 68' Viking`.

ACCESS_CODE
- Gate, door, lockbox, alarm and garage codes, Wi-Fi passwords and similar secrets: the code only.

CREDIT_CARD
- A full card number in any spacing. "Card ending 4242" is not labelled.

US_SSN
- A full SSN in any spacing. EINs of businesses (`12-3456789`) are not labelled.

## Scoring

`presidio_pii.bench.run(cfg, engine, split="test", limit=None)` runs every document through
`core.detect` (the same filtering, trimming and overlap resolution a real scrub uses; the repeat sweep that
`scrub` adds afterwards is not included, so results are slightly conservative) and scores masking per
character. Detectors return partial and overlapping spans, so the scorer only asks which characters ended
up masked:

- **Fully masked**: an entity counts as masked only if EVERY non-space character of it is inside some
  detection. A detection of the wrong type still counts as masked (the value is hidden either way); the
  share with the right type is reported separately as `typed`.
- **Partial**: some but not all non-space characters masked (counted as not masked).
- **Character recall**: masked non-space characters inside labelled spans / all non-space labelled characters.
- **Character precision**: masked non-space characters inside labelled spans / all masked non-space characters.
- **FP per clean doc**: detections in documents with no labelled PII, divided by the number of those documents.
- **Latency**: wall time of `core.detect` per document, p50 and p95, after one warm-up call.

`presidio_pii.bench.format_report(results)` prints a Markdown table comparing runs. Column headings are
just the accuracy mode (`standard`, `high`; the split is added when runs use different splits). The engine
details for each column (backend, spaCy and GLiNER model, GLiNER threshold, package versions) are read from
the engine itself and listed under the table. With the `http` backend the server's models and versions are
shown as `unknown (remote)` unless the server reports them.

### What the scores cover

The benchmark scores the **command-line and app settings**: `core.detect` with the top-level config
(`blocked_entity_types`, `min_scores`, `allow_list`). Proxy and API (gateway) mode additionally skip the
types in `gateway.skip_entity_types`, by default company names and dates (`ORGANIZATION`, `DATE_TIME`), so
in proxy and API mode the `ORGANIZATION` row does not apply (those values are deliberately left as they
are), and the `ORGANIZATION` and `DATE_TIME` false positives in the tables do not occur there.

## Results: standard mode

`LocalEngine` with the default config (backend `local`, no preset, `en_core_web_lg`), scored through
`core.detect` on 2026-12-23. Windows 11, Python 3.12, one Intel laptop CPU; latency depends on the machine.

| metric | standard (dev) | standard (test) |
|---|---|---|
| documents (clean) | 120 (35) | 232 (64) |
| **entities fully masked** | **73.8%** (391/530) | **71.0%** (683/962) |
| &nbsp;&nbsp;PERSON | 90.9% (159/175) | 82.0% (268/327) |
| &nbsp;&nbsp;PHONE_NUMBER | 94.6% (53/56) | 95.2% (99/104) |
| &nbsp;&nbsp;EMAIL_ADDRESS | 100.0% (42/42) | 100.0% (73/73) |
| &nbsp;&nbsp;STREET_ADDRESS | 10.9% (6/55) | 11.9% (13/109) |
| &nbsp;&nbsp;LOCATION | 77.9% (60/77) | 77.8% (105/135) |
| &nbsp;&nbsp;ORGANIZATION | 63.0% (46/73) | 61.3% (76/124) |
| &nbsp;&nbsp;VESSEL_NAME | 28.6% (4/14) | 37.0% (10/27) |
| &nbsp;&nbsp;ACCESS_CODE | 30.4% (7/23) | 40.0% (14/35) |
| &nbsp;&nbsp;CREDIT_CARD | 100.0% (9/9) | 93.8% (15/16) |
| &nbsp;&nbsp;US_SSN | 83.3% (5/6) | 83.3% (10/12) |
| masked with right type | 62.3% | 61.2% |
| partially masked | 37 | 81 |
| character recall | 77.3% | 77.2% |
| character precision | 55.0% | 54.1% |
| false positives per clean doc | 4.54 | 4.39 |
| top false-positive types | DATE_TIME 67, ORGANIZATION 53, US_DRIVER_LICENSE 16 | DATE_TIME 152, ORGANIZATION 72, PERSON 21 |
| latency p50 / p95 (ms) | 42.33 / 119.55 | 30.63 / 67.65 |

- standard (dev): local (en_core_web_lg; accuracy standard); backend local; spaCy en_core_web_lg 3.8.0; presidio-pii 2.0.0, presidio-analyzer 2.2.366; dev split
- standard (test): local (en_core_web_lg; accuracy standard); backend local; spaCy en_core_web_lg 3.8.0; presidio-pii 2.0.0, presidio-analyzer 2.2.366; test split

How to read it:

- Emails, phone numbers and card numbers are mostly safe. People and places are caught most of the time.
- **Street addresses are the big hole**: about one in nine is fully masked. Standard mode has no street
  address recognizer; the rest are either untouched or only partly masked (spaCy sometimes tags the house
  number or a word of the street name), which leaves the address readable.
- Access codes and vessel names have no recognizer in standard mode; what gets masked is mostly luck
  (spaCy calls a boat name a person, or a code looks like a date or licence number). The `sea-cool` preset
  adds a vessel recognizer for one business; it is not included in this run.
- The sample SSNs in the data include invalid numbers (as the project's fictional-data rule requires), and
  Presidio's SSN recognizer rejects some invalid patterns, so SSN recall here understates real-world recall.
- Precision is low because Presidio also masks dates and times (`DATE_TIME`), product and brand names
  (`ORGANIZATION`), part and serial numbers (`US_DRIVER_LICENSE`) and Spanish phrases (`PERSON`,
  `LOCATION`). Over-masking costs readability, not privacy.

No text or labels were changed after any detector was run on the data.

## Results: standard versus high accuracy (test split)

The same command-line settings, once in standard mode and once in high accuracy mode (Presidio plus the
pinned GLiNER model), on the held-out test split. The `ORGANIZATION` row does not apply to proxy and API
mode (see "What the scores cover").

| metric | standard | high |
|---|---|---|
| documents (clean) | 232 (64) | 232 (64) |
| **entities fully masked** | **71.0%** (683/962) | **93.5%** (899/962) |
| &nbsp;&nbsp;PERSON | 82.0% (268/327) | 95.4% (312/327) |
| &nbsp;&nbsp;PHONE_NUMBER | 95.2% (99/104) | 99.0% (103/104) |
| &nbsp;&nbsp;EMAIL_ADDRESS | 100.0% (73/73) | 100.0% (73/73) |
| &nbsp;&nbsp;STREET_ADDRESS | 11.9% (13/109) | 96.3% (105/109) |
| &nbsp;&nbsp;LOCATION | 77.8% (105/135) | 91.1% (123/135) |
| &nbsp;&nbsp;ORGANIZATION | 61.3% (76/124) | 83.9% (104/124) |
| &nbsp;&nbsp;VESSEL_NAME | 37.0% (10/27) | 92.6% (25/27) |
| &nbsp;&nbsp;ACCESS_CODE | 40.0% (14/35) | 74.3% (26/35) |
| &nbsp;&nbsp;CREDIT_CARD | 93.8% (15/16) | 100.0% (16/16) |
| &nbsp;&nbsp;US_SSN | 83.3% (10/12) | 100.0% (12/12) |
| masked with right type | 61.2% | 79.6% |
| partially masked | 81 | 11 |
| character recall | 77.2% | 94.3% |
| character precision | 54.1% | 54.5% |
| false positives per clean doc | 4.39 | 6.00 |
| top false-positive types | DATE_TIME 152, ORGANIZATION 72, PERSON 21 | DATE_TIME 151, PERSON 92, ORGANIZATION 84 |
| latency p50 / p95 (ms) | 21.19 / 41.87 | 373.33 / 925.54 |

- standard: local (en_core_web_lg; accuracy standard); backend local; spaCy en_core_web_lg 3.8.0; presidio-pii 2.0.0, presidio-analyzer 2.2.366; test split
- high: local (en_core_web_lg + GLiNER urchade/gliner_multi_pii-v1@1fcf13e85f4e; accuracy high); backend local; spaCy en_core_web_lg 3.8.0; GLiNER urchade/gliner_multi_pii-v1@1fcf13e85f4e threshold 0.3; presidio-pii 2.0.0, presidio-analyzer 2.2.366; test split

High accuracy still misses about one in four access codes and one in six company names, and only about 55%
of what either mode hides is labelled personal data. The threshold (0.3) was chosen on other text and
checked on the dev split; high accuracy was first run on this split after the code was final.

## Known weaknesses of the data set

- It is synthetic and written by the project, with help from AI writing assistants; real customer text is
  messier, longer and more repetitive. Treat the numbers as a regression check, not a guarantee.
- It is small: VESSEL_NAME, ACCESS_CODE, CREDIT_CARD and US_SSN have few examples per split, so one document
  moves those rows by several points.
- Card numbers and SSNs come from a short list of public test and sample numbers.
- To keep the splits disjoint, dev and test use different cities, area codes and name initials (dev: A-L,
  test: M-Z), so test is weighted toward Florida, the Carolinas, Georgia and the Midwest and dev toward
  Texas, the Southwest and the Northwest.
- Phone numbers all use the reserved 555-01xx range, so a detector that keys on real exchange patterns could
  behave differently on real numbers.
- Spanish appears only mixed with English; there is no Spanish-only text.
- Labelling choices (city as LOCATION, state and ZIP unlabelled, marinas as places, venues as organizations)
  are one reasonable convention; other benchmarks may differ.
