---
name: presidio-pii
version: 2.1.0
description: Local PII protection for AI agents. Scrub customer data before model use, then restore it before delivery. Fail-closed.
---

# Presidio PII Protection

Use this skill whenever customer data may contain PII. Install the tool first (see README.md): `uv tool install git+https://github.com/ARegalado1/presidio-pii-skill`.

## When to use it

Use it for:
- customer notes, CRM or lead data, estimates and project records
- emails or documents containing names, phone numbers, email addresses, street addresses, account details, vessel names or similar identifiers

Don't use it for internal ops data with no customer PII, or for general system, product, SOP or status work.

## Fail-closed rule

If PII protection is unhealthy, stop and tell the owner:

> Cannot query or process customer data because Presidio PII protection is offline. Customer data will not be sent unprotected.

## Workflow

1. Check health with `presidio-pii health`. Continue only if it exits 0.
2. Scrub with `echo "RAW DATA" | presidio-pii scrub SESSION_ID --text-only`. For a file, use `presidio-pii scrub SESSION_ID --file notes.pdf`.
3. Reason only over the scrubbed text. Keep tokens such as `[PERSON_1]` exactly as written.
4. Restore before delivery with `echo "RESPONSE WITH TOKENS" | presidio-pii restore SESSION_ID`. This deletes the session's mapping unless you pass `--keep`.

Exit code 2 means blocked, because protection is offline. Apply the fail-closed rule.

If the model calls already go through the `presidio-pii gateway` proxy, scrubbing is automatic and you will see tokens such as `[PERSON_3f9a21bc]`. Copy them exactly. Never guess the real value behind a token.

## Rules

- Treat customer data as confidential.
- Never send customer PII to an external AI without Presidio scrubbing.
- If Presidio is down, block customer-data work.
- Do not print, log or paste mapping files or the gateway vault.
- Keep this skill strict, minimal, and local-first.
