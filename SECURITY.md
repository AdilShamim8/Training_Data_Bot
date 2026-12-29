# Security Policy

## Supported versions

The `main` branch and the current release line receive security fixes.

## Reporting a vulnerability

Open a private security advisory on GitHub (Security → Advisories → Report),
or open a regular issue clearly prefixed `[security]` if the advisory route is
unavailable to you. Please include reproduction steps and affected versions.
Do not open public PRs that expose a live vulnerability before it is triaged.

## Security model of this software

Training Data Bot processes **your documents** and produces training datasets.
Its security boundaries and their measured implementations:

| Boundary | Implementation |
|:---|:---|
| SSRF on web ingestion | Scheme/port allowlists; DNS resolution with private/reserved/loopback/link-local address blocking; **per-hop redirect re-validation**; response size caps; content-type allowlist (`sources/readers/web_fetcher.py`) |
| Credential handling | Provider keys come only from environment variables; never hardcoded, never logged, never echoed in responses (`generation/providers.py`) |
| Unbounded consumption | Hard call/token budgets checked **before** external calls; timeouts on every request (OWASP LLM10) |
| PII / secrets in data | Pattern + checksum recognizers; replace/mask/hash operators; structural secrets (private-key blocks) quarantined, not token-redacted (`governance/pii.py`, `governance/stages.py`) |
| Sensitive-data egress | Sensitivity classification with an explicit authorization boundary for external generation (`governance/sensitivity.py`, `SensitivityGateStage`) |
| Data poisoning surface | Provenance on every document and record (content hashes, sources, generator identity, processing history); hash-chained audit log; manifests with license summaries (LLM03/LLM04 mitigations) |
| Audit integrity | Entry hashes chain over content; any edit breaks the chain at a named sequence — tamper-**evidence**, not tamper-proofing (`governance/audit.py`) |

### Known limitations (read before deploying)

- The **legacy** `WebLoader` (`sources/web.py`) predates the SSRF hardening
  and is retained for API compatibility; it is **not** hardened. Use the
  modern pipeline (`IngestStage`) for untrusted URLs.
- Automated PII redaction **reduces** risk and does not guarantee
  anonymization; the lexical safety check is a floor, not a classifier.
- The audit log protects against casual tampering, not an adversary with
  write access to the log file.
- Deterministic generation cannot hallucinate (it is rule-based), but
  model-based generation via configured providers can; provider outputs are
  validated structurally, never for truth.

## Scope of "security" for a data tool

Threats this project explicitly considers: server-side request forgery via
ingested URLs, credential leakage into logs or exports, secret leakage into
training data, sensitive-document egress to external providers, unbounded
provider spend, and silent data poisoning via untraceable provenance.
Threats outside scope: adversarial model attacks on consumers of your
exported datasets (that is the downstream trainer's domain).
