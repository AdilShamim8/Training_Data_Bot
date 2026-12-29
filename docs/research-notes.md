# Research Notes — 2026-12-29

Phase Two research. Each entry lists a source actually inspected during this session,
what it concretely says, and the design decision it drives in this repository. Sources
behind paywalls were **not** accessed (see §3); they are listed as bibliographic
references only and no content from them is reproduced or paraphrased into the
codebase or docs.

## 1. Inspected sources and the decisions they drive

### Hugging Face TRL — dataset formats (inspected: `docs/source/dataset_formats.md` @ repo `main`, fetched via raw.githubusercontent.com)

Verified record schemas (quoted field names exactly as documented):

| Type | Standard format | Conversational format | Used by |
|:---|:---|:---|:---|
| Language modeling | `{"text": ...}` | `{"messages": [{"role","content"}, ...]}` | SFTTrainer |
| Prompt-only | `{"prompt": ...}` | `{"prompt": [{"role","content"}, ...]}` | GRPOTrainer, RLOOTrainer |
| Prompt-completion | `{"prompt": ..., "completion": ...}` | prompt/completion message lists | SFTTrainer, GKDTrainer |
| Preference | `{"prompt", "chosen", "rejected"}` (explicit prompt recommended; implicit = `{"chosen","rejected"}` only) | message lists per field | DPOTrainer, CPO, ORPO (RewardTrainer prefers implicit) |
| Unpaired preference | `{"prompt", "completion", "label"}` | message lists | KTOTrainer |
| Tool calling | `"messages"` with `role: "tool"`, assistant `tool_calls` + separate `"tools"` column of JSON schemas | — | SFT with tools |

**Decision:** the canonical record models and exporters (Workstream E) implement
exactly these shapes; a schema conformance test suite asserts the field names and
role constraints above. Roles are restricted to the documented set
(`system`/`user`/`assistant`/`developer`/`tool`), and preference pairs are validated
so `chosen` and `rejected` address the same prompt.

### Hugging Face datatrove (inspected: repo README)

Verified architecture facts: pipelines are lists of typed blocks (readers →
extractors → filters → stats/tokens → dedup → writers) over a streaming
`Document(text, id, metadata)` model; filters return booleans with removed documents
routed to an `exclusion_writer` (removal evidence is first-class); dedup blocks
include MinHash; executors provide task-level checkpointing with completion markers
so failed jobs resume by relaunching.

**Decision:** our pipeline stage contracts (`core/pipeline.py`) adopt the same
shape — stages consume/emit records, every rejection records a reason (removal
ledger), and checkpointing is keyed to content so reruns are duplicate-safe.

### Lee et al. 2022, "Deduplicating Training Data Makes Language Models Better" (arXiv:2107.06499, ACL 2022 — inspected: abstract)

Verified findings: a single 61-word English sentence appears 60,000+ times in C4;
over 1% of unprompted model output is copied verbatim from training data; after
deduplication, models emit memorized text ~10x less frequently and reach equal or
better accuracy with fewer training steps; over 4% of standard validation sets
overlap training data.

**Decision:** deduplication is Workstream C's core deliverable (exact + MinHash
near-duplicate), and cross-split overlap auditing (GAP-007/018) is a release gate,
not an option.

### Wang et al. 2022, "Self-Instruct" (arXiv:2212.10560 — inspected: abstract)

Verified findings: LLMs can bootstrap instruction-following from their own
generations; the pipeline generates instruction/input/output samples, then **filters
invalid and near-duplicate items** before fine-tuning; +33% absolute improvement over
vanilla GPT-3 on Super-NaturalInstructions.

**Decision:** the generation workstream (D) pairs generation with validation and
near-duplicate filtering by default, and the diversity experiment (H/Exp5) measures
what filtering changes.

### Gebru et al., "Datasheets for Datasets" (arXiv:1803.09010 — inspected: abstract)

Verified scope: datasets should document motivation, composition, collection
process, preprocessing, recommended uses and more.

**Decision:** the dataset card generator (Workstream G) emits sections for
motivation, composition, collection, preprocessing, uses/limitations, and
maintenance — mapped onto the mission's required manifest fields.

### Microsoft Presidio (inspected: repo README)

Verified facts: an analyzer engine (NER + regex + rule-based + checksum-validated
recognizers, context-aware, multilingual) is separated from an anonymizer engine
applying operators; the project itself states there is **no guarantee** it finds all
sensitive information.

**Decision:** our PII module (Workstream G) follows the analyzer/anonymizer split
(pattern + checksum recognizers for emails, phone numbers, cards, IPs, secrets;
configurable replace/mask/hash operators) — and the dataset documentation inherits
Presidio's own caveat verbatim in spirit: redaction **reduces** risk, it never
guarantees anonymization.

### OWASP Top 10 for LLM Applications 2025 (inspected: genai.owasp.org)

Verified list; training-data-relevant entries: LLM02 Sensitive Information
Disclosure, LLM03 Supply Chain, LLM04 Data and Model Poisoning, LLM10 Unbounded
Consumption.

**Decisions:** (a) PII/secret detection and sensitive-document quarantine address
LLM02; (b) provenance + permission tracking + audit logging address LLM03/04 supply
chain and poisoning vectors (untraceable data cannot be audited); (c) generation
providers are wrapped in hard budgets, timeouts and retries (LLM10).

### Argilla distilabel (inspected: repo README)

Verified facts: step-based pipelines over a unified LLM provider abstraction with
per-provider extras; structured output via outlines/instructor; preference datasets
as chosen/rejected; minhash-based dedup via datasketch in their data tooling.

**Decision:** same provider-abstraction pattern — the deterministic engine is the
default provider (zero cost, offline), real providers are optional extras with
identical contracts; structured output validation runs on every generated record.

### ML Foundations DCLM (inspected: repo README)

Verified facts: DataComp-LM studies curation at scale — model-based filtering (a
fastText OH2.5+ELI5 classifier), fuzzy dedup (BFF), and data mixing tracks;
DCLM-Baseline at 7B/2.6T tokens reaches CORE 57.1, exceeding open-dataset peers
(OLMo-1.7 47.0, Falcon-7B 44.1) and approaching Llama3 8B.

**Decision:** the quality-filtering experiment (H/Exp2) measures retention and
false-rejection trade-offs of heuristic vs. score-based filtering on a controlled
corpus, and the research docs are explicit that our toy-scale results do not
extrapolate to DCLM-scale claims.

## 2. Rejected alternatives (with reasons)

- **Full async rewrite of the engine** — the legacy public API is async and stays
  async; new internals are synchronous and deterministic because the heavy work is
  CPU/text-bound, which also keeps tests trivially reproducible.
- **Hard dependency on `datasets`/`trl` for export validation** — multi-hundred-MB
  installs (torch) contradict the zero-cost offline core. Exports are validated
  against the published schema contract with a conformance suite; a real
  `datasets.load_dataset("json", ...)` smoke runs when the optional extra is
  installed.
- **LLM-as-judge quality scoring by default** — violates the deterministic,
  no-cost, reproducible core. Model-based judgment is an explicitly labeled,
  opt-in dimension when a provider is configured.

## 3. Bibliographic references (NOT accessed; no content used)

The mission brief lists O'Reilly titles (Fundamentals of Data Engineering; AI
Engineering; Designing Machine Learning Systems; Build a Large Language Model From
Scratch; LLM Engineer's Handbook; Practical Data Privacy; Practical Statistics for
Data Scientists). These are paywalled commercial works: publication details were not
verified here, no chapters were accessed, and nothing in this repository derives
from them. They remain useful reading for maintainers; the implementation above
rests exclusively on the inspected open sources in §1 and on first-principles
engineering.
