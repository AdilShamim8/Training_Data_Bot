# Architecture

How the platform is put together, and why. Status: as shipped for 0.2.0;
every component named below exists and is tested.

## Two engines, one lineage

The repository contains **two execution surfaces over shared data models**:

1. **The legacy async API** (`TrainingDataBot`, `UnifiedLoader`, `TaskManager`,
   `QualityEvaluator`, `DatasetExporter`) — the original tutorial pipeline,
   preserved for API compatibility, with its measured defects fixed
   (dangling export paths, placeholder-text examples, dropped metadata,
   fabricated quality constants).
2. **The modern pipeline** — typed stages over `PipelineDocument` /
   `TrainingRecord` with a removal ledger, wired through the CLI
   (`training-data-bot …`), `TrainingDataBot.run_pipeline`, and the
   quickstart.

Both produce compatible artifacts; the modern engine is where every new
capability lives.

## The data spine

```
PipelineDocument (content + DocumentProvenance + metadata)
        │  ingest → clean → dedup (stages operate on documents)
        ▼
TrainingRecord (canonical, family-typed, evidence-carrying)
        │  generate flips the stream document → record
        ▼
scored/filtered/reviewed/split records ──▶ exporters ──▶ trainer formats
```

- **`core/provenance.py`** — identity: stable document ids
  (`sha256(source + content)`), content hashes, licenses, usage permissions,
  processing history. Everything downstream can name where a byte came from.
- **`core/records.py`** — the canonical record: 8 task families
  (pretraining, prompt-completion, instruction, conversation, tool-use,
  preference, reward-model, prompt-only), per-family validation, and a
  `record_id` that is a content hash of the canonical payload — so the same
  example is a detectable duplicate anywhere in the pipeline.
- **`core/pipeline.py`** — stage contracts (documents ↔ records kind
  discipline), the removal ledger (every rejection carries reason codes and
  measured evidence), and the run report.

## Stage inventory

| Stage | Kind in → out | What it guarantees |
|:---|:---|:---|
| `IngestStage` | sources → documents | deterministic expansion, per-source license mapping, failures ledgered with error types |
| `CleanStage` | documents → documents | script-safe normalization (ZWJ/ZWNJ preserved), measured signals, opt-in language/license gates |
| `RedactionStage` | documents → documents | PII/secret redaction with audit entries; structural secrets quarantined |
| `SensitivityGateStage` | documents → documents | sensitive documents blocked for external generation without recorded authorization |
| `ExactDedupStage` / `NearDuplicateDedupStage` | documents → documents | first-occurrence-wins; MinHash+LSH candidates verified by exact Jaccard; cluster membership stamped for splitting |
| `GenerationStage` | documents → records | 13 grounded deterministic generators; validation gating; generator crashes isolated; per-doc caps |
| `QualityStage` | records → records | 9 transparent dimensions (value + basis + limitations); policy failures ledgered with measurements |
| `SplitStage` | records → records | whole source groups and duplicate clusters in exactly one split; seeded largest-remainder |

## Design rules that shape everything

1. **Nothing is silently dropped.** Every removal lands in the ledger with
   reason + evidence; the run report doubles as the release evidence trail.
2. **Measured, never asserted.** Dedup precision/recall, leakage counts,
   quality agreement, experiment results — all numbers in this repository
   come from executed runs recorded by the run itself.
3. **Deterministic by default.** Seeded splitters, keyed-hash MinHash (never
   Python's randomized `hash()`), zero-wait retry policies, offline
   generation. Real model providers are opt-in with budgets and typed errors.
4. **Honest labels.** Deterministic scores say "deterministic"; author
   annotations say "author"; synthetic demo data is badged SYNTHETIC. An
   unmeasured metric is not reported at all (the fabricated bias constant
   was deleted, not renamed).
5. **Provenance survives export.** Every exported record carries a `meta`
   column with source ids, generator identity, review status and split —
   extra columns are ignored by trainers, so traceability is free.

## Exporters

`exporters/schemas.py` mirrors the published TRL dataset-format contract
(verified 2026-12-29; see `docs/research-notes.md`); every record is
schema-validated *before* it is written, so an export file cannot contain an
unvalidated record. The bundle writes one file per present family;
`hf_compat.py` emits a `datasets.load_dataset("json", …)`-ready layout with a
card stating the code-license/content-license distinction.

## Governance and lineage

Hash-chained audit log (tamper-evidence), content-addressed dataset versions
(same records → same version), manifests with every mission-required field,
Datasheets-mapped cards, retention policies with transitive deletion
(a source deletion removes every derived record — and the deletion manifest
proves it), and an export approval gate: reviewed coverage, or an explicit
recorded override, never silence.

## Studio

A dependency-free static page (`studio/`) that loads the demo bundle (or your
`records.jsonl` via a local file picker — data never leaves the browser) and
provides nine views over the same artifact formats the CLI produces. Enforced
by tests: no `fetch`/XHR/WebSocket/sendBeacon anywhere in the script.

## Testing strategy

216 tests: unit (every module), contract (provider HTTP behavior against a
local mock server, TRL schema shapes), regression (each fixed P0 defect),
end-to-end (CLI commands over tmp workspaces; the installed console script
was exercised via a real `pip install`), integration (legacy API
compatibility; checkpoint resume across store instances), and studio
(structure + JS validity + no-network + real headless-browser session).
CI runs the suite plus the quickstart on Python 3.10–3.12 and asserts the
split audit is clean before uploading the run artifacts.
