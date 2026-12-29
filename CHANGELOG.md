# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project follows
semantic versioning.

## [0.2.0] — release candidate (`feat/training-data-engineering-platform`)

The 2026-12-29 mission: transformation from a 19-commit tutorial into a
training-data engineering platform. Baseline `48b4b0b` → this release.

### Added
- **Core architecture** — document provenance (stable ids, content hashes,
  licenses, permissions, processing history), canonical TrainingRecord model
  for 8 task families with per-family validation, structured JSONL logging,
  retry/budget/bounded-concurrency utilities, pipeline stage contracts with a
  removal ledger, content-keyed checkpointing for resumable runs.
- **Ingestion** — reader registry (txt/md/html/csv/json/jsonl/pdf, parquet +
  HF as extras) with deterministic directory walking, per-source license
  mapping, failure ledgering, and an SSRF-hardened web fetcher (scheme/port/
  DNS-address allowlists, per-hop redirect re-validation, size caps).
- **Cleaning** — script-safe normalization (ZWJ/ZWNJ preserved for Indic
  scripts), honest token counting, script-based language identification,
  measured repetition/corruption signals, configurable cleaning policy with
  ledgered evidence; language and license gates opt-in only.
- **Deduplication** — stable (PYTHONHASHSEED-independent) MinHash + LSH with
  exact-Jaccard-verified clustering, exact-hash stage, cluster metadata for
  group-aware splitting, cross-dataset n-gram overlap detection, and a
  precision/recall evaluation harness against a labeled fixture corpus.
- **Generation** — 13 deterministic grounded generators (quote-QA, cloze,
  continuation, extraction, classification, extractive summary, code,
  multi-turn, tool-use with real local tool execution, preference pairs with
  a stated ordering rule, unanswerable, refusal, error correction) plus
  optional OpenAI-compatible/HF providers with budgets, timeouts, typed
  errors and no default model.
- **Training formats** — TRL-contract-mirroring schema validators for 8
  dataset types; per-family exporters that never write an unvalidated record;
  JSONL/JSON/CSV/Parquet writers; `datasets`-ready layout; legacy adapter.
- **Quality + annotation** — 9 transparent deterministic dimensions with
  basis and limitations, policy gating with evidence, dataset reports with
  distributions and a cannot-measure list; append-only human review store
  with reviewer provenance, disagreement surfacing, stratified sampling;
  author-labeled benchmark (measured agreement 0.9333) that caught a real
  groundedness defect during construction.
- **Privacy + governance** — PII/secret detection (Luhn-validated) with
  replace/mask/hash redaction, sensitivity classification with an external-
  provider boundary, hash-chained audit log, retention policies, transitive
  source deletion, content-addressed dataset versioning, manifests,
  Datasheets-mapped dataset cards, export approval gate (reviewed or
  explicitly-overridden, never silent).
- **Splitting** — seeded source-group-aware assignment, cross-split audit
  (identity/group/8-gram), temporal and domain-aware strategies.
- **CLI** — `training-data-bot` with ingest/clean/generate/evaluate/
  deduplicate/split/export/inspect/manifest/quickstart, plus `verify`
  (records vs manifest, nonzero exit on drift), `overlap` (n-gram
  contamination flags against a reference file) and `apply-review` (stamp
  review-log verdicts onto records with disagreement surfacing);
  quickstart runs the full offline no-cost pipeline end to end.
- **Training Data Studio** — nine-view local-first static app (pipeline
  builder, explorer, quality dashboard, review, preference annotation,
  lineage, split inspector, export manager, research dashboard); your data
  never leaves the browser; verified headlessly with zero console errors.
- **Research laboratory** — 7 executed experiments with recorded measured
  results (dedup P/R, filtering retention/false-rejections, leakage,
  grounding degeneracy, diversity trade-off, multilingual symmetry, curation
  vs bigram-LM perplexity with a five-seed variance arm) and stated
  limitations.
- **Reliability** — content-keyed checkpointing with crash-resume proven
  across store instances; `run_pipeline` byte-deterministic for fixed
  sources+seed (regression-tested).
- **Manifest verification** — recompute hash/count/composition from records
  and name every mismatch against the manifest.
- **Examples** — six runnable scripts covering the main workflows
  (`examples/`), all executed in-session.
- **Docs** — SECURITY.md (boundary table + caveats), CONTRIBUTING.md
  (trust rules + stage-authoring guide), docs/architecture.md, ROADMAP.md.
- **Tests + CI** — 230 tests; GitHub Actions matrix (Python 3.10–3.12)
  running the suite and the quickstart with artifact assertions.
- **Docs** — verified recovery report, 28-gap register with closure
  evidence, research notes mapping every inspected source to its design
  decision.

### Fixed
- GAP-003 (dangling export path; JSON/CSV ignoring `split_data`),
  GAP-004 (placeholder-text training examples), GAP-005 (dropped loader
  metadata), GAP-006 (fabricated bias/toxicity constants; overall score
  could exceed 1.0 via length_ratio), GAP-019 (degenerate prefix answers),
  GAP-021 (deprecated `utcnow` routed through a warning shim that preserves
  values), GAP-022 (bare ValueError), GAP-002/015 (Windows-only paths,
  unsupported "enterprise" claims), GAP-001 (committed bytecode),
  GAP-020 (mandatory optional deps).

### Known limitations (stated, not hidden)
- The legacy async API and placeholder clients remain for compatibility;
  the legacy `WebLoader` is not SSRF-hardened (the modern fetcher is) and
  now warns at instantiation.
- Deterministic quality/safety dimensions are heuristics with stated
  limitations; redaction never guarantees anonymization; experiments are
  mechanism demonstrations at synthetic-corpus scale — the Exp 7
  five-seed arm shows the weaker comparison sitting within seed spread.
- CI had not yet run on GitHub when this entry was written; the first run
  fires on the branch push that carries it.

## [0.1.0] — baseline (`48b4b0b`)

- Initial tutorial implementation: PDF/text/web ingestion, overlapping chunker,
  deterministic QA/classification/summarization generators, heuristic quality
  evaluator, JSONL/JSON/CSV export with positional splits.
