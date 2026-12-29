# AGENTS.md — repository instructions for AI coding agents

The fastest way to be useful here without breaking what makes this
repository valuable.

## The trust contract (read first)

This repository's product is *trustworthy claims about data*. Four rules
override everything else:

1. **Never fabricate.** No invented metrics, experiment results, citations,
   reviews or benchmark numbers. If a number isn't produced by an executed
   command, it doesn't get written. Negative results are recorded, not
   hidden.
2. **No silent drops.** Pipeline removals must land in the removal ledger
   with reason codes and measured evidence. Silent deletion of data — or of
   a failing test — is the worst thing an agent can do here.
3. **Determinism.** Reproducible outputs must never touch Python's
   randomized `hash()` — use the keyed hashing in
   `training_data_bot/deduplication/minhash.py`. Splitters take seeds.
   Tests must not depend on wall-clock, network or dict ordering.
4. **Honest labels.** Scores carry their basis (`deterministic` / `model` /
   `human`); synthetic data says synthetic; author annotations say author.
   An unmeasured dimension is omitted, never faked (the fabricated
   `bias=0.95` constant was this project's original sin — see GAP-006).

## Map

- `training_data_bot/core/` — provenance, canonical records, pipeline
  contracts, checkpointing, resilience, logging, compat
- `training_data_bot/sources/` — reader registry, SSRF-hardened fetcher,
  ingest stage (legacy async loaders preserved at the top level)
- `training_data_bot/preprocessing/` — normalization (ZWJ/ZWNJ-safe),
  signals, language ID, cleaning policy
- `training_data_bot/deduplication/` — MinHash/LSH, clustering, stages,
  P/R evaluation harness
- `training_data_bot/generation/` — grounded deterministic generators,
  provider layer (budgets, typed errors)
- `training_data_bot/evaluation/` — 9-dimension quality system, legacy
  evaluator, author-labeled benchmark
- `training_data_bot/annotation/` — review store, stratified sampling
- `training_data_bot/governance/` — PII, redaction, sensitivity, audit
  log, retention, approval
- `training_data_bot/lineage/` — manifests, versioning, cards,
  verification
- `training_data_bot/splitting/` — group-aware/temporal/domain splitters,
  cross-split audit
- `training_data_bot/exporters/` — TRL-mirroring schema validators,
  per-family exporters, HF layout, legacy adapter
- `experiments/` — recorded results; only `framework.py` writes them
- `studio/` — static local-first app; NO network primitives ever
- `datasets/synthetic/` — the only acceptable fixture source
- `docs/` — gap register (single source of status truth), research notes,
  reports

## Workflow

```bash
pip install -e ".[dev]"
python -m pytest tests/          # must be green before any commit
training-data-bot quickstart --out-dir runs/smoke
```

- Match the repo's commit style: `type(scope): summary` + a body stating
  what and why. One coherent improvement per commit; never fragment, never
  mix.
- Every fix ships with the regression test that would have caught it.
- Update `docs/gap-register.md` in the same commit that closes a gap.
- Experiments: run through `experiments/framework.py` (it refuses to record
  results missing question/hypothesis/measurements and writes provenance
  itself). Never hand-edit `experiments/results/*.json`.
- Studio changes: keep `node --check studio/studio.js` green and add no
  `fetch`/XHR/WebSocket/sendBeacon (a test enforces this).
- New stages: subclass `PipelineStage`, ledger every removal, add unit +
  composition tests, update the stage inventory in `docs/architecture.md`.

## Things that look wrong but are deliberate

- The legacy async API, placeholder clients and unhardened `WebLoader` are
  **preserved on purpose** (compatibility); the WebLoader warns at
  instantiation. Don't delete them; don't "fix" them by silently changing
  behavior.
- `tests/` contains a few tests asserting that *bad things are refused*
  (unimplemented task types, half-configured providers, private-key
  quarantine). Those failures are the contract.
- Benchmark agreement is 0.9333, not 1.0 — the one disagreement is a
  documented limitation (record-level duplicate blindness), not a bug to
  "fix" away.
