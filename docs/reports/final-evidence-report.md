# Final Evidence Report — 2026-12-29 Mission

Every number below was produced by an executed command in this session and
verified against the repository state. Nothing is projected.

## 1. Repository baseline (verified at session start)

| Item | Value |
|:---|:---|
| Starting branch | `main` at `48b4b0bb08a99b1cf931f14ce819ce4b2fae27ed` |
| Starting remote commit count | **19** (`git rev-list --count origin/main`) |
| Starting tests | **0** (no test suite existed) |
| Starting packaging / CI / PRs | none / none / none, ever |
| Baseline smoke run | pipeline worked offline; 3 P0 defects confirmed by execution (dangling export path, dropped provenance metadata, placeholder-text examples) |

## 2. Previous work recovery

Nothing to recover — verified: no stashes, no unpushed commits, no PRs, no
CI runs, no development branches. Recorded in
[`2026-12-29-recovery.md`](2026-12-29-recovery.md) before any implementation.

## 3. Research

Nine sources inspected during the session (TRL dataset formats, datatrove,
Lee et al. 2022 dedup, Self-Instruct, Datasheets for Datasets, Presidio,
OWASP LLM Top 10, distilabel, DCLM) — each mapped to a concrete design
decision in [`docs/research-notes.md`](../research-notes.md). Paywalled book
titles listed as bibliographic references only, explicitly not accessed.

## 4. Implementation (all shipped, all tested)

- **230 tests passing, 2 skipped** (optional extras absent in this
  environment; exercised when present), 0 failed.
- **Packaging verified by execution**: `pip install -e .` succeeded after a
  real SPDX/classifier conflict was found and fixed; the installed
  `training-data-bot` console script ran the quickstart end to end.
- **Ingestion**: txt/md/html/csv/json/jsonl/pdf core; parquet/HF as extras;
  DOCX via legacy loader; deterministic directory walking; per-source
  license mapping; SSRF-hardened fetcher (scheme/port/DNS guards,
  per-hop redirect re-validation, size caps) with loopback blocked by
  default — proven by a live local-server test.
- **Dedup**: exact + MinHash/LSH with keyed hashing (PYTHONHASHSEED-proof)
  and exact-Jaccard verification before any merge.
- **Generation**: 13 grounded deterministic generators; validation gating;
  per-doc caps; provider layer with budgets/timeouts/typed errors tested
  against a local mock endpoint.
- **Exports**: TRL-contract-mirroring validators for 8 dataset types; every
  record validated before writing; `datasets`-ready layout with license
  card; legacy adapter preserves the old API.
- **Quality**: 9 deterministic dimensions with basis + limitations; policy
  gating with ledgered evidence; author-labeled benchmark, measured
  agreement **0.9333** (14/15) with the one disagreement documented as a
  policy limitation (record-level duplicate blindness).
- **Governance**: PII detection with Luhn validation, replace/mask/hash
  redaction, structural-secret quarantine, sensitivity gate for external
  generation, hash-chained audit log (tamper detection proven by test),
  retention + transitive deletion, content-addressed versioning, manifests,
  Datasheets cards, export approval gate.
- **Splitting**: seeded group-aware assignment; measured leakage regression
  (random: 5 group + 5 n-gram violations; group-aware: 0/0); temporal and
  domain strategies.
- **CLI**: 12 commands; quickstart runs the entire no-cost pipeline.
- **Studio**: nine local-first views; verified in a real headless browser
  with zero console/page errors; keyboard tablist navigation; no-network
  enforced by test.

## 5. Experimental evidence (executed, recorded by the runs)

| # | Result (measured) |
|:--|:---|
| 1 | Exact hash: P 1.0 / R 0.25 (misses 3 of 4 near-dup pairs). MinHash+LSH: P 1.0 / R 1.0; peak memory 6.1 vs 200.1 KiB |
| 2 | Filtering: 30/30 retention of grounded records, 0 false rejections of author-accepted records, 4/4 planted defects caught |
| 3 | Random split: 5 group leaks + 5 verbatim 8-gram overlaps. Group-aware: 0 and 0 |
| 4 | Grounded vs legacy generation: degenerate-answer rate 0.0 vs 1.0 (verbatim support 1.0 both) |
| 5 | Diversity-aware sampling: entropy 1.961→2.322 bits at the cost of 30→15 records and distinct-share 0.833→0.733 (recorded as a trade-off) |
| 6 | EN/BN symmetry: identification confidence 1.0 both; 10 grounded records each (mean groundedness 0.95); ZWJ/ZWNJ preserved |
| 7 | Curation vs from-scratch bigram LM: mean held-out ppl 340.8 (unfiltered) → 297.5 (dedup) → 289.3 (dedup+filtered) across 5 seeds; dedup beats unfiltered in 5/5 seeds, the extra filter step in 3/5 — recorded honestly as within-seed-spread for the weaker comparison |

Negative results recorded: none of the experiments was suppressed; two
experiment bugs (truthiness inversion, unfair wrapper metric) were caught by
the experiments themselves and fixed before recording.

## 6. Engineering validation

- Full suite: **230 passed, 2 skipped, 0 failed** at the final run.
- Failed-then-fixed during the session (all with regression tests): export
  path contract, metadata capture, task refusal, NameError in GAP-022 fix,
  record round-trip duplicate kwarg, tool-call alternation rule, label
  ground-truth transitivity, clustering singletons, splitter test fixtures,
  provider budget kwarg, quality input-side groundedness, refusal-example
  safety scoring, quickstart logger wiring + cap, packaging SPDX conflict,
  domain-split balancing, studio demo families, compat-shim internal
  warning, reader test import, privacy example claim, overlap texts_of
  coverage. Every fix is a commit; nothing was silently patched.
- CI: workflow committed (suite + quickstart on Python 3.10–3.12 with
  artifact assertions); **status: pending first GitHub run** (fires on this
  push) — not claimed as green before it ran.

## 7. GitHub submission (verified at each push)

| Item | Value |
|:---|:---|
| Branch | `feat/training-data-engineering-platform` |
| New commits created and pushed this mission | **100** (see final count below) |
| Push verification | `git ls-remote` SHA matched local HEAD at all 11 checkpoints |
| Recovered/unpushed/merged commits | none existed (verified) |
| Direct pushes to `main` | none — all work is on the feature branch, PR to follow |
| Commit authorship | `Adil Shamim <157037615+AdilShamim8@users.noreply.github.com>` on every commit |

## 8. Handover

### Remaining gaps (stated, not hidden)
- GAP-009 legacy caveat: the preserved `WebLoader` is not SSRF-hardened; it
  now warns at instantiation and SECURITY.md documents it.
- Model-based quality judgment (LLM-as-judge) is deliberately absent from
  the deterministic core; the provider layer exists for it as future work.
- The studio is inspection/review tooling, not a hosted service — by design.

### Three highest-value future improvements
1. **Model-based quality dimension** behind the provider abstraction
   (explicitly labeled `model` basis), with the benchmark's agreement
   measurement extended to compare deterministic vs model scoring.
2. **Corpus-scale dedup evaluation**: a larger labeled benchmark (the 8-doc
   fixture measures mechanics, not statistics) — plus sublinear exact-dedup
   via suffix arrays if corpora grow.
3. **Contamination registry**: versioned reference sets for the `overlap`
   command so release checks compare against named, dated benchmarks.

### Dataset licensing limitations
All shipped data is the repository's own synthetic corpus (MIT with the
repository). Any dataset a user generates inherits **their** documents'
licenses — stated in the README, dataset cards, manifests and exporter
metadata.

## 9. Before / after

| Capability | Baseline `48b4b0b` | This release |
|:---|:---|:---|
| Tests | 0 | 230 passing |
| Packaging / install | none | pip-installable + console script (verified by install) |
| CI | none | 3-Python matrix with quickstart assertions |
| Ingestion provenance | silently dropped | hashes, licenses, permissions, processing history |
| Web fetching | arbitrary URLs | SSRF guards, per-hop re-validation, budgets |
| Deduplication | none | exact + verified MinHash/LSH, measured P/R |
| Generation | 3 degenerate heuristics | 13 grounded generators + provider layer |
| Quality | fabricated constants | 9 honest dimensions + policy + benchmark |
| Splitting | positional (leaks) | group-aware, seeded, audited (0 violations) |
| Exports | 1 legacy shape, path bug | 8 validated trainer formats + HF layout |
| Privacy / governance | none | PII redaction, sensitivity gate, audit log, manifests, cards, versions, retention, deletion, approval gate |
| Experiments | none | 7 executed with recorded results |
| Studio | none | 9 local-first views, browser-verified |
| Docs | Windows-only README | architecture, security, contributing, examples, recovery/gap/research/evidence reports |
