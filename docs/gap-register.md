# Verified Gap Register

Phase One audit of the `48b4b0b` baseline. Every `verified` entry was confirmed by
reading the source and/or executing the pipeline during this session (see
[`docs/reports/2026-12-29-recovery.md`](reports/2026-12-29-recovery.md) for the
executed evidence). `proposed` entries are planned capabilities, not defects.

Status legend: `open` → `in-progress` → `fixed` / `resolved` / `blocked`.

| ID | Class | Sev | Finding (evidence) | Status |
|:---|:--|:--|:---|:--|
| GAP-001 | hygiene | P0 | 13 `__pycache__/*.pyc` files committed (`git ls-files '*__pycache__*'`) | **fixed** — `3fd59b8` |
| GAP-002 | docs | P0 | Machine-specific Windows path `D:\Training_Data_Bot-main` in README setup (README "Step-by-step" section); instructions are Windows-only although macOS/Linux are claimed targets | **fixed** — `74fd2be` |
| GAP-003 | correctness | P0 | `export_dataset` returns a path that does not exist when `split_data=True` (baseline run: `returned path exists: False`); for `json`/`csv` the `split_data` flag is silently ignored — full dataset written instead of splits (`storage/exporter.py`) | **fixed** — `0a6a98c` |
| GAP-004 | correctness | P0 | Unimplemented task types (`NER`, `RED_TEAMING`, `INSTRUCTION_RESPONSE` in `TaskType`) produce examples whose output is the literal string `"Not implemented task type"` (baseline run; `tasks/manager.py`) | **fixed** — `b0f9255` |
| GAP-005 | provenance | P0 | Loader metadata (`extraction_method`) is silently dropped by pydantic v2 extra-field handling; `Document.metadata` and `TrainingExample.metadata` are `{}` at runtime (baseline run) | **fixed** — `38fac21` |
| GAP-006 | honesty | P0 | `QualityEvaluator.score_example` hardcodes `bias = 0.95` and `toxicity = 0.98` for every example — fabricated scores presented as measured metrics (`evaluation/quality_evaluator.py`) | open |
| GAP-007 | leakage | P0 | Exporter splits examples by position with no grouping: overlapping chunks of the same document land across train/validation/test (`storage/exporter.py::_split_examples`) | open |
| GAP-008 | dedup | P0 | No duplicate detection of any kind; overlapping chunking actively multiplies near-duplicate examples (no dedup module exists) | open |
| GAP-009 | security | P1 | `WebLoader` fetches arbitrary URLs with no SSRF guard (localhost/metadata IPs reachable), no redirect cap, no response-size cap (`sources/web.py`) | open |
| GAP-010 | packaging | P1 | No `pyproject.toml`/`setup.py`: package not pip-installable, no console script, no extras split | in-progress — `1f58aa3` (CLI entry point pending) |
| GAP-011 | tests | P1 | Zero automated tests exist | in-progress — `0a6a98c` (11 tests; suite grows per workstream) |
| GAP-012 | ci | P1 | No CI workflow directory | open |
| GAP-013 | licensing | P1 | No license/permission tracking for ingested documents; README does not state that the code's MIT license does not cover third-party source documents or generated datasets | in-progress — README clarified in `74fd2be`; per-document tracking pending |
| GAP-014 | privacy | P1 | No PII detection or redaction: personal data in sources flows unmodified into exported datasets | open |
| GAP-015 | honesty | P2 | Package docstring claims "Enterprise-grade … using Decodo Python automation"; placeholder email `team@company.com`; both unsupported (module docstrings in `__init__.py`) | **fixed** — `338b0a3`, `74fd2be` |
| GAP-016 | quality | P2 | Quality is a single arbitrary averaged score; no per-dimension transparency, no rejection reasons, no policy configuration | open |
| GAP-017 | formats | P2 | Only the legacy JSONL/JSON/CSV record shape is exported; no validated trainer-compatible formats (SFT prompt-completion, conversational messages, preference pairs, prompt-only/GRPO) | open |
| GAP-018 | splitting | P2 | Splits ignore seeds/stratification; `int()` truncation makes proportions drift; no cross-split contamination audit | open |
| GAP-019 | generation | P2 | Deterministic generators produce degenerate examples: the "answer" is a prefix of the prompt text; QA answer is the first 220 characters of the passage (`tasks/generators.py`) | open |
| GAP-020 | deps | P2 | All five dependencies are mandatory for import although DOCX/PDF are optional paths; no extras; no dev requirements | **fixed** — `1f58aa3` |
| GAP-021 | modernization | P3 | `datetime.utcnow()` (deprecated since Python 3.12) used in hot paths (`bot.py`, `models.py`, `sources/base.py`) | open |
| GAP-022 | errors | P2 | `ValueError` leaks from `get_document_type` on unknown suffixes instead of the documented `DocumentLoadError` taxonomy (`sources/base.py`) | open |
| GAP-023 | studio | P2 | (proposed) No interactive inspection/review interface | open |
| GAP-024 | experiments | P1 | (proposed) No reproducible experiments; no measured evidence for curation decisions | open |
| GAP-025 | annotation | P1 | (proposed) No human review workflow; automated scores cannot be audited or overridden | open |
| GAP-026 | interop | P2 | (proposed) No Parquet / Hugging Face datasets interoperability | open |
| GAP-027 | reliability | P2 | No checkpointing or resumability: a failed run restarts from zero; no duplicate-safe execution guarantees | open |
| GAP-028 | governance | P2 | (proposed) No manifests, dataset cards, versioning, audit log, retention or deletion support | open |

## Acceptance criteria (selected P0s)

- **GAP-003 fixed** when: for every format, split export writes train/validation/test
  artifacts for all of jsonl/json/csv and the returned path exists on disk; covered by
  tests.
- **GAP-004 fixed** when: requesting an unimplemented task type raises a documented
  error and produces no examples; covered by tests.
- **GAP-005 fixed** when: loader-supplied metadata is retrievable from
  `Document.metadata` at runtime; covered by tests.
- **GAP-006 fixed** when: no metric is reported without a real computation behind it;
  fabricated constants are removed; replacement dimensions document their formulas and
  limitations.
- **GAP-007 fixed** when: a seeded, source-group-aware splitter exists, chunks of one
  document never span train/test, and a cross-split overlap audit reports zero
  leakage on a controlled corpus; covered by tests.
- **GAP-008 fixed** when: exact (content-hash) and near-duplicate (MinHash+LSH)
  detection exist with configurable thresholds, removal reasons recorded, and
  Bengali+English fixtures; covered by tests.

This register is the working backlog for Workstreams A–J. Statuses are synced with
the commits that close each gap — a closing commit both fixes the gap and references
its GAP id, and the status column records that commit's short SHA.
