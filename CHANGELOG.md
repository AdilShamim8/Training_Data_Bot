# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project follows
semantic versioning.

## [0.2.0] — in development (`feat/training-data-engineering-platform`)

### Fixed
- **GAP-003** — split exports now write train/validation/test artifacts for JSONL,
  JSON *and* CSV (previously JSON/CSV silently ignored `split_data`), and
  `DatasetExporter.export()` returns the path of the train artifact actually
  written instead of a path that never existed on disk.
- **GAP-004** — requesting a declared-but-unimplemented task type (e.g. `NER`,
  `RED_TEAMING`, `INSTRUCTION_RESPONSE`) now raises `UnsupportedTaskTypeError`
  instead of producing training examples whose output is the literal string
  `"Not implemented task type"`.
- **GAP-005** — loader-supplied metadata (e.g. `extraction_method`) is captured
  into `Document.metadata` instead of being silently dropped by pydantic's
  extra-field handling.

### Changed
- **GAP-002** — setup instructions are portable across Windows, macOS and Linux;
  the machine-specific `D:\Training_Data_Bot-main` path is gone. Standard
  `pip install -e .` flow with optional extras.
- **GAP-015** — the package no longer describes itself as "Enterprise-grade …
  using Decodo Python automation"; placeholder clients and the deterministic,
  tutorial-oriented scope are stated explicitly. The placeholder
  `team@company.com` contact was replaced with the maintainer identity.
- **GAP-020** — dependencies split into core (pydantic, httpx, beautifulsoup4,
  PyMuPDF) and optional extras (`docx`, `parquet`, `hf`, `dev`); DOCX support is
  no longer a mandatory import path. `requirements.txt` remains as the full
  legacy set.

### Added
- `pyproject.toml` packaging (GAP-010, partial — the CLI entry point arrives with
  the CLI module).
- First automated test suite: export/split contracts, task manager behavior,
  loader provenance capture (GAP-011, partial — the repository previously had
  zero tests).
- `.gitignore`; 13 committed `__pycache__` bytecode files removed (GAP-001).
- Verified recovery report, gap register and research notes under `docs/`.

## [0.1.0] — baseline (`48b4b0b`)

- Initial tutorial implementation: PDF/text/web ingestion, overlapping chunker,
  deterministic QA/classification/summarization generators, heuristic quality
  evaluator, JSONL/JSON/CSV export with positional splits.
