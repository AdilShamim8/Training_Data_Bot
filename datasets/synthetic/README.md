# Synthetic fixture corpora

Original, machine-written corpora generated for this repository's tests,
examples and experiments. They contain **no personal data, no third-party
content, and no scraped material**.

- `cleaning/` — English and Bengali documents used by cleaning, language and
  quality experiments (4 documents).
- `dedup/` — a duplicate-detection benchmark: 8 documents with a
  `labels.json` ground truth (one byte-identical pair, two single-word-edit
  near-duplicate pairs, four uniques covering EN and BN).

## License

These fixtures are part of the repository and covered by its MIT license.
They may be freely used with the software.

## Provenance

Generated 2026-12-29 for the training-data-engineering-platform mission.
The Bengali documents were written as plain, simple technical prose; they
are language examples, not authoritative content.
