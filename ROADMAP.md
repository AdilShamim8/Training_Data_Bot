# Roadmap

Where the platform goes next, in priority order. Items are commitments of
direction, not of schedule; each lands behind tests and honest labels.

## 0.3 — model-based judgment, explicitly labeled

- **Model-based quality dimension** behind the existing provider
  abstraction: opt-in, budgeted, and labeled `basis: model` — never mixed
  into deterministic scores. The author-labeled benchmark extends to
  measure deterministic-vs-model agreement, the same way it caught the
  groundedness input-side defect.
- **Structured-output generation** via the provider `response_format`
  contract, feeding the existing structured-output validation.
- **LLM-as-preference-annotator** with `preference_source: model`, kept
  strictly separate from human preferences in stores and exports.

## 0.4 — corpus-scale machinery

- **Larger labeled dedup benchmark** (the 8-document fixture measures
  mechanics; recall/precision claims need hundreds of labeled pairs) and a
  sublinear exact-dedup path (suffix-array based) for million-document
  corpora.
- **Contamination registry**: versioned, dated reference sets for the
  `overlap` command, so a release check can state "checked against
  benchmarks X, Y (versions, dates)" instead of an unnamed file.
- **Streaming ingestion** for sources larger than memory (the stage
  contracts already stream-shaped; the checkpoint store keys make resumable
  streaming natural).

## 0.5 — studio depth

- **Review round-trip**: load a review log back into the studio (currently
  export-only) with disagreement resolution UI.
- **Pipeline run diffing**: two `pipeline_report.json` files side by side —
  what changed between dataset versions, driven by the existing report
  schema.
- **Optional local server mode** for teams that want file-system access,
  remaining local-first (no cloud calls) by construction.

## Standing non-goals

- **No silent anything**: no silent drops, no silent defaults with cost or
  licensing consequences (there is no default model, and there will not be
  one).
- **No fabricated claims**: an unmeasured metric stays unreported; negative
  results stay recorded.
- **No paywalled core**: the deterministic, offline pipeline remains the
  default path with zero API cost.
