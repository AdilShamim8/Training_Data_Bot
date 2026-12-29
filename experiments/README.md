# Data-centric AI research laboratory

Seven reproducible experiments, each executed during the 2026-12-29 mission
with results recorded by the run itself into `results/` — no number below was
hand-entered. Every results JSON carries the research question, hypothesis,
sample, seed, configuration, measurements, failure cases, limitations and the
exact reproduction command.

Reproduce everything: `for f in experiments/exp*.py; do python "$f"; done`

| # | Experiment | Headline measured result | Result file |
|:--|:---|:---|:---|
| 1 | Exact vs MinHash+LSH dedup (labeled corpus) | exact: P=1.0, R=0.25 (misses 3 of 4 near-dup pairs); minhash: P=1.0, R=1.0; memory 6.1 KiB vs 200.1 KiB | `results/exp1_dedup.json` |
| 2 | Unfiltered vs heuristic quality filtering | retention 30/30 on generated records, 0 false rejections of author-accepted records, 4/4 planted defects caught | `results/exp2_quality_filtering.json` |
| 3 | Random vs source-group-aware splitting | random: 5 group leaks + 5 verbatim 8-gram overlaps; group-aware: 0 and 0 | `results/exp3_leakage.json` |
| 4 | Grounded vs unconstrained (legacy) generation | verbatim support 1.0 on both arms; degenerate-answer rate 0.0 (grounded) vs 1.0 (legacy) | `results/exp4_grounding.json` |
| 5 | Unrestricted vs diversity-aware sampling | entropy 1.961 → 2.322 bits with trade-off: 30 → 15 records, distinct-share 0.833 → 0.733 | `results/exp5_diversity.json` |
| 6 | Bengali vs English pipeline behavior | symmetric: identification confidence 1.0 both, 10 grounded records both (groundedness mean 0.95); ZWJ/ZWNJ preserved through cleaning | `results/exp6_multilingual.json` |
| 7 | Curation vs downstream model perplexity | bigram-LM held-out perplexity: unfiltered 311.9 → deduplicated 275.7 → deduplicated+filtered 261.1 | `results/exp7_quality_vs_model.json` |

## What these results do and do not show

- Scale: every corpus here is the synthetic fixture set (8–62 documents).
  The experiments measure *mechanisms* with controlled data — precision/
  recall mechanics, leakage mechanics, the curation→model-behavior link at
  toy scale. None of these numbers extrapolate to web-scale curation claims
  (see the Lee et al. and DCLM entries in `docs/research-notes.md` for the
  corpus-scale evidence).
- Model in Exp 7 is an add-k smoothed bigram trained from scratch in ~40
  lines — a real trained model and a toy one. The claim tested is
  "curation changes what a model learns," not "dedup improves LLMs."
- Negative/unexpected results recorded honestly: Exp 5's diversity-aware
  policy *lowered* per-record distinct output share (0.833 → 0.733) while
  raising family entropy — a trade-off, not a win; Exp 2's policy retained
  100% of generated records (it is permissive by design on grounded data;
  its value shows in the defect-catch and false-rejection numbers).
- Two experiment bugs were found and fixed *by the experiments themselves*
  before any result was recorded: a truthiness inversion in Exp 5's sampler
  (produced zero records) and an unfair wrapper-format penalty in Exp 4's
  legacy-arm metric.

## Framework

`framework.py` enforces the recording contract: a result missing its research
question, hypothesis or measurements refuses to write. All artifact data is
the repository's own synthetic corpus (MIT with the repository); no external
datasets are consumed.
