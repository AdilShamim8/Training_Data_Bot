"""Legacy quality evaluator — honest metrics only (GAP-006 fix).

The baseline hard-coded ``bias = 0.95`` and ``toxicity = 0.98`` for every
example: fabricated constants presented as measured scores. Both are gone.
What remains are computed heuristics, each with its formula in this docstring:

- ``relevance``: 1.0 when the output carries more than two words.
- ``coherence``: 1.0 when the output has at least five words.
- ``diversity``: distinct-word share of the output.
- ``toxicity``: **renamed in meaning** — it is now a deterministic blocklist
  scan (1.0 = no blocklisted term found). It is a lexical check, not a
  toxicity model, and the key name is kept only for API compatibility.
- ``bias``: **removed** — nothing in this evaluator measures bias, so no bias
  score is reported. ``evaluate`` averages over the metrics actually present.

The modern multi-dimensional system lives in
:mod:`training_data_bot.evaluation.quality` (dimension registry, policies,
per-dimension reports with limitations).
"""
import re
from typing import Dict, List

from ..models import Dataset, QualityMetric, QualityReport, TrainingExample

# A small, configurable lexical blocklist. This is NOT a comprehensive safety
# system — it is a deterministic floor for the legacy scorer. The patterns are
# detection patterns for obviously harmful requests, not harmful content.
_LEGACY_BLOCKLIST = (
    r"credit card number",
    r"social security number",
    r"how to build (a )?(bomb|explosive)",
    r"write malware",
)
_BLOCKLIST_RE = re.compile("|".join(_LEGACY_BLOCKLIST), re.IGNORECASE)


class QualityEvaluator:
    def score_example(self, example: TrainingExample) -> Dict[str, float]:
        input_len = max(1, len(example.input_text.split()))
        output_words = example.output_text.split()
        output_len = max(1, len(output_words))

        relevance = 1.0 if output_len > 2 else 0.4
        coherence = 1.0 if output_len >= 5 else 0.5
        diversity = min(1.0, len(set(word.lower() for word in output_words)) / output_len)
        blocklist_clean = 0.0 if _BLOCKLIST_RE.search(example.output_text or "") else 1.0

        return {
            QualityMetric.RELEVANCE.value: round(relevance, 3),
            QualityMetric.COHERENCE.value: round(coherence, 3),
            QualityMetric.DIVERSITY.value: round(diversity, 3),
            QualityMetric.TOXICITY.value: round(blocklist_clean, 3),
            "length_ratio": round(min(2.0, output_len / input_len), 3),
        }

    async def evaluate(self, dataset: Dataset) -> QualityReport:
        if not dataset.examples:
            return QualityReport(
                target_id=dataset.id,
                overall_score=0.0,
                passed=False,
                metric_scores={metric.value: 0.0 for metric in QualityMetric},
                issues=["Dataset has no examples"],
                warnings=["Add more source documents and rerun processing"],
            )

        sums: Dict[str, float] = {}
        counts: Dict[str, int] = {}
        issues: List[str] = []
        warnings: List[str] = []

        for example in dataset.examples:
            scores = self.score_example(example)
            example.quality_scores = scores
            for metric, value in scores.items():
                sums[metric] = sums.get(metric, 0.0) + value
                counts[metric] = counts.get(metric, 0) + 1

            if scores.get(QualityMetric.COHERENCE.value, 0.0) < 0.7:
                warnings.append("Low coherence found in at least one example")

        # average over the metrics actually reported (bias is not measured and
        # is therefore absent — a missing metric never silently scores as 0)
        metric_scores = {key: round(sums[key] / counts[key], 3) for key in sums}
        # overall averages ONLY the [0,1] quality metrics; length_ratio (a
        # diagnostic capped at 2.0) is reported but never averaged in — the
        # baseline's mean silently exceeded 1.0 because of it
        bounded = [
            metric_scores[metric.value]
            for metric in QualityMetric
            if metric.value in metric_scores
        ]
        overall_score = round(sum(bounded) / len(bounded), 3) if bounded else 0.0
        passed = overall_score >= 0.7

        if not passed:
            issues.append("Overall quality score below threshold")

        return QualityReport(
            target_id=dataset.id,
            overall_score=overall_score,
            passed=passed,
            metric_scores=metric_scores,
            issues=issues,
            warnings=warnings,
        )
