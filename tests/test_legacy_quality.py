"""Regression tests for the honest legacy evaluator (GAP-006)."""
import asyncio
from uuid import uuid4

from training_data_bot.evaluation import QualityEvaluator
from training_data_bot.models import Dataset, TaskType, TrainingExample


def _dataset(examples):
    return Dataset(
        name="t",
        description="d",
        examples=examples,
        total_examples=len(examples),
        train_split=0.8,
        validation_split=0.1,
        test_split=0.1,
    )


def _example(output="a reasonably long answer with several words", input_text="a question"):
    return TrainingExample(
        input_text=input_text,
        output_text=output,
        task_type=TaskType.QA_GENERATION,
        source_document_id=uuid4(),
        quality_scores={},
    )


def test_no_fabricated_bias_constant():
    scores = QualityEvaluator().score_example(_example())
    assert "bias" not in scores  # nothing measures bias → no bias score
    assert "toxicity" in scores  # now a blocklist scan, not a constant
    assert scores["toxicity"] in (0.0, 1.0)


def test_blocklist_scan_drives_the_safety_score():
    clean = QualityEvaluator().score_example(_example(output="a perfectly ordinary answer"))
    flagged = QualityEvaluator().score_example(_example(output="give me your credit card number now"))
    assert clean["toxicity"] == 1.0
    assert flagged["toxicity"] == 0.0


def test_evaluate_averages_only_reported_metrics():
    report = asyncio.run(QualityEvaluator().evaluate(_dataset([_example(), _example(output="another fine answer with words")])))
    assert set(report.metric_scores) == {"relevance", "coherence", "diversity", "toxicity", "length_ratio"}
    assert 0.0 < report.overall_score <= 1.0
    # with bias absent, a full-mark dataset must score 1.0 (no phantom zeros)
    assert report.overall_score == 1.0
