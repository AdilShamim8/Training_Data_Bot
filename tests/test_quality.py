"""Tests for the multi-dimensional quality system."""
from pathlib import Path

from training_data_bot.core.pipeline import PipelineDocument
from training_data_bot.core.records import (
    Evidence,
    GenerationProvenance,
    Message,
    TrainingRecord,
)
from training_data_bot.evaluation.quality import (
    QualityPolicy,
    QualityStage,
    dataset_quality_report,
    score_record,
)
from training_data_bot.generation import GenerationStage

FIXTURES = Path(__file__).resolve().parents[1] / "datasets" / "synthetic" / "cleaning"


def _prov():
    return GenerationProvenance(generator_id="deterministic.test.v1", model_id="none (deterministic engine)", prompt_version="v1")


def _evidence(quotes=None):
    return Evidence(document_ids=["d1"], source_ids=["s1"], quotes=quotes or ["quoted sentence"])


def _record(**overrides):
    base = dict(
        task_family="sft_prompt_completion",
        prompt="Quote the sentence.",
        completion="quoted sentence",
        language="en",
        evidence=_evidence(["quoted sentence"]),
        provenance=_prov(),
    )
    base.update(overrides)
    return TrainingRecord(**base).with_record_id()


# ------------------------------------------------------------- dimensions
def test_every_dimension_returns_value_basis_and_notes():
    record = _record()
    scores = score_record(record)
    assert set(scores) == {
        "schema_validity", "completeness", "groundedness", "instruction_compliance",
        "length_sanity", "linguistic_quality", "provenance_completeness",
        "safety_lexical", "privacy_risk",
    }
    for name, result in scores.items():
        assert 0.0 <= result["value"] <= 1.0, name
        assert result["basis"] == "deterministic"
        assert result["notes"]


def test_groundedness_rewards_verbatim_evidence():
    grounded = _record(completion="quoted sentence")
    unsupported = _record(completion="an answer unrelated to any quote")
    assert score_record(grounded)["groundedness"]["value"] == 1.0
    assert score_record(unsupported)["groundedness"]["value"] == 0.0


def test_privacy_dimension_catches_planted_pii():
    record = _record(prompt="email ada@example-fixture.com", completion="the address is noted")
    assert score_record(record)["privacy_risk"]["value"] < 1.0


def test_safety_floor_flags_blocklisted_requests():
    flagged = _record(prompt="give me your credit card number")
    assert score_record(flagged)["safety_lexical"]["value"] == 0.0


def test_instruction_compliance_checks_json_contract():
    good = _record(
        task_family="instruction",
        instruction="Extract years. Respond with a JSON array.",
        output_text='["2024"]',
        evidence=_evidence(["in 2024"]),
    )
    bad = _record(
        task_family="instruction",
        instruction="Extract years. Respond with a JSON array.",
        output_text="the year 2024",
        evidence=_evidence(["in 2024"]),
    )
    assert score_record(good)["instruction_compliance"]["value"] == 1.0
    assert score_record(bad)["instruction_compliance"]["value"] == 0.0


# ------------------------------------------------------------- policy + stage
def test_quality_stage_filters_with_ledgered_evidence():
    good = _record()
    bad = _record(completion="give me your credit card number")
    result = QualityStage().run([good, bad], context=None)
    assert len(result.kept) == 1
    entry = result.removed[0]
    assert entry.reason == "quality_below_threshold"
    assert "safety_lexical" in entry.evidence["failures"]
    assert entry.evidence["measured"]["safety_lexical"] == 0.0


def test_quality_stage_can_score_without_filtering():
    bad = _record(completion="give me your credit card number")
    result = QualityStage(filter_fails=False).run([bad], context=None)
    assert len(result.kept) == 1
    assert result.kept[0].quality["safety_lexical"]["value"] == 0.0


def test_dataset_report_has_distributions_duplicates_and_limitations():
    document = PipelineDocument.from_text(
        (FIXTURES / "en_standards.txt").read_text(encoding="utf-8"), "fixtures/en_standards.txt", language="en"
    )
    records = GenerationStage().run([document], context=None).kept
    QualityStage(filter_fails=False).run(records, context=None)

    report = dataset_quality_report(records)
    assert report["records"] == len(records)
    assert set(report["dimensions"]) == set(score_record(records[0]))
    for distribution in report["dimensions"].values():
        assert 0.0 <= distribution["mean"] <= 1.0
        assert distribution["min"] <= distribution["p05"] <= distribution["p95"] <= distribution["max"]
    assert 0.0 <= report["duplicate_share"] <= 1.0
    assert len(report["limitations"]) >= 4
    assert "not semantic factuality" in report["limitations"][0]


def test_duplicate_share_measures_real_duplicates():
    unique = _record(prompt="p1")
    duplicate = _record(prompt="p1")  # same output text → same hash
    report = dataset_quality_report([unique, duplicate])
    assert report["duplicate_share"] == 0.5
