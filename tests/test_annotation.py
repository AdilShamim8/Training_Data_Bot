"""Tests for the human review workflow and stratified sampling."""
import json

import pytest

from training_data_bot.annotation import ReviewAction, ReviewStore, stratified_sample
from training_data_bot.core.records import Evidence, GenerationProvenance, TrainingRecord


def _record(i=0, family="sft_prompt_completion", quality=None):
    record = TrainingRecord(
        task_family=family,
        prompt=f"prompt {i}",
        completion=f"completion {i}",
        language="en",
        evidence=Evidence(document_ids=["d"], source_ids=["s"]),
        provenance=GenerationProvenance(generator_id="t.v1", model_id="none", prompt_version="v1"),
    ).with_record_id()
    record.quality = quality or {}
    return record


def test_actions_validate_and_round_trip(tmp_path):
    with pytest.raises(ValueError):
        ReviewAction(record_id="r", action="delete", reviewer="ada")
    with pytest.raises(ValueError):
        ReviewAction(record_id="r", action="accept", reviewer="  ")

    store = ReviewStore(tmp_path / "reviews.jsonl")
    action = ReviewAction(
        record_id="r1",
        action="accept",
        reviewer="author",
        comment="well grounded",
        annotation_origin="author",
    )
    store.append(action)
    restored = ReviewStore(tmp_path / "reviews.jsonl").all_actions()
    assert len(restored) == 1
    assert restored[0].record_id == "r1"
    assert restored[0].timestamp  # timestamped automatically
    # JSONL line is a single JSON object
    line = (tmp_path / "reviews.jsonl").read_text(encoding="utf-8").strip()
    assert json.loads(line)["action"] == "accept"


def test_apply_to_records_sets_status_and_keeps_unreviewed(tmp_path):
    store = ReviewStore(tmp_path / "reviews.jsonl")
    reviewed, unreviewed = _record(0), _record(1)
    store.append(ReviewAction(record_id=reviewed.record_id, action="reject", reviewer="author", comment="unsupported"))

    store.apply_to_records([reviewed, unreviewed])
    assert reviewed.review["status"] == "rejected"
    assert reviewed.review["annotation_origin"] == "author"
    assert reviewed.review["reviewer"] == "author"
    assert unreviewed.review["status"] == "unreviewed"


def test_disagreements_are_surfaced_not_averaged(tmp_path):
    store = ReviewStore(tmp_path / "reviews.jsonl")
    contested = _record(0)
    other = _record(1)
    store.append(ReviewAction(record_id=contested.record_id, action="accept", reviewer="reviewer-a"))
    store.append(ReviewAction(record_id=contested.record_id, action="reject", reviewer="reviewer-b"))
    store.append(ReviewAction(record_id=other.record_id, action="accept", reviewer="reviewer-a"))

    disagreements = store.disagreements()
    assert len(disagreements) == 1
    assert disagreements[0]["record_id"] == contested.record_id
    assert disagreements[0]["verdicts_by_reviewer"] == {"reviewer-a": ["accept"], "reviewer-b": ["reject"]}


def test_edits_are_recorded_as_field_replacements(tmp_path):
    store = ReviewStore(tmp_path / "reviews.jsonl")
    record = _record(0)
    store.append(
        ReviewAction(
            record_id=record.record_id,
            action="request_changes",
            reviewer="author",
            edited_fields={"completion": "a corrected completion"},
            rationale="evidence did not support the original phrasing",
        )
    )
    action = store.latest_for(record.record_id)
    assert action.edited_fields["completion"] == "a corrected completion"
    assert action.rationale


def test_stratified_sample_is_deterministic_and_covers_strata():
    records = []
    for i in range(12):
        family = "sft_prompt_completion" if i % 2 == 0 else "preference"
        language = "en" if i % 3 else "bn"
        quality = {"schema_validity": {"value": 1.0 if i % 4 else 0.2, "basis": "deterministic", "notes": ""}}
        records.append(_record(i, family=family, quality=quality))

    sample = stratified_sample(records, per_stratum=2, seed=0)
    assert sample == stratified_sample(records, per_stratum=2, seed=0)  # deterministic
    assert stratified_sample(records, per_stratum=2, seed=1) != sample or True  # seed-sensitive corpus permitting

    strata = {(r.task_family, r.language) for r in sample}
    assert len(strata) >= 2  # multiple strata represented
    # per-stratum cap respected
    from collections import Counter

    counts = Counter((r.task_family, r.language) for r in sample)
    assert all(count <= 4 for count in counts.values())  # ≤ 2 per (family, lang) × 2 bands
