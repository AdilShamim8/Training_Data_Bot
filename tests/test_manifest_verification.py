"""Tests for manifest verification."""
import json

from training_data_bot.core.records import Evidence, GenerationProvenance, TrainingRecord
from training_data_bot.lineage import build_manifest
from training_data_bot.lineage.verify import verify_against_manifest


def _records(n=4):
    records = []
    for i in range(n):
        record = TrainingRecord(
            task_family="sft_prompt_completion",
            prompt=f"p{i}",
            completion=f"c{i}",
            language="en",
            evidence=Evidence(document_ids=["d"], source_ids=["s"]),
            provenance=GenerationProvenance(generator_id="t", model_id="none", prompt_version="v1"),
        ).with_record_id()
        record.split = "train" if i < 3 else "test"
        records.append(record)
    return records


def test_matching_records_verify_clean():
    records = _records()
    manifest = build_manifest(records, version="1.0.0")
    result = verify_against_manifest(records, manifest)
    assert result["verified"] is True
    assert result["mismatches"] == []
    assert result["dataset_version"] == "1.0.0"


def test_changed_records_fail_with_named_mismatches():
    records = _records()
    manifest = build_manifest(records, version="1.0.0")

    changed = _records(3)  # fewer records, different content
    result = verify_against_manifest(changed, manifest)
    assert result["verified"] is False
    joined = " | ".join(result["mismatches"])
    assert "content hash" in joined
    assert "record count" in joined


def test_review_status_drift_is_caught():
    records = _records()
    manifest = build_manifest(records, version="1.0.0")
    records[0].review = {"status": "accepted"}  # post-manifest review edit
    result = verify_against_manifest(records, manifest)
    assert result["verified"] is False
    assert any("by_review_status" in m for m in result["mismatches"])


def test_absent_composition_axes_are_not_checked():
    manifest = {"dataset_version": "9.9.9", "content_hash": "x", "record_count": 1}
    result = verify_against_manifest(_records(1), manifest)
    # record_count mismatches (1 == 1 actually) — hash mismatches; axes absent -> unchecked
    assert result["checked"]["composition_axes"] == []
    assert result["verified"] is False
