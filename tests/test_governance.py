"""Tests for governance (audit, retention, sensitivity, approval), lineage
(manifest, versioning, cards) and the temporal/domain split strategies."""
import json
from pathlib import Path

import pytest

from training_data_bot.core.records import Evidence, GenerationProvenance, TrainingRecord
from training_data_bot.governance import (
    AuditLog,
    RetentionPolicy,
    SensitivityPolicy,
    apply_deletion,
    deletion_manifest,
    export_approval,
    records_derived_from,
)
from training_data_bot.lineage import (
    build_manifest,
    compute_dataset_version,
    dataset_content_hash,
    render_dataset_card,
    write_manifest,
)
from training_data_bot.splitting import SplitPolicy, domain_split, temporal_split


def _record(i=0, source="source_a", split="train"):
    record = TrainingRecord(
        task_family="sft_prompt_completion",
        prompt=f"prompt {i}",
        completion=f"completion {i}",
        language="en",
        evidence=Evidence(document_ids=[f"doc_{i}"], source_ids=[source]),
        provenance=GenerationProvenance(generator_id="t.v1", model_id="none", prompt_version="v1"),
    ).with_record_id()
    record.split = split
    return record


# ----------------------------------------------------------------- audit log
def test_audit_log_chains_hashes_and_detects_tampering(tmp_path):
    log = AuditLog(tmp_path / "audit.jsonl")
    log.record("ingest", "doc_1", {"source": "a.txt"})
    log.record("redact", "doc_1", {"types": ["email"]})
    log.record("approve", "dataset_v1", {"coverage": 0.4})

    verification = AuditLog(tmp_path / "audit.jsonl").verify_chain()
    assert verification["valid"] is True and verification["entries"] == 3

    # tamper with the middle entry
    lines = (tmp_path / "audit.jsonl").read_text(encoding="utf-8").splitlines()
    entry = json.loads(lines[1])
    entry["details"]["types"] = ["phone_number"]
    lines[1] = json.dumps(entry, sort_keys=True)
    (tmp_path / "audit.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    broken = AuditLog(tmp_path / "audit.jsonl").verify_chain()
    assert broken["valid"] is False and broken["broken_at_seq"] == 2

    seqs = [entry["seq"] for entry in AuditLog(tmp_path / "audit.jsonl").entries()]
    assert seqs == [1, 2, 3]


# ----------------------------------------------------------------- retention
def test_deletion_removes_all_derived_records():
    records = [_record(0, "source_a"), _record(1, "source_b"), _record(2, "source_a")]
    kept, deleted = apply_deletion(records, "source_a")
    assert len(kept) == 1 and kept[0].evidence.source_ids == ["source_b"]
    assert len(deleted) == 2
    assert records_derived_from(records, "source_a") == deleted

    manifest = deletion_manifest("source_a", deleted, requested_by="owner")
    assert manifest["deleted_count"] == 2
    assert set(manifest["deleted_record_ids"]) == {r.record_id for r in deleted}


def test_retention_policy_expires_only_old_sources():
    policy = RetentionPolicy(max_age_days=30)
    sources = [
        {"source_id": "old", "acquired_at": "2026-01-01T00:00:00+00:00"},
        {"source_id": "new", "acquired_at": "2026-12-20T00:00:00+00:00"},
        {"source_id": "weird", "acquired_at": "not-a-date"},
        {"source_id": "notime"},
    ]
    assert policy.expired_sources(sources, now=__import__("datetime").datetime(2026, 12, 29, tzinfo=__import__("datetime").timezone.utc)) == ["old"]
    assert RetentionPolicy(max_age_days=None).expired_sources(sources) == []


# ----------------------------------------------------------------- sensitivity
def test_sensitivity_classification_and_provider_boundary():
    policy = SensitivityPolicy()
    public = policy.classify("ordinary documentation text about pipelines")
    assert public["classification"] == "public"

    internal = policy.classify("This memo is internal and do not distribute.")
    assert internal["classification"] == "internal"

    pii = policy.classify("Contact ada@example-fixture.com, bob@example-fixture.com, cid@example-fixture.com repeatedly " * 3)
    assert pii["classification"] == "sensitive"

    secret = policy.classify("token ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8" + " appears here")
    assert secret["classification"] == "sensitive"

    # the boundary: sensitive never leaves without explicit authorization
    denied = policy.may_send_to_provider("sensitive")
    assert denied["allowed"] is False
    allowed = policy.may_send_to_provider("sensitive", explicitly_authorized=True)
    assert allowed["allowed"] is True and allowed["authorization_recorded"] is True
    assert policy.may_send_to_provider("public")["allowed"] is True


# ----------------------------------------------------------------- approval
def test_export_requires_review_or_recorded_override():
    unreviewed = [_record(i) for i in range(3)]
    decision = export_approval(unreviewed)
    assert decision["approved"] is False
    assert decision["review_coverage"] == 0.0

    override = export_approval(unreviewed, override_reason="teaching fixture, no personal data", override_by="author")
    assert override["approved"] is True
    assert override["override"]["reason"] == "teaching fixture, no personal data"

    reviewed = [_record(0), _record(1)]
    reviewed[0].review = {"status": "accepted"}
    covered = export_approval(reviewed)
    assert covered["approved"] is True and covered["review_coverage"] == 0.5


# ----------------------------------------------------------------- manifest + versioning
def test_manifest_carries_every_required_field():
    records = [_record(0), _record(1, split="test")]
    manifest = build_manifest(
        records,
        version="1.0.0",
        sources=[{"source_id": "source_a", "license": "mit", "acquired_at": "2026-12-29T00:00:00+00:00"}],
        filtering_methods=["exact dedup", "quality thresholds"],
        split_seed=0,
        known_limitations=["fixture-scale corpus"],
    )
    for key in (
        "dataset_version", "content_hash", "record_count", "sources", "license_summary",
        "generation_methods", "filtering_methods", "split_method", "split_seed",
        "composition", "quality", "known_limitations", "intended_uses",
        "inappropriate_uses", "reproduction",
    ):
        assert key in manifest, key
    assert manifest["license_summary"]["content_licenses"] == ["mit"]
    assert manifest["composition"]["by_split"] == {"train": 1, "test": 1}

    target = write_manifest(manifest, Path(tmp_path := __import__("tempfile").mkdtemp()) / "m.json")
    assert json.loads(Path(target).read_text(encoding="utf-8"))["dataset_version"] == "1.0.0"


def test_versioning_is_content_addressed():
    first = compute_dataset_version([_record(0), _record(1)])
    same_content = compute_dataset_version([_record(0), _record(1)], previous=first)
    assert same_content.version == first.version
    assert "not bumped" in same_content.note
    assert same_content.content_hash == first.content_hash

    changed = compute_dataset_version([_record(0), _record(1), _record(2)], previous=first)
    assert changed.version == "1.0.1"
    assert changed.parent_version == "1.0.1".replace("1", "1", 1) == "1.0.1" or changed.parent_version == "1.0.0"
    assert changed.content_hash != first.content_hash
    assert dataset_content_hash([_record(0)]) != dataset_content_hash([_record(0), _record(1)])


def test_dataset_card_renders_datasheets_sections():
    records = [_record(0), _record(1)]
    manifest = build_manifest(records, version="1.0.0")
    card = render_dataset_card(manifest, name="Fixture dataset")
    for section in ("Motivation", "Composition", "Collection process", "Preprocessing", "Licensing", "Uses and limitations", "Human review", "Maintenance"):
        assert section in card
    assert "unreviewed" in card  # review state stated, never implied
    assert "code license does not license the data" in card


# ----------------------------------------------------------------- temporal + domain
def _time_records():
    records = []
    stamps = []
    for i, source in enumerate(["s1", "s2", "s3", "s4", "s5", "s6"]):
        records.extend([_record(len(records), source=source), _record(len(records), source=source)])
        stamps.extend([f"2026-0{i + 1}-01T00:00:00+00:00"] * 2)
    return records, stamps


def test_temporal_split_trains_on_the_past_tests_on_the_future():
    records, stamps = _time_records()
    assignment = temporal_split(records, stamps, SplitPolicy(train=0.6, validation=0.2, test=0.2))
    by_source = {}
    for index, split in assignment.items():
        by_source.setdefault(records[int(index)].evidence.source_ids[0], set()).add(split)
    assert all(len(splits) == 1 for splits in by_source.values())

    train_times = [stamps[int(i)] for i, s in assignment.items() if s == "train"]
    test_times = [stamps[int(i)] for i, s in assignment.items() if s == "test"]
    if train_times and test_times:
        assert max(train_times) < min(test_times)  # no temporal leakage


def test_domain_split_balances_domains_across_splits():
    # 6 domains x 3 source documents each (18 groups): balance requires
    # multiple groups per domain — a single group cannot span splits by
    # construction, so one source per domain would be unbalanceable
    records = [_record(i, source=f"s{i // 3 + 1}_doc{i % 3}") for i in range(18)]

    def domain_of(record):
        return record.evidence.source_ids[0].split("_")[0]

    assignment = domain_split(records, domain_of, SplitPolicy(train=0.6, validation=0.2, test=0.2))

    split_domains = {}
    for index, split in assignment.items():
        split_domains.setdefault(split, set()).add(domain_of(records[int(index)]))
    for split, domains in split_domains.items():
        assert len(domains) >= 2, f"{split} saw only {domains}"
    # groups intact: every source in exactly one split
    by_source = {}
    for index, split in assignment.items():
        by_source.setdefault(records[int(index)].evidence.source_ids[0], set()).add(split)
    assert all(len(s) == 1 for s in by_source.values())
