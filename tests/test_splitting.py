"""Leakage-prevention tests for source-group-aware splitting (GAP-007).

The headline test compares the group-aware splitter against the naive random
control on a corpus of overlapping chunks: the control leaks, the fix doesn't
— measured by the audit, not asserted by construction.
"""
import pytest

from training_data_bot.core.records import Evidence, GenerationProvenance, TrainingRecord
from training_data_bot.splitting import (
    SplitPolicy,
    SplitStage,
    assign_splits,
    audit_cross_split,
    group_key_of,
    naive_random_split,
    split_counts,
)

def _chunk_records(n_docs=10, chunks_per_doc=3):
    """Overlapping chunks of one document share real text, like the chunker.

    Each document is a doc-unique token sequence; chunk ``c`` is a sliding
    30-token window (step 15), so chunks of the same document share 15 tokens
    while different documents share nothing. Cross-document boilerplate would
    create n-gram overlap that no splitter can fix — that is a deduplication
    concern, not a splitting concern, and this fixture isolates GAP-007.
    """
    records = []
    for doc in range(n_docs):
        tokens = [f"d{doc}t{i}" for i in range(15 * chunks_per_doc + 15)]
        for chunk in range(chunks_per_doc):
            content = " ".join(tokens[chunk * 15 : chunk * 15 + 30])
            record = TrainingRecord(
                task_family="pretraining",
                text=content,
                provenance=GenerationProvenance(generator_id="fixture", model_id="none", prompt_version="t"),
                evidence=Evidence(document_ids=[f"doc_{doc}"], source_ids=[f"source_doc_{doc}"]),
            ).with_record_id()
            records.append(record)
    return records


def test_split_policy_validates_fractions():
    with pytest.raises(ValueError):
        SplitPolicy(train=0.7, validation=0.1, test=0.1)  # sums to 0.9
    with pytest.raises(ValueError):
        SplitPolicy(train=-0.1, validation=0.2, test=0.9)
    assert SplitPolicy(train=1.0, validation=0.0, test=0.0)


def test_group_aware_split_keeps_whole_documents_together():
    records = _chunk_records()
    assignment = assign_splits(records, SplitPolicy(seed=0))

    by_doc = {}
    for index, record in enumerate(records):
        by_doc.setdefault(record.evidence.source_ids[0], set()).add(assignment[str(index)])
    for doc, splits in by_doc.items():
        assert len(splits) == 1, f"document {doc} spans splits {splits}"

    counts = split_counts(assignment)
    assert counts == {"train": 24, "validation": 3, "test": 3}


def test_assignment_is_deterministic_and_seed_sensitive():
    records = _chunk_records()
    same_seed = assign_splits(records, SplitPolicy(seed=42))
    assert same_seed == assign_splits(records, SplitPolicy(seed=42))
    different_seed = assign_splits(records, SplitPolicy(seed=7))
    assert different_seed != same_seed  # this corpus is large enough to differ


def test_duplicate_clusters_never_span_splits():
    records = _chunk_records(n_docs=4, chunks_per_doc=2)
    # declare docs 2 and 3 near-duplicates of each other
    for record in records:
        if record.evidence.source_ids[0] in ("source_doc_2", "source_doc_3"):
            record.evidence.source_ids = ["cluster:dup_2_3"]
    assignment = assign_splits(records, SplitPolicy(seed=1))
    cluster_splits = {
        assignment[str(i)]
        for i, record in enumerate(records)
        if record.evidence.source_ids == ["cluster:dup_2_3"]
    }
    assert len(cluster_splits) == 1


def test_zero_fraction_split_never_receives_items():
    records = _chunk_records(n_docs=5, chunks_per_doc=2)
    assignment = assign_splits(records, SplitPolicy(train=0.8, validation=0.2, test=0.0, seed=3))
    assert set(assignment.values()) <= {"train", "validation"}


def test_naive_control_leaks_while_group_aware_split_does_not():
    """The GAP-007 regression and the Experiment-3 harness in one test."""
    records = _chunk_records()

    naive = naive_random_split(records, SplitPolicy(seed=0))
    naive_splits = {"train": [], "validation": [], "test": []}
    for index, split in naive.items():
        naive_splits[split].append(records[int(index)])
    naive_audit = audit_cross_split(naive_splits)
    assert naive_audit["group_violation_count"] > 0
    assert naive_audit["ngram_overlap_count"] > 0  # overlapping chunks leaked verbatim

    aware = assign_splits(records, SplitPolicy(seed=0))
    aware_splits = {"train": [], "validation": [], "test": []}
    for index, split in aware.items():
        aware_splits[split].append(records[int(index)])
    aware_audit = audit_cross_split(aware_splits)
    assert aware_audit["clean"] is True
    assert aware_audit["group_violation_count"] == 0
    assert aware_audit["ngram_overlap_count"] == 0


def test_audit_reports_planted_violations_with_evidence():
    base = TrainingRecord(
        task_family="pretraining",
        text="totally distinct content with unique words alpha beta the planted phrase appears in both splits here",
        provenance=GenerationProvenance(generator_id="fixture", model_id="none", prompt_version="t"),
        evidence=Evidence(document_ids=["doc_x"], source_ids=["source_x"]),
    ).with_record_id()
    other = TrainingRecord(
        task_family="pretraining",
        text="unrelated document that shares nothing with the training material at all",
        provenance=GenerationProvenance(generator_id="fixture", model_id="none", prompt_version="t"),
        evidence=Evidence(document_ids=["doc_y"], source_ids=["source_y"]),
    ).with_record_id()

    audit = audit_cross_split({"train": [base, other], "test": [base, other]})
    assert audit["identity_violation_count"] == 2
    assert audit["group_violation_count"] == 2
    assert audit["ngram_overlap_count"] >= 1
    assert audit["clean"] is False
    assert audit["ngram_overlap_violations"][0]["examples"]


def test_split_stage_assigns_and_reports_counts():
    records = _chunk_records(n_docs=5, chunks_per_doc=2)
    result = SplitStage(SplitPolicy(seed=5)).run(records, context=None)
    assert len(result.kept) == 10
    assert all(record.split in ("train", "validation", "test") for record in result.kept)
    assert result.stats["counts"]["train"] + result.stats["counts"]["validation"] + result.stats["counts"]["test"] == 10
    assert result.stats["seed"] == 5
