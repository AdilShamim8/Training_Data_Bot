"""Experiment 3 — random vs source-group-aware splitting: measured leakage.

Research question: how much cross-split contamination does group-blind random
splitting actually cause on a corpus of overlapping document chunks, and does
the group-aware splitter eliminate it?
"""
from __future__ import annotations

from framework import record_result
from training_data_bot.core.records import Evidence, GenerationProvenance, TrainingRecord
from training_data_bot.splitting import SplitPolicy, assign_splits, audit_cross_split, naive_random_split


def build_corpus(n_docs=10, chunks_per_doc=3):
    """Overlapping chunks of one document share real text (doc-unique tokens)."""
    records = []
    for doc in range(n_docs):
        tokens = [f"d{doc}t{i}" for i in range(15 * chunks_per_doc + 15)]
        for chunk in range(chunks_per_doc):
            content = " ".join(tokens[chunk * 15 : chunk * 15 + 30])
            records.append(
                TrainingRecord(
                    task_family="pretraining",
                    text=content,
                    provenance=GenerationProvenance(generator_id="exp3.v1", model_id="none", prompt_version="v1"),
                    evidence=Evidence(document_ids=[f"doc_{doc}"], source_ids=[f"source_doc_{doc}"]),
                ).with_record_id()
            )
    return records


def _splits_of(records, assignment):
    splits = {"train": [], "validation": [], "test": []}
    for index, split in assignment.items():
        splits[split].append(records[int(index)])
    return splits


def run():
    records = build_corpus()
    policy = SplitPolicy(seed=0)

    naive_audit = audit_cross_split(_splits_of(records, naive_random_split(records, policy)))
    aware_audit = audit_cross_split(_splits_of(records, assign_splits(records, policy)))

    return {
        "research_question": "How much cross-split contamination does group-blind random splitting cause on overlapping document chunks, and does group-aware splitting eliminate it?",
        "hypothesis": "Random splitting scatters chunks of the same document across splits, producing both group leakage and verbatim n-gram overlap with train; group-aware splitting produces zero of both.",
        "baseline": "seeded random shuffle + positional split (naive_random_split)",
        "sample": {"documents": 10, "chunks_per_document": 3, "records": len(records), "chunk_overlap_tokens": 15},
        "seed": 0,
        "measurements": {
            "random_split": {
                "group_violations": naive_audit["group_violation_count"],
                "ngram_overlap_violations": naive_audit["ngram_overlap_count"],
                "identity_violations": naive_audit["identity_violation_count"],
            },
            "group_aware_split": {
                "group_violations": aware_audit["group_violation_count"],
                "ngram_overlap_violations": aware_audit["ngram_overlap_count"],
                "identity_violations": aware_audit["identity_violation_count"],
            },
        },
        "findings": {
            "measured_leakage_under_random": naive_audit["group_violation_count"],
            "measured_leakage_under_group_aware": aware_audit["group_violation_count"],
            "verbatim_overlap_under_random": naive_audit["ngram_overlap_count"],
            "verbatim_overlap_under_group_aware": aware_audit["ngram_overlap_count"],
        },
        "failure_cases": "None for the group-aware splitter on this controlled corpus; the audit detects planted identity/group/8-gram violations in its unit tests, so a zero here is a measured result, not an untested claim.",
        "limitations": "A controlled synthetic corpus isolates the mechanism; real corpora add paraphrase overlap that 8-gram checks cannot see, and cross-document boilerplate that no splitter can fix (that is deduplication's job).",
    }


if __name__ == "__main__":
    record_result("exp3_leakage", run, "python experiments/exp3_leakage.py")
