"""Random vs source-group-aware splitting, audited both ways.

Builds a corpus of overlapping document chunks (the classic leakage setup),
splits it both ways, and prints the measured cross-split violations.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training_data_bot.core.records import Evidence, GenerationProvenance, TrainingRecord
from training_data_bot.splitting import SplitPolicy, assign_splits, audit_cross_split, naive_random_split


def build_corpus(n_docs=10, chunks_per_doc=3):
    records = []
    for doc in range(n_docs):
        tokens = [f"d{doc}t{i}" for i in range(15 * chunks_per_doc + 15)]
        for chunk in range(chunks_per_doc):
            records.append(
                TrainingRecord(
                    task_family="pretraining",
                    text=" ".join(tokens[chunk * 15 : chunk * 15 + 30]),
                    provenance=GenerationProvenance(generator_id="example.v1", model_id="none", prompt_version="v1"),
                    evidence=Evidence(document_ids=[f"doc_{doc}"], source_ids=[f"source_doc_{doc}"]),
                ).with_record_id()
            )
    return records


def splits_of(records, assignment):
    splits = {"train": [], "validation": [], "test": []}
    for index, split in assignment.items():
        splits[split].append(records[int(index)])
    return splits


def main() -> None:
    records = build_corpus()
    policy = SplitPolicy(seed=0)
    print(f"corpus: {len(records)} overlapping chunks from {len(records) // 3} documents\n")

    naive = audit_cross_split(splits_of(records, naive_random_split(records, policy)))
    aware = audit_cross_split(splits_of(records, assign_splits(records, policy)))

    for name, audit in (("random split   ", naive), ("group-aware    ", aware)):
        print(
            f"{name} group leaks: {audit['group_violation_count']:>2}  "
            f"verbatim 8-gram overlaps with train: {audit['ngram_overlap_count']:>2}  "
            f"clean: {audit['clean']}"
        )
    print()
    print("random splitting scatters one document's chunks across train and test —")
    print("evaluation then measures memorization. Group-aware splitting keeps whole")
    print("documents (and near-duplicate clusters) in exactly one split.")
    print("\nre-run the recorded experiment: python experiments/exp3_leakage.py")


if __name__ == "__main__":
    main()
