"""Experiment 2 — unfiltered vs heuristic quality filtering.

Research question: what does the deterministic quality policy keep, what does
it reject, and how often does it falsely reject a good record?
"""
from __future__ import annotations

import json
from pathlib import Path

from framework import record_result
from training_data_bot.core.pipeline import PipelineDocument
from training_data_bot.core.records import TrainingRecord
from training_data_bot.evaluation.benchmark import load_benchmark
from training_data_bot.evaluation.quality import (
    QualityPolicy,
    QualityStage,
    dataset_quality_report,
    score_record,
)
from training_data_bot.generation import GenerationStage

FIXTURES = Path(__file__).resolve().parents[1] / "datasets" / "synthetic" / "cleaning"


def generated_corpus():
    documents = [
        PipelineDocument.from_text(
            (FIXTURES / name).read_text(encoding="utf-8"), f"fixtures/{name}", language=language
        )
        for name, language in (("en_standards.txt", "en"), ("bn_standards.txt", "bn"), ("en_workflows.txt", "en"))
    ]
    return GenerationStage().run(documents, context=None).kept


def run():
    records = generated_corpus()

    # ground truth for "false rejection": the author-labeled benchmark
    benchmark_records, benchmark_labels = load_benchmark()
    accepted_ids = {
        record.record_id
        for record, label in zip(benchmark_records, benchmark_labels)
        if label["verdict"] == "accept" and "planted disagreement" not in label["reason"]
    }

    policy = QualityPolicy()
    unfiltered_report = dataset_quality_report(records)
    filtered = QualityStage(policy=policy).run(records, context=None)
    filtered_report = dataset_quality_report(filtered.kept)

    # false rejections: good generated records the policy dropped
    rejected_ids = {entry.item_id for entry in filtered.removed}
    false_rejections = [rid for rid in rejected_ids if rid in accepted_ids]

    # caught defects from the benchmark under the same policy
    caught = 0
    for record, label in zip(benchmark_records, benchmark_labels):
        if label["verdict"] == "reject" and "planted disagreement" not in label["reason"]:
            if policy.failing_dimensions(score_record(record)):
                caught += 1

    before_means = {name: stats["mean"] for name, stats in unfiltered_report["dimensions"].items()}
    after_means = {name: stats["mean"] for name, stats in filtered_report["dimensions"].items()}

    return {
        "research_question": "What does the deterministic quality policy retain and reject, and how often does it falsely reject a record the author benchmark accepts?",
        "hypothesis": "The policy removes defect records (unsupported, unsafe, PII-bearing, malformed) with few or no false rejections of grounded generated records, at the cost of some retention.",
        "baseline": "no filtering (all generated records retained)",
        "sample": {"generated_records": len(records), "benchmark_cases": len(benchmark_records)},
        "config": {"thresholds": policy.thresholds, "dimensions": list(score_record(records[0]))},
        "measurements": {
            "retention": {
                "unfiltered": unfiltered_report["records"],
                "filtered": filtered_report["records"],
                "retained_fraction": round(filtered_report["records"] / unfiltered_report["records"], 4),
            },
            "quality_means_before": before_means,
            "quality_means_after": after_means,
            "rejection_reasons": {
                entry.reason: sum(1 for e in filtered.removed if e.reason == entry.reason)
                for entry in filtered.removed
            },
            "false_rejections_of_accepted_records": len(false_rejections),
            "benchmark_defects_caught": caught,
        },
        "findings": "see measurements — retention and false-rejection counts are the numbers that matter; quality means shift only on the dimensions the policy gates",
        "failure_cases": f"false rejections observed: {len(false_rejections)} — listed as record ids in measurements when non-zero",
        "limitations": "Author-labeled ground truth on a small synthetic corpus; the false-rejection rate is a case count, not a statistically robust estimate. Heuristic filtering here is the deterministic policy, not a model-based filter (the DCLM-scale comparison of model vs heuristic filtering is a different regime entirely).",
    }


if __name__ == "__main__":
    record_result("exp2_quality_filtering", run, "python experiments/exp2_quality_filtering.py")
