"""Author-labeled quality benchmark and automated-score agreement measurement.

The benchmark is small and original: records generated from the synthetic
fixture corpus plus hand-planted defect cases, labeled by the repository
author. The labels are **author judgments, not crowd annotations** — the
provenance field says so in every label, and the agreement report repeats it.

The measurement compares the deterministic QualityPolicy verdict against the
author labels: overall agreement, a confusion breakdown, and every
disagreement listed with the policy's failing dimensions and the author's
reason. Disagreements are results, not failures of the test: at least one
planted defect (a duplicate record) is *designed* to expose that the policy
cannot see dataset-level duplication — a limit the report states.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from ..core.records import TrainingRecord
from .quality import QualityPolicy, score_record

DEFAULT_BENCHMARK = Path(__file__).resolve().parents[2] / "benchmarks" / "quality" / "benchmark.json"


def load_benchmark(path=DEFAULT_BENCHMARK) -> Tuple[List[TrainingRecord], List[Dict[str, Any]]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    records = [TrainingRecord.from_dict(entry["record"]) for entry in payload["cases"]]
    labels = [entry["label"] for entry in payload["cases"]]
    return records, labels


def measure_agreement(
    records: Sequence[TrainingRecord],
    labels: Sequence[Dict[str, Any]],
    policy: "QualityPolicy | None" = None,
) -> Dict[str, Any]:
    policy = policy or QualityPolicy()
    confusion: Dict[str, int] = {}
    disagreements: List[Dict[str, Any]] = []
    matches = 0

    for record, label in zip(records, labels):
        scores = score_record(record)
        policy_reject = bool(policy.failing_dimensions(scores))
        author_reject = label["verdict"] == "reject"
        key = f"{'reject' if policy_reject else 'accept'}/{'reject' if author_reject else 'accept'}"
        confusion[key] = confusion.get(key, 0) + 1
        if policy_reject == author_reject:
            matches += 1
        else:
            disagreements.append(
                {
                    "record_id": record.record_id,
                    "policy_verdict": "reject" if policy_reject else "accept",
                    "policy_failures": policy.failing_dimensions(scores),
                    "author_verdict": label["verdict"],
                    "author_reason": label["reason"],
                    "author_origin": label.get("annotation_origin", "author"),
                }
            )

    total = len(records)
    return {
        "total": total,
        "agreement": round(matches / total, 4) if total else 0.0,
        "confusion": confusion,
        "disagreements": disagreements,
        "label_provenance": "author judgments (repository author, 2026-12-29) — not crowd annotations",
        "limitations": [
            "small benchmark; agreement numbers are descriptive, not statistically robust",
            "the policy is deterministic and cannot see dataset-level duplication by design",
        ],
    }
