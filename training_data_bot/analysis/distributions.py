"""Sequence-length and data-mixture analysis for exported corpora.

Mission §10 asked the pretraining workstream to investigate tokenization,
sequence length distributions and data mixtures. These functions measure them
over real records — the honest estimate is the whitespace+punctuation token
count (documented as such, never claimed as tokenizer parity).

- :func:`sequence_length_profile` — distribution stats (min/p05/median/p95/max)
  per family, plus how many records exceed common context windows (512/2048/
  4096/8192) so packing/mixture decisions are grounded in measurements.
- :func:`mixture_profile` — language/family/split shares with a normalized
  entropy, so a data mixture is a reported fact, not a vibe.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

from ..core.records import TrainingRecord
from ..preprocessing.tokens import approx_token_count

CONTEXT_WINDOWS = (512, 2048, 4096, 8192)


def record_token_count(record: TrainingRecord) -> int:
    parts = [
        record.text or "",
        record.prompt or "",
        record.completion or "",
        record.instruction or "",
        record.input_text or "",
        record.output_text or "",
        record.chosen or "",
        record.rejected or "",
        " ".join(message.content for message in (record.messages or [])),
    ]
    return sum(approx_token_count(part) for part in parts)


def _percentile(sorted_values: List[int], fraction: float) -> int:
    if not sorted_values:
        return 0
    index = min(len(sorted_values) - 1, max(0, int(round(fraction * (len(sorted_values) - 1)))))
    return sorted_values[index]


def sequence_length_profile(records: Sequence[TrainingRecord]) -> Dict[str, Any]:
    if not records:
        return {"records": 0, "families": {}, "context_windows": {}}

    by_family: Dict[str, List[int]] = {}
    for record in records:
        by_family.setdefault(record.task_family, []).append(record_token_count(record))

    families: Dict[str, Any] = {}
    for family, values in sorted(by_family.items()):
        ordered = sorted(values)
        families[family] = {
            "count": len(ordered),
            "min": ordered[0],
            "p05": _percentile(ordered, 0.05),
            "median": _percentile(ordered, 0.50),
            "p95": _percentile(ordered, 0.95),
            "max": ordered[-1],
            "mean": round(sum(ordered) / len(ordered), 1),
        }

    all_lengths = sorted(value for values in by_family.values() for value in values)
    context_windows = {
        str(window): {
            "exceeding": sum(1 for length in all_lengths if length > window),
            "share": round(sum(1 for length in all_lengths if length > window) / len(all_lengths), 4),
        }
        for window in CONTEXT_WINDOWS
    }

    return {
        "records": len(records),
        "token_estimate_basis": "whitespace words + punctuation — relative measure, NOT tokenizer parity",
        "total_tokens_estimate": sum(all_lengths),
        "families": families,
        "context_windows": context_windows,
    }


def _entropy(counts: Dict[str, int]) -> float:
    total = sum(counts.values())
    if not total:
        return 0.0
    return round(
        -sum((count / total) * math.log2(count / total) for count in counts.values() if count),
        3,
    )


def mixture_profile(records: Sequence[TrainingRecord]) -> Dict[str, Any]:
    """Composition shares + normalized entropy per mixture axis."""
    if not records:
        return {"records": 0}

    def counts(key_fn) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for record in records:
            key = key_fn(record) or "unknown"
            out[key] = out.get(key, 0) + 1
        return out

    languages = counts(lambda r: r.language)
    families = counts(lambda r: r.task_family)
    splits = counts(lambda r: r.split)

    total = len(records)
    return {
        "records": total,
        "by_language": languages,
        "by_task_family": families,
        "by_split": splits,
        "entropy_bits": {
            "language": _entropy(languages),
            "task_family": _entropy(families),
            "split": _entropy(splits),
        },
    }
