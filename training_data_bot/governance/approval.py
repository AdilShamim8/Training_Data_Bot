"""Export approval gate.

A dataset ships either with human review coverage or with an explicit,
recorded override stating why it is being released unreviewed. "Silently
export whatever is in memory" is exactly the failure mode this gate exists
to prevent.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

from ..core.records import TrainingRecord


def export_approval(
    records: Sequence[TrainingRecord],
    override_reason: Optional[str] = None,
    override_by: Optional[str] = None,
) -> Dict[str, Any]:
    reviewed = [
        record
        for record in records
        if (record.review or {}).get("status") not in (None, "unreviewed")
    ]
    coverage = round(len(reviewed) / len(records), 4) if records else 0.0

    if records and reviewed:
        return {
            "approved": True,
            "basis": "human review coverage present",
            "review_coverage": coverage,
            "override": None,
        }

    if override_reason and override_reason:
        return {
            "approved": True,
            "basis": "explicit unreviewed-release override",
            "review_coverage": coverage,
            "override": {"reason": override_reason, "by": override_by},
        }

    return {
        "approved": False,
        "basis": "no human review coverage and no recorded override",
        "review_coverage": coverage,
        "override": None,
    }
