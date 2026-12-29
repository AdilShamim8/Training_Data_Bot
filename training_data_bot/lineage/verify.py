"""Verify a records file against its manifest.

A dataset is what its manifest says it is — or the manifest is stale. This
check makes the difference a fact: content hash, record count, composition
and split assignment are recomputed from the records and compared against
the manifest, with every mismatch listed.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

from ..core.records import TrainingRecord
from .manifest import composition, dataset_content_hash


def verify_against_manifest(
    records: Sequence[TrainingRecord],
    manifest: Dict[str, Any],
) -> Dict[str, Any]:
    mismatches: List[str] = []

    actual_hash = dataset_content_hash(records)
    if manifest.get("content_hash") != actual_hash:
        mismatches.append(
            f"content hash: manifest says {str(manifest.get('content_hash'))[:16]}…, "
            f"records hash to {actual_hash[:16]}…"
        )

    if manifest.get("record_count") != len(records):
        mismatches.append(
            f"record count: manifest says {manifest.get('record_count')}, found {len(records)}"
        )

    expected_composition = manifest.get("composition") or {}
    actual_composition = composition(records)
    for axis in ("by_task_family", "by_language", "by_split", "by_review_status"):
        expected_axis = expected_composition.get(axis)
        if expected_axis is None:
            continue  # axis absent from the manifest: not a claim, not checked
        if expected_axis != actual_composition.get(axis):
            mismatches.append(f"composition {axis}: manifest {expected_axis} != actual {actual_composition.get(axis)}")

    return {
        "verified": not mismatches,
        "dataset_version": manifest.get("dataset_version"),
        "expected_hash": manifest.get("content_hash"),
        "actual_hash": actual_hash,
        "checked": {"content_hash": True, "record_count": True, "composition_axes": list(expected_composition)},
        "mismatches": mismatches,
    }


def verify_records_file(records_path, manifest_path) -> Dict[str, Any]:
    from ..io import load_records

    records = load_records(records_path)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    return verify_against_manifest(records, manifest)
