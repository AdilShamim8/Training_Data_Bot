"""Dataset manifests: every mission-§12 field, machine-checkable.

A manifest is the reproducibility contract for a dataset release: identity
(content hashes), composition, sources and their licenses, how the data was
generated and filtered, how it was split, measured quality, limitations,
intended and inappropriate uses, and exact reproduction steps.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ..core.records import TrainingRecord


def dataset_content_hash(records: Sequence[TrainingRecord]) -> str:
    """Stable hash over the sorted record ids — the dataset's content address."""
    ids = sorted(r.record_id for r in records)
    blob = "\n".join(ids)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def composition(records: Sequence[TrainingRecord]) -> Dict[str, Any]:
    by_family: Dict[str, int] = {}
    by_language: Dict[str, int] = {}
    by_split: Dict[str, int] = {}
    review_status: Dict[str, int] = {}
    for record in records:
        by_family[record.task_family] = by_family.get(record.task_family, 0) + 1
        language = record.language or "unknown"
        by_language[language] = by_language.get(language, 0) + 1
        split = record.split or "unassigned"
        by_split[split] = by_split.get(split, 0) + 1
        status = (record.review or {}).get("status", "unreviewed")
        review_status[status] = review_status.get(status, 0) + 1
    return {
        "total_records": len(records),
        "by_task_family": by_family,
        "by_language": by_language,
        "by_split": by_split,
        "by_review_status": review_status,
    }


def build_manifest(
    records: Sequence[TrainingRecord],
    version: str,
    sources: Optional[List[Dict[str, Any]]] = None,
    generation_methods: Optional[List[str]] = None,
    filtering_methods: Optional[List[str]] = None,
    split_method: str = "source-group-aware (sha256-seeded, largest remainder)",
    split_seed: Optional[int] = None,
    quality_report: Optional[Dict[str, Any]] = None,
    dedup_report: Optional[Dict[str, Any]] = None,
    known_limitations: Optional[List[str]] = None,
    intended_uses: Optional[List[str]] = None,
    inappropriate_uses: Optional[List[str]] = None,
    reproduction: Optional[Dict[str, Any]] = None,
    parent_version: Optional[str] = None,
) -> Dict[str, Any]:
    sources = sources or []
    licenses = sorted({str(source.get("license", "unknown")) for source in sources}) or ["unknown"]
    any_unknown = "unknown" in licenses

    return {
        "manifest_version": "1",
        "dataset_version": version,
        "parent_version": parent_version,
        "content_hash": dataset_content_hash(records),
        "record_count": len(records),
        "sources": sources,
        "license_summary": {
            "code_license": "MIT (this repository's software)",
            "content_licenses": licenses,
            "unknown_licenses_present": any_unknown,
            "note": "the code license does not license the data; source licenses govern the content",
        },
        "generation_methods": generation_methods or ["deterministic grounded generators (offline, no model calls)"],
        "filtering_methods": filtering_methods or [],
        "split_method": split_method,
        "split_seed": split_seed,
        "composition": composition(records),
        "quality": quality_report or {},
        "deduplication": dedup_report or {},
        "known_limitations": known_limitations or [],
        "intended_uses": intended_uses
        or [
            "fine-tuning experiments on data you are licensed to use",
            "data-engineering and curation research and teaching",
        ],
        "inappropriate_uses": inappropriate_uses
        or [
            "training or evaluating models on content whose license you have not verified",
            "claiming the deterministic quality scores are human or model judgments",
            "publishing the dataset without carrying this manifest and its license summary",
        ],
        "reproduction": reproduction or {},
    }


def write_manifest(manifest: Dict[str, Any], path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return target
