"""Cross-split integrity audits.

Three measurable failure modes, each reported with evidence rather than a
pass/fail assertion alone:

1. **record identity leakage** — the same record_id in more than one split;
2. **source-group leakage** — items of one group (same source document or
   near-duplicate cluster) spanning splits — the exact defect GAP-007 fixed;
3. **n-gram overlap** — verbatim 8-gram sharing across splits (catches
   paraphrase-free copies that slipped through group tracking).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from ..deduplication.stages import ngram_set


def _identity(item: Any) -> Optional[str]:
    record_id = getattr(item, "record_id", None)
    if record_id:
        return record_id
    provenance = getattr(item, "provenance", None)
    if provenance is not None:
        return provenance.document_id
    return None


def _text_of(item: Any) -> str:
    for attribute in ("text", "content"):
        value = getattr(item, attribute, None)
        if isinstance(value, str) and value:
            return value
    prompt = getattr(item, "prompt", None)
    completion = getattr(item, "completion", None)
    if isinstance(prompt, str) or isinstance(completion, str):
        return f"{prompt or ''} {completion or ''}"
    return ""


def _group_of(item: Any) -> Optional[str]:
    from .splitter import group_key_of

    return group_key_of(item)


def audit_cross_split(
    splits: Dict[str, Sequence[Any]],
    n: int = 8,
) -> Dict[str, Any]:
    """Audit split integrity; returns measured violations with evidence."""
    identity_locations: Dict[str, List[str]] = {}
    group_locations: Dict[str, List[str]] = {}

    for split_name, items in splits.items():
        for item in items:
            identity = _identity(item)
            if identity:
                identity_locations.setdefault(identity, []).append(split_name)
            group = _group_of(item)
            if group:
                group_locations.setdefault(group, []).append(split_name)

    identity_violations = sorted(
        identity for identity, locations in identity_locations.items() if len(set(locations)) > 1
    )
    group_violations = sorted(
        group for group, locations in group_locations.items() if len(set(locations)) > 1
    )

    train_grams = set()
    for item in splits.get("train", []):
        train_grams |= ngram_set(_text_of(item), n)
    overlap_violations: List[Dict[str, Any]] = []
    for split_name in ("validation", "test"):
        for position, item in enumerate(splits.get(split_name, [])):
            shared = ngram_set(_text_of(item), n) & train_grams
            if shared:
                overlap_violations.append(
                    {
                        "split": split_name,
                        "position": position,
                        "identity": _identity(item),
                        "shared_grams": len(shared),
                        "examples": sorted(shared)[:3],
                    }
                )

    total = sum(len(items) for items in splits.values())
    return {
        "total_items": total,
        "identity_violations": identity_violations,
        "identity_violation_count": len(identity_violations),
        "group_violations": group_violations,
        "group_violation_count": len(group_violations),
        "ngram_overlap_violations": overlap_violations,
        "ngram_overlap_count": len(overlap_violations),
        "clean": len(identity_violations) == 0 and len(group_violations) == 0 and not overlap_violations,
    }
