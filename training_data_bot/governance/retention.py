"""Retention policies and source-scoped deletion.

Deletion is transitive by design: removing a source document removes every
example derived from it, because a dataset cannot honor a deletion request
while keeping the derived rows. Retention works on acquisition timestamps.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..core.records import TrainingRecord


def records_derived_from(records: Sequence[TrainingRecord], source_id: str) -> List[TrainingRecord]:
    return [record for record in records if record.evidence and source_id in record.evidence.source_ids]


def apply_deletion(records: Sequence[TrainingRecord], source_id: str) -> Tuple[List[TrainingRecord], List[TrainingRecord]]:
    """Split records into (kept, deleted) by source id."""
    kept = [record for record in records if not (record.evidence and source_id in record.evidence.source_ids)]
    deleted = records_derived_from(records, source_id)
    return kept, deleted


@dataclass
class RetentionPolicy:
    """Keep source documents (and derived data) for at most ``max_age_days``.

    ``None`` disables age-based expiry — no data is silently dropped without
    an explicit policy.
    """

    max_age_days: Optional[int] = None

    def expired_sources(
        self,
        sources: Sequence[Dict[str, Any]],
        now: Optional[datetime] = None,
    ) -> List[str]:
        if self.max_age_days is None:
            return []
        now = now or datetime.now(timezone.utc)
        cutoff = now - timedelta(days=self.max_age_days)
        expired = []
        for source in sources:
            acquired = source.get("acquired_at")
            if not acquired:
                continue
            try:
                acquired_at = datetime.fromisoformat(str(acquired))
            except ValueError:
                continue
            if acquired_at.tzinfo is None:
                acquired_at = acquired_at.replace(tzinfo=timezone.utc)
            if acquired_at < cutoff:
                expired.append(str(source.get("source_id", "")))
        return [source for source in expired if source]


def deletion_manifest(source_id: str, deleted: Sequence[TrainingRecord], requested_by: str = "owner") -> Dict[str, Any]:
    """Evidence that a deletion actually removed the derived rows."""
    from ..core.provenance import utc_now_iso

    return {
        "action": "delete_source",
        "source_id": source_id,
        "requested_by": requested_by,
        "timestamp": utc_now_iso(),
        "deleted_record_ids": sorted(r.record_id for r in deleted),
        "deleted_count": len(deleted),
    }
