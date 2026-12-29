"""Content-addressed dataset versioning.

A dataset's identity is its content hash; the version string is bookkeeping
on top. Re-deriving the same records from the same sources confirms the
version rather than bumping it; changed content yields a new version with the
parent recorded.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from ..core.provenance import utc_now_iso
from ..core.records import TrainingRecord
from .manifest import dataset_content_hash


@dataclass
class DatasetVersion:
    version: str
    content_hash: str
    created_at: str
    parent_version: Optional[str] = None
    note: str = ""

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "content_hash": self.content_hash,
            "created_at": self.created_at,
            "parent_version": self.parent_version,
            "note": self.note,
        }


def _bump(version: str) -> str:
    """Bump the patch segment: 1.2.3 -> 1.2.4 (splits are not semver-police)."""
    parts = version.split(".")
    try:
        parts[-1] = str(int(parts[-1]) + 1)
        return ".".join(parts)
    except ValueError:
        return f"{version}.1"


def compute_dataset_version(
    records: Sequence[TrainingRecord],
    previous: Optional[DatasetVersion] = None,
    base_version: str = "1.0.0",
    change_note: str = "",
) -> DatasetVersion:
    digest = dataset_content_hash(records)
    if previous is None:
        return DatasetVersion(base_version, digest, utc_now_iso(), None, change_note or "initial version")
    if previous.content_hash == digest:
        return DatasetVersion(
            previous.version,
            digest,
            previous.created_at,
            previous.parent_version,
            "content unchanged — version confirmed, not bumped",
        )
    return DatasetVersion(
        _bump(previous.version),
        digest,
        utc_now_iso(),
        previous.version,
        change_note or "content changed from parent version",
    )
