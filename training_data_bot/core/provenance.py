"""Document provenance: every ingested document carries verifiable identity.

Mission §7: each document retains a stable document identifier, source identifier,
content hash, acquisition timestamp, source location, license information, usage
permissions, language, version and processing history.

Design notes:
- ``content_hash`` is SHA-256 over the raw UTF-8 bytes exactly as ingested.
  Downstream stages (cleaning, dedup) hash *their* inputs separately, so a
  cleaning change never silently re-identifies the source document.
- ``document_id`` is stable across runs for the same source location + content:
  re-ingesting an unchanged file yields the same id (duplicate-safe ingestion),
  while changed content yields a different id and increments ``version`` under
  the same ``source_id``.
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


def utc_now_iso() -> str:
    """Timezone-aware UTC timestamp (the baseline used deprecated utcnow())."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def compute_content_hash(text: str) -> str:
    """SHA-256 over the raw UTF-8 encoding of ``text``."""
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def stable_document_id(source_location: str, content_hash: str) -> str:
    """Deterministic document id from source location + content hash."""
    digest = hashlib.sha256(f"{source_location}\x00{content_hash}".encode("utf-8")).hexdigest()
    return f"doc_{digest[:24]}"


@dataclass
class SourcePermissions:
    """License and usage rights for a source document.

    ``license="unknown"`` is the honest default: the pipeline never *assumes*
    rights it cannot verify. Exporters and dataset cards surface this so a
    released dataset cannot silently claim permissions its sources lack.
    """

    license: str = "unknown"  # SPDX id or label: "mit", "cc-by-4.0", "proprietary", "unknown"
    usage: List[str] = field(default_factory=list)  # allowed uses, e.g. ["sft", "eval"]; empty = unspecified
    allow_derivatives: Optional[bool] = None  # None = unknown
    attribution_required: bool = True
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "SourcePermissions":
        data = dict(data or {})
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class ProcessingStep:
    """One recorded stage application over the document."""

    stage: str
    parameters: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = ""
    outputs: int = 0

    def __post_init__(self) -> None:
        if not self.timestamp:
            self.timestamp = utc_now_iso()


@dataclass
class DocumentProvenance:
    """Complete, serializable provenance for one ingested document."""

    document_id: str
    source_id: str
    content_hash: str
    acquired_at: str
    source_location: str
    license: str = "unknown"
    usage_permissions: SourcePermissions = field(default_factory=SourcePermissions)
    language: str = ""  # "" = not yet identified
    version: int = 1
    processing_history: List[ProcessingStep] = field(default_factory=list)

    def add_processing_step(self, stage: str, parameters: Optional[Dict[str, Any]] = None, outputs: int = 0) -> ProcessingStep:
        step = ProcessingStep(stage=stage, parameters=dict(parameters or {}), outputs=outputs)
        self.processing_history.append(step)
        return step

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["usage_permissions"] = self.usage_permissions.to_dict()
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DocumentProvenance":
        data = dict(data)
        permissions = SourcePermissions.from_dict(data.pop("usage_permissions", None))
        history = [ProcessingStep(**step) for step in data.pop("processing_history", [])]
        return cls(usage_permissions=permissions, processing_history=history, **data)

    @classmethod
    def for_content(
        cls,
        content: str,
        source_location: str,
        source_id: Optional[str] = None,
        license: str = "unknown",
        usage_permissions: Optional[SourcePermissions] = None,
        language: str = "",
    ) -> "DocumentProvenance":
        content_hash = compute_content_hash(content)
        return cls(
            document_id=stable_document_id(source_location, content_hash),
            source_id=source_id or source_location,
            content_hash=content_hash,
            acquired_at=utc_now_iso(),
            source_location=source_location,
            license=license,
            usage_permissions=usage_permissions or SourcePermissions(license=license),
            language=language,
        )


def provenance_from_legacy_document(document) -> DocumentProvenance:
    """Build provenance for a legacy pydantic :class:`Document` (compat bridge)."""
    metadata = dict(getattr(document, "metadata", None) or {})
    permissions = SourcePermissions.from_dict(metadata.get("usage_permissions"))
    return DocumentProvenance.for_content(
        content=document.content,
        source_location=str(document.source),
        source_id=f"legacy:{getattr(document, 'id', '')}",
        license=metadata.get("license", "unknown"),
        usage_permissions=permissions,
        language=metadata.get("language", ""),
    )
