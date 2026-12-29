"""Pipeline stage contracts, the removal ledger, and the runner.

Design follows the pattern verified in datatrove: stages transform streams of
items, rejections are routed to an explicit removal ledger (never silently
dropped), and the runner emits a per-stage report that doubles as a run record.

Kind discipline: every stage declares the kind of item it consumes and
produces (``"documents"`` or ``"records"``); the runner refuses to compose
mismatched stages. The first stage must accept documents, generation flips the
stream to records, and later stages operate on records.
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

from .provenance import DocumentProvenance, utc_now_iso
from .records import TrainingRecord
from .structured_log import StructuredLogger, new_run_id


@dataclass
class PipelineDocument:
    """A document flowing through ingestion/cleaning stages."""

    content: str
    provenance: DocumentProvenance
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def item_key(self) -> str:
        return self.provenance.document_id

    def to_dict(self) -> Dict[str, Any]:
        return {
            "content": self.content,
            "provenance": self.provenance.to_dict(),
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PipelineDocument":
        return cls(
            content=data["content"],
            provenance=DocumentProvenance.from_dict(data["provenance"]),
            metadata=dict(data.get("metadata", {})),
        )

    @classmethod
    def from_text(cls, content: str, source_location: str, **provenance_kwargs: Any) -> "PipelineDocument":
        return cls(
            content=content,
            provenance=DocumentProvenance.for_content(content, source_location, **provenance_kwargs),
        )


@dataclass
class RemovalEntry:
    """Why an item was dropped, with the measurements that decided it."""

    item_id: str
    stage: str
    reason: str  # machine-readable code, e.g. "empty_document"
    detail: str  # human explanation
    evidence: Dict[str, Any] = field(default_factory=dict)  # measured values

    def to_dict(self) -> Dict[str, Any]:
        return {
            "item_id": self.item_id,
            "stage": self.stage,
            "reason": self.reason,
            "detail": self.detail,
            "evidence": self.evidence,
        }


@dataclass
class StageResult:
    stage: str
    kept: List[Any]
    removed: List[RemovalEntry] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)

    @property
    def summary(self) -> Dict[str, Any]:
        return {
            "stage": self.stage,
            "kept": len(self.kept),
            "removed": len(self.removed),
            "stats": self.stats,
        }


class PipelineStage(ABC):
    """Base class for every pipeline stage."""

    name: str = "stage"
    input_kind: str = "documents"  # "documents" | "records" | "any"
    output_kind: str = "documents"

    @abstractmethod
    def run(self, items: Sequence[Any], context: "PipelineContext") -> StageResult:
        """Process items; return kept items plus a removal ledger."""

    def reject(self, item_id: str, reason: str, detail: str, evidence: Optional[Dict[str, Any]] = None) -> RemovalEntry:
        return RemovalEntry(item_id=item_id, stage=self.name, reason=reason, detail=detail, evidence=evidence or {})


@dataclass
class PipelineContext:
    run_id: str = field(default_factory=new_run_id)
    seed: int = 0
    config: Dict[str, Any] = field(default_factory=dict)
    logger: Optional[StructuredLogger] = None


class PipelineReport:
    """Per-stage accounting for one run — the run's evidence trail."""

    def __init__(self, run_id: str):
        self.run_id = run_id
        self.started_at = utc_now_iso()
        self.finished_at = ""
        self.stage_summaries: List[Dict[str, Any]] = []
        self.ledger: List[RemovalEntry] = []

    def add(self, result: StageResult) -> None:
        self.stage_summaries.append(result.summary)
        self.ledger.extend(result.removed)

    def finish(self) -> None:
        self.finished_at = utc_now_iso()

    def removals_by_reason(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for entry in self.ledger:
            counts[entry.reason] = counts.get(entry.reason, 0) + 1
        return counts

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "stages": self.stage_summaries,
            "removals_by_reason": self.removals_by_reason(),
            "ledger": [entry.to_dict() for entry in self.ledger],
        }

    def write_json(self, path) -> None:
        from pathlib import Path

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")


class PipelineRunner:
    """Compose stages with kind checks, duplicate-safe ingestion and a report."""

    def __init__(self, stages: Sequence[PipelineStage], logger: Optional[StructuredLogger] = None):
        if not stages:
            raise ValueError("a pipeline needs at least one stage")
        self.stages = list(stages)
        self.logger = logger
        self._validate_kinds()

    def _validate_kinds(self) -> None:
        for previous, following in zip(self.stages, self.stages[1:]):
            if previous.output_kind == "any" or following.input_kind == "any":
                continue
            if previous.output_kind != following.input_kind:
                raise ValueError(
                    f"stage kind mismatch: '{previous.name}' produces {previous.output_kind} "
                    f"but '{following.name}' consumes {following.input_kind}"
                )

    def execute(
        self,
        documents: Sequence[PipelineDocument],
        context: Optional[PipelineContext] = None,
    ) -> tuple:
        """Run the pipeline; returns ``(outputs, report)``.

        Duplicate-safe: two input documents with the same content hash are the
        same document by definition — the second is ledgered as
        ``duplicate_input`` rather than processed twice.
        """
        context = context or PipelineContext(logger=self.logger)
        report = PipelineReport(run_id=context.run_id)

        if context.logger:
            context.logger.event("pipeline_started", stage="", stages=[s.name for s in self.stages])

        current: List[Any] = list(documents)
        if self.stages[0].input_kind == "sources":
            # IngestStage consumes raw source specs and performs its own
            # spec-level dedup and failure ledgering.
            pass
        else:
            seen_hashes = set()
            deduped: List[PipelineDocument] = []
            duplicate_entries: List[RemovalEntry] = []
            for document in current:
                digest = document.provenance.content_hash
                if digest in seen_hashes:
                    duplicate_entries.append(
                        RemovalEntry(
                            item_id=document.item_key,
                            stage="ingestion-dedup",
                            reason="duplicate_input",
                            detail="identical content hash already ingested in this run",
                            evidence={"content_hash": digest},
                        )
                    )
                else:
                    seen_hashes.add(digest)
                    deduped.append(document)
            if duplicate_entries:
                report.ledger.extend(duplicate_entries)
            current = deduped

        for stage in self.stages:
            if context.logger:
                context.logger.stage_started(stage.name, items=len(current))
            result = stage.run(current, context)
            report.add(result)
            current = result.kept
            if context.logger:
                context.logger.stage_finished(
                    stage.name,
                    kept=len(result.kept),
                    removed=len(result.removed),
                )

        report.finish()
        if context.logger:
            context.logger.event("pipeline_finished", stage="", outputs=len(current))
        return current, report
