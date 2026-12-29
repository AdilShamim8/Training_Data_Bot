"""Content-keyed checkpointing for resumable, duplicate-safe pipelines.

A :class:`CheckpointStore` persists completion markers keyed by
``(stage name, item key)`` with atomic writes (temp file + ``os.replace``), so
an interrupted run resumes by relaunching: completed items are replayed from
their stored payloads and only the remainder is computed.

:func:`CheckpointedStage` wraps any stage with per-item caching. Two honest
limitations, by design:

- the inner stage runs once per item (batch-level optimizations are lost);
  wrap only the expensive stages (generation, model-based evaluation).
- items without a stable key (records missing ``record_id``) bypass the cache.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from .pipeline import PipelineDocument, PipelineStage, PipelineContext, RemovalEntry, StageResult
from .records import TrainingRecord


class CheckpointStore:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, stage: str, key: str) -> Path:
        digest = hashlib.sha256(f"{stage}\x00{key}".encode("utf-8")).hexdigest()[:32]
        return self.directory / f"{digest}.json"

    def is_complete(self, stage: str, key: str) -> bool:
        return self._path(stage, key).exists()

    def mark_complete(self, stage: str, key: str, payload: Dict[str, Any]) -> None:
        target = self._path(stage, key)
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, default=str), encoding="utf-8")
        os.replace(tmp, target)  # atomic on POSIX and Windows

    def load_payload(self, stage: str, key: str) -> Optional[Dict[str, Any]]:
        path = self._path(stage, key)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None  # a corrupt marker means "recompute", never "skip silently"

    def count(self) -> int:
        return len(list(self.directory.glob("*.json")))


def item_key_of(item: Any) -> Optional[str]:
    """Stable checkpoint key for pipeline items, or None when unavailable."""
    if isinstance(item, PipelineDocument):
        return item.provenance.document_id
    if isinstance(item, TrainingRecord):
        return item.record_id or None
    return None


def serialize_item(item: Any) -> Dict[str, Any]:
    if isinstance(item, PipelineDocument):
        return {"kind": "document", "data": item.to_dict()}
    if isinstance(item, TrainingRecord):
        return {"kind": "record", "data": item.to_dict()}
    raise TypeError(f"cannot checkpoint items of type {type(item).__name__}")


def deserialize_item(payload: Dict[str, Any]) -> Any:
    if payload["kind"] == "document":
        return PipelineDocument.from_dict(payload["data"])
    if payload["kind"] == "record":
        return TrainingRecord.from_dict(payload["data"])
    raise TypeError(f"unknown checkpoint payload kind: {payload['kind']}")


class CheckpointedStage(PipelineStage):
    """Per-item caching wrapper around another stage."""

    def __init__(self, inner: PipelineStage, store: CheckpointStore):
        self.inner = inner
        self.store = store
        self.name = inner.name
        self.input_kind = inner.input_kind
        self.output_kind = inner.output_kind

    def run(self, items: List[Any], context: PipelineContext) -> StageResult:
        kept: List[Any] = []
        removed: List[RemovalEntry] = []
        cache_hits = 0
        computed = 0
        bypassed = 0

        for item in items:
            key = item_key_of(item)
            if key and self.store.is_complete(self.name, key):
                payload = self.store.load_payload(self.name, key)
                if payload is not None:
                    kept.extend(deserialize_item(entry) for entry in payload.get("outputs", []))
                    removed.extend(RemovalEntry(**entry) for entry in payload.get("removed", []))
                    cache_hits += 1
                    continue

            result = self.inner.run([item], context)
            computed += 1
            key = key or item_key_of(item)  # generation assigns record_id during the run
            if key:
                try:
                    self.store.mark_complete(
                        self.name,
                        key,
                        {
                            "outputs": [serialize_item(output) for output in result.kept],
                            "removed": [entry.to_dict() for entry in result.removed],
                        },
                    )
                except TypeError:
                    bypassed += 1  # unserializable output: computed, not cached
            else:
                bypassed += 1
            kept.extend(result.kept)
            removed.extend(result.removed)

        return StageResult(
            stage=self.name,
            kept=kept,
            removed=removed,
            stats={"cache_hits": cache_hits, "computed": computed, "uncached": bypassed},
        )
