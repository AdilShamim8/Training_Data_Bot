"""Intermediate storage: JSONL serialization for pipeline documents and records.

The CLI passes artifacts between stage invocations via these files; both
formats are line-delimited JSON with a ``kind`` discriminator so a file is
self-describing.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Sequence

from .core.pipeline import PipelineDocument
from .core.records import TrainingRecord


def save_documents(documents: Sequence[PipelineDocument], path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for document in documents:
            payload = {"kind": "document", "data": document.to_dict()}
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return target


def load_documents(path) -> List[PipelineDocument]:
    documents = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        payload = json.loads(line)
        if payload.get("kind") != "document":
            raise ValueError(f"expected a document record, got '{payload.get('kind')}' in {path}")
        documents.append(PipelineDocument.from_dict(payload["data"]))
    return documents


def save_records(records: Sequence[TrainingRecord], path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for record in records:
            payload = {"kind": "record", "data": record.to_dict()}
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return target


def load_records(path) -> List[TrainingRecord]:
    records = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        payload = json.loads(line)
        if payload.get("kind") != "record":
            raise ValueError(f"expected a training record, got '{payload.get('kind')}' in {path}")
        records.append(TrainingRecord.from_dict(payload["data"]))
    return records
