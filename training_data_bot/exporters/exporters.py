"""Canonical record → trainer-format exporters.

Projections map the canonical :class:`TrainingRecord` onto the exact record
shapes the published TRL contract specifies (see :mod:`.schemas`), then every
payload is schema-validated *before* it is written: an export file never
contains an unvalidated record. Provenance rides along in a ``meta`` column
(extra columns are ignored by trainers), so a released dataset stays
traceable to its source documents after export.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ..core.records import TrainingRecord
from .schemas import conforms

PROVENANCE_KEYS = ("record_id", "source_ids", "document_ids", "license", "language", "synthetic", "preference_source", "task_family")


def _meta_of(record: TrainingRecord) -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "record_id": record.record_id,
        "task_family": record.task_family,
        "language": record.language or None,
        "synthetic": record.provenance.synthetic if record.provenance else None,
        "generator": record.provenance.generator_id if record.provenance else None,
        "split": record.split,
    }
    if record.evidence:
        meta["source_ids"] = record.evidence.source_ids
        meta["document_ids"] = record.evidence.document_ids
    if record.preference_source:
        meta["preference_source"] = record.preference_source
    if record.review and record.review.get("status") != "unreviewed":
        meta["review_status"] = record.review.get("status")
    return {k: v for k, v in meta.items() if v is not None}


# ------------------------------------------------------------------ projections
def project_record(record: TrainingRecord, dataset_type: str) -> Optional[Dict[str, Any]]:
    """Map a canonical record onto a dataset type's payload, or None."""
    payload: Dict[str, Any] = {}

    if dataset_type == "language_modeling":
        if record.task_family != "pretraining":
            return None
        payload["text"] = record.text

    elif dataset_type == "prompt_completion":
        if record.task_family == "sft_prompt_completion":
            payload["prompt"] = record.prompt
            payload["completion"] = record.completion
        elif record.task_family == "instruction":
            prompt = record.instruction
            if record.input_text:
                prompt = f"{record.instruction}\n\n{record.input_text}"
            payload["prompt"] = prompt
            payload["completion"] = record.output_text
        else:
            return None

    elif dataset_type == "conversational":
        if record.task_family != "conversation":
            return None
        payload["messages"] = [m.to_dict() for m in (record.messages or [])]

    elif dataset_type == "tool_use":
        if record.task_family != "tool_use":
            return None
        payload["messages"] = [m.to_dict() for m in (record.messages or [])]
        payload["tools"] = record.tools

    elif dataset_type == "preference":
        if record.task_family not in ("preference", "reward_model"):
            return None
        payload["prompt"] = record.prompt
        payload["chosen"] = record.chosen
        payload["rejected"] = record.rejected

    elif dataset_type == "preference_implicit":
        if record.task_family not in ("preference", "reward_model"):
            return None
        user = {"role": "user", "content": record.prompt or ""}
        payload["chosen"] = [user, {"role": "assistant", "content": record.chosen or ""}]
        payload["rejected"] = [user, {"role": "assistant", "content": record.rejected or ""}]

    elif dataset_type == "prompt_only":
        if record.task_family != "prompt_only":
            return None
        if record.messages:
            payload["prompt"] = [m.to_dict() for m in record.messages]
        else:
            payload["prompt"] = record.prompt
        if record.verifiable_reward:
            payload["verifiable_reward"] = record.verifiable_reward

    elif dataset_type == "unpaired_preference":
        if record.task_family not in ("preference", "reward_model"):
            return None
        payload["prompt"] = record.prompt
        payload["completion"] = record.chosen
        payload["label"] = True

    else:
        return None

    payload["meta"] = _meta_of(record)
    return payload


def unpaired_from_preference(record: TrainingRecord) -> List[Dict[str, Any]]:
    """One preference pair → two KTO-style unpaired payloads."""
    if record.task_family not in ("preference", "reward_model"):
        return []
    meta = _meta_of(record)
    return [
        {"prompt": record.prompt, "completion": record.chosen, "label": True, "meta": meta},
        {"prompt": record.prompt, "completion": record.rejected, "label": False, "meta": meta},
    ]


# ------------------------------------------------------------------ writers
def write_jsonl(path, payloads: Sequence[Dict[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for payload in payloads:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    tmp.replace(target)


def write_json(path, payloads: Sequence[Dict[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(list(payloads), indent=2, ensure_ascii=False), encoding="utf-8")


def write_csv(path, payloads: Sequence[Dict[str, Any]]) -> None:
    """CSV as a *flattened view*: nested values are JSON-serialized strings.

    CSV is structurally appropriate for flat tabular consumption (spreadsheets,
    quick inspection); the nested provenance ``meta`` column survives as JSON
    text. For lossless structured consumption prefer JSONL or Parquet.
    """
    if not payloads:
        raise ValueError("CSV export requires at least one record")

    def _flatten(value: Any) -> Any:
        if isinstance(value, (dict, list)):
            return json.dumps(value, ensure_ascii=False)
        return value

    rows = [{k: _flatten(v) for k, v in payload.items()} for payload in payloads]
    flat_keys: List[str] = []
    for row in rows:
        for key in row:
            if key not in flat_keys:
                flat_keys.append(key)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=flat_keys)
        writer.writeheader()
        writer.writerows(rows)


def write_parquet(path, payloads: Sequence[Dict[str, Any]]) -> None:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as error:
        raise ImportError(
            "Parquet export requires the optional 'parquet' extra: pip install -e \".[parquet]\""
        ) from error
    if not payloads:
        raise ValueError("Parquet export requires at least one record")

    def _flatten(value: Any) -> Any:
        if isinstance(value, (dict, list)):
            return json.dumps(value, ensure_ascii=False)
        return value

    flat = [{k: _flatten(v) for k, v in payload.items()} for payload in payloads]
    keys: List[str] = []
    for row in flat:
        for key in row:
            if key not in keys:
                keys.append(key)
    table = pa.table({key: [row.get(key) for row in flat] for key in keys})
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, target)


WRITERS = {"jsonl": write_jsonl, "json": write_json, "csv": write_csv, "parquet": write_parquet}


# ------------------------------------------------------------------ exporter
@dataclass
class ExportResult:
    path: str
    dataset_type: str
    written: int
    skipped: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": self.path,
            "dataset_type": self.dataset_type,
            "written": self.written,
            "skipped": self.skipped,
        }


class TrainingFormatExporter:
    """Schema-validating exporter for one trainer dataset type."""

    def __init__(self, dataset_type: str, writer: str = "jsonl", split: Optional[str] = None):
        if dataset_type not in ("language_modeling", "prompt_completion", "conversational", "tool_use", "preference", "preference_implicit", "prompt_only", "unpaired_preference"):
            raise ValueError(f"unknown dataset type: {dataset_type}")
        if writer not in WRITERS:
            raise ValueError(f"unknown writer: {writer} (available: {sorted(WRITERS)})")
        self.dataset_type = dataset_type
        self.writer = writer
        self.split = split

    def export(self, records: Sequence[TrainingRecord], path) -> ExportResult:
        payloads: List[Dict[str, Any]] = []
        skipped: List[Dict[str, Any]] = []

        for record in records:
            if self.split is not None and record.split != self.split:
                continue
            payload = project_record(record, self.dataset_type)
            if payload is None:
                continue  # wrong family for this exporter — not an error
            errors = conforms(payload, self.dataset_type)
            if errors:
                skipped.append({"record_id": record.record_id, "reasons": errors})
                continue
            payloads.append(payload)

        if self.dataset_type == "unpaired_preference":
            unpaired: List[Dict[str, Any]] = []
            for record in records:
                if self.split is not None and record.split != self.split:
                    continue
                for payload in unpaired_from_preference(record):
                    errors = conforms(payload, self.dataset_type)
                    if errors:
                        skipped.append({"record_id": record.record_id, "reasons": errors})
                    else:
                        unpaired.append(payload)
            payloads = unpaired

        if payloads:
            WRITERS[self.writer](path, payloads)
        return ExportResult(
            path=str(path),
            dataset_type=self.dataset_type,
            written=len(payloads),
            skipped=skipped,
        )


class ExportBundle:
    """Write every present family as its own validated trainer-format file."""

    FAMILY_TYPES = [
        ("language_modeling", "language_modeling"),
        ("prompt_completion", "prompt_completion"),
        ("conversational", "conversational"),
        ("tool_use", "tool_use"),
        ("preference", "preference"),
        ("prompt_only", "prompt_only"),
    ]

    def __init__(self, writer: str = "jsonl", split: Optional[str] = None):
        self.writer = writer
        self.split = split

    def export_all(self, records: Sequence[TrainingRecord], directory) -> List[ExportResult]:
        base = Path(directory)
        results: List[ExportResult] = []
        for dataset_type in dict(self.FAMILY_TYPES).values():
            exporter = TrainingFormatExporter(dataset_type, writer=self.writer, split=self.split)
            relevant = [r for r in records if project_record(r, dataset_type) is not None]
            if not relevant:
                continue
            suffix = {"jsonl": "jsonl", "json": "json", "csv": "csv", "parquet": "parquet"}[self.writer]
            path = base / f"{dataset_type}.{suffix}"
            results.append(exporter.export(records, path))
        return results
