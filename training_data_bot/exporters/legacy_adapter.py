"""Compatibility adapter: legacy pydantic datasets → canonical records.

The legacy public API (``TrainingDataBot`` + ``DatasetExporter``) keeps its
behavior; this adapter lifts legacy :class:`Dataset` objects into the
canonical pipeline so old workloads can flow through the validated exporters
without rewriting anything.
"""
from __future__ import annotations

from typing import List

from ..core.records import (
    Evidence,
    GenerationProvenance,
    TrainingRecord,
    family_for_legacy_task_type,
)


def canonical_records_from_legacy(dataset) -> List[TrainingRecord]:
    """Convert a legacy :class:`Dataset` (pydantic) into canonical records."""
    records: List[TrainingRecord] = []
    for example in dataset.examples:
        family = family_for_legacy_task_type(example.task_type)
        record = TrainingRecord(
            task_family=family,
            prompt=example.input_text,
            completion=example.output_text,
            evidence=Evidence(
                document_ids=[str(example.source_document_id)],
                source_ids=[f"legacy:{example.source_document_id}"],
            ),
            provenance=GenerationProvenance(
                generator_id="legacy-import",
                model_id="none (deterministic engine)",
                prompt_version="legacy",
                generation_config={"quality_scores": dict(example.quality_scores)},
            ),
            quality={
                key: {"value": value, "basis": "legacy heuristic"}
                for key, value in (example.quality_scores or {}).items()
            },
        ).with_record_id()
        records.append(record)
    return records


def export_legacy_dataset(dataset, path, writer: str = "jsonl"):
    """Export a legacy dataset through the validated prompt-completion exporter."""
    from .exporters import TrainingFormatExporter

    records = canonical_records_from_legacy(dataset)
    exporter = TrainingFormatExporter("prompt_completion", writer=writer)
    return exporter.export(records, path)
