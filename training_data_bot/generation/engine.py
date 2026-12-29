"""GenerationStage: documents in, validated training records out.

Invalid records never reach the output — they are ledgered with their exact
validation errors; a generator that crashes is ledgered without killing the
run; a per-document cap keeps any single document from dominating the dataset.
"""
from __future__ import annotations

from typing import List, Optional

from ..core.pipeline import PipelineContext, PipelineDocument, PipelineStage, RemovalEntry, StageResult
from .dialogue import MultiTurnQuoteGenerator, ToolUseGenerator
from .grounded import (
    ClassificationGenerator,
    ClozeGenerator,
    CodeExplanationGenerator,
    ContinuationGenerator,
    EntityExtractionGenerator,
    ExtractiveSummaryGenerator,
    QuoteQAGenerator,
    TaskGenerator,
)
from .preference import PreferencePairGenerator
from .safety import ErrorCorrectionGenerator, RefusalGenerator, UnanswerableGenerator


def default_generators() -> List[TaskGenerator]:
    """The deterministic offline generator suite."""
    return [
        QuoteQAGenerator(),
        ClozeGenerator(),
        ContinuationGenerator(),
        EntityExtractionGenerator(),
        ClassificationGenerator(),
        ExtractiveSummaryGenerator(),
        CodeExplanationGenerator(),
        MultiTurnQuoteGenerator(),
        ToolUseGenerator(),
        PreferencePairGenerator(),
        UnanswerableGenerator(),
        RefusalGenerator(),
        ErrorCorrectionGenerator(),
    ]


class GenerationStage(PipelineStage):
    name = "generate"
    input_kind = "documents"
    output_kind = "records"

    def __init__(self, generators: Optional[List[TaskGenerator]] = None, max_examples_per_doc: int = 10):
        self.generators = generators if generators is not None else default_generators()
        self.max_examples_per_doc = max_examples_per_doc

    def run(self, documents: List[PipelineDocument], context: PipelineContext) -> StageResult:
        kept: List = []
        removed: List[RemovalEntry] = []
        per_generator = {
            generator.task_name: {"produced": 0, "invalid": 0, "errors": 0}
            for generator in self.generators
        }
        per_family: dict = {}
        languages: dict = {}

        for document in documents:
            doc_records: List = []
            for generator in self.generators:
                stats = per_generator[generator.task_name]
                try:
                    produced = generator.generate(document, context)
                except Exception as error:  # noqa: BLE001 — ledgered, never fatal
                    stats["errors"] += 1
                    removed.append(
                        RemovalEntry(
                            item_id=document.item_key,
                            stage=self.name,
                            reason="generator_error",
                            detail=f"{generator.task_name}: {error}",
                            evidence={"generator": generator.task_name, "error_type": type(error).__name__},
                        )
                    )
                    continue

                for record in produced:
                    errors = record.validate()
                    if errors:
                        stats["invalid"] += 1
                        removed.append(
                            RemovalEntry(
                                item_id=document.item_key,
                                stage=self.name,
                                reason="invalid_record",
                                detail="; ".join(errors[:4]),
                                evidence={"generator": generator.task_name, "validation_errors": errors},
                            )
                        )
                        continue
                    stats["produced"] += 1
                    doc_records.append(record.with_record_id())

            if len(doc_records) > self.max_examples_per_doc:
                for overflow in doc_records[self.max_examples_per_doc :]:
                    removed.append(
                        RemovalEntry(
                            item_id=overflow.record_id,
                            stage=self.name,
                            reason="cap_exceeded",
                            detail=f"per-document cap of {self.max_examples_per_doc} examples",
                            evidence={"generator": overflow.provenance.generator_id},
                        )
                    )
                doc_records = doc_records[: self.max_examples_per_doc]

            for record in doc_records:
                per_family[record.task_family] = per_family.get(record.task_family, 0) + 1
                language = record.language or "unknown"
                languages[language] = languages.get(language, 0) + 1
            kept.extend(doc_records)

        return StageResult(
            stage=self.name,
            kept=kept,
            removed=removed,
            stats={
                "per_generator": per_generator,
                "per_family": per_family,
                "languages": languages,
                "documents": len(documents),
            },
        )
