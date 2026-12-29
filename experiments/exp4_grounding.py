"""Experiment 4 — source-grounded vs unconstrained generation.

Research question: do the grounded generators and the legacy unconstrained
generators differ in verbatim source support and degenerate-answer rate?

Honest framing: the "unconstrained" arm is the repository's own legacy
implementation (GAP-019: the QA answer is a 220-character prefix of the
passage; the summary is a 260-character prefix). Both arms run on the same
fixture documents, and both are measured by the same deterministic metrics.
"""
from __future__ import annotations

from pathlib import Path

from framework import record_result
from training_data_bot.core.records import Evidence, GenerationProvenance, TrainingRecord
from training_data_bot.generation import QuoteQAGenerator
from training_data_bot.tasks.generators import QAGenerator as LegacyQA, SummarizationGenerator as LegacySummary

FIXTURES = Path(__file__).resolve().parents[1] / "datasets" / "synthetic" / "cleaning"
DOC = (FIXTURES / "en_standards.txt").read_text(encoding="utf-8")


def _prov(generator):
    return GenerationProvenance(generator_id=generator, model_id="none (deterministic engine)", prompt_version="v1")


def grounded_arm():
    from training_data_bot.core.pipeline import PipelineDocument

    document = PipelineDocument.from_text(DOC, "fixtures/en_standards.txt", language="en")
    records = QuoteQAGenerator().generate(document, context=None)
    return [
        {
            "prompt": record.prompt,
            "completion": record.completion,
        }
        for record in records
    ]


def legacy_arm():
    """Legacy outputs wrap the answer in a format; measure the answer payload."""
    outputs = []
    for chunk_text in (DOC[:800], DOC[400:1200]):
        prompt, answer = LegacyQA().generate(chunk_text)
        payload = answer.split("A: ", 1)[1] if "A: " in answer else answer
        outputs.append({"prompt": prompt, "completion": payload})
        prompt, answer = LegacySummary().generate(chunk_text)
        payload = answer.split("Summary: ", 1)[1] if "Summary: " in answer else answer
        outputs.append({"prompt": prompt, "completion": payload})
    return outputs


def measure(arm):
    n = len(arm)
    supported = sum(1 for item in arm if item["completion"].strip() in DOC)
    degenerate = sum(
        1
        for item in arm
        if item["completion"].strip() and item["completion"].strip() in item["prompt"]
    )
    return {
        "records": n,
        "verbatim_source_support": round(supported / n, 4) if n else 0.0,
        "degenerate_answer_rate": round(degenerate / n, 4) if n else 0.0,
    }


def run():
    grounded = grounded_arm()
    legacy = legacy_arm()

    return {
        "research_question": "Do source-grounded generators and the legacy unconstrained generators differ in verbatim source support and degenerate-answer rate on the same documents?",
        "hypothesis": "The grounded arm produces answers that are verbatim source sentences; the legacy arm produces answers that are prefixes of the input passage (supported by the document but degenerate as answers).",
        "baseline": "legacy QA/summarization generators (truncated-passage answers)",
        "sample": {"grounded_records": len(grounded), "legacy_records": len(legacy), "document": "fixtures/en_standards.txt"},
        "measurements": {
            "grounded": measure(grounded),
            "legacy": measure(legacy),
        },
        "findings": "verbatim support is high in both arms because both quote the document; the arms separate on degeneracy — the legacy answer restates part of the prompt instead of answering it",
        "failure_cases": "grounded generation is limited to records its evidence rules can satisfy: documents without repeated distinctive terms produce no quote-QA examples (a coverage cost, not a correctness cost)",
        "limitations": "Two deterministic implementations on one document family; 'degenerate' is operationalized as 'completion is contained in the prompt', a lexical definition. Neither arm involves a language model, so nothing here measures hallucination.",
    }


if __name__ == "__main__":
    record_result("exp4_grounding", run, "python experiments/exp4_grounding.py")
