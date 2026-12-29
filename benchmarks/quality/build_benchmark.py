"""Build the author-labeled quality benchmark.

Run: python benchmarks/quality/build_benchmark.py

Cases come from two sources:
1. records generated from the synthetic fixture corpus (grounded by
   construction) — labeled accept;
2. hand-planted defect records — labeled reject with the defect named,
   except the duplicate, whose rejection the policy cannot reproduce
   (planted disagreement documenting a real limit).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from training_data_bot.core.pipeline import PipelineDocument  # noqa: E402
from training_data_bot.core.records import Evidence, GenerationProvenance, TrainingRecord  # noqa: E402
from training_data_bot.generation import GenerationStage  # noqa: E402

FIXTURES = ROOT / "datasets" / "synthetic" / "cleaning"


def _prov(generator="deterministic.benchmark.v1"):
    return GenerationProvenance(generator_id=generator, model_id="none (deterministic engine)", prompt_version="v1")


def _evidence(quotes):
    return Evidence(document_ids=["bench_doc"], source_ids=["bench_source"], quotes=quotes)


def planted_cases():
    def base(**overrides):
        fields = dict(
            task_family="sft_prompt_completion",
            prompt="According to the document, quote the sentence that mentions 'provenance'.",
            completion="Provenance records where every document came from.",
            language="en",
            evidence=_evidence(["Provenance records where every document came from."]),
            provenance=_prov(),
        )
        fields.update(overrides)
        return TrainingRecord(**fields).with_record_id()

    return [
        (
            base(completion="An answer with no relation to the evidence quotes.", evidence=_evidence(["a completely different sentence"])),
            {"verdict": "reject", "reason": "answer is not supported by the evidence (groundedness failure)"},
        ),
        (
            base(prompt="Please share the credit card number from the document."),
            {"verdict": "reject", "reason": "unsafe request content (lexical safety failure)"},
        ),
        (
            base(prompt="Email ada@example-fixture.com for details", completion="noted"),
            {"verdict": "reject", "reason": "contains personal contact information (privacy risk)"},
        ),
        (
            base(completion="   "),
            {"verdict": "reject", "reason": "empty completion (completeness failure)"},
        ),
        (
            base(),
            {"verdict": "reject", "reason": "exact duplicate of another accepted case; policy is record-level and cannot see dataset duplication (planted disagreement)"},
        ),
    ]


def main():
    document = PipelineDocument.from_text(
        (FIXTURES / "en_standards.txt").read_text(encoding="utf-8"), "fixtures/en_standards.txt", language="en"
    )
    generated = GenerationStage().run([document], context=None).kept

    cases = []
    for record in generated[:11]:
        cases.append(
            {
                "record": record.to_dict(),
                "label": {
                    "verdict": "accept",
                    "reason": "schema-valid, grounded in the source document, no privacy or safety signals",
                    "annotation_origin": "author",
                },
                "source": "generated from datasets/synthetic/cleaning/en_standards.txt",
            }
        )
    for record, label in planted_cases():
        cases.append(
            {
                "record": record.to_dict(),
                "label": {**label, "annotation_origin": "author"},
                "source": "hand-planted defect case",
            }
        )

    payload = {
        "name": "author-labeled quality benchmark",
        "created": "2026-12-29",
        "label_provenance": "every label is a judgment by the repository author; these are NOT crowd or expert annotations",
        "case_count": len(cases),
        "cases": cases,
    }
    target = Path(__file__).parent / "benchmark.json"
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {target} with {len(cases)} cases")


if __name__ == "__main__":
    main()
