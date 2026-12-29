"""Experiment 5 — unrestricted vs diversity-aware generation sampling.

Research question: does a diversity-aware sampling policy (family balancing
per document) change task coverage, output distinctness and redundancy
relative to unrestricted generation?
"""
from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

from framework import record_result
from training_data_bot.core.pipeline import PipelineDocument
from training_data_bot.core.provenance import compute_content_hash
from training_data_bot.generation import GenerationStage, default_generators

FIXTURES = Path(__file__).resolve().parents[1] / "datasets" / "synthetic" / "cleaning"
NAMES = (("en_standards.txt", "en"), ("bn_standards.txt", "bn"), ("en_workflows.txt", "en"))


def corpus():
    return [
        PipelineDocument.from_text((FIXTURES / name).read_text(encoding="utf-8"), f"fixtures/{name}", language=language)
        for name, language in NAMES
    ]


def diversity_aware_stage(cap_per_family_per_doc=1, total_cap=6):
    """Balanced sampling: at most N records per task family per document."""

    class BalancedStage(GenerationStage):
        def run(self, documents, context):
            from training_data_bot.core.pipeline import StageResult

            kept, removed = [], []
            for document in documents:
                per_family = Counter()
                doc_records = []
                for generator in self.generators:
                    for record in generator.generate(document, context):
                        errors = record.validate()
                        if errors:
                            continue
                        if per_family[record.task_family] >= cap_per_family_per_doc:
                            continue
                        per_family[record.task_family] += 1
                        doc_records.append(record.with_record_id())
                doc_records = doc_records[:total_cap]
                kept.extend(doc_records)
            return StageResult(stage=self.name, kept=kept, stats={})

    return BalancedStage(max_examples_per_doc=total_cap)


def measure(records):
    families = Counter(record.task_family for record in records)
    total = sum(families.values())
    entropy = -sum((count / total) * math.log2(count / total) for count in families.values()) if total else 0.0
    completions = [
        record.completion or record.output_text or record.chosen or " ".join(m.content for m in (record.messages or []))
        for record in records
    ]
    unique_outputs = len({compute_content_hash(text) for text in completions})
    return {
        "records": total,
        "family_counts": dict(sorted(families.items())),
        "family_entropy_bits": round(entropy, 3),
        "distinct_output_share": round(unique_outputs / total, 4) if total else 0.0,
    }


def run():
    documents = corpus()
    unrestricted = GenerationStage(generators=default_generators()).run(documents, context=None).kept
    balanced = diversity_aware_stage().run(documents, context=None).kept

    return {
        "research_question": "Does a diversity-aware per-document family cap change task-family coverage entropy, distinct-output share and record yield relative to unrestricted generation?",
        "hypothesis": "The balanced policy trades raw record count for higher family entropy (more task types per document) while keeping output distinctness.",
        "baseline": "unrestricted generation (all generators, 10-record per-document cap)",
        "sample": {"documents": len(documents)},
        "config": {"cap_per_family_per_doc": 1, "total_cap": 6, "generators": len(default_generators())},
        "measurements": {
            "unrestricted": measure(unrestricted),
            "diversity_aware": measure(balanced),
        },
        "findings": "compare family_entropy_bits and distinct_output_share between arms in measurements — the trade-off is the result, not a winner declaration",
        "failure_cases": "over-tight caps can starve productive families on short documents; the caps here are illustrative, not tuned",
        "limitations": "Three synthetic documents; entropy differences at this scale demonstrate the mechanism, not an optimal policy. 'Diversity' is operationalized as task-family balance plus output distinctness — semantic diversity is not measured.",
    }


if __name__ == "__main__":
    record_result("exp5_diversity", run, "python experiments/exp5_diversity.py")
