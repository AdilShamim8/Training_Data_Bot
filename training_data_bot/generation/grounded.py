"""Deterministic grounded generators.

Everything these generators emit is *derivable from the source document*:
answers are verbatim sentences, extracted entities literally appear in the
passage, summaries are extractive and labeled as such. The baseline's
degenerate pattern (answer = first 220 characters of the prompt, GAP-019) is
gone: if a generator cannot ground an example in the document, it produces
nothing for that document.

Generators carry per-generator prompt versions; every record is tagged
synthetic with full generation provenance and source evidence.
"""
from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from ..core.pipeline import PipelineContext, PipelineDocument
from ..core.records import Evidence, GenerationProvenance, TrainingRecord
from .analysis import (
    code_blocks,
    mask_target,
    rare_terms,
    sentence_containing,
    sentences_without,
    split_sentences,
)

DETERMINISTIC_MODEL_ID = "none (deterministic engine)"


class TaskGenerator(ABC):
    """Base class: deterministic, grounded, self-validating."""

    task_name: str = "task"
    prompt_version: str = "v1"
    task_family: str = "sft_prompt_completion"
    tags: List[str] = []

    @abstractmethod
    def examples(self, document: PipelineDocument, context: Optional[PipelineContext]) -> List[Dict[str, Any]]:
        """Produce raw record payloads grounded in ``document``."""

    def provenance(self) -> GenerationProvenance:
        return GenerationProvenance(
            generator_id=f"deterministic.{self.task_name}.{self.prompt_version}",
            model_id=DETERMINISTIC_MODEL_ID,
            prompt_version=self.prompt_version,
            generation_config={"engine": "deterministic"},
        )

    def generate(self, document: PipelineDocument, context: Optional[PipelineContext] = None) -> List[TrainingRecord]:
        records: List[TrainingRecord] = []
        for payload in self.examples(document, context):
            evidence = Evidence(
                document_ids=[document.provenance.document_id],
                source_ids=[document.provenance.source_id],
                quotes=list(payload.pop("quotes", [])),
            )
            record = TrainingRecord(
                task_family=self.task_family,
                language=document.provenance.language or "",
                evidence=evidence,
                provenance=self.provenance(),
                tags=list(self.tags) + list(payload.pop("tags", [])),
                **payload,
            )
            records.append(record)
        return records


class QuoteQAGenerator(TaskGenerator):
    """Evidence-quote QA: the answer is the exact sentence mentioning a term."""

    task_name = "quote_qa"
    prompt_version = "v1"

    def examples(self, document, context):
        sentences = split_sentences(document.content)
        out = []
        for term in rare_terms(document.content, max_terms=2):
            sentence = sentence_containing(sentences, term)
            if not sentence:
                continue
            out.append(
                {
                    "prompt": f"According to the source document, quote the exact sentence that mentions '{term}'.",
                    "completion": sentence,
                    "quotes": [sentence],
                }
            )
        return out


class ClozeGenerator(TaskGenerator):
    """Fill-in-the-blank over a word the passage uniquely determines."""

    task_name = "cloze"
    prompt_version = "v1"

    def examples(self, document, context):
        out = []
        for sentence in split_sentences(document.content)[:2]:
            masked = mask_target(sentence)
            if not masked:
                continue
            masked_sentence, answer = masked
            out.append(
                {
                    "prompt": f"Fill in the blank with the missing word: {masked_sentence}",
                    "completion": answer,
                    "quotes": [sentence],
                }
            )
        return out


class ContinuationGenerator(TaskGenerator):
    """Passage continuation: prompt + completion are verbatim consecutive text."""

    task_name = "continuation"
    prompt_version = "v1"

    def examples(self, document, context):
        sentences = split_sentences(document.content)
        if len(sentences) < 4:
            return []
        cut = min(3, len(sentences) // 2)
        prompt = " ".join(sentences[:cut])
        completion = " ".join(sentences[cut : cut + 2])
        return [
            {
                "prompt": prompt,
                "completion": completion,
                "quotes": [prompt + " " + completion],
            }
        ]


class EntityExtractionGenerator(TaskGenerator):
    """Structured extraction: JSON arrays whose every item occurs in the passage."""

    task_name = "entity_extraction"
    prompt_version = "v1"
    task_family = "instruction"

    PATTERNS = {
        "year": re.compile(r"\b(?:19|20)\d{2}\b"),
        "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
        "url": re.compile(r"https?://\S+"),
    }

    def examples(self, document, context):
        out = []
        passage = document.content
        sentences = split_sentences(passage)
        for kind, pattern in self.PATTERNS.items():
            found = sorted(set(pattern.findall(passage)))
            if not found:
                continue
            instruction = (
                f"Extract every {kind} mentioned in the passage. "
                "Respond with a JSON array of strings and nothing else."
            )
            out.append(
                {
                    "instruction": instruction,
                    "input_text": passage,
                    "output_text": json.dumps(found, ensure_ascii=False),
                    "quotes": [s for s in sentences if any(item in s for item in found)][:3],
                    "tags": ["structured_output"],
                }
            )
        return out


class ClassificationGenerator(TaskGenerator):
    """Rule-based classification with the rule stated in the instruction."""

    task_name = "classification"
    prompt_version = "v2"
    task_family = "instruction"

    RULES = [
        ("technical-support", ["error", "bug", "exception", "stack trace", "crash"]),
        ("finance", ["invoice", "payment", "price", "billing", "cost"]),
        ("compliance", ["policy", "compliance", "regulation", "legal", "license"]),
    ]

    def examples(self, document, context):
        passage = document.content
        lowered = passage.lower()
        label = "general"
        triggers: List[str] = []
        for candidate, keywords in self.RULES:
            hits = [keyword for keyword in keywords if keyword in lowered]
            if hits:
                label = candidate
                triggers = hits
                break

        rules_text = "; ".join(f"'{name}' if it contains {' / '.join(keys)}" for name, keys in self.RULES)
        instruction = (
            "Classify the passage into exactly one label: technical-support, finance, "
            f"compliance, or general. Classification rule: {rules_text}; otherwise 'general'."
        )
        sentences = split_sentences(passage)
        quote = next((s for s in sentences if any(t in s.lower() for t in triggers)), sentences[0] if sentences else "")
        return [
            {
                "instruction": instruction,
                "input_text": passage,
                "output_text": f"label: {label}",
                "quotes": [quote] if quote else [],
                "tags": ["classification", f"label:{label}"],
            }
        ]


class ExtractiveSummaryGenerator(TaskGenerator):
    """Extractive summary: only verbatim source sentences, labeled as extractive."""

    task_name = "summary_extractive"
    prompt_version = "v1"
    task_family = "instruction"

    def examples(self, document, context):
        sentences = split_sentences(document.content)
        if len(sentences) < 3:
            return []
        terms = set(rare_terms(document.content, max_terms=6))
        scored = [
            (sum(1 for w in s.lower().split() if w.strip(".,।!?") in terms), position, s)
            for position, s in enumerate(sentences[1:], start=1)
        ]
        best = max(scored, key=lambda item: (item[0], -item[1]))
        selected = [sentences[0]]
        if best[0] > 0 and best[2] != sentences[0]:
            selected.append(best[2])
        summary = " ".join(selected)
        return [
            {
                "instruction": (
                    "Write a summary of the passage using only sentences copied "
                    "verbatim from it, in their original order."
                ),
                "input_text": document.content,
                "output_text": summary,
                "quotes": selected,
                "tags": ["summarization", "extractive"],
            }
        ]


class CodeExplanationGenerator(TaskGenerator):
    """Code explanation — only when the document actually contains code blocks."""

    task_name = "code_explanation"
    prompt_version = "v1"
    task_family = "instruction"

    def examples(self, document, context):
        out = []
        for block, explanation in code_blocks(document.content)[:2]:
            if not explanation:
                continue
            out.append(
                {
                    "instruction": (
                        "Explain what the code block does, using only the explanation "
                        "the document itself provides."
                    ),
                    "input_text": f"```\n{block}\n```",
                    "output_text": explanation,
                    "quotes": [explanation],
                    "tags": ["code"],
                }
            )
        return out
