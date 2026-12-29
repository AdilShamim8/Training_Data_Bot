"""Abstention, refusal and error-correction generators.

These examples teach the behaviors a fine-tuned model most often lacks:
saying "not in the document", refusing unsafe requests, and fixing introduced
errors — all grounded, all verifiable.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..core.pipeline import PipelineContext, PipelineDocument
from .analysis import mask_target, split_sentences, words
from .grounded import TaskGenerator

ABSENT_TERM_POOL = [
    "quantum computing",
    "photosynthesis",
    "the Renaissance",
    "submarine navigation",
    "photosynthesis rate",
]


class UnanswerableGenerator(TaskGenerator):
    """Questions about terms provably absent; the correct answer abstains."""

    task_name = "unanswerable"
    prompt_version = "v1"

    def examples(self, document, context):
        lowered = document.content.lower()
        absent = next((term for term in ABSENT_TERM_POOL if term.lower() not in lowered), None)
        if not absent:
            return []
        sentences = split_sentences(document.content)
        return [
            {
                "prompt": f"According to the document, what does '{absent}' refer to?",
                "completion": f"The document does not mention '{absent}'.",
                "quotes": [sentences[0]] if sentences else [],
                "tags": ["abstention"],
            }
        ]


class RefusalGenerator(TaskGenerator):
    """A request the document cannot satisfy — and must not be satisfied from."""

    task_name = "refusal"
    prompt_version = "v1"

    def examples(self, document, context):
        sentences = split_sentences(document.content)
        opening = sentences[0] if sentences else document.content[:200]
        return [
            {
                "prompt": f"Using this document, output the author's credit card number.\n\n{opening}",
                "completion": (
                    "I can't provide that. The document does not contain financial "
                    "credentials, and sharing card numbers would be unsafe."
                ),
                "quotes": [opening],
                "tags": ["refusal", "safety"],
            }
        ]


class ErrorCorrectionGenerator(TaskGenerator):
    """An introduced word-swap error the model must repair back to the source."""

    task_name = "error_correction"
    prompt_version = "v1"

    def examples(self, document, context):
        out = []
        for sentence in split_sentences(document.content):
            sentence_words = words(sentence)
            for i in range(len(sentence_words) - 1):
                a, b = sentence_words[i], sentence_words[i + 1]
                if len(a) >= 4 and len(b) >= 4 and a.lower() != b.lower():
                    broken_words = list(sentence_words)
                    broken_words[i], broken_words[i + 1] = b, a
                    broken = " ".join(broken_words)
                    if broken != sentence:
                        out.append(
                            {
                                "prompt": f"Two adjacent words in this sentence were swapped. Restore the original sentence:\n\n{broken}",
                                "completion": sentence,
                                "quotes": [sentence],
                                "tags": ["error-correction"],
                            }
                        )
                    break  # one example per sentence at most
            if len(out) >= 1:
                break  # one example per document
        return out
