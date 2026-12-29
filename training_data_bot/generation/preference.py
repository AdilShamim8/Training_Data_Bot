"""Preference-pair generation with an explicit, deterministic ordering rule.

Mission ground rules (§10): preference labels are never random and never
misrepresented as human judgment. Here the ordering rule is stated, applied
deterministically, and recorded on the record:

- chosen  = a sentence that actually answers the query (contains the term)
- rejected = a sentence that provably does not (same document, different
  sentence, term absent)

``preference_source`` is always ``deterministic-heuristic``; the rationale
records the rule so a downstream consumer knows exactly what the label means.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..core.pipeline import PipelineContext, PipelineDocument
from .analysis import rare_terms, sentence_containing, sentences_without, split_sentences
from .grounded import TaskGenerator


class PreferencePairGenerator(TaskGenerator):
    task_name = "preference_quote"
    prompt_version = "v1"
    task_family = "preference"

    def examples(self, document, context):
        sentences = split_sentences(document.content)
        out = []
        for term in rare_terms(document.content, max_terms=2):
            chosen = sentence_containing(sentences, term)
            others = sentences_without(sentences, term)
            if not chosen or not others:
                continue
            rejected = max(others, key=len)  # deterministic: the longest non-answer
            if rejected == chosen:
                continue
            out.append(
                {
                    "prompt": f"According to the source document, quote the exact sentence that mentions '{term}'.",
                    "chosen": chosen,
                    "rejected": rejected,
                    "preference_source": "deterministic-heuristic",
                    "preference_rationale": (
                        f"The chosen response contains the queried term '{term}'; "
                        "the rejected response is a different sentence that does not."
                    ),
                    "quotes": [chosen, rejected],
                }
            )
        return out
