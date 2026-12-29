"""Conversational and tool-use generators.

The tool-use generator executes *real local tools* (word and sentence counts
computed from the actual passage) — the tool results in these conversations
are measured facts, not fabricated outputs. Model-based tool-calling examples
belong to the provider-configured path, not the deterministic engine.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..core.pipeline import PipelineContext, PipelineDocument
from ..core.records import Message
from .analysis import rare_terms, sentence_containing, split_sentences, words
from .grounded import TaskGenerator

WORD_COUNT_TOOL = {
    "type": "function",
    "function": {
        "name": "count_words",
        "description": "Count the whitespace-separated words in the provided text.",
        "parameters": {
            "type": "object",
            "properties": {"text": {"type": "string", "description": "The text to count."}},
            "required": ["text"],
        },
    },
}


def count_words(text: str) -> int:
    """The actual local tool: honest word counting."""
    return len(words(text))


class MultiTurnQuoteGenerator(TaskGenerator):
    """Two grounded retrieval turns over two different terms."""

    task_name = "multi_turn_quote"
    prompt_version = "v1"
    task_family = "conversation"

    def examples(self, document, context):
        sentences = split_sentences(document.content)
        answers = []
        for term in rare_terms(document.content, max_terms=2):
            sentence = sentence_containing(sentences, term)
            if sentence:
                answers.append((term, sentence))
        if len(answers) < 2:
            return []

        (term_a, answer_a), (term_b, answer_b) = answers[0], answers[1]
        return [
            {
                "messages": [
                    Message(role="user", content=f"According to the document, quote the sentence that mentions '{term_a}'."),
                    Message(role="assistant", content=answer_a),
                    Message(role="user", content=f"Now quote the sentence that mentions '{term_b}'."),
                    Message(role="assistant", content=answer_b),
                ],
                "quotes": [answer_a, answer_b],
            }
        ]


class ToolUseGenerator(TaskGenerator):
    """A real tool call: the count is computed from the passage at generation time."""

    task_name = "tool_use_count_words"
    prompt_version = "v1"
    task_family = "tool_use"

    def examples(self, document, context):
        passage = document.content.strip()
        if len(words(passage)) < 10:
            return []
        count = count_words(passage)  # the tool really runs
        return [
            {
                "tools": [WORD_COUNT_TOOL],
                "messages": [
                    Message(role="user", content=f"How many words are in this passage?\n\n{passage}"),
                    Message(
                        role="assistant",
                        content="",
                        tool_calls=[
                            {
                                "type": "function",
                                "function": {"name": "count_words", "arguments": {"text": passage}},
                            }
                        ],
                    ),
                    Message(role="tool", name="count_words", content=str(count)),
                    Message(role="assistant", content=f"The passage contains {count} words."),
                ],
                "quotes": [passage[:200]],
            }
        ]
