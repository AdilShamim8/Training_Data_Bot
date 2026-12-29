"""Token counting.

An honest approximation, not tokenizer parity: one token per whitespace-
separated word plus one per standalone punctuation mark. Real tokenizers
(BPE/SentencePiece) split long words and normalize differently — this estimate
is a consistent *relative* measure for length filtering and statistics, and it
is labeled as an approximation everywhere it is reported.
"""
from __future__ import annotations

import re
from typing import Dict

_WORD = re.compile(r"[^\s]+")
_PUNCT = re.compile(r"[!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~…।]|[!-\/;-@\[-`{-~]")


def word_count(text: str) -> int:
    return len(_WORD.findall(text or ""))


def approx_token_count(text: str) -> int:
    """Whitespace words + standalone punctuation — a lower-bound estimate."""
    if not text:
        return 0
    return word_count(text) + len(_PUNCT.findall(text))


def length_profile(text: str) -> Dict[str, int]:
    """Char, word, line and estimated-token counts for one document."""
    return {
        "chars": len(text or ""),
        "words": word_count(text or ""),
        "lines": len((text or "").splitlines()),
        "approx_tokens": approx_token_count(text or ""),
    }
