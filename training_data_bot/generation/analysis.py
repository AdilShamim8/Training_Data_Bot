"""Language-agnostic text analysis helpers for the deterministic generators.

Sentence boundaries include the Bengali danda (।) so multilingual documents
segment correctly; the content-word filter keeps a small English stopword list
and lets Bengali content words through untouched.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import List, Optional, Tuple

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?।…])\s+")
_WORD = re.compile(r"[^\s]+")

EN_STOPWORDS = {
    "the", "and", "for", "are", "but", "not", "you", "all", "can", "her", "was",
    "one", "our", "out", "has", "have", "been", "some", "them", "than", "its",
    "over", "into", "this", "that", "with", "they", "from", "which", "their",
    "each", "will", "would", "there", "what", "about", "should", "these",
    "document", "passage", "text",
}


def split_sentences(text: str) -> List[str]:
    """Split on sentence-final punctuation (Latin + danda) and newlines."""
    parts = []
    for chunk in (text or "").split("\n"):
        parts.extend(piece.strip() for piece in _SENTENCE_SPLIT.split(chunk.strip()))
    return [part for part in parts if part]


def words(text: str) -> List[str]:
    return _WORD.findall(text or "")


def content_words(text: str) -> List[str]:
    """Lowercased words excluding a small English stopword list."""
    return [w.lower() for w in words(text) if len(w) >= 3 and w.lower() not in EN_STOPWORDS]


def rare_terms(text: str, max_terms: int = 4) -> List[str]:
    """Distinctive repeated terms, longest first — quote-worthy anchors.

    Case-insensitive counting; returns the original first-seen casing.
    """
    counts = Counter(content_words(text))
    first_seen: dict = {}
    for word in words(text):
        lowered = word.lower()
        if lowered in counts and lowered not in first_seen:
            first_seen[lowered] = word
    ranked = sorted(
        (term for term, count in counts.items() if count >= 2),
        key=lambda term: (-len(term), term),
    )
    return [first_seen[term] for term in ranked[:max_terms]]


def sentence_containing(sentences: List[str], term: str) -> Optional[str]:
    """First sentence mentioning ``term`` (case-insensitive)."""
    lowered = term.lower()
    for sentence in sentences:
        if lowered in sentence.lower():
            return sentence
    return None


def sentences_without(sentences: List[str], term: str) -> List[str]:
    lowered = term.lower()
    return [sentence for sentence in sentences if lowered not in sentence.lower()]


def mask_target(sentence: str) -> Optional[Tuple[str, str]]:
    """Pick a maskable word: a content word occurring exactly once.

    Returns ``(masked_sentence, answer_word)`` or ``None`` when no suitable
    word exists. The blank is a plain ``_____`` run, language-neutral.
    """
    candidates = []
    for word in words(sentence):
        lowered = word.lower()
        if len(word) >= 4 and lowered not in EN_STOPWORDS:
            if sentence.lower().count(lowered) == 1:
                candidates.append(word)
    if not candidates:
        return None
    target = max(candidates, key=len)
    masked = sentence.replace(target, "_____", 1)
    return masked, target


def code_blocks(text: str) -> List[Tuple[str, str]]:
    """Fenced code blocks with the sentence that follows each block."""
    blocks: List[Tuple[str, str]] = []
    pattern = re.compile(r"```[^\n]*\n(.*?)```", re.S)
    matches = list(pattern.finditer(text or ""))
    for match in matches:
        following = text[match.end():]
        sentences = split_sentences(following)
        explanation = sentences[0] if sentences else ""
        blocks.append((match.group(1).strip(), explanation))
    return blocks
