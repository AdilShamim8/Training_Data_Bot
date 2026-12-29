"""Repetition and corruption signals for document-level filtering.

Every function returns a measured value in [0, 1] (or a count) that can be
thresholded by the cleaning policy and recorded as removal evidence.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List

_REPLACEMENT_CHAR = "\ufffd"


def line_repetition_ratio(text: str) -> float:
    """Share of non-empty lines that duplicate an earlier line."""
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    if not lines:
        return 0.0
    seen = set()
    duplicates = 0
    for line in lines:
        if line in seen:
            duplicates += 1
        else:
            seen.add(line)
    return duplicates / len(lines)


def word_ngram_repetition(text: str, n: int = 10) -> float:
    """Share of ``n``-grams that appeared earlier in the document."""
    words = re.findall(r"\S+", text or "")
    if len(words) < n:
        return 0.0
    grams = [" ".join(words[i : i + n]) for i in range(len(words) - n + 1)]
    seen = set()
    duplicates = 0
    for gram in grams:
        if gram in seen:
            duplicates += 1
        else:
            seen.add(gram)
    return duplicates / len(grams)


def char_run_ratio(text: str) -> float:
    """Longest single-character run as a share of total length."""
    if not text:
        return 0.0
    longest = 1
    current = 1
    for previous, char in zip(text, text[1:]):
        if char == previous:
            current += 1
            longest = max(longest, current)
        else:
            current = 1
    return longest / len(text)


def replacement_char_ratio(text: str) -> float:
    """U+FFFD density — direct evidence of failed decoding."""
    if not text:
        return 0.0
    return text.count(_REPLACEMENT_CHAR) / len(text)


def control_char_ratio(text: str) -> float:
    """Density of control characters other than newline/tab."""
    if not text:
        return 0.0
    controls = sum(
        1
        for char in text
        if ord(char) < 32 and char not in ("\n", "\t")
    )
    return controls / len(text)


def printable_ratio(text: str) -> float:
    """Share of printable characters (approximately RFC 20-ish)."""
    if not text:
        return 1.0
    printable = sum(1 for char in text if char.isprintable() or char in ("\n", "\t"))
    return printable / len(text)


def top_line_share(text: str) -> float:
    """Share of all lines occupied by the single most common line."""
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    if not lines:
        return 0.0
    most_common, count = Counter(lines).most_common(1)[0]
    return count / len(lines)


def document_signals(text: str) -> Dict[str, float]:
    """All document-level signals in one measured bundle."""
    return {
        "line_repetition": round(line_repetition_ratio(text), 4),
        "ngram_repetition": round(word_ngram_repetition(text), 4),
        "char_run_ratio": round(char_run_ratio(text), 4),
        "replacement_char_ratio": round(replacement_char_ratio(text), 5),
        "control_char_ratio": round(control_char_ratio(text), 5),
        "printable_ratio": round(printable_ratio(text), 4),
        "top_line_share": round(top_line_share(text), 4),
    }
