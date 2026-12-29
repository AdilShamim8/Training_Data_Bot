"""Script-based language identification.

Honest scope: this identifies the dominant *Unicode script*, which is a strong
language signal for Bengali (Bangla script ⇒ Bengali) but only a weak one for
Latin (English, French, German, …). Results are labeled accordingly:
``language`` carries the best-guess code, ``script`` the measured fact, and
``confidence`` the script's share of letter characters. Mixed-script documents
are reported as ``mixed`` rather than forced to a winner.
"""
from __future__ import annotations

import unicodedata
from typing import Dict, Optional

_SCRIPT_RANGES = [
    ("latin", 0x0041, 0x024F),
    ("greek", 0x0370, 0x03FF),
    ("cyrillic", 0x0400, 0x04FF),
    ("hebrew", 0x0590, 0x05FF),
    ("arabic", 0x0600, 0x06FF),
    ("bengali", 0x0980, 0x09FF),
    ("devanagari", 0x0900, 0x097F),
    ("thai", 0x0E00, 0x0E7F),
    ("hangul", 0x1100, 0x11FF),
    ("han", 0x2E80, 0x9FFF),
    ("hiragana_katakana", 0x3040, 0x30FF),
]

_SCRIPT_TO_LANGUAGE = {
    "bengali": "bn",
    "devanagari": "hi",
    "thai": "th",
    "hangul": "ko",
    "han": "zh",
    "hiragana_katakana": "ja",
    "arabic": "ar",
    "hebrew": "he",
    "cyrillic": "ru",
    "greek": "el",
    "latin": "en",  # weak guess: Latin script is not necessarily English
}


def _script_for_char(code: int) -> Optional[str]:
    for name, low, high in _SCRIPT_RANGES:
        if low <= code <= high:
            return name
    return None


def script_histogram(text: str) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for char in text or "":
        if not char.isalpha():
            continue
        script = _script_for_char(ord(char))
        if script is None and unicodedata.category(char).startswith("L"):
            script = "other"
        if script:
            counts[script] = counts.get(script, 0) + 1
    return counts


def identify_language(text: str, min_dominance: float = 0.75) -> Dict[str, object]:
    """Best-effort language + measured script facts for one document.

    A language is claimed only when its script holds at least ``min_dominance``
    of all letters; anything with a meaningful second script is reported as
    ``mixed`` rather than forced to a winner.
    """
    histogram = script_histogram(text)
    total = sum(histogram.values())
    if total == 0:
        return {"language": "unknown", "script": "none", "confidence": 0.0, "scripts": {}}

    ranked = sorted(histogram.items(), key=lambda kv: (-kv[1], kv[0]))
    top_script, top_count = ranked[0]
    confidence = top_count / total

    if confidence < min_dominance and len(ranked) > 1:
        language = "mixed"
    else:
        language = _SCRIPT_TO_LANGUAGE.get(top_script, "unknown")

    return {
        "language": language,
        "script": top_script,
        "confidence": round(confidence, 3),
        "scripts": histogram,
    }
