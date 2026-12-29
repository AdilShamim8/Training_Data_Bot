"""Text normalization that respects non-Latin scripts.

Design rules (mission §8: never apply English-specific cleaning
indiscriminately to multilingual data):

- NFKC is the default Unicode form; it preserves Bengali conjuncts and is
  required to make visually-identical compatibility forms comparable.
- Zero-width joiner (U+200D) and zero-width non-joiner (U+200C) are KEPT by
  default: in Bengali/Devanagari they encode meaningful conjunct/ligature
  behavior. Removing them corrupts the text.
- Control characters (other than ``\\n`` and ``\\t``) are stripped.
- Optional mojibake repair only fires when double-encoded UTF-8 is actually
  decodable AND reduces the suspicious-sequence density — it never guesses.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Optional

# zero-width characters: 200B zero-width space, 200E/200F marks, 2060 word joiner, FEFF BOM
_DROP_ZERO_WIDTH = {"\u200b", "\u200e", "\u200f", "\u2060", "\ufeff"}
# 200C (ZWNJ) and 200D (ZWJ) are script-meaningful and kept by default

_KEEP_CONTROL = {"\n", "\t"}
_WHITESPACE_RUN = re.compile(r"[ \t\x0b\x0c\r]+")
_MANY_BLANKS = re.compile(r"\n{3,}")
_MOJIBAKE_PATTERN = re.compile(r"[\u00c0-\u00ff][\u0080-\u00ff?]")
_TRAILING_SPACE = re.compile(r"[ \t]+(?=\n)")


def normalize_unicode(text: str, form: str = "NFKC") -> str:
    """Apply a Unicode normalization form (``none`` disables)."""
    if form == "none":
        return text
    return unicodedata.normalize(form, text)


def strip_control_characters(text: str, keep_zero_width_joiners: bool = True) -> str:
    """Remove control characters and (optionally) meaningless zero-widths.

    ``\\n`` and ``\\t`` survive; ZWJ/U+200D and ZWNJ/U+200C survive when
    ``keep_zero_width_joiners`` is true (the default) because they carry
    linguistic meaning in Indic scripts.
    """
    kept_joiners = {"\u200c", "\u200d"} if keep_zero_width_joiners else set()
    out = []
    for char in text:
        code = ord(char)
        if char in _KEEP_CONTROL:
            out.append(char)
        elif unicodedata.category(char).startswith("C") and char not in kept_joiners:
            continue  # control/format characters dropped
        elif char in _DROP_ZERO_WIDTH:
            continue
        else:
            out.append(char)
    return "".join(out)


def normalize_whitespace(text: str) -> str:
    """Collapse space runs, strip line-trailing spaces, cap blank-line runs.

    Newlines are structural and preserved (never converted to spaces) so
    paragraphs survive cleaning.
    """
    text = _WHITESPACE_RUN.sub(" ", text)
    text = _TRAILING_SPACE.sub("", text)
    text = _MANY_BLANKS.sub("\n\n", text)
    return text.strip()


def mojibake_score(text: str) -> float:
    """Density of UTF-8-decoded-as-latin1 telltale sequences."""
    if not text:
        return 0.0
    hits = len(_MOJIBAKE_PATTERN.findall(text))
    return hits / len(text)


def repair_mojibake(text: str) -> tuple:
    """Attempt double-encoding repair; returns ``(repaired_text, applied)``.

    Applied only when re-decoding strictly succeeds and the suspicious-sequence
    score actually drops — a failed or unchanged guess leaves the text alone.
    """
    before = mojibake_score(text)
    if before == 0.0:
        return text, False
    try:
        repaired = text.encode("latin-1", errors="strict").decode("utf-8", errors="strict")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text, False
    if mojibake_score(repaired) < before:
        return repaired, True
    return text, False


def clean_text(
    text: str,
    unicode_form: str = "NFKC",
    fix_mojibake: bool = True,
    keep_zero_width_joiners: bool = True,
) -> dict:
    """Run the full normalization chain; returns text plus applied-record."""
    applied = []
    if fix_mojibake:
        text, was_repaired = repair_mojibake(text)
        if was_repaired:
            applied.append("mojibake_repair")
    text = normalize_unicode(text, unicode_form)
    if unicode_form != "none":
        applied.append(f"unicode_{unicode_form}")
    stripped = strip_control_characters(text, keep_zero_width_joiners=keep_zero_width_joiners)
    if stripped != text:
        applied.append("control_chars")
    text = stripped
    text = normalize_whitespace(text)
    applied.append("whitespace")
    return {"text": text, "applied": applied}
