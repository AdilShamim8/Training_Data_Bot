"""PII and secret detection (Presidio-inspired: analyze, then anonymize).

Recognizers are pattern-based with checksum validation where a checksum exists
(credit cards via Luhn). Confidence values are honest: a bare pattern match
without checksum support is 0.3–0.7, a checksum-validated match is 1.0.

Standing caveat, inherited from the pattern itself rather than invented:
detection **reduces** exposure risk; it never guarantees that all sensitive
information was found. Tests use synthetic personal information only.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Pattern


def luhn_valid(digits: str) -> bool:
    """Luhn checksum over the digit characters."""
    numbers = [int(char) for char in digits if char.isdigit()]
    if len(numbers) < 13:
        return False
    checksum = 0
    parity = len(numbers) % 2
    for index, digit in enumerate(numbers):
        if index % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit
    return checksum % 10 == 0


@dataclass
class PIIMatch:
    entity_type: str
    value: str
    start: int
    end: int
    confidence: float
    checksum_validated: bool = False


_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_CREDIT_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_IPV4 = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b")
_PHONE = re.compile(r"(?<![\w-])\+?\d(?:[\d ().-]{7,17}\d)?(?![\w-])")
_SSN_LIKE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_SECRET_PATTERNS = {
    "github_token": re.compile(r"\bghp_[A-Za-z0-9]{36}\b"),
    "aws_access_key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "openai_style_key": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    "private_key_block": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
}


class PIIAnalyzer:
    """Pattern + checksum recognizers for personally identifiable information."""

    def analyze(self, text: str) -> List[PIIMatch]:
        matches: List[PIIMatch] = []

        for match in _EMAIL.finditer(text):
            matches.append(PIIMatch("email", match.group(), match.start(), match.end(), 1.0))

        for match in _CREDIT_CARD.finditer(text):
            value = match.group()
            validated = luhn_valid(value)
            # a 13-19 digit blob that fails Luhn is probably not a card
            matches.append(
                PIIMatch(
                    "credit_card",
                    value,
                    match.start(),
                    match.end(),
                    1.0 if validated else 0.3,
                    checksum_validated=validated,
                )
            )

        for match in _IPV4.finditer(text):
            matches.append(PIIMatch("ip_address", match.group(), match.start(), match.end(), 0.9))

        for match in _SSN_LIKE.finditer(text):
            matches.append(PIIMatch("national_id_like", match.group(), match.start(), match.end(), 0.7))

        for match in _PHONE.finditer(text):
            digits = re.sub(r"\D", "", match.group())
            if 8 <= len(digits) <= 15 and not _SSN_LIKE.match(match.group()):
                matches.append(PIIMatch("phone_number", match.group(), match.start(), match.end(), 0.5))

        for kind, pattern in _SECRET_PATTERNS.items():
            for match in pattern.finditer(text):
                matches.append(PIIMatch(f"secret:{kind}", match.group(), match.start(), match.end(), 1.0))

        # drop low-confidence card false-positives entirely
        matches = [m for m in matches if not (m.entity_type == "credit_card" and not m.checksum_validated)]
        return sorted(matches, key=lambda m: m.start)

    def counts_by_type(self, text: str) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for match in self.analyze(text):
            counts[match.entity_type] = counts.get(match.entity_type, 0) + 1
        return counts

    def risk_summary(self, text: str) -> Dict[str, object]:
        matches = self.analyze(text)
        return {
            "total_matches": len(matches),
            "types": self.counts_by_type(text),
            "secret_present": any(m.entity_type.startswith("secret:") for m in matches),
            "has_pii": bool(matches),
        }


def redact(
    text: str,
    matches: List[PIIMatch],
    operator: str = "replace",
    replacement_template: str = "[REDACTED-{type}]",
) -> str:
    """Apply a redaction operator to every match, right-to-left.

    Operators (Presidio-style):
    - ``replace``: ``[REDACTED-email]`` markers (auditable, keeps readability)
    - ``mask``: fixed-length asterisks
    - ``hash``: deterministic sha256 prefix (stable pseudonyms, not recovery*)
      *hashing is NOT encryption — it does not anonymize uniquely-identifying
      values; it only avoids verbatim leakage.
    """
    result = text
    for match in sorted(matches, key=lambda m: -m.start):
        if operator == "replace":
            replacement = replacement_template.format(type=match.entity_type)
        elif operator == "mask":
            replacement = "*" * min(8, max(4, len(match.value)))
        elif operator == "hash":
            digest = hashlib.sha256(match.value.encode("utf-8")).hexdigest()[:12]
            replacement = f"[HASHED-{match.entity_type}-{digest}]"
        else:
            raise ValueError(f"unknown redaction operator: {operator}")
        result = result[: match.start] + replacement + result[match.end :]
    return result


def redact_text(text: str, operator: str = "replace", analyzer: Optional["PIIAnalyzer"] = None) -> Dict[str, object]:
    """Detect and redact in one pass; returns the text plus the audit trail."""
    analyzer = analyzer or PIIAnalyzer()
    matches = analyzer.analyze(text)
    return {
        "text": redact(text, matches, operator=operator),
        "redaction_count": len(matches),
        "types": analyzer.counts_by_type(text),
        "operator": operator,
        "note": "automated redaction reduces risk; it does not guarantee anonymization",
    }
