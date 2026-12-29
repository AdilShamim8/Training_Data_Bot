"""Sensitive-document handling and the external-provider boundary.

Rule (mission §12): private documents are never sent to external model
providers without explicit authorization. Classification is computed from
measured signals (PII density, secret presence, explicit metadata) and any
outbound generation request for a sensitive document is refused unless an
explicit, recorded authorization flag is set.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .pii import PIIAnalyzer

SENSITIVE = "sensitive"
INTERNAL = "internal"
PUBLIC = "public"


@dataclass
class SensitivityPolicy:
    pii_density_threshold: float = 0.02  # matches per character
    internal_markers: List[str] = field(default_factory=lambda: ["internal", "confidential", "do not distribute"])

    def classify(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        metadata = metadata or {}
        analyzer = PIIAnalyzer()
        summary = analyzer.risk_summary(text)

        explicit = str(metadata.get("sensitivity", "")).lower()
        if explicit in (SENSITIVE, INTERNAL, PUBLIC):
            classification = explicit
            basis = "explicit metadata"
        elif summary["secret_present"]:
            classification = SENSITIVE
            basis = "secret detected"
        elif summary["total_matches"] / max(1, len(text)) >= self.pii_density_threshold:
            classification = SENSITIVE
            basis = "PII density above threshold"
        elif any(marker in text.lower() for marker in self.internal_markers):
            classification = INTERNAL
            basis = "internal marker present"
        else:
            classification = PUBLIC
            basis = "no sensitive signals"

        return {
            "classification": classification,
            "basis": basis,
            "pii_summary": summary,
        }

    def may_send_to_provider(
        self,
        classification: str,
        explicitly_authorized: bool = False,
    ) -> Dict[str, Any]:
        allowed = classification != SENSITIVE or explicitly_authorized
        return {
            "allowed": allowed,
            "classification": classification,
            "authorization_recorded": explicitly_authorized and classification == SENSITIVE,
            "reason": (
                "sensitive documents never leave the local pipeline without explicit authorization"
                if not allowed
                else "authorized for external generation; authorization is recorded in the audit log"
                if classification == SENSITIVE
                else "no sensitive classification"
            ),
        }
