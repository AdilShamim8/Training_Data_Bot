"""Privacy and sensitivity pipeline stages.

- :class:`RedactionStage` runs PII/secret detection over documents, applies
  the configured operator, and records every redaction in the audit log and
  document metadata. Documents whose secrets cannot be removed (a private-key
  block is structural, not a token) are quarantined with a ledger entry.
- :class:`SensitivityGateStage` classifies documents and refuses to pass
  sensitive ones onward when the run is marked as externally visible
  (``external_generation=True``) — the pipeline-level enforcement of the
  provider boundary, not just a helper.

Both stages keep the audit trail: what was found, what was changed, and why.
"""
from __future__ import annotations

from typing import List, Optional

from ..core.pipeline import PipelineContext, PipelineDocument, PipelineStage, RemovalEntry, StageResult
from .audit import AuditLog
from .pii import PIIAnalyzer, redact
from .sensitivity import SensitivityPolicy

QUARANTINE_TYPES = {"secret:private_key_block"}


class RedactionStage(PipelineStage):
    """Detect and redact PII/secrets in documents before any export."""

    name = "redact"
    input_kind = "documents"
    output_kind = "documents"

    def __init__(
        self,
        operator: str = "replace",
        audit_log: Optional[AuditLog] = None,
        quarantine_secrets: bool = True,
    ):
        self.operator = operator
        self.audit_log = audit_log
        self.quarantine_secrets = quarantine_secrets
        self.analyzer = PIIAnalyzer()

    def run(self, items: List[PipelineDocument], context: PipelineContext) -> StageResult:
        kept: List[PipelineDocument] = []
        removed: List[RemovalEntry] = []
        total_redactions = 0
        redacted_documents = 0

        for document in items:
            matches = self.analyzer.analyze(document.content)
            quarantined_types = sorted({m.entity_type for m in matches if m.entity_type in QUARANTINE_TYPES})

            if quarantined_types and self.quarantine_secrets:
                removed.append(
                    RemovalEntry(
                        item_id=document.item_key,
                        stage=self.name,
                        reason="unredactable_secret",
                        detail=f"structural secret material cannot be token-redacted: {quarantined_types}",
                        evidence={"entity_types": quarantined_types, "match_count": len(matches)},
                    )
                )
                if self.audit_log:
                    self.audit_log.record(
                        "quarantine_document",
                        document.item_key,
                        {"reason": "unredactable_secret", "types": quarantined_types},
                    )
                continue

            if matches:
                redacted_content = redact(document.content, matches, operator=self.operator)
                total_redactions += len(matches)
                redacted_documents += 1
                if self.audit_log:
                    self.audit_log.record(
                        "redact_document",
                        document.item_key,
                        {
                            "operator": self.operator,
                            "count": len(matches),
                            "types": self.analyzer.counts_by_type(document.content),
                        },
                    )
                metadata = dict(document.metadata)
                metadata["redaction"] = {
                    "operator": self.operator,
                    "count": len(matches),
                    "types": self.analyzer.counts_by_type(document.content),
                    "note": "automated redaction reduces risk; it does not guarantee anonymization",
                }
                document.provenance.add_processing_step(
                    "redact",
                    {"operator": self.operator, "count": len(matches)},
                    outputs=1,
                )
                kept.append(
                    PipelineDocument(content=redacted_content, provenance=document.provenance, metadata=metadata)
                )
            else:
                kept.append(document)

        stats = {
            "redacted_documents": redacted_documents,
            "total_redactions": total_redactions,
            "quarantined": len(removed),
        }
        return StageResult(stage=self.name, kept=kept, removed=removed, stats=stats)


class SensitivityGateStage(PipelineStage):
    """Classify documents and hold sensitive ones back for external runs."""

    name = "sensitivity_gate"
    input_kind = "documents"
    output_kind = "documents"

    def __init__(
        self,
        policy: Optional[SensitivityPolicy] = None,
        external_generation: bool = False,
        authorized_source_ids: Optional[List[str]] = None,
        audit_log: Optional[AuditLog] = None,
    ):
        self.policy = policy or SensitivityPolicy()
        self.external_generation = external_generation
        self.authorized_source_ids = set(authorized_source_ids or [])
        self.audit_log = audit_log

    def run(self, items: List[PipelineDocument], context: PipelineContext) -> StageResult:
        kept: List[PipelineDocument] = []
        removed: List[RemovalEntry] = []
        classifications: dict = {}

        for document in items:
            decision = self.policy.classify(document.content, document.metadata)
            classification = decision["classification"]
            classifications[classification] = classifications.get(classification, 0) + 1

            if self.external_generation and classification == "sensitive":
                authorized = document.provenance.source_id in self.authorized_source_ids
                boundary = self.policy.may_send_to_provider(classification, explicitly_authorized=authorized)
                if not boundary["allowed"]:
                    removed.append(
                        RemovalEntry(
                            item_id=document.item_key,
                            stage=self.name,
                            reason="sensitive_blocked_for_external",
                            detail=boundary["reason"],
                            evidence={
                                "classification": classification,
                                "basis": decision["basis"],
                                "pii_summary": decision["pii_summary"],
                                "authorized": authorized,
                            },
                        )
                    )
                    if self.audit_log:
                        self.audit_log.record(
                            "block_external_document",
                            document.item_key,
                            {"classification": classification, "basis": decision["basis"]},
                        )
                    continue

            metadata = dict(document.metadata)
            metadata["sensitivity"] = classification
            metadata["sensitivity_basis"] = decision["basis"]
            kept.append(PipelineDocument(content=document.content, provenance=document.provenance, metadata=metadata))

        stats = {"classifications": classifications, "blocked": len(removed)}
        return StageResult(stage=self.name, kept=kept, removed=removed, stats=stats)
