"""Tests for the redaction and sensitivity-gate pipeline stages."""
from training_data_bot.core.pipeline import PipelineDocument
from training_data_bot.governance import AuditLog
from training_data_bot.governance.stages import RedactionStage, SensitivityGateStage

DOC_WITH_PII = (
    "Contact ops@example-fixture.com about the invoice. "
    "The synthetic test card is 4111 1111 1111 1111."
)
DOC_CLEAN = "Ordinary documentation about pipeline stages and dataset exports."
DOC_WITH_KEY = "-----BEGIN RSA PRIVATE KEY-----\nabc\n-----END RSA PRIVATE KEY-----"


def _doc(content, name="doc.txt"):
    return PipelineDocument.from_text(content, name)


def test_redaction_stage_redacts_pii_and_records_metadata():
    stage = RedactionStage()
    result = stage.run([_doc(DOC_WITH_PII), _doc(DOC_CLEAN)], context=None)

    assert len(result.kept) == 2
    redacted_doc = result.kept[0]
    assert "ops@example-fixture.com" not in redacted_doc.content
    assert "[REDACTED-email]" in redacted_doc.content
    assert "4111 1111 1111 1111" not in redacted_doc.content
    assert redacted_doc.metadata["redaction"]["count"] >= 2
    assert "does not guarantee anonymization" in redacted_doc.metadata["redaction"]["note"]
    # provenance records the step
    assert redacted_doc.provenance.processing_history[-1].stage == "redact"
    # clean documents pass through untouched
    assert result.kept[1].content == DOC_CLEAN
    assert "redaction" not in result.kept[1].metadata
    assert result.stats["total_redactions"] >= 2


def test_redaction_stage_quarantines_structural_secrets():
    stage = RedactionStage()
    result = stage.run([_doc(DOC_WITH_KEY, "key.txt")], context=None)
    assert result.kept == []
    assert result.removed[0].reason == "unredactable_secret"
    assert result.removed[0].evidence["entity_types"] == ["secret:private_key_block"]


def test_redaction_stage_writes_audit_log(tmp_path):
    log = AuditLog(tmp_path / "audit.jsonl")
    stage = RedactionStage(audit_log=log)
    stage.run([_doc(DOC_WITH_PII)], context=None)

    entries = log.entries()
    actions = [entry["action"] for entry in entries]
    assert "redact_document" in actions
    redaction_entry = next(entry for entry in entries if entry["action"] == "redact_document")
    assert redaction_entry["details"]["count"] >= 2
    assert log.verify_chain()["valid"] is True


def test_sensitivity_gate_blocks_sensitive_documents_only_for_external_runs():
    sensitive = _doc(DOC_WITH_PII, "sensitive.txt")

    # local run (default): classification recorded, nothing blocked
    local = SensitivityGateStage(external_generation=False)
    local_result = local.run([sensitive, _doc(DOC_CLEAN)], context=None)
    assert len(local_result.kept) == 2
    assert local_result.kept[0].metadata["sensitivity"] == "sensitive"
    assert local_result.kept[1].metadata["sensitivity"] == "public"

    # external run without authorization: sensitive is blocked with evidence
    external = SensitivityGateStage(external_generation=True)
    external_result = external.run([sensitive, _doc(DOC_CLEAN)], context=None)
    assert len(external_result.kept) == 1
    assert external_result.kept[0].metadata["sensitivity"] == "public"
    assert external_result.removed[0].reason == "sensitive_blocked_for_external"
    assert external_result.removed[0].evidence["classification"] == "sensitive"


def test_sensitivity_gate_honors_explicit_authorization():
    sensitive = _doc(DOC_WITH_PII, "authorized_doc.txt")
    stage = SensitivityGateStage(
        external_generation=True,
        authorized_source_ids=[sensitive.provenance.source_id],
        audit_log=AuditLog.__new__(AuditLog),  # not used on this path
    )
    result = stage.run([sensitive], context=None)
    assert len(result.kept) == 1  # authorized source passes the boundary


def test_gate_composes_after_redaction():
    """Redaction lowers the risk: after redaction the document classifies public-safe."""
    redacted_then_gated = RedactionStage()
    documents = redacted_then_gated.run([_doc(DOC_WITH_PII)], context=None).kept
    gated = SensitivityGateStage(external_generation=True)
    result = gated.run(documents, context=None)
    # emails/cards were removed; remaining text carries no sensitive signals
    assert len(result.kept) == 1
