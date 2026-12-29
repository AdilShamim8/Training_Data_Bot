"""PII detection, redaction, sensitivity gating and the audit log.

All identifiers are synthetic test values (a standard test card number and a
fake address) — no real personal data appears or is needed.
"""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training_data_bot.core.pipeline import PipelineDocument
from training_data_bot.governance import AuditLog, RedactionStage, SensitivityGateStage

DOC = (
    "Payment contact is ops@example-fixture.com and the test card is "
    "4111 1111 1111 1111. Internal memo: do not distribute outside the team."
)


def main() -> None:
    log_path = Path(tempfile.mkdtemp(prefix="tdb_privacy_")) / "audit.jsonl"
    audit_log = AuditLog(log_path)

    print("before:", DOC[:80], "…\n")

    redaction = RedactionStage(operator="replace", audit_log=audit_log)
    redacted = redaction.run([PipelineDocument.from_text(DOC, "memo.txt")], context=None).kept[0]
    print("after redaction:", redacted.content[:100], "…")
    print(f"redaction metadata: {redacted.metadata['redaction']['count']} matches, types={redacted.metadata['redaction']['types']}\n")

    gate = SensitivityGateStage(external_generation=True)
    gated = gate.run([redacted], context=None)
    print(f"after redaction, classification for an external run: {gated.kept[0].metadata['sensitivity']}")
    print("  (emails and card were removed, so the document passes the provider boundary)\n")

    # the memo's 'do not distribute' marker makes the UNREDACTED text internal;
    # a PII-dense or secret-bearing document is what the gate blocks outright
    unredacted_gate = SensitivityGateStage(external_generation=True)
    raw_result = unredacted_gate.run([PipelineDocument.from_text(DOC, "memo.txt")], context=None)
    print(f"without redaction, the same memo classifies: {raw_result.kept[0].metadata['sensitivity']}")
    print(f"  (basis: {raw_result.kept[0].metadata['sensitivity_basis']} — it passes the gate as internal)\n")

    dense_pii = " ".join(f"contact user{i}@example-fixture.com" for i in range(12))
    blocked = unredacted_gate.run([PipelineDocument.from_text(dense_pii, "dense.txt")], context=None)
    print(f"a PII-dense document is blocked for external runs: {blocked.removed[0].reason}")
    print(f"  evidence: {blocked.removed[0].evidence['classification']} ({blocked.removed[0].evidence['basis']})\n")

    entries = audit_log.entries()
    print(f"audit log ({len(entries)} chained entries, verify: {audit_log.verify_chain()['valid']}):")
    for entry in entries:
        print(f"  seq={entry['seq']} {entry['action']} -> {entry['subject']}")
    print(f"\nthe log lives at {log_path}; edit any line and verify_chain() will name the break.")


if __name__ == "__main__":
    main()
