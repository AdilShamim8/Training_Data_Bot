"""Tests for PII/secret detection and redaction (synthetic data only)."""
from training_data_bot.governance import PIIAnalyzer, luhn_valid, redact, redact_text

# Every identifier below is synthetic and standard test material.
TEXT = (
    "Contact ada.lovelace@example-fixture.com or call +1 (555) 123-4567. "
    "The test card 4111 1111 1111 1111 was declined; the blob 1234567890123 is not a card. "
    "Server 192.168.1.42 responded. Key ghp_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8" + " leaked."
)


def test_luhn_checksum():
    assert luhn_valid("4111111111111111")  # canonical synthetic test number
    assert not luhn_valid("1234567890123")


def test_detection_finds_each_entity_type():
    matches = PIIAnalyzer().analyze(TEXT)
    types = {m.entity_type for m in matches}
    assert "email" in types
    assert "credit_card" in types  # Luhn-validated
    assert "phone_number" in types
    assert "ip_address" in types
    assert "secret:github_token" in types


def test_card_blob_failing_luhn_is_dropped():
    matches = [m for m in PIIAnalyzer().analyze(TEXT) if m.entity_type == "credit_card"]
    assert len(matches) == 1
    assert matches[0].checksum_validated
    assert "1234567890123" not in [m.value for m in matches]


def test_risk_summary_flags_secrets():
    summary = PIIAnalyzer().risk_summary(TEXT)
    assert summary["secret_present"] is True
    assert summary["has_pii"] is True
    assert summary["total_matches"] >= 5


def test_redaction_operators():
    matches = PIIAnalyzer().analyze(TEXT)

    replaced = redact(TEXT, matches, operator="replace")
    assert "ada.lovelace@example-fixture.com" not in replaced
    assert "[REDACTED-email]" in replaced
    assert "[REDACTED-secret:github_token]" in replaced

    masked = redact(TEXT, matches, operator="mask")
    assert "ada.lovelace@example-fixture.com" not in masked
    assert "****" in masked

    hashed = redact(TEXT, matches, operator="hash")
    assert "[HASHED-email-" in hashed


def test_redact_text_returns_audit_trail():
    result = redact_text(TEXT, operator="replace")
    assert "ada.lovelace@example-fixture.com" not in result["text"]
    assert result["redaction_count"] == len(PIIAnalyzer().analyze(TEXT))
    assert "does not guarantee anonymization" in result["note"]


def test_clean_text_has_no_matches():
    clean = "The pipeline cleans documents and generates examples deterministically."
    assert PIIAnalyzer().analyze(clean) == []
    assert redact_text(clean)["text"] == clean
