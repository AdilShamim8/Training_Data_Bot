"""Tests for the document provenance model."""
from training_data_bot.core.provenance import (
    DocumentProvenance,
    ProcessingStep,
    SourcePermissions,
    compute_content_hash,
    provenance_from_legacy_document,
    stable_document_id,
    utc_now_iso,
)


def test_content_hash_is_deterministic_and_content_sensitive():
    a = compute_content_hash("same text")
    b = compute_content_hash("same text")
    c = compute_content_hash("different text")
    assert a == b and len(a) == 64
    assert a != c


def test_stable_document_id_deterministic_and_source_sensitive():
    h = compute_content_hash("content")
    assert stable_document_id("a.txt", h) == stable_document_id("a.txt", h)
    assert stable_document_id("a.txt", h) != stable_document_id("b.txt", h)
    assert stable_document_id("a.txt", h).startswith("doc_")


def test_for_content_builds_complete_provenance():
    prov = DocumentProvenance.for_content("hello", "docs/hello.txt", license="mit")
    assert prov.document_id.startswith("doc_")
    assert prov.content_hash == compute_content_hash("hello")
    assert prov.acquired_at  # ISO timestamp present
    assert prov.source_location == "docs/hello.txt"
    assert prov.source_id == "docs/hello.txt"
    assert prov.license == "mit"
    assert prov.usage_permissions.license == "mit"
    assert prov.usage_permissions.attribution_required is True
    assert prov.processing_history == []
    # honest default: unknown license stays unknown
    assert DocumentProvenance.for_content("x", "x.txt").license == "unknown"


def test_processing_history_appends_timestamped_steps():
    prov = DocumentProvenance.for_content("hello", "s.txt")
    step = prov.add_processing_step("clean", {"normalization": "nfkc"}, outputs=1)
    assert isinstance(step, ProcessingStep)
    assert prov.processing_history[-1].stage == "clean"
    assert prov.processing_history[-1].timestamp
    prov.add_processing_step("dedup", {}, outputs=0)
    assert [s.stage for s in prov.processing_history] == ["clean", "dedup"]


def test_dict_round_trip_preserves_everything():
    prov = DocumentProvenance.for_content("body", "s.txt", license="cc-by-4.0")
    prov.usage_permissions.usage = ["sft", "eval"]
    prov.add_processing_step("chunk", {"size": 800}, outputs=3)
    prov.language = "en"

    restored = DocumentProvenance.from_dict(prov.to_dict())
    assert restored.document_id == prov.document_id
    assert restored.content_hash == prov.content_hash
    assert restored.usage_permissions.usage == ["sft", "eval"]
    assert restored.language == "en"
    assert restored.processing_history[0].stage == "chunk"
    assert restored.processing_history[0].parameters == {"size": 800}


def test_legacy_document_conversion():
    from training_data_bot.models import DocumentType
    from training_data_bot.sources.document import DocumentLoader

    doc = DocumentLoader().create_document(
        "t", "legacy body", "old.txt", DocumentType.TXT, license="mit"
    )
    prov = provenance_from_legacy_document(doc)
    assert prov.content_hash == compute_content_hash("legacy body")
    assert prov.source_location == "old.txt"
    assert prov.source_id.startswith("legacy:")
    assert prov.license == "mit"


def test_utc_now_iso_is_timezone_aware():
    assert utc_now_iso().endswith("+00:00")
