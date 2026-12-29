"""Regression tests for loader provenance capture (GAP-005).

The baseline passed loader kwargs straight into the pydantic model constructor,
where unknown fields were silently dropped — provenance never reached callers.
"""
import asyncio

from training_data_bot.models import DocumentType
from training_data_bot.sources.document import DocumentLoader


def test_create_document_captures_extra_metadata():
    loader = DocumentLoader()
    doc = loader.create_document(
        "title",
        "content words here",
        "src.txt",
        DocumentType.TXT,
        extraction_method="test-marker",
    )
    assert doc.metadata.get("extraction_method") == "test-marker"


def test_txt_load_smoke(tmp_path):
    source = tmp_path / "a.txt"
    source.write_text("hello world from the fixture", encoding="utf-8")
    doc = asyncio.run(DocumentLoader().load_single(source))
    assert doc.content == "hello world from the fixture"
    assert doc.doc_type.value == "txt"
    assert doc.word_count == 5
