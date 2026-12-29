"""Coverage for the remaining readers: DOCX (optional extra) and HF spec parsing."""
import json

import pytest

from training_data_bot.core.exceptions import DocumentLoadError
from training_data_bot.sources.readers import DocumentLoader, HFReader


def test_docx_loader_via_legacy_loader(tmp_path):
    docx = pytest.importorskip("docx")
    document = docx.Document()
    document.add_paragraph("First paragraph of the synthetic document.")
    document.add_paragraph("Second paragraph with more text.")
    source = tmp_path / "note.docx"
    document.save(str(source))

    loaded = asyncio_run(DocumentLoader().load_single(source))
    assert "First paragraph" in loaded.content
    assert "Second paragraph" in loaded.content
    assert loaded.doc_type.value == "docx"


def asyncio_run(coro):
    import asyncio

    return asyncio.run(coro)


def test_hf_spec_parsing():
    reader = HFReader()
    assert reader.supports("hf:wikimedia/wikipedia")
    assert not reader.supports("https://example.com")

    spec = reader.parse_spec("hf:wikimedia/wikipedia?config=20231101.bn&split=train&max_rows=5")
    assert spec == {
        "dataset_id": "wikimedia/wikipedia",
        "config": "20231101.bn",
        "split": "train",
        "max_rows": 5,
    }
    assert reader.parse_spec("hf:some/dataset")["max_rows"] == 1000  # documented default
    assert reader.parse_spec("hf:")["dataset_id"] == ""


def test_hf_reader_requires_extra_when_missing(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    try:
        import datasets  # noqa: F401

        pytest.skip("datasets installed; missing-extra path not exercisable")
    except ImportError:
        pass
    with pytest.raises(ImportError) as excinfo:
        HFReader().read("hf:org/data")
    assert "optional" in str(excinfo.value)


def test_legacy_html_load_strips_scripts(tmp_path):
    source = tmp_path / "page.html"
    source.write_text(
        "<html><body><p>Visible text</p><script>bad()</script></body></html>", encoding="utf-8"
    )
    loaded = asyncio_run(DocumentLoader().load_single(source))
    assert "Visible text" in loaded.content
    assert "bad()" not in loaded.content
