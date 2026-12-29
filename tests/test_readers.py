"""Tests for the sync source readers, registry and directory walker."""
import json

import pytest

from training_data_bot.core.exceptions import DocumentLoadError
from training_data_bot.sources.readers import (
    CSVReader,
    HTMLReader,
    JSONLReader,
    JSONReader,
    MarkdownReader,
    ParquetReader,
    ReaderRegistry,
    TextReader,
)


def test_text_reader_extracts_content_and_encoding_metadata(tmp_path):
    source = tmp_path / "note.txt"
    source.write_text("plain text body", encoding="utf-8")
    documents = TextReader().read(str(source))
    assert len(documents) == 1
    assert documents[0].content == "plain text body"
    assert documents[0].metadata["extraction_method"] == "TextReader.raw"
    assert documents[0].metadata["byte_length"] > 0


def test_text_reader_falls_back_on_bad_encoding(tmp_path):
    source = tmp_path / "latin.txt"
    source.write_bytes("café au lait".encode("latin-1"))
    documents = TextReader().read(str(source), encoding="ascii")
    assert "café au lait" in documents[0].content
    assert "fallback" in documents[0].metadata["encoding_used"]


def test_markdown_reader_keeps_raw_structure(tmp_path):
    source = tmp_path / "page.md"
    source.write_text("# Heading\n\nBody with `code`.", encoding="utf-8")
    documents = MarkdownReader().read(str(source))
    assert "# Heading" in documents[0].content  # structure preserved deliberately
    assert documents[0].format == "md"


def test_csv_reader_serializes_rows_with_headers(tmp_path):
    source = tmp_path / "rows.csv"
    source.write_text("name,role\nAda,pioneer\nGrace,admiral\n", encoding="utf-8")
    documents = CSVReader().read(str(source))
    content = documents[0].content
    assert "Headers: name | role" in content
    assert "Row 1: name: Ada | role: pioneer" in content
    assert documents[0].metadata["row_count"] == 2
    assert documents[0].metadata["columns"] == ["name", "role"]


def test_json_reader_handles_objects_arrays_and_text_field(tmp_path):
    obj = tmp_path / "obj.json"
    obj.write_text(json.dumps({"a": 1, "b": 2}), encoding="utf-8")
    docs = JSONReader().read(str(obj))
    assert "a: 1" in docs[0].content

    arr = tmp_path / "arr.json"
    arr.write_text(json.dumps([1, 2]), encoding="utf-8")
    docs = JSONReader().read(str(arr))
    assert "array(2)" in docs[0].metadata["json_shape"]

    with_text = tmp_path / "text.json"
    with_text.write_text(json.dumps({"text": "the real body", "id": 9}), encoding="utf-8")
    docs = JSONReader().read(str(with_text))
    assert docs[0].content == "the real body"


def test_jsonl_reader_one_document_per_line_and_text_extraction(tmp_path):
    source = tmp_path / "docs.jsonl"
    lines = [
        json.dumps({"text": "first document body", "id": 1}),
        json.dumps({"text": "second document body", "id": 2}),
        json.dumps({"other": "no text field here"}),
        "not json at all",
    ]
    source.write_text("\n".join(lines), encoding="utf-8")
    documents = JSONLReader().read(str(source))
    assert len(documents) == 3
    assert documents[0].content == "first document body"
    assert documents[1].content == "second document body"
    assert documents[2].metadata["text_field_extracted"] is False
    assert documents[0].metadata["skipped_lines"] == 1
    assert documents[1].source_location.endswith("#L2")


def test_html_reader_strips_boilerplate_and_scripts(tmp_path):
    source = tmp_path / "page.html"
    source.write_text(
        "<html><head><title>Real Page</title><script>steal()</script></head>"
        "<body><nav>menu menu</nav><article>Actual article text</article>"
        "<footer>copyright chrome</footer></body></html>",
        encoding="utf-8",
    )
    documents = HTMLReader().read(str(source))
    content = documents[0].content
    assert "Actual article text" in content
    assert "steal()" not in content
    assert "menu menu" not in content and "copyright chrome" not in content
    assert documents[0].metadata["title"] == "Real Page"


def test_registry_routes_by_suffix_and_refuses_unknown_formats(tmp_path):
    registry = ReaderRegistry.with_default_readers()
    source = tmp_path / "x.txt"
    source.write_text("data", encoding="utf-8")
    docs = registry.read(str(source))
    assert docs[0].content == "data"

    unknown = tmp_path / "archive.zip"
    with pytest.raises(DocumentLoadError) as excinfo:
        registry.reader_for(str(unknown))
    message = str(excinfo.value)
    assert "no reader supports" in message
    assert ".zip" in message
    assert "txt" in message  # supported set is listed


def test_parquet_reader_optional_and_row_extraction(tmp_path):
    pyarrow = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    table = pyarrow.table({"text": ["row one", "row two"], "id": [1, 2]})
    source = tmp_path / "data.parquet"
    pq.write_table(table, source)

    documents = ParquetReader().read(str(source))
    assert [d.content for d in documents] == ["row one", "row two"]
    assert documents[0].metadata["text_field_extracted"] is True


def test_missing_parquet_extra_raises_actionable_error(tmp_path):
    source = tmp_path / "data.parquet"
    source.write_bytes(b"fake parquet")
    try:
        import pyarrow  # noqa: F401
        pytest.skip("pyarrow installed; optional-extra path not exercisable here")
    except ImportError:
        pass
    with pytest.raises(ImportError) as excinfo:
        ParquetReader().read(str(source))
    assert "optional" in str(excinfo.value)
