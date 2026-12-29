"""Row- and record-oriented readers: CSV, JSON, JSONL, Parquet.

Structured sources are serialized into line-oriented text that a language model
pipeline can chunk meaningfully. Where a row carries a natural text field
(JSONL/Parquet), that field is extracted instead of re-serializing the record.
"""
from __future__ import annotations

import csv
import io
import json
from typing import Any, Dict, List, Optional

from .base import RawDocument, SourceReader, decode_bytes, require_existing_file

TEXT_FIELD_CANDIDATES = ("text", "content", "body", "document", "page_content", "raw")


def _extract_text_field(record: Dict[str, Any]) -> Optional[str]:
    for key in TEXT_FIELD_CANDIDATES:
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


class CSVReader(SourceReader):
    format_name = "csv"
    suffixes = (".csv", ".tsv")

    def supports(self, source: str) -> bool:
        return source.lower().endswith(self.suffixes)

    def read(self, source: str, encoding: str = "utf-8", max_rows: int = 5000, **options: Any) -> List[RawDocument]:
        path = require_existing_file(source)
        delimiter = "\t" if source.lower().endswith(".tsv") else ","
        text = decode_bytes(path.read_bytes(), source, encoding)

        rows: List[List[str]] = []
        truncated = False
        with io.StringIO(text, newline="") as handle:
            reader = csv.reader(handle, delimiter=delimiter)
            for i, row in enumerate(reader):
                if i >= max_rows:
                    truncated = True
                    break
                rows.append(row)
        if not rows:
            raise ValueError("csv source contains no rows")

        header = rows[0]
        lines = ["Headers: " + " | ".join(header)]
        for number, row in enumerate(rows[1:], start=1):
            pairs = [f"{name}: {value}" for name, value in zip(header, row)]
            lines.append(f"Row {number}: " + " | ".join(pairs))

        return [
            RawDocument(
                content="\n".join(lines),
                source_location=str(source),
                format=self.format_name,
                metadata={
                    "extraction_method": "CSVReader.tabular",
                    "row_count": len(rows) - 1,
                    "columns": list(header),
                    "truncated": truncated,
                },
            )
        ]


class JSONReader(SourceReader):
    format_name = "json"
    suffixes = (".json",)

    def supports(self, source: str) -> bool:
        return source.lower().endswith(self.suffixes)

    def read(self, source: str, encoding: str = "utf-8", **options: Any) -> List[RawDocument]:
        path = require_existing_file(source)
        text = decode_bytes(path.read_bytes(), source, encoding)
        try:
            data = json.loads(text)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid JSON in {source}: {error}") from error

        if isinstance(data, dict):
            if isinstance(data.get("text"), str):
                content, shape = data["text"], "object-with-text"
            else:
                content = "\n".join(f"{k}: {v}" for k, v in data.items())
                shape = "object"
        elif isinstance(data, list):
            content = "\n".join(f"Item {i}: {item}" for i, item in enumerate(data, start=1))
            shape = f"array({len(data)})"
        else:
            content, shape = str(data), "scalar"

        return [
            RawDocument(
                content=content,
                source_location=str(source),
                format=self.format_name,
                metadata={"extraction_method": "JSONReader.serialize", "json_shape": shape},
            )
        ]


class JSONLReader(SourceReader):
    """Each line is one record; a natural text field is extracted when present."""

    format_name = "jsonl"
    suffixes = (".jsonl", ".ndjson")

    def supports(self, source: str) -> bool:
        return source.lower().endswith(self.suffixes)

    def read(self, source: str, encoding: str = "utf-8", **options: Any) -> List[RawDocument]:
        path = require_existing_file(source)
        text = decode_bytes(path.read_bytes(), source, encoding)

        documents: List[RawDocument] = []
        skipped = 0
        for line_number, line in enumerate(text.splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue
            if not isinstance(record, dict):
                skipped += 1
                continue
            extracted = _extract_text_field(record)
            content = extracted if extracted is not None else json.dumps(record, ensure_ascii=False)
            documents.append(
                RawDocument(
                    content=content,
                    source_location=f"{source}#L{line_number}",
                    format=self.format_name,
                    metadata={
                        "extraction_method": "JSONLReader.per-line",
                        "text_field_extracted": extracted is not None,
                        "record": None if extracted is not None else record,
                    },
                )
            )
        if not documents:
            raise ValueError(f"jsonl source contained no usable records: {source}")
        if skipped:
            documents[0].metadata["skipped_lines"] = skipped
        return documents


class ParquetReader(SourceReader):
    """Optional pyarrow-based reader (extra: ``pip install -e \".[parquet]\"``)."""

    format_name = "parquet"
    suffixes = (".parquet", ".pq")

    def supports(self, source: str) -> bool:
        return source.lower().endswith(self.suffixes)

    def read(self, source: str, text_column: Optional[str] = None, **options: Any) -> List[RawDocument]:
        try:
            import pyarrow.parquet as pq
        except ImportError as error:
            raise ImportError(
                "Parquet support requires the optional 'parquet' extra: pip install -e \".[parquet]\""
            ) from error

        path = require_existing_file(source)
        table = pq.read_table(path)
        columns = table.column_names
        column = text_column or next((c for c in TEXT_FIELD_CANDIDATES if c in columns), None)

        rows = table.to_pylist()
        documents: List[RawDocument] = []
        for index, row in enumerate(rows):
            if column is not None and isinstance(row.get(column), str) and row[column].strip():
                content, extracted = row[column], True
            else:
                content = json.dumps(row, ensure_ascii=False, default=str)
                extracted = False
            documents.append(
                RawDocument(
                    content=content,
                    source_location=f"{source}#row{index}",
                    format=self.format_name,
                    metadata={
                        "extraction_method": "ParquetReader.rows",
                        "text_field_extracted": extracted,
                        "row_index": index,
                    },
                )
            )
        if not documents:
            raise ValueError(f"parquet source contained no rows: {source}")
        return documents
