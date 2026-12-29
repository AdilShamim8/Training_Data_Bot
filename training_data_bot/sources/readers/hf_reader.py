"""Hugging Face datasets reader (optional extra).

Source spec format: ``hf:<dataset_id>`` with optional ``?config=...&split=...``
query parameters, e.g. ``hf:wikimedia/wikipedia?config=20231101.bn&split=train``.

Only datasets you are authorized to use should be ingested; the reader records
the dataset id, config and split as provenance so the dataset card can state
exactly what was consumed.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List
from urllib.parse import parse_qs, urlparse

from .base import RawDocument, SourceReader
from .structured import TEXT_FIELD_CANDIDATES


class HFReader(SourceReader):
    format_name = "hf"
    scheme = "hf:"

    def supports(self, source: str) -> bool:
        return source.startswith(self.scheme)

    def parse_spec(self, source: str) -> Dict[str, Any]:
        spec = source[len(self.scheme):]
        parsed = urlparse(spec)
        params = {k: v[0] for k, v in parse_qs(parsed.query).items()}
        return {
            "dataset_id": parsed.path,
            "config": params.get("config"),
            "split": params.get("split"),
            "max_rows": int(params.get("max_rows", 1000)),
        }

    def read(self, source: str, text_column: str = "", **options: Any) -> List[RawDocument]:
        try:
            from datasets import load_dataset
        except ImportError as error:
            raise ImportError(
                "Hugging Face datasets support requires the optional 'hf' extra: "
                "pip install -e \".[hf]\""
            ) from error

        spec = self.parse_spec(source)
        if not spec["dataset_id"]:
            raise ValueError(f"missing dataset id in HF source spec: {source}")

        dataset = load_dataset(
            spec["dataset_id"],
            spec["config"],
            split=spec["split"],
        )

        columns = dataset.column_names
        column = text_column or next((c for c in TEXT_FIELD_CANDIDATES if c in columns), None)

        documents: List[RawDocument] = []
        for index, row in enumerate(dataset):
            if index >= spec["max_rows"]:
                break
            row = dict(row)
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
                        "extraction_method": "HFReader.rows",
                        "hf_dataset_id": spec["dataset_id"],
                        "hf_config": spec["config"],
                        "hf_split": spec["split"],
                        "text_field_extracted": extracted,
                        "row_index": index,
                    },
                )
            )
        if not documents:
            raise ValueError(f"HF dataset yielded no rows: {source}")
        return documents
