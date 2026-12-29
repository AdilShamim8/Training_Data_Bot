"""Plain-text and Markdown readers.

Markdown is intentionally read raw: its structure is semantically meaningful
for training data, and stripping it would destroy information. Encoding
failures fall back with the actual encoding recorded in metadata.
"""
from __future__ import annotations

from typing import Any, List

from .base import RawDocument, SourceReader, decode_bytes, require_existing_file


class TextReader(SourceReader):
    format_name = "txt"
    suffixes = (".txt", ".text")

    def supports(self, source: str) -> bool:
        return source.lower().endswith(self.suffixes)

    def read(self, source: str, encoding: str = "utf-8", **options: Any) -> List[RawDocument]:
        path = require_existing_file(source)
        data = path.read_bytes()
        used_encoding = encoding
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError:
            text = decode_bytes(data, source, encoding="utf-8")
            used_encoding = "utf-8 (fallback)"
        return [
            RawDocument(
                content=text,
                source_location=str(source),
                format=self.format_name,
                metadata={
                    "extraction_method": "TextReader.raw",
                    "encoding_used": used_encoding,
                    "byte_length": len(data),
                },
                encoding="utf-8",
            )
        ]


class MarkdownReader(TextReader):
    format_name = "md"
    suffixes = (".md", ".markdown")

    def read(self, source: str, encoding: str = "utf-8", **options: Any) -> List[RawDocument]:
        documents = super().read(source, encoding=encoding, **options)
        for document in documents:
            document.format = self.format_name
            document.metadata["extraction_method"] = "MarkdownReader.raw"
        return documents
