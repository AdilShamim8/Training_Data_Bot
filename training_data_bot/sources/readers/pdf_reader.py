"""Synchronous PDF reader (PyMuPDF, a core dependency).

Mirrors the legacy async PDFLoader's extraction so both engines produce the
same page-prefixed text, but attaches page counts and per-page sizes as
metadata.
"""
from __future__ import annotations

from typing import Any, List

from .base import RawDocument, SourceReader, require_existing_file


class PDFReader(SourceReader):
    format_name = "pdf"
    suffixes = (".pdf",)

    def supports(self, source: str) -> bool:
        return source.lower().endswith(self.suffixes)

    def read(self, source: str, **options: Any) -> List[RawDocument]:
        path = require_existing_file(source)
        try:
            import fitz  # PyMuPDF
        except ImportError as error:
            raise ImportError(
                "PDF support requires PyMuPDF: pip install PyMuPDF"
            ) from error

        try:
            document = fitz.open(path)
        except Exception as error:
            raise ValueError(f"could not open PDF {source}: {error}") from error

        try:
            pages: List[str] = []
            empty_pages = 0
            for page_number in range(document.page_count):
                text = document[page_number].get_text()
                if text.strip():
                    pages.append(f"Page {page_number + 1}:\n{text}")
                else:
                    empty_pages += 1
        finally:
            document.close()

        content = "\n\n".join(pages)
        if not content.strip():
            raise ValueError(f"PDF contained no extractable text (scanned/image PDF?): {source}")

        return [
            RawDocument(
                content=content,
                source_location=str(source),
                format=self.format_name,
                metadata={
                    "extraction_method": "PDFReader.pymupdf",
                    "page_count": document.page_count,
                    "empty_pages": empty_pages,
                },
            )
        ]
