"""Reader registry: one lookup for every supported source format.

Unknown formats fail with a :class:`DocumentLoadError` naming the supported
set (GAP-022: the baseline leaked bare ``ValueError`` from enum coercion).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Type

from ...core.exceptions import DocumentLoadError
from .base import RawDocument, SourceReader
from .html_reader import HTMLReader
from .hf_reader import HFReader
from .pdf_reader import PDFReader
from .structured import CSVReader, JSONLReader, JSONReader, ParquetReader
from .text import MarkdownReader, TextReader
from .web_fetcher import WebFetcher


class ReaderRegistry:
    def __init__(self) -> None:
        self._readers: List[SourceReader] = []

    def register(self, reader: SourceReader) -> None:
        self._readers.append(reader)

    def reader_for(self, source: str) -> SourceReader:
        source = str(source)
        for reader in self._readers:
            if reader.supports(source):
                return reader
        suffix = Path(source).suffix.lower() or "<none>"
        supported = sorted({r.format_name for r in self._readers})
        raise DocumentLoadError(
            f"no reader supports source '{source}' (suffix '{suffix}'); "
            f"supported formats: {', '.join(supported)}"
        )

    def read(self, source: str, **options) -> List[RawDocument]:
        return self.reader_for(source).read(str(source), **options)

    @classmethod
    def with_default_readers(
        cls,
        web_fetcher: Optional[WebFetcher] = None,
    ) -> "ReaderRegistry":
        registry = cls()
        for reader in (
            TextReader(),
            MarkdownReader(),
            HTMLReader(),
            CSVReader(),
            JSONReader(),
            JSONLReader(),
            PDFReader(),
            ParquetReader(),
            HFReader(),
            web_fetcher or WebFetcher(),
        ):
            registry.register(reader)
        return registry
