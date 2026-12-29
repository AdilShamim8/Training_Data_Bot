"""HTML reader with boilerplate removal.

Uses BeautifulSoup (core dependency) with a stdlib fallback so the reader
still functions in minimal environments. Navigation chrome (nav, header,
footer, aside, form) is removed before text extraction; script/style content
never reaches the pipeline.
"""
from __future__ import annotations

import re
from typing import Any, List

from .base import RawDocument, SourceReader, decode_bytes, require_existing_file

BOILERPLATE_TAGS = ("script", "style", "nav", "header", "footer", "aside", "form", "noscript")


class HTMLReader(SourceReader):
    format_name = "html"
    suffixes = (".html", ".htm", ".xhtml")

    def supports(self, source: str) -> bool:
        return source.lower().endswith(self.suffixes)

    def read(self, source: str, encoding: str = "utf-8", **options: Any) -> List[RawDocument]:
        path = require_existing_file(source)
        html = decode_bytes(path.read_bytes(), source, encoding)
        title, content, method = self.extract(html)
        return [
            RawDocument(
                content=content,
                source_location=str(source),
                format=self.format_name,
                metadata={
                    "extraction_method": method,
                    "title": title,
                },
            )
        ]

    def extract(self, html: str):
        try:
            from bs4 import BeautifulSoup

            soup = BeautifulSoup(html, "html.parser")
            title_tag = soup.find("title")
            title = title_tag.get_text(strip=True) if title_tag else ""
            for tag in soup(list(BOILERPLATE_TAGS)):
                tag.decompose()
            text = soup.get_text(separator="\n")
            method = "HTMLReader.bs4"
        except ImportError:
            title = ""
            cleaned = re.sub(r"<(script|style)[^>]*>.*?</\1>", "", html, flags=re.S | re.I)
            cleaned = re.sub(r"<[^>]+>", " ", cleaned)
            text = re.sub(r"\s+", " ", cleaned)
            method = "HTMLReader.stdlib-fallback"
        lines = [line.strip() for line in text.splitlines()]
        content = "\n".join(line for line in lines if line)
        return title, content, method
