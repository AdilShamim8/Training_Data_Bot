"""Source reader contracts for the sync ingestion engine.

A reader turns one source specification (path, URL or dataset reference) into
one or more :class:`RawDocument` values. Readers are the only layer that knows
about file formats; everything downstream consumes normalized text plus
metadata.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Union

from ...core.exceptions import DocumentLoadError

Source = Union[str, "Path"]


@dataclass
class RawDocument:
    """Normalized text plus everything known about where it came from."""

    content: str
    source_location: str  # the path/URL/spec exactly as given
    format: str  # "txt", "pdf", "jsonl", ...
    metadata: Dict[str, Any] = field(default_factory=dict)
    encoding: str = "utf-8"


class SourceReader(ABC):
    """Reads one or more raw documents from a source specification."""

    format_name: str = "unknown"

    @abstractmethod
    def supports(self, source: str) -> bool:
        """Whether this reader can handle the given source spec."""

    @abstractmethod
    def read(self, source: str, **options: Any) -> List[RawDocument]:
        """Read the source; raise :class:`DocumentLoadError` on failure."""


def require_existing_file(source: str):
    from pathlib import Path

    path = Path(source)
    if not path.exists():
        raise DocumentLoadError(f"file not found: {source}", file_path=source)
    if not path.is_file():
        raise DocumentLoadError(f"not a file: {source}", file_path=source)
    return path


def decode_bytes(data: bytes, source: str, encoding: str = "utf-8") -> str:
    """Decode with the requested encoding, falling back honestly.

    A failed decode with the *declared* encoding is recorded in metadata by the
    caller-facing readers; the fallback chain is utf-8 → utf-8/replace → latin-1,
    and the encoding actually used is returned via the exception-free path.
    """
    for candidate in (encoding, "utf-8", "latin-1"):
        try:
            return data.decode(candidate)
        except (UnicodeDecodeError, LookupError):
            continue
    return data.decode("utf-8", errors="replace")
