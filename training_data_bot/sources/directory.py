"""Deterministic directory walking for batch ingestion.

Order is sorted and stable (no filesystem-order dependence); hidden files,
bytecode caches and git internals are skipped by default. Symlink cycles are
avoided by not following directory symlinks.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Set

SKIP_DIRS: Set[str] = {"__pycache__", ".git", ".venv", "venv", ".pytest_cache", "node_modules", ".ipynb_checkpoints"}


def walk_directory(
    directory,
    recursive: bool = True,
    suffixes: Optional[Iterable[str]] = None,
    skip_dirs: Set[str] = SKIP_DIRS,
) -> List[Path]:
    """Return a deterministically sorted list of files.

    By default *every* non-hidden file is returned so the ingestion stage can
    ledger unreadable formats as evidence-backed removals instead of skipping
    them silently; pass ``suffixes`` to pre-filter when that behavior is
    wanted.
    """
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"directory not found: {directory}")
    if not root.is_dir():
        raise NotADirectoryError(f"not a directory: {directory}")

    wanted = None
    if suffixes is not None:
        wanted = {s.lower() if s.startswith(".") else f".{s.lower()}" for s in suffixes}
    matches: List[Path] = []

    def _wanted(path: Path) -> bool:
        return wanted is None or path.suffix.lower() in wanted

    if recursive:
        for path in root.rglob("*"):
            if any(part in skip_dirs for part in path.parts):
                continue
            if path.is_file() and not path.name.startswith(".") and _wanted(path):
                matches.append(path)
    else:
        for path in root.iterdir():
            if path.is_file() and not path.name.startswith(".") and _wanted(path):
                matches.append(path)

    return sorted(matches)
