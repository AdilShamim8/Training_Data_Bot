"""Ingestion stage: source specifications in, provenance-carrying documents out.

Directories are expanded deterministically; every failure is ledgered with a
reason code (never silently dropped); per-source license/usage permissions are
attached from an explicit mapping so provenance reflects real rights.
"""
from __future__ import annotations

import fnmatch
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ..core.exceptions import DocumentLoadError
from ..core.pipeline import PipelineContext, PipelineDocument, PipelineStage, RemovalEntry, StageResult
from ..core.provenance import DocumentProvenance, SourcePermissions
from .directory import walk_directory
from .readers import ReaderRegistry, WebFetcher


class IngestStage(PipelineStage):
    name = "ingest"
    input_kind = "sources"
    output_kind = "documents"

    def __init__(
        self,
        registry: Optional[ReaderRegistry] = None,
        source_permissions: Optional[Dict[str, Any]] = None,
        directory_recursive: bool = True,
        reader_options: Optional[Dict[str, Any]] = None,
    ):
        self.registry = registry or ReaderRegistry.with_default_readers()
        self.source_permissions = {
            pattern: (permissions if isinstance(permissions, SourcePermissions) else SourcePermissions.from_dict(permissions))
            for pattern, permissions in (source_permissions or {}).items()
        }
        self.directory_recursive = directory_recursive
        self.reader_options = dict(reader_options or {})

    # ------------------------------------------------------------ permissions
    def permissions_for(self, location: str) -> SourcePermissions:
        """Exact match first, then shell-style glob patterns."""
        if location in self.source_permissions:
            return self.source_permissions[location]
        for pattern, permissions in self.source_permissions.items():
            if fnmatch.fnmatch(location, pattern):
                return permissions
        return SourcePermissions()  # honest default: unknown license and usage

    # ------------------------------------------------------------ expansion
    def expand_sources(self, sources: Sequence[Any]) -> List[str]:
        specs: List[str] = []
        for source in sources:
            spec = str(source)
            if spec.startswith(("http://", "https://", "hf:")):
                specs.append(spec)
                continue
            path = Path(spec)
            if path.is_dir():
                specs.extend(str(found) for found in walk_directory(path, recursive=self.directory_recursive))
            else:
                specs.append(spec)
        return specs

    # ------------------------------------------------------------ stage API
    def run(self, sources: Sequence[Any], context: PipelineContext) -> StageResult:
        kept: List[Any] = []
        removed: List[RemovalEntry] = []

        unique_specs: List[str] = []
        seen: set = set()
        for spec in self.expand_sources(list(sources)):
            if spec in seen:
                removed.append(
                    RemovalEntry(
                        item_id=spec,
                        stage=self.name,
                        reason="duplicate_source",
                        detail="identical source specification listed more than once",
                        evidence={},
                    )
                )
                continue
            seen.add(spec)
            unique_specs.append(spec)

        load_failures = 0
        for spec in unique_specs:
            try:
                raw_documents = self.registry.read(spec, **self.reader_options)
            except DocumentLoadError as error:
                load_failures += 1
                removed.append(
                    RemovalEntry(
                        item_id=spec,
                        stage=self.name,
                        reason="load_failed",
                        detail=str(error),
                        evidence={"error_type": type(error).__name__},
                    )
                )
                continue
            except (ValueError, ImportError, FileNotFoundError, NotADirectoryError) as error:
                load_failures += 1
                removed.append(
                    RemovalEntry(
                        item_id=spec,
                        stage=self.name,
                        reason="load_failed",
                        detail=str(error),
                        evidence={"error_type": type(error).__name__},
                    )
                )
                continue

            for raw in raw_documents:
                permissions = self.permissions_for(raw.source_location)
                provenance = DocumentProvenance.for_content(
                    raw.content,
                    raw.source_location,
                    license=permissions.license,
                    usage_permissions=permissions,
                )
                provenance.add_processing_step("ingest", {"format": raw.format}, outputs=1)
                provenance.language = raw.metadata.get("language", "")
                kept.append(
                    PipelineDocument(
                        content=raw.content,
                        provenance=provenance,
                        metadata=dict(raw.metadata),
                    )
                )

        stats = {
            "sources": len(unique_specs),
            "documents": len(kept),
            "load_failures": load_failures,
        }
        return StageResult(stage=self.name, kept=kept, removed=removed, stats=stats)
