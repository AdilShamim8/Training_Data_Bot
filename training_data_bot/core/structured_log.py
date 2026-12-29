"""Structured, machine-readable pipeline logging.

Events are single-line JSON objects appended to a sink (a path or any open
file-like object) and optionally mirrored to stderr. Every event carries a
``run_id``, an event ``kind``, a ``stage`` and a UTC timestamp; measured fields
ride along as top-level keys.

This is the pipeline's flight recorder. It is *not* the governance audit log —
that is a separate, append-only, hash-chained construct (Workstream G) with
different integrity requirements.
"""
from __future__ import annotations

import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, TextIO, Union

Sink = Union[str, Path, TextIO, None]


def new_run_id() -> str:
    return f"run_{uuid.uuid4().hex[:12]}"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class StructuredLogger:
    """Append-only JSONL event log with optional stderr mirroring."""

    def __init__(
        self,
        sink: Sink = None,
        run_id: str = "",
        mirror: bool = True,
        extra: Optional[Dict[str, Any]] = None,
    ):
        self.run_id = run_id or new_run_id()
        self.mirror = mirror
        self.extra = dict(extra or {})
        self._close_file = False
        if sink is None:
            self._file: Optional[TextIO] = sys.stderr
        elif isinstance(sink, (str, Path)):
            path = Path(sink)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._file = path.open("a", encoding="utf-8")
            self._close_file = True
        else:
            self._file = sink

    def event(self, kind: str, stage: str = "", **fields: Any) -> Dict[str, Any]:
        record: Dict[str, Any] = {
            "ts": _now_iso(),
            "run_id": self.run_id,
            "kind": kind,
            "stage": stage,
        }
        record.update(self.extra)
        record.update(fields)
        line = json.dumps(record, ensure_ascii=False, default=str)
        if self._file is not None:
            self._file.write(line + "\n")
            self._file.flush()
        return record

    def stage_started(self, stage: str, **fields: Any) -> None:
        self.event("stage_started", stage, **fields)

    def stage_finished(self, stage: str, **fields: Any) -> None:
        self.event("stage_finished", stage, **fields)

    def warning(self, stage: str, message: str, **fields: Any) -> None:
        self.event("warning", stage, message=message, **fields)

    def error(self, stage: str, message: str, **fields: Any) -> None:
        self.event("error", stage, message=message, **fields)

    def close(self) -> None:
        if self._close_file and self._file is not None:
            self._file.close()
            self._file = None
            self._close_file = False

    def __enter__(self) -> "StructuredLogger":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
