"""Hash-chained, append-only audit log.

Every processing decision worth reviewing lands here: ingest, cleaning
rejections, dedup removals, redactions, approvals, deletions. Entries chain
``entry_hash = sha256(canonical_entry_including_prev_hash)`` so any later
edit or deletion breaks the chain and :meth:`verify_chain` says exactly where.

Honest scope: this is tamper-*evidence* — anyone with write access to the
file can rewrite the whole chain; the check catches casual edits and
accidents, not a determined adversary with file control.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..core.provenance import utc_now_iso


class AuditLog:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text("", encoding="utf-8")

    # ------------------------------------------------------------------ write
    def record(self, action: str, subject: str, details: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        previous = self._last_entry()
        entry = {
            "seq": (previous["seq"] + 1) if previous else 1,
            "timestamp": utc_now_iso(),
            "action": action,
            "subject": subject,
            "details": details or {},
            "prev_hash": previous["entry_hash"] if previous else "",
        }
        entry["entry_hash"] = self._hash(entry)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
        return entry

    # ------------------------------------------------------------------ read
    def entries(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(json.loads(line))
        return out

    def verify_chain(self) -> Dict[str, Any]:
        """Verify hashes and sequence; report the first break, if any."""
        previous_hash = ""
        expected_seq = 1
        for entry in self.entries():
            recomputed = self._hash(entry)
            if entry["seq"] != expected_seq or entry["prev_hash"] != previous_hash or entry["entry_hash"] != recomputed:
                return {"valid": False, "broken_at_seq": entry["seq"]}
            previous_hash = entry["entry_hash"]
            expected_seq += 1
        return {"valid": True, "broken_at_seq": None, "entries": expected_seq - 1}

    def by_action(self, action: str) -> List[Dict[str, Any]]:
        return [entry for entry in self.entries() if entry["action"] == action]

    # ------------------------------------------------------------------ util
    def _last_entry(self) -> Optional[Dict[str, Any]]:
        entries = self.entries()
        return entries[-1] if entries else None

    @staticmethod
    def _hash(entry: Dict[str, Any]) -> str:
        payload = {k: v for k, v in entry.items() if k != "entry_hash"}
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()
