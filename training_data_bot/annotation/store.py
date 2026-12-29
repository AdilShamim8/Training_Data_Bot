"""Human review workflow: an append-only review log over training records.

Ground rules (mission §11):
- annotation provenance is explicit — every action carries a reviewer id and
  timestamp; reviews produced by the repository author are labeled as author
  annotations, never presented as crowd or expert judgment;
- records with no review keep ``status: unreviewed`` — datasets ship with
  their review coverage stated, not implied;
- disagreements between reviewers are surfaced, not averaged away.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ..core.provenance import utc_now_iso
from ..core.records import TrainingRecord

ALLOWED_ACTIONS = {"accept", "reject", "request_changes", "flag"}

VERDICTS = {"accept": "accepted", "reject": "rejected", "request_changes": "changes_requested", "flag": "flagged"}


@dataclass
class ReviewAction:
    record_id: str
    action: str
    reviewer: str
    comment: str = ""
    rationale: str = ""
    edited_fields: Dict[str, str] = field(default_factory=dict)  # field -> replacement
    annotation_origin: str = "author"  # author | reviewer | crowd — never unstated
    timestamp: str = ""

    def __post_init__(self) -> None:
        if self.action not in ALLOWED_ACTIONS:
            raise ValueError(f"unknown review action '{self.action}' (allowed: {sorted(ALLOWED_ACTIONS)})")
        if not self.reviewer.strip():
            raise ValueError("every review action must name its reviewer")
        if not self.timestamp:
            self.timestamp = utc_now_iso()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ReviewAction":
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in dict(data).items() if k in known})


class ReviewStore:
    """Append-only JSONL log of review actions."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text("", encoding="utf-8")

    def append(self, action: ReviewAction) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(action.to_dict(), ensure_ascii=False) + "\n")

    def all_actions(self) -> List[ReviewAction]:
        actions: List[ReviewAction] = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                actions.append(ReviewAction.from_dict(json.loads(line)))
        return actions

    def actions_for(self, record_id: str) -> List[ReviewAction]:
        return [action for action in self.all_actions() if action.record_id == record_id]

    def latest_for(self, record_id: str) -> Optional[ReviewAction]:
        actions = self.actions_for(record_id)
        return actions[-1] if actions else None

    def disagreements(self) -> List[Dict[str, Any]]:
        """Records where different reviewers issued conflicting verdicts."""
        by_record: Dict[str, Dict[str, set]] = {}
        for action in self.all_actions():
            verdicts = by_record.setdefault(action.record_id, {})
            verdicts.setdefault(action.reviewer, set()).add(action.action)
        conflicts = []
        for record_id, reviewer_verdicts in by_record.items():
            distinct = {next(iter(verdicts)) for verdicts in reviewer_verdicts.values() if verdicts}
            if len(distinct) > 1:
                conflicts.append(
                    {
                        "record_id": record_id,
                        "verdicts_by_reviewer": {r: sorted(v) for r, v in reviewer_verdicts.items()},
                    }
                )
        return conflicts

    def apply_to_records(self, records: Sequence[TrainingRecord]) -> None:
        """Write the latest review verdict into each record's review state."""
        latest: Dict[str, ReviewAction] = {}
        for action in self.all_actions():
            latest[action.record_id] = action  # file order = chronological
        for record in records:
            action = latest.get(record.record_id)
            if action is None:
                record.review = {"status": "unreviewed"}
            else:
                record.review = {
                    "status": VERDICTS[action.action],
                    "reviewer": action.reviewer,
                    "reviewed_at": action.timestamp,
                    "comment": action.comment,
                    "annotation_origin": action.annotation_origin,
                    "action_count": len(self.actions_for(record.record_id)),
                }

    def summary(self) -> Dict[str, Any]:
        actions = self.all_actions()
        by_action: Dict[str, int] = {}
        for action in actions:
            by_action[action.action] = by_action.get(action.action, 0) + 1
        return {
            "total_actions": len(actions),
            "by_action": by_action,
            "records_reviewed": len({a.record_id for a in actions}),
            "disagreements": self.disagreements(),
        }


def quality_band(record: TrainingRecord) -> str:
    """Coarse band from existing deterministic scores (unscored → its own band)."""
    if not record.quality:
        return "unscored"
    values = [entry["value"] for entry in record.quality.values() if isinstance(entry, dict) and "value" in entry]
    if not values:
        return "unscored"
    mean = sum(values) / len(values)
    if mean >= 0.9:
        return "high"
    if mean >= 0.7:
        return "mid"
    return "low"


def stratified_sample(
    records: Sequence[TrainingRecord],
    per_stratum: int = 3,
    seed: int = 0,
) -> List[TrainingRecord]:
    """Seeded, deterministic review sample stratified by family × language × band.

    Sampling never claims statistical representativeness for the full dataset:
    it exists to spread human attention across strata, and the review coverage
    it produces is reported alongside the dataset.
    """
    strata: Dict[tuple, List[TrainingRecord]] = {}
    for record in records:
        key = (record.task_family, record.language or "unknown", quality_band(record))
        strata.setdefault(key, []).append(record)

    sample: List[TrainingRecord] = []
    for key in sorted(strata, key=lambda k: (str(k))):
        members = sorted(
            strata[key],
            key=lambda r: hashlib.sha256(f"{seed}:{r.record_id}".encode("utf-8")).hexdigest(),
        )
        sample.extend(members[:per_stratum])
    return sample
