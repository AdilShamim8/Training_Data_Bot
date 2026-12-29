"""Split assignment as a pipeline stage."""
from __future__ import annotations

from typing import List, Optional

from ..core.pipeline import PipelineContext, PipelineStage, StageResult
from .splitter import SplitPolicy, assign_splits, group_key_of, split_counts


class SplitStage(PipelineStage):
    """Assigns records to train/validation/test without breaking groups.

    The assignment is written to ``record.split``; nothing is removed, so the
    stage's ledger stays empty and proportions are reported in stats.
    """

    name = "split"
    input_kind = "records"
    output_kind = "records"

    def __init__(self, policy: Optional[SplitPolicy] = None):
        self.policy = policy or SplitPolicy()

    def run(self, items: List, context: PipelineContext) -> StageResult:
        if not items:
            return StageResult(stage=self.name, kept=[], stats={"counts": {}})
        assignment = assign_splits(items, self.policy, group_key_of)
        for index, item in enumerate(items):
            item.split = assignment[str(index)]
        counts = split_counts(assignment)
        return StageResult(stage=self.name, kept=items, stats={"counts": counts, "seed": self.policy.seed})
