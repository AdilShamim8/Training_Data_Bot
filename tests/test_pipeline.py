"""Tests for pipeline stage contracts and the runner."""
import json

import pytest

from training_data_bot.core.pipeline import (
    PipelineContext,
    PipelineDocument,
    PipelineReport,
    PipelineRunner,
    PipelineStage,
    RemovalEntry,
    StageResult,
)


class KeepAllStage(PipelineStage):
    name = "keep_all"
    input_kind = "documents"
    output_kind = "documents"

    def run(self, items, context):
        return StageResult(stage=self.name, kept=list(items), stats={"processed": len(items)})


class DropEmptyStage(PipelineStage):
    name = "drop_empty"
    input_kind = "documents"
    output_kind = "documents"

    def run(self, items, context):
        kept, removed = [], []
        for item in items:
            if not item.content.strip():
                removed.append(self.reject(item.item_key, "empty_document", "no non-whitespace content", {"length": len(item.content)}))
            else:
                kept.append(item)
        return StageResult(stage=self.name, kept=kept, removed=removed)


def _docs(*contents):
    return [PipelineDocument.from_text(content, f"src_{i}.txt") for i, content in enumerate(contents)]


def test_runner_reports_per_stage_counts_and_ledger():
    runner = PipelineRunner([DropEmptyStage(), KeepAllStage()])
    outputs, report = runner.execute(_docs("real text", "   ", "more text"))
    assert len(outputs) == 2
    summaries = {entry["stage"]: entry for entry in report.stage_summaries}
    assert summaries["drop_empty"]["kept"] == 2 and summaries["drop_empty"]["removed"] == 1
    assert summaries["keep_all"]["kept"] == 2
    assert report.removals_by_reason() == {"empty_document": 1}
    ledger_entry = report.ledger[0]
    assert ledger_entry.item_id and ledger_entry.stage == "drop_empty"
    assert ledger_entry.evidence == {"length": 3}


def test_duplicate_inputs_are_ledgered_not_processed_twice():
    runner = PipelineRunner([KeepAllStage()])
    outputs, report = runner.execute(_docs("identical", "identical", "unique"))
    assert len(outputs) == 2
    assert report.removals_by_reason() == {"duplicate_input": 1}


def test_kind_mismatch_is_refused_at_construction():
    class RecordsStage(PipelineStage):
        name = "records"
        input_kind = "records"
        output_kind = "records"

        def run(self, items, context):
            return StageResult(stage=self.name, kept=[])

    with pytest.raises(ValueError) as excinfo:
        PipelineRunner([DropEmptyStage(), RecordsStage()])
    assert "kind mismatch" in str(excinfo.value)


def test_report_serializes_and_writes(tmp_path):
    runner = PipelineRunner([DropEmptyStage()])
    _, report = runner.execute(_docs("x", ""))
    report.finish()
    data = report.to_dict()
    assert data["run_id"] and data["started_at"] and data["finished_at"]
    assert data["stages"][0]["stage"] == "drop_empty"

    target = tmp_path / "runs" / "report.json"
    report.write_json(target)
    loaded = json.loads(target.read_text(encoding="utf-8"))
    assert loaded["run_id"] == data["run_id"]


def test_logger_receives_stage_events(tmp_path):
    from training_data_bot.core.structured_log import StructuredLogger

    sink = tmp_path / "log.jsonl"
    with StructuredLogger(sink=sink, mirror=False) as logger:
        runner = PipelineRunner([KeepAllStage()], logger=logger)
        runner.execute(_docs("one"), context=PipelineContext(logger=logger, seed=7))
    events = [json.loads(line) for line in sink.read_text(encoding="utf-8").strip().splitlines()]
    kinds = [event["kind"] for event in events]
    assert kinds == ["pipeline_started", "stage_started", "stage_finished", "pipeline_finished"]
