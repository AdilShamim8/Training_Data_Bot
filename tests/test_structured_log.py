"""Tests for the structured JSONL logger."""
import io
import json

from training_data_bot.core.structured_log import StructuredLogger, new_run_id


def test_events_are_json_lines_with_core_fields(tmp_path):
    sink = tmp_path / "events.jsonl"
    logger = StructuredLogger(sink=sink, run_id="run_test", mirror=False)
    logger.stage_started("ingest", items=3)
    logger.stage_finished("ingest", kept=2, removed=1)
    logger.close()

    lines = sink.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    second = json.loads(lines[1])
    assert first["kind"] == "stage_started" and first["stage"] == "ingest"
    assert first["run_id"] == "run_test"
    assert first["items"] == 3
    assert first["ts"].endswith("Z") or "+" in first["ts"]
    assert second["kept"] == 2 and second["removed"] == 1


def test_stream_sink_and_default_run_id():
    buffer = io.StringIO()
    logger = StructuredLogger(sink=buffer, mirror=False)
    assert logger.run_id.startswith("run_")
    logger.event("custom", "stage", any_field={"nested": [1, 2]})
    payload = json.loads(buffer.getvalue().strip())
    assert payload["kind"] == "custom"
    assert payload["any_field"] == {"nested": [1, 2]}


def test_extra_fields_attach_to_every_event():
    buffer = io.StringIO()
    logger = StructuredLogger(sink=buffer, mirror=False, extra={"pipeline": "smoke"})
    logger.event("a", "s1")
    logger.event("b", "s2")
    lines = [json.loads(line) for line in buffer.getvalue().strip().splitlines()]
    assert all(entry["pipeline"] == "smoke" for entry in lines)


def test_new_run_ids_are_unique():
    assert new_run_id() != new_run_id()
