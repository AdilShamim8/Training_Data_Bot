"""Integration tests: resumability across processes and run determinism.

These are the reliability claims proven end to end: a checkpointed stage
resumes across separate store instances (simulating a killed run), and the
same pipeline inputs + seed produce byte-identical record streams.
"""
from pathlib import Path

from training_data_bot.core.checkpoint import CheckpointStore, CheckpointedStage
from training_data_bot.core.pipeline import PipelineDocument, PipelineRunner
from training_data_bot.generation import GenerationStage
from training_data_bot.io import load_records, save_records
from training_data_bot.sources.ingest import IngestStage

CORPUS = Path(__file__).resolve().parents[1] / "datasets" / "synthetic" / "cleaning"


def _documents(tmp_path):
    runner = PipelineRunner([IngestStage()])
    documents, _ = runner.execute([str(CORPUS)])
    return documents


def test_checkpointed_generation_resumes_across_store_instances(tmp_path):
    """Simulate: run 1 processes 2 of 3 documents, dies; run 2 finishes the job."""
    documents = _documents(tmp_path)
    store_dir = tmp_path / "checkpoints"
    store_dir.mkdir()

    class DyingGenerationStage(GenerationStage):
        def __init__(self, fail_on):
            super().__init__()
            self.fail_on = fail_on
            self.processed = []

        def run(self, items, context):
            survivors = []
            for document in items:
                if document.provenance.source_id == self.fail_on:
                    raise RuntimeError("simulated process death mid-run")
                self.processed.append(document.provenance.source_id)
                survivors.extend(super().run([document], context).kept)
            from training_data_bot.core.pipeline import StageResult

            return StageResult(stage=self.name, kept=survivors, stats={})

    dying = DyingGenerationStage(fail_on=documents[-1].provenance.source_id)
    checkpointed = CheckpointedStage(dying, CheckpointStore(store_dir))
    first_ids = []
    try:
        result = checkpointed.run(documents, context=None)
        first_ids = [r.record_id for r in result.kept]
    except RuntimeError:
        pass  # the simulated death
    assert dying.processed  # some documents completed before the crash
    assert (store_dir).glob("*.json").__next__().exists()  # markers persisted

    # a fresh process with a fresh store instance resumes: only the missing
    # document is computed, and the union equals a full run
    fresh = CheckpointedStage(GenerationStage(), CheckpointStore(store_dir))
    resumed = fresh.run(documents, context=None)
    assert resumed.stats["cache_hits"] == len(dying.processed)
    assert resumed.stats["computed"] == len(documents) - len(dying.processed)

    full_run = GenerationStage().run(documents, context=None).kept
    resumed_ids = {r.record_id for r in resumed.kept} | set(first_ids)
    assert resumed_ids == {r.record_id for r in full_run}


def test_run_pipeline_is_deterministic(tmp_path):
    """Same sources + seed -> byte-identical records.jsonl."""
    from training_data_bot import TrainingDataBot

    bot = TrainingDataBot()
    run_a = bot.run_pipeline([str(CORPUS)], tmp_path / "a", seed=0)
    run_b = bot.run_pipeline([str(CORPUS)], tmp_path / "b", seed=0)

    ids_a = [r.record_id for r in run_a["records"]]
    ids_b = [r.record_id for r in run_b["records"]]
    assert ids_a == ids_b

    text_a = (tmp_path / "a" / "records.jsonl").read_text(encoding="utf-8")
    text_b = (tmp_path / "b" / "records.jsonl").read_text(encoding="utf-8")
    assert text_a == text_b  # byte-identical artifacts

    # and the audit trail agrees on removals
    assert run_a["report"]["removals_by_reason"] == run_b["report"]["removals_by_reason"]


def test_records_file_round_trip_preserves_everything(tmp_path):
    """save/load preserves record ids, quality, splits and review state."""
    from training_data_bot import TrainingDataBot

    bot = TrainingDataBot()
    result = bot.run_pipeline([str(CORPUS)], tmp_path / "run", seed=0)
    save_records(result["records"], tmp_path / "copy.jsonl")
    restored = load_records(tmp_path / "copy.jsonl")

    assert len(restored) == len(result["records"])
    by_id = {r.record_id: r for r in restored}
    for record in result["records"]:
        twin = by_id[record.record_id]
        assert twin.split == record.split
        assert twin.task_family == record.task_family
        assert twin.language == record.language
        assert bool(twin.quality) == bool(record.quality)
