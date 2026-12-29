"""Integration tests: the legacy async API still works and the modern
run_pipeline composes the full stage chain."""
import asyncio
from pathlib import Path

from training_data_bot import TrainingDataBot

CORPUS = Path(__file__).resolve().parents[1] / "datasets" / "synthetic" / "cleaning"


def test_legacy_async_api_still_works(tmp_path):
    async def scenario():
        async with TrainingDataBot() as bot:
            documents = await bot.load_documents([str(CORPUS / "en_standards.txt")])
            assert len(documents) == 1
            dataset = await bot.process_documents(documents=documents, quality_filter=False, chunk_size=400, overlap=50)
            report = await bot.evaluate_dataset(dataset)
            out = tmp_path / "legacy.jsonl"
            returned = await bot.export_dataset(dataset=dataset, output_path=out, format="jsonl", split_data=True)
            assert Path(returned).exists()  # GAP-003: returned path is real
            assert report.overall_score >= 0
            stats = bot.get_statistics()
            assert stats["documents"]["total"] == 1

    asyncio.run(scenario())


def test_run_pipeline_composes_the_modern_stage_chain(tmp_path):
    bot = TrainingDataBot()
    result = bot.run_pipeline([str(CORPUS)], tmp_path / "run")

    out = tmp_path / "run"
    records = result["records"]
    assert records, "pipeline must produce records"
    assert all(r.record_id for r in records)
    assert all(r.split in ("train", "validation", "test") for r in records)
    assert result["split_audit"]["clean"] is True

    for artifact in ("records.jsonl", "pipeline_report.json", "split_audit.json", "manifest.json", "DATASET_CARD.md"):
        assert (out / artifact).exists(), artifact

    stage_names = [stage["stage"] for stage in result["report"]["stages"]]
    assert stage_names == ["ingest", "clean", "dedup_exact", "dedup_near", "generate", "evaluate", "split"]

    manifest = result["report"]
    assert result["version"]["version"] == "1.0.0"
