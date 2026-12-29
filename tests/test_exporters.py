"""End-to-end exporter tests: real records → validated trainer-format files.

Records come from the actual generation stage over the fixture corpus plus
hand-built records for families the generators don't cover here, so every
export assertion runs against genuine pipeline output.
"""
import json
from pathlib import Path

import pytest

from training_data_bot.core.records import (
    Evidence,
    GenerationProvenance,
    Message,
    TrainingRecord,
)
from training_data_bot.core.pipeline import PipelineDocument
from training_data_bot.exporters import (
    ExportBundle,
    TrainingFormatExporter,
    canonical_records_from_legacy,
    conforms,
    export_legacy_dataset,
    project_record,
    write_hf_dataset,
)
from training_data_bot.generation import GenerationStage

FIXTURES = Path(__file__).resolve().parents[1] / "datasets" / "synthetic" / "cleaning"


def _prov(generator="deterministic.test.v1"):
    return GenerationProvenance(generator_id=generator, model_id="none (deterministic engine)", prompt_version="v1")


def _evidence(doc="doc_t", source="source_t"):
    return Evidence(document_ids=[doc], source_ids=[source])


def _fixture_records():
    document = PipelineDocument.from_text(
        (FIXTURES / "en_standards.txt").read_text(encoding="utf-8"), "fixtures/en_standards.txt", language="en"
    )
    records = GenerationStage().run([document], context=None).kept
    extra = [
        TrainingRecord(task_family="pretraining", text=document.content, provenance=_prov(), evidence=_evidence()).with_record_id(),
        TrainingRecord(
            task_family="prompt_only",
            prompt="Solve: 41*7",
            verifiable_reward={"reference_answer": "287", "checker": "exact_match"},
            provenance=_prov(),
            evidence=_evidence(),
        ).with_record_id(),
        TrainingRecord(
            task_family="reward_model",
            prompt="What is 2+2?",
            chosen="4",
            rejected="5",
            preference_source="deterministic-heuristic",
            provenance=_prov(),
            evidence=_evidence(),
        ).with_record_id(),
    ]
    return records + extra


def _assign(records, seed=0):
    from training_data_bot.splitting import SplitPolicy, assign_splits

    for index, split in assign_splits(records, SplitPolicy(seed=seed)).items():
        records[int(index)].split = split
    return records


def test_prompt_completion_export_writes_only_valid_schema_records(tmp_path):
    records = _assign(_fixture_records())
    result = TrainingFormatExporter("prompt_completion", split="train").export(records, tmp_path / "sft.jsonl")

    assert result.written > 0
    lines = (tmp_path / "sft.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == result.written
    for line in lines:
        payload = json.loads(line)
        assert conforms(payload, "prompt_completion") == []
        assert payload["meta"]["record_id"].startswith("rec_")
        assert payload["meta"]["source_ids"]


def test_invalid_records_are_skipped_with_reasons(tmp_path):
    broken = TrainingRecord(
        task_family="sft_prompt_completion", prompt="p", completion="", provenance=_prov(), evidence=_evidence()
    ).with_record_id()
    result = TrainingFormatExporter("prompt_completion").export([broken], tmp_path / "sft.jsonl")
    assert result.written == 0
    assert result.skipped[0]["reasons"]
    assert not (tmp_path / "sft.jsonl").exists()  # nothing valid → nothing written


def test_split_filter_selects_only_that_split(tmp_path):
    records = _assign(_fixture_records())
    train_only = TrainingFormatExporter("prompt_completion", split="train").export(records, tmp_path / "train.jsonl")
    test_only = TrainingFormatExporter("prompt_completion", split="test").export(records, tmp_path / "test.jsonl")
    assert train_only.written + test_only.written <= len([r for r in records if r.task_family in ("sft_prompt_completion", "instruction")])
    for line in (tmp_path / "train.jsonl").read_text(encoding="utf-8").splitlines():
        assert json.loads(line)["meta"]["split"] == "train"


def test_conversational_tool_and_preference_exports(tmp_path):
    records = _assign(_fixture_records())
    for dataset_type in ("conversational", "tool_use", "preference", "preference_implicit", "prompt_only", "language_modeling"):
        result = TrainingFormatExporter(dataset_type).export(records, tmp_path / f"{dataset_type}.jsonl")
        if result.written:
            for line in (tmp_path / f"{dataset_type}.jsonl").read_text(encoding="utf-8").splitlines():
                assert conforms(json.loads(line), dataset_type) == []

    # spot-check the families the fixture generators actually produce
    assert TrainingFormatExporter("preference").export(records, tmp_path / "p.jsonl").written > 0
    assert TrainingFormatExporter("conversational").export(records, tmp_path / "c.jsonl").written > 0
    assert TrainingFormatExporter("tool_use").export(records, tmp_path / "t.jsonl").written > 0


def test_unpaired_preference_doubles_records(tmp_path):
    records = _assign(_fixture_records())
    result = TrainingFormatExporter("unpaired_preference").export(records, tmp_path / "kto.jsonl")
    pairs = len([r for r in records if r.task_family in ("preference", "reward_model")])
    assert result.written == 2 * pairs
    labels = [json.loads(line)["label"] for line in (tmp_path / "kto.jsonl").read_text(encoding="utf-8").splitlines()]
    assert labels.count(True) == pairs and labels.count(False) == pairs


def test_export_bundle_writes_per_family_files(tmp_path):
    records = _assign(_fixture_records())
    results = ExportBundle().export_all(records, tmp_path / "bundle")
    written_types = {result.dataset_type for result in results}
    assert {"prompt_completion", "conversational", "tool_use", "preference", "language_modeling"} <= written_types
    for result in results:
        assert result.written > 0
        assert Path(result.path).exists()


def test_parquet_writer_round_trip(tmp_path):
    pyarrow = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    records = _assign(_fixture_records())
    result = TrainingFormatExporter("preference", writer="parquet").export(records, tmp_path / "pref.parquet")
    assert result.written > 0
    table = pq.read_table(tmp_path / "pref.parquet")
    assert table.num_rows == result.written
    # nested fields survive as JSON text
    meta = json.loads(table.to_pylist()[0]["meta"])
    assert meta["record_id"].startswith("rec_")


def test_csv_writer_flattens_nested_meta(tmp_path):
    records = _assign(_fixture_records())
    result = TrainingFormatExporter("prompt_completion", writer="csv").export(records, tmp_path / "sft.csv")
    assert result.written > 0
    import csv as csv_module

    with (tmp_path / "sft.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv_module.DictReader(handle))
    assert len(rows) == result.written
    meta = json.loads(rows[0]["meta"])
    assert meta["record_id"]


def test_hf_dataset_layout_and_card(tmp_path):
    records = _assign(_fixture_records())
    manifest = write_hf_dataset(records, tmp_path / "hf", name="smoke_export")

    assert (tmp_path / "hf" / "README.md").exists()
    card = (tmp_path / "hf" / "README.md").read_text(encoding="utf-8")
    assert "load_dataset" in card
    assert "covers the CODE only" in card  # the license honesty clause
    assert (tmp_path / "hf" / "export_manifest.json").exists()
    assert manifest["files"], "at least one split must have files"
    for split, files in manifest["files"].items():
        for file in files:
            assert Path(file).exists()


def test_legacy_dataset_flows_through_validated_export(tmp_path):
    from training_data_bot.models import Dataset, TaskType, TrainingExample
    from uuid import uuid4

    examples = [
        TrainingExample(
            input_text=f"question {i}",
            output_text=f"answer {i}",
            task_type=TaskType.QA_GENERATION,
            source_document_id=uuid4(),
            quality_scores={"coherence": 0.9},
        )
        for i in range(3)
    ]
    dataset = Dataset(
        name="legacy",
        description="legacy-shaped dataset",
        examples=examples,
        total_examples=3,
        train_split=0.8,
        validation_split=0.1,
        test_split=0.1,
    )

    records = canonical_records_from_legacy(dataset)
    assert len(records) == 3
    assert all(r.validate() == [] for r in records)
    assert records[0].prompt == "question 0"
    assert records[0].provenance.generator_id == "legacy-import"

    result = export_legacy_dataset(dataset, tmp_path / "legacy.jsonl")
    assert result.written == 3
    lines = (tmp_path / "legacy.jsonl").read_text(encoding="utf-8").strip().splitlines()
    for line in lines:
        payload = json.loads(line)
        assert conforms(payload, "prompt_completion") == []
        assert payload["completion"] == "answer 0" or payload["completion"].startswith("answer ")
