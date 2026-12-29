"""Regression tests for the split-export contract (GAP-003).

The baseline behavior returned a path that did not exist and silently ignored
``split_data`` for JSON/CSV. These tests pin the corrected contract: three
artifacts per split export, and a returned path that exists on disk.
"""
import asyncio
import csv
import json

from training_data_bot.storage.exporter import DatasetExporter


def _run(coro):
    return asyncio.run(coro)


def test_jsonl_split_writes_three_files_and_returns_existing_train_path(tmp_path, dataset_factory):
    ds = dataset_factory(n=10)
    returned = _run(DatasetExporter().export(ds, tmp_path / "out.jsonl", "jsonl", split_data=True))

    train_file = tmp_path / "out_train.jsonl"
    validation_file = tmp_path / "out_validation.jsonl"
    test_file = tmp_path / "out_test.jsonl"

    assert train_file.exists() and validation_file.exists() and test_file.exists()
    assert returned == train_file
    assert returned.exists()  # GAP-003 core assertion: the returned path is real

    assert len(train_file.read_text(encoding="utf-8").strip().splitlines()) == 8
    assert len(validation_file.read_text(encoding="utf-8").strip().splitlines()) == 1
    assert len(test_file.read_text(encoding="utf-8").strip().splitlines()) == 1


def test_json_split_writes_three_files_with_correct_counts(tmp_path, dataset_factory):
    ds = dataset_factory(n=10)
    returned = _run(DatasetExporter().export(ds, tmp_path / "out.json", "json", split_data=True))

    assert returned == tmp_path / "out_train.json"
    for name, expected in (("train", 8), ("validation", 1), ("test", 1)):
        payload = json.loads((tmp_path / f"out_{name}.json").read_text(encoding="utf-8"))
        assert len(payload["examples"]) == expected
        assert payload["total_examples"] == expected


def test_csv_split_writes_three_files_with_correct_counts(tmp_path, dataset_factory):
    ds = dataset_factory(n=10)
    returned = _run(DatasetExporter().export(ds, tmp_path / "out.csv", "csv", split_data=True))

    assert returned == tmp_path / "out_train.csv"
    for name, expected in (("train", 8), ("validation", 1), ("test", 1)):
        with (tmp_path / f"out_{name}.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == expected


def test_no_split_returns_exact_path(tmp_path, dataset_factory):
    ds = dataset_factory(n=5)
    target = tmp_path / "single.jsonl"
    returned = _run(DatasetExporter().export(ds, target, "jsonl", split_data=False))
    assert returned == target
    assert target.exists()
    assert len(target.read_text(encoding="utf-8").strip().splitlines()) == 5


def test_empty_dataset_writes_single_artifact(tmp_path, dataset_factory):
    ds = dataset_factory(n=0)
    target = tmp_path / "empty.jsonl"
    returned = _run(DatasetExporter().export(ds, target, "jsonl", split_data=True))
    assert returned == target
    assert target.exists()


def test_unsupported_format_raises_early(tmp_path, dataset_factory):
    ds = dataset_factory(n=3)
    try:
        _run(DatasetExporter().export(ds, tmp_path / "out.xlsx", "xlsx", split_data=True))
        raised = False
    except ValueError as e:
        raised = True
        assert "Unsupported export format" in str(e)
    assert raised
