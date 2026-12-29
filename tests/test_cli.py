"""End-to-end CLI tests: every command against real files in a tmp workspace."""
import json
from pathlib import Path

import pytest

from training_data_bot.cli import main

CORPUS = Path(__file__).resolve().parents[1] / "datasets" / "synthetic" / "cleaning"


def _run(*argv) -> int:
    return main(list(argv))


def test_full_cli_pipeline_end_to_end(tmp_path):
    work = tmp_path / "work"
    work.mkdir()

    docs = work / "documents.jsonl"
    assert _run("ingest", str(CORPUS), "--out", str(docs)) == 0
    assert docs.exists()
    ledger = json.loads(Path(str(docs).replace(".jsonl", ".ledger.json")).read_text(encoding="utf-8"))
    assert ledger["total"] >= 0
    line = json.loads(docs.read_text(encoding="utf-8").splitlines()[0])
    assert line["kind"] == "document"

    cleaned = work / "cleaned.jsonl"
    assert _run("clean", "--in-path", str(docs), "--out", str(cleaned)) == 0
    assert cleaned.exists()

    records = work / "records.jsonl"
    assert _run("generate", "--in-path", str(cleaned), "--out", str(records)) == 0
    first = json.loads(records.read_text(encoding="utf-8").splitlines()[0])
    assert first["kind"] == "record"

    quality_report = work / "quality.json"
    filtered = work / "filtered.jsonl"
    assert _run("evaluate", "--in-path", str(records), "--report", str(quality_report), "--filter", "--out", str(filtered)) == 0
    report = json.loads(quality_report.read_text(encoding="utf-8"))
    assert report["records"] > 0 and report["limitations"]

    assert _run("split", "--in-path", str(records), "--seed", "0") == 0
    split_info = json.loads(Path(str(records).replace(".jsonl", ".split.json")).read_text(encoding="utf-8"))
    assert split_info["audit"]["clean"] is True
    total_lines = len(records.read_text(encoding="utf-8").strip().splitlines())
    assert sum(split_info["counts"].values()) == total_lines

    exports = work / "exports"
    assert _run("export", "--in-path", str(records), "--out-dir", str(exports)) == 0
    exported = sorted(p.name for p in exports.glob("*.jsonl"))
    assert "prompt_completion.jsonl" in exported
    assert "preference.jsonl" in exported

    manifest = work / "manifest.json"
    assert _run("manifest", "--in-path", str(records), "--out", str(manifest)) == 0
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert payload["dataset_version"] and payload["content_hash"]
    assert (work / "DATASET_CARD.md").exists()


def test_deduplicate_command(tmp_path):
    docs = tmp_path / "docs.jsonl"
    assert _run("ingest", str(CORPUS), "--out", str(docs)) == 0
    out = tmp_path / "deduped.jsonl"
    assert _run("deduplicate", "--in-path", str(docs), "--out", str(out)) == 0
    assert out.exists()


def test_inspect_prints_composition(tmp_path, capsys):
    records = tmp_path / "records.jsonl"
    assert _run("ingest", str(CORPUS), "--out", str(tmp_path / "docs.jsonl")) == 0
    assert _run("clean", "--in-path", str(tmp_path / "docs.jsonl"), "--out", str(tmp_path / "c.jsonl")) == 0
    assert _run("generate", "--in-path", str(tmp_path / "c.jsonl"), "--out", str(records)) == 0

    capsys.readouterr()  # flush the earlier commands' output
    assert _run("inspect", "--in-path", str(records)) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["records"] > 0
    assert "by_task_family" in printed and "by_language" in printed
    assert "en" in printed["by_language"] and "bn" in printed["by_language"]


def test_quickstart_runs_the_whole_pipeline_offline(tmp_path):
    out_dir = tmp_path / "quickstart"
    assert _run("quickstart", "--out-dir", str(out_dir)) == 0

    expected = [
        "records.jsonl", "pipeline_report.json", "quality_report.json", "split_audit.json",
        "exports", "hf_dataset", "manifest.json", "DATASET_CARD.md", "export_approval.json", "run.jsonl",
    ]
    for name in expected:
        assert (out_dir / name).exists(), name

    audit = json.loads((out_dir / "split_audit.json").read_text(encoding="utf-8"))
    assert audit["clean"] is True

    approval = json.loads((out_dir / "export_approval.json").read_text(encoding="utf-8"))
    assert approval["approved"] is True
    assert "override" in approval  # unreviewed release is explicit, never silent

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["reproduction"]["command"].startswith("training-data-bot quickstart")

    events = [json.loads(line) for line in (out_dir / "run.jsonl").read_text(encoding="utf-8").splitlines()]
    assert events[0]["kind"] == "pipeline_started"
    assert events[-1]["kind"] == "pipeline_finished"


def test_missing_input_is_a_clean_error(tmp_path):
    code = _run("clean", "--in-path", str(tmp_path / "missing.jsonl"), "--out", str(tmp_path / "x.jsonl"))
    assert code == 2


def test_apply_review_stamps_verdicts_and_reports_disagreements(tmp_path, capsys):
    from training_data_bot.annotation import ReviewAction, ReviewStore
    from training_data_bot.cli import main

    records_path = tmp_path / "records.jsonl"
    assert main(["ingest", str(CORPUS), "--out", str(tmp_path / "docs.jsonl")]) == 0
    assert main(["clean", "--in-path", str(tmp_path / "docs.jsonl"), "--out", str(tmp_path / "c.jsonl")]) == 0
    assert main(["generate", "--in-path", str(tmp_path / "c.jsonl"), "--out", str(records_path)]) == 0

    from training_data_bot.io import load_records

    first_id = load_records(str(records_path))[0].record_id

    store = ReviewStore(tmp_path / "reviews.jsonl")
    store.append(ReviewAction(record_id=first_id, action="accept", reviewer="ada", comment="grounded"))
    store.append(ReviewAction(record_id=first_id, action="reject", reviewer="bob", comment="weak evidence"))

    assert main(["apply-review", "--in-path", str(records_path), "--review-log", str(tmp_path / "reviews.jsonl")]) == 0
    out = capsys.readouterr().out
    assert "coverage" in out and "disagreement" in out

    restored = load_records(str(records_path))
    target = next(r for r in restored if r.record_id == first_id)
    assert target.review["status"] == "rejected"  # latest verdict wins
    assert target.review["reviewer"] == "bob"
    others = [r for r in restored if r.record_id != first_id]
    assert all(r.review["status"] == "unreviewed" for r in others)


def test_verify_command_detects_drift(tmp_path, capsys):
    from training_data_bot.cli import main
    from training_data_bot.lineage import build_manifest, write_manifest
    from training_data_bot.io import load_records

    records_path = tmp_path / "records.jsonl"
    assert main(["ingest", str(CORPUS), "--out", str(tmp_path / "docs.jsonl")]) == 0
    assert main(["clean", "--in-path", str(tmp_path / "docs.jsonl"), "--out", str(tmp_path / "c.jsonl")]) == 0
    assert main(["generate", "--in-path", str(tmp_path / "c.jsonl"), "--out", str(records_path)]) == 0
    records = load_records(str(records_path))
    manifest = build_manifest(records, version="1.0.0")
    manifest_path = write_manifest(manifest, tmp_path / "manifest.json")

    assert main(["verify", "--in-path", str(records_path), "--manifest", str(manifest_path)]) == 0
    assert "verified" in capsys.readouterr().out

    # drift the records: the verify command must fail with named mismatches
    altered = load_records(str(records_path))[:-1]
    from training_data_bot.io import save_records

    save_records(altered, str(records_path))
    assert main(["verify", "--in-path", str(records_path), "--manifest", str(manifest_path)]) == 1
    out = capsys.readouterr().out
    assert "MISMATCHES" in out and "record count" in out


def test_overlap_command_reports_flags(tmp_path, capsys):
    from training_data_bot.cli import main

    docs = tmp_path / "docs.jsonl"
    records = tmp_path / "records.jsonl"
    assert main(["ingest", str(CORPUS), "--out", str(docs)]) == 0
    assert main(["clean", "--in-path", str(docs), "--out", str(tmp_path / "c.jsonl")]) == 0
    assert main(["generate", "--in-path", str(tmp_path / "c.jsonl"), "--out", str(records)]) == 0

    out = tmp_path / "overlap.json"
    assert main(["overlap", "--in-path", str(records), "--reference", str(records), "--out", str(out)]) == 0
    assert "flagged" in capsys.readouterr().out
    import json as json_module

    summary = json_module.loads(out.read_text(encoding="utf-8"))
    assert summary["records"] == summary["flagged"]  # self-comparison flags everything
    assert "never certifies cleanliness" in summary["note"]
