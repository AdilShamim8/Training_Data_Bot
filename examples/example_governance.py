"""Dataset governance end to end: versioning, manifest, card, approval gate."""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training_data_bot.core.pipeline import PipelineDocument
from training_data_bot.core.records import Evidence, GenerationProvenance, TrainingRecord
from training_data_bot.governance import export_approval
from training_data_bot.lineage import build_manifest, compute_dataset_version, render_dataset_card, write_manifest


def make_records():
    records = []
    for i in range(6):
        record = TrainingRecord(
            task_family="sft_prompt_completion",
            prompt=f"question {i}",
            completion=f"answer {i}",
            language="en",
            evidence=Evidence(document_ids=["doc_fixture"], source_ids=["fixture/corpus"]),
            provenance=GenerationProvenance(generator_id="example.v1", model_id="none", prompt_version="v1"),
        ).with_record_id()
        record.split = "train" if i < 4 else "test"
        records.append(record)
    return records


def main() -> None:
    out_dir = Path(tempfile.mkdtemp(prefix="tdb_governance_"))
    records = make_records()

    v1 = compute_dataset_version(records)
    print(f"version 1: {v1.version} (content hash {v1.content_hash[:12]})")

    # unchanged content confirms the version instead of bumping it
    confirmed = compute_dataset_version(records, previous=v1)
    print(f"re-derived : {confirmed.version} — {confirmed.note}")

    # a changed record bumps with the parent recorded
    changed_records = records[:-1] + [
        TrainingRecord(
            task_family="sft_prompt_completion",
            prompt="a different question",
            completion="a different answer",
            language="en",
            evidence=Evidence(document_ids=["doc_fixture"], source_ids=["fixture/corpus"]),
            provenance=GenerationProvenance(generator_id="example.v1", model_id="none", prompt_version="v1"),
        ).with_record_id()
    ]
    v2 = compute_dataset_version(changed_records, previous=v1)
    print(f"version 2: {v2.version} (parent {v2.parent_version})\n")

    manifest = build_manifest(
        changed_records,
        version=v2.version,
        sources=[{"source_id": "fixture/corpus", "license": "mit"}],
        known_limitations=["example-scale fixture corpus"],
    )
    manifest_path = write_manifest(manifest, out_dir / "manifest.json")
    card = render_dataset_card(manifest, name="governance example")
    (out_dir / "DATASET_CARD.md").write_text(card, encoding="utf-8")
    print(f"manifest -> {manifest_path}")
    print(f"card     -> {out_dir / 'DATASET_CARD.md'}\n")

    approval = export_approval(changed_records)
    print(f"approval without review: approved={approval['approved']} — {approval['basis']}")
    override = export_approval(changed_records, override_reason="fixture demo", override_by="author")
    print(f"approval with override : approved={override['approved']} — {override['basis']}\n")

    print("The gate forces a choice: review coverage, or an explicit recorded override.")
    print("Silent shipping is exactly what it prevents.")


if __name__ == "__main__":
    main()
