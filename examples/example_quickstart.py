"""The full pipeline in one call.

Runs ingest -> clean -> dedup -> generate -> evaluate -> split over the
synthetic fixtures and explains every artifact written to the output
directory.
"""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training_data_bot import TrainingDataBot

CORPUS = ROOT / "datasets" / "synthetic" / "cleaning"


def main() -> None:
    out_dir = Path(tempfile.mkdtemp(prefix="tdb_quickstart_"))
    print(f"output directory: {out_dir}\n")

    bot = TrainingDataBot()
    result = bot.run_pipeline([str(CORPUS)], out_dir)

    records = result["records"]
    families = sorted({record.task_family for record in records})
    print(f"produced {len(records)} records across families: {', '.join(families)}")
    print(f"version: {result['version']['version']} (content hash {result['version']['content_hash'][:12]})")
    print(f"split audit clean: {result['split_audit']['clean']}")
    print()

    for artifact in ("records.jsonl", "pipeline_report.json", "split_audit.json", "manifest.json", "DATASET_CARD.md"):
        target = out_dir / artifact
        print(f"  {artifact:22} {target.stat().st_size:>8,} bytes")
    print()

    reasons = result["report"].get("removals_by_reason", {})
    if reasons:
        print("removal ledger (every rejection carries measured evidence):")
        for reason, count in sorted(reasons.items()):
            print(f"  {reason}: {count}")
    else:
        print("removal ledger: empty (the fixture corpus is clean)")

    print(f"\ninspect any artifact directly — e.g.:\n  python -m json.tool {out_dir / 'split_audit.json'} | head -20")


if __name__ == "__main__":
    main()
