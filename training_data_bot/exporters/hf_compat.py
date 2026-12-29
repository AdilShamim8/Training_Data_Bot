"""Hugging Face datasets interoperability.

Writes a directory layout that ``datasets.load_dataset("json", ...)`` reads
directly, with a dataset-card stub documenting provenance. Pushing to the Hub
is a deliberate non-feature: publishing is an authorized-workflow decision
(mission §15), never a library default.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ..core.records import TrainingRecord
from .exporters import ExportBundle, write_jsonl

CARD_TEMPLATE = """---
dataset_name: {name}
---

# {name}

Exported by Training Data Bot on {date}.

- Records: {records} (train {train} / validation {validation} / test {test})
- Families: {families}
- Every record carries a `meta` column with source ids, document ids,
  language, synthetic flag and generator identity.
- The MIT license covers the CODE only. The dataset's CONTENT inherits the
  licenses of its source documents (see meta.source_ids); the code license
  does not license the data.

## Loading

```python
from datasets import load_dataset
ds = load_dataset("json", data_files={data_files})
```
"""


def write_hf_dataset(
    records: Sequence[TrainingRecord],
    directory,
    name: str = "training_data_bot_export",
    splits: Optional[Sequence[str]] = ("train", "validation", "test"),
) -> Dict[str, Any]:
    """Write a JSONL-per-split layout plus a README card; returns a manifest."""
    base = Path(directory)
    base.mkdir(parents=True, exist_ok=True)

    bundle = ExportBundle(writer="jsonl")
    manifest: Dict[str, Any] = {"name": name, "files": {}, "families": []}

    for split in splits:
        split_records = [r for r in records if r.split == split]
        if not split_records:
            continue
        results = bundle.export_all(split_records, base / split)
        for result in results:
            manifest["files"].setdefault(split, []).append(result.path)
            if result.dataset_type not in manifest["families"]:
                manifest["families"].append(result.dataset_type)

    all_families = sorted({r.task_family for r in records})
    counts = {split: sum(1 for r in records if r.split == split) for split in (splits or [])}
    data_files = {
        split: [f"{name}" for name in files]  # relative names for the card snippet
        for split, files in manifest["files"].items()
    }
    card = CARD_TEMPLATE.format(
        name=name,
        date=__import__("datetime").date.today().isoformat(),
        records=len(records),
        train=counts.get("train", 0),
        validation=counts.get("validation", 0),
        test=counts.get("test", 0),
        families=", ".join(all_families),
        data_files=json.dumps(data_files, indent=2),
    )
    (base / "README.md").write_text(card, encoding="utf-8")
    (base / "export_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def smoke_load_dataset(directory):
    """Real `datasets` smoke check when the optional extra is installed.

    Returns a dict of split name → number of loaded rows, or raises
    ImportError when `datasets` is absent (the caller decides whether that is
    fatal). This is the honest end of the compatibility claim: loading with
    the actual library, not just writing files that resemble it.
    """
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise ImportError(
            "The datasets smoke check requires the optional 'hf' extra: pip install -e \".[hf]\""
        ) from error

    base = Path(directory)
    rows: Dict[str, int] = {}
    for split_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        files = sorted(str(p) for p in split_dir.glob("*.jsonl"))
        if not files:
            continue
        dataset = load_dataset("json", data_files=files, split="train")
        rows[split_dir.name] = len(dataset)
    return rows
