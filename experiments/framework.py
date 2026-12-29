"""Shared experiment conventions.

Every experiment records a results JSON containing the mission's required
fields: research question, hypothesis, dataset version, source commit,
baseline, configuration, sample size, seed, metrics, actual measurements,
statistical honesty, failure cases, limitations and the exact reproduction
command. Numbers are only ever written from measured runs — never hand-entered.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RESULTS_DIR = Path(__file__).parent / "results"


def source_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
    except Exception:
        return "unknown"


def record_result(experiment: str, runner: Callable[[], Dict[str, Any]], reproduction_command: str) -> Dict[str, Any]:
    """Execute ``runner`` and persist its measurements with full provenance."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    payload = runner()
    elapsed = time.perf_counter() - started

    payload.setdefault("experiment", experiment)
    payload["recorded_at"] = time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime())
    payload["elapsed_seconds"] = round(elapsed, 3)
    payload["source_commit"] = source_commit()
    payload["reproduction"] = reproduction_command
    payload["dataset_provenance"] = "synthetic fixture corpora under datasets/synthetic/ (original, machine-written, MIT with the repository)"

    for required in ("research_question", "hypothesis", "measurements"):
        if required not in payload:
            raise ValueError(f"experiment {experiment} is missing required field '{required}'")

    target = RESULTS_DIR / f"{experiment}.json"
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[{experiment}] recorded -> {target}")
    return payload
