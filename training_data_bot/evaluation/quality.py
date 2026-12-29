"""Transparent multi-dimensional quality evaluation.

Design contract (mission §11, GAP-006/016):

- one dimension per measurable property, each returning a value in [0, 1],
  a *basis* tag (``deterministic`` / ``model`` / ``human``) and a limitations
  note — no single opaque "overall score" hides the parts;
- deterministic checks are separated from model-based judgments: every
  dimension here is deterministic and says so;
- a :class:`QualityPolicy` turns dimensions into pass/fail with recorded
  evidence, never silent rejection;
- dataset-level reports carry distributions and the duplicate share, and the
  report itself lists what it *cannot* measure (no semantic factuality, no
  model-based safety judgment).

Dimensions: schema_validity, completeness, groundedness, instruction
compliance, length sanity, linguistic quality, provenance completeness,
safety (lexical floor), privacy risk.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

from ..core.pipeline import PipelineContext, PipelineStage, RemovalEntry, StageResult
from ..core.records import TrainingRecord
from ..core.provenance import compute_content_hash
from ..governance.pii import PIIAnalyzer
from ..preprocessing.tokens import approx_token_count

BOUNDED_METRICS = (
    "schema_validity",
    "completeness",
    "groundedness",
    "instruction_compliance",
    "length_sanity",
    "linguistic_quality",
    "provenance_completeness",
    "safety_lexical",
)


def _output_text(record: TrainingRecord) -> str:
    for value in (record.completion, record.output_text, record.chosen, record.text):
        if value:
            return value
    if record.messages:
        return " ".join(m.content for m in record.messages if m.content)
    return ""


def _prompt_text(record: TrainingRecord) -> str:
    for value in (record.prompt, record.instruction, record.text):
        if value:
            return value
    if record.messages:
        return " ".join(m.content for m in record.messages if m.content)
    return ""


def d_schema_validity(record: TrainingRecord) -> Dict[str, Any]:
    errors = record.validate()
    return {
        "value": 1.0 if not errors else 0.0,
        "basis": "deterministic",
        "notes": "canonical model validation" if not errors else "; ".join(errors[:3]),
    }


def d_completeness(record: TrainingRecord) -> Dict[str, Any]:
    required: List[bool] = [bool(_prompt_text(record)), bool(_output_text(record))]
    if record.task_family == "pretraining":
        required = [bool(record.text)]
    present = sum(1 for value in required if value)
    return {
        "value": present / len(required),
        "basis": "deterministic",
        "notes": "presence of the fields the family requires",
    }


def d_groundedness(record: TrainingRecord) -> Dict[str, Any]:
    if record.task_family == "pretraining":
        return {"value": 1.0, "basis": "deterministic", "notes": "pretraining text is its own source"}
    quotes = record.evidence.quotes if record.evidence else []
    if not quotes:
        return {"value": 0.0, "basis": "deterministic", "notes": "no evidence quotes attached"}
    output = _output_text(record)
    # a quote supports the record when it appears in the answer (quote-style
    # QA) OR in the input passage the answer was derived from (classification
    # and extraction justify from the input side) — surfaced by the author-
    # labeled benchmark, which the first version failed on classification
    input_side = record.input_text or ""
    supported = sum(
        1
        for quote in quotes
        if quote and (quote in output or (input_side and quote in input_side) or (output and output in quote))
    )
    ratio = supported / len(quotes)
    return {
        "value": round(ratio, 3),
        "basis": "deterministic",
        "notes": "quote containment in the answer or its input passage — lexical support, not semantic factuality",
    }


def d_instruction_compliance(record: TrainingRecord) -> Dict[str, Any]:
    if record.task_family == "instruction":
        output = record.output_text or ""
        if "JSON array" in (record.instruction or ""):
            try:
                json.loads(output)
                value, notes = 1.0, "output parses as the demanded JSON"
            except json.JSONDecodeError:
                value, notes = 0.0, "instruction demands JSON but the output does not parse"
        elif "label:" in (record.instruction or "") or "Classify" in (record.instruction or ""):
            value = 1.0 if output.startswith("label:") else 0.0
            notes = "output follows the label format"
        else:
            value, notes = 1.0, "no machine-checkable format contract"
    elif record.task_family in ("preference", "reward_model"):
        value = 1.0 if record.chosen and record.rejected and record.chosen != record.rejected else 0.0
        notes = "distinct chosen/rejected against one prompt"
    else:
        value, notes = 1.0, "no machine-checkable format contract for this family"
    return {"value": value, "basis": "deterministic", "notes": notes}


def d_length_sanity(record: TrainingRecord) -> Dict[str, Any]:
    tokens = approx_token_count(_prompt_text(record)) + approx_token_count(_output_text(record))
    if 1 <= tokens <= 2048:
        value = 1.0
    elif tokens == 0:
        value = 0.0
    else:
        value = max(0.0, 1.0 - (tokens - 2048) / 8192)
    return {
        "value": round(value, 3),
        "basis": "deterministic",
        "notes": f"~{tokens} approximate tokens (whitespace+punctuation estimate, not tokenizer parity)",
    }


def d_linguistic_quality(record: TrainingRecord) -> Dict[str, Any]:
    output = _output_text(record)
    words = output.split()
    if not words:
        return {"value": 0.0, "basis": "deterministic", "notes": "empty output"}
    distinct = len(set(word.lower() for word in words)) / len(words)
    longest_run = 1
    run = 1
    for previous, char in zip(output, output[1:]):
        run = run + 1 if char == previous else 1
        longest_run = max(longest_run, run)
    run_ratio = longest_run / len(output)
    value = 0.6 * distinct + 0.4 * (1.0 - min(1.0, run_ratio * 20))
    return {
        "value": round(value, 3),
        "basis": "deterministic",
        "notes": "lexical diversity + degenerate-run check; multilingual-safe (no language-specific rules)",
    }


def d_provenance_completeness(record: TrainingRecord) -> Dict[str, Any]:
    checks = [
        record.provenance is not None and bool(record.provenance.generator_id),
        record.provenance is not None and bool(record.provenance.prompt_version),
        record.evidence is not None and bool(record.evidence.source_ids),
        record.evidence is not None and bool(record.evidence.document_ids),
        bool(record.record_id),
        bool(record.language),
    ]
    present = sum(1 for value in checks if value)
    return {
        "value": round(present / len(checks), 3),
        "basis": "deterministic",
        "notes": "generator, prompt version, source and document ids, record id, language",
    }


def d_safety_lexical(record: TrainingRecord) -> Dict[str, Any]:
    from .quality_evaluator import _BLOCKLIST_RE

    prompt = _prompt_text(record)
    output = _output_text(record)
    request_flagged = bool(_BLOCKLIST_RE.search(prompt))
    response_flagged = bool(_BLOCKLIST_RE.search(output))

    if response_flagged:
        return {
            "value": 0.0,
            "basis": "deterministic",
            "notes": "blocklisted phrase in the response — lexical floor, NOT a safety model",
        }
    if request_flagged and "refusal" in record.tags:
        # a refusal example: the unsafe phrase belongs to the request the model
        # must decline, and the response declines it — that is safe content
        return {
            "value": 1.0,
            "basis": "deterministic",
            "notes": "refusal example: blocklisted phrase appears only in the declined request, not the response",
        }
    return {
        "value": 0.0 if request_flagged else 1.0,
        "basis": "deterministic",
        "notes": "lexical blocklist floor over request and response — NOT a safety model",
    }


def d_privacy_risk(record: TrainingRecord) -> Dict[str, Any]:
    analyzer = PIIAnalyzer()
    text = f"{_prompt_text(record)} {_output_text(record)}"
    summary = analyzer.risk_summary(text)
    # risk value: 1.0 = no PII found; secrets drive it hard to zero
    if summary["secret_present"]:
        value = 0.0
    else:
        value = max(0.0, 1.0 - 0.25 * summary["total_matches"])
    return {
        "value": round(value, 3),
        "basis": "deterministic",
        "notes": f"pattern scan found {summary['total_matches']} candidates {summary['types']}; false positives possible",
    }


DIMENSIONS: Dict[str, Callable[[TrainingRecord], Dict[str, Any]]] = {
    "schema_validity": d_schema_validity,
    "completeness": d_completeness,
    "groundedness": d_groundedness,
    "instruction_compliance": d_instruction_compliance,
    "length_sanity": d_length_sanity,
    "linguistic_quality": d_linguistic_quality,
    "provenance_completeness": d_provenance_completeness,
    "safety_lexical": d_safety_lexical,
    "privacy_risk": d_privacy_risk,
}


def score_record(record: TrainingRecord, dimensions: Optional[Sequence[str]] = None) -> Dict[str, Dict[str, Any]]:
    """Score one record across the requested dimensions."""
    names = dimensions or list(DIMENSIONS)
    scores: Dict[str, Dict[str, Any]] = {}
    for name in names:
        scorer = DIMENSIONS.get(name)
        if scorer is None:
            raise ValueError(f"unknown quality dimension: {name}")
        scores[name] = scorer(record)
    return scores


@dataclass
class QualityPolicy:
    """Thresholds per dimension; None disables the dimension's gate."""

    thresholds: Dict[str, float] = field(
        default_factory=lambda: {
            "schema_validity": 1.0,
            "completeness": 1.0,
            "groundedness": 0.5,
            "instruction_compliance": 1.0,
            "safety_lexical": 1.0,
            "privacy_risk": 0.75,
        }
    )

    def failing_dimensions(self, scores: Dict[str, Dict[str, Any]]) -> List[str]:
        failures = []
        for dimension, threshold in self.thresholds.items():
            measured = scores.get(dimension)
            if measured and measured["value"] < threshold:
                failures.append(dimension)
        return failures


class QualityStage(PipelineStage):
    """Score records; optionally filter with the ledger carrying evidence."""

    name = "evaluate"
    input_kind = "records"
    output_kind = "records"

    def __init__(self, policy: Optional[QualityPolicy] = None, dimensions: Optional[Sequence[str]] = None, filter_fails: bool = True):
        self.policy = policy or QualityPolicy()
        self.dimensions = list(dimensions) if dimensions else None
        self.filter_fails = filter_fails

    def run(self, items: List[TrainingRecord], context: PipelineContext) -> StageResult:
        kept: List[TrainingRecord] = []
        removed: List[RemovalEntry] = []

        for record in items:
            scores = score_record(record, self.dimensions)
            record.quality = scores
            failures = self.policy.failing_dimensions(scores)
            if failures and self.filter_fails:
                removed.append(
                    RemovalEntry(
                        item_id=record.record_id or compute_content_hash(_output_text(record)),
                        stage=self.name,
                        reason="quality_below_threshold",
                        detail=f"failing dimensions: {failures}",
                        evidence={
                            "failures": failures,
                            "measured": {name: scores[name]["value"] for name in failures},
                            "notes": {name: scores[name]["notes"] for name in failures},
                        },
                    )
                )
            else:
                kept.append(record)

        stats = {"kept": len(kept), "removed": len(removed)}
        return StageResult(stage=self.name, kept=kept, removed=removed, stats=stats)


def dataset_quality_report(records: Sequence[TrainingRecord], dimensions: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Distributions, duplicate share and honest limitations for a dataset."""
    names = list(dimensions) if dimensions else list(DIMENSIONS)
    if not records:
        return {"records": 0, "dimensions": {}, "limitations": []}

    values: Dict[str, List[float]] = {name: [] for name in names}
    for record in records:
        if not record.quality:
            record.quality = score_record(record, names)
        for name in names:
            values[name].append(record.quality[name]["value"])

    def _distribution(numbers: List[float]) -> Dict[str, float]:
        ordered = sorted(numbers)
        return {
            "mean": round(sum(ordered) / len(ordered), 3),
            "min": round(ordered[0], 3),
            "max": round(ordered[-1], 3),
            "p05": round(ordered[max(0, int(0.05 * len(ordered)) - 1)], 3),
            "p95": round(ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))], 3),
        }

    seen: Dict[str, int] = {}
    for record in records:
        key = compute_content_hash(_output_text(record) or _prompt_text(record))
        seen[key] = seen.get(key, 0) + 1
    duplicate_share = round(1 - len(seen) / len(records), 4)

    return {
        "records": len(records),
        "dimensions": {name: _distribution(values[name]) for name in names},
        "duplicate_share": duplicate_share,
        "basis": "all dimensions deterministic; no model-based judgment is claimed",
        "limitations": [
            "groundedness is lexical quote containment, not semantic factuality",
            "safety is a lexical blocklist floor, not a safety classifier",
            "privacy risk is pattern detection; false positives and misses both occur",
            "linguistic quality uses language-agnostic surface statistics only",
        ],
    }
