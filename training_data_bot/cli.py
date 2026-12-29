"""Command-line interface.

Every command is a thin, testable wrapper over the pipeline stages — the CLI
contains no pipeline logic of its own. Intermediate artifacts are the
self-describing JSONL files from :mod:`training_data_bot.io`, so any stage's
output can be inspected, re-run or audited independently.

Commands: ingest, clean, generate, evaluate, deduplicate, split, export,
inspect, manifest, quickstart.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Sequence

from . import __version__
from .core.pipeline import PipelineReport, PipelineRunner
from .core.structured_log import StructuredLogger
from .deduplication import ExactDedupStage, NearDuplicateDedupStage
from .evaluation.quality import QualityPolicy, QualityStage, dataset_quality_report
from .exporters import ExportBundle, write_hf_dataset
from .generation import GenerationStage
from .io import load_documents, load_records, save_documents, save_records
from .lineage import build_manifest, compute_dataset_version, render_dataset_card, write_manifest
from .preprocessing import CleanStage, CleaningPolicy
from .sources.ingest import IngestStage
from .splitting import SplitPolicy, SplitStage, audit_cross_split


def _write_json(data, path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    return target


def _report_dict(report: PipelineReport) -> dict:
    return report.to_dict()


# ------------------------------------------------------------------ commands
def cmd_ingest(args) -> int:
    stage = IngestStage(source_permissions=_parse_permissions(args.source_permissions))
    result = stage.run(args.sources, context=None)
    save_documents(result.kept, args.out)
    _write_json(_ledger_summary(result.removed), Path(args.out).with_suffix(".ledger.json"))
    print(f"ingested {len(result.kept)} documents -> {args.out} ({len(result.removed)} removals)")
    return 0


def _parse_permissions(pairs: Optional[List[str]]):
    from .core.provenance import SourcePermissions

    if not pairs:
        return None
    mapping = {}
    for pair in pairs:
        pattern, _, license_value = pair.partition("=")
        mapping[pattern] = SourcePermissions(license=license_value or "unknown")
    return mapping


def cmd_clean(args) -> int:
    documents = load_documents(args.in_path)
    policy = CleaningPolicy(
        min_chars=args.min_chars,
        min_words=args.min_words,
        allowed_languages=set(args.allowed_language) if args.allowed_language else None,
    )
    result = CleanStage(policy).run(documents, context=None)
    save_documents(result.kept, args.out)
    _write_json(result.stats, Path(args.out).with_suffix(".stats.json"))
    print(f"cleaned {len(result.kept)}/{len(documents)} documents -> {args.out}")
    return 0


def cmd_generate(args) -> int:
    documents = load_documents(args.in_path)
    result = GenerationStage(max_examples_per_doc=args.max_per_doc).run(documents, context=None)
    save_records(result.kept, args.out)
    _write_json(result.stats, Path(args.out).with_suffix(".stats.json"))
    print(f"generated {len(result.kept)} records -> {args.out}")
    return 0


def cmd_evaluate(args) -> int:
    records = load_records(args.in_path)
    result = QualityStage(filter_fails=args.filter).run(records, context=None)
    if args.filter:
        save_records(result.kept, args.out)
    else:
        args.out = args.in_path
    report = dataset_quality_report(result.kept)
    _write_json(report, args.report)
    print(f"evaluated {len(result.kept)} records (report -> {args.report})")
    return 0


def cmd_deduplicate(args) -> int:
    documents = load_documents(args.in_path)
    runner = PipelineRunner([ExactDedupStage(), NearDuplicateDedupStage(threshold=args.threshold)])
    kept, report = runner.execute(documents)
    save_documents(kept, args.out)
    _write_json(_report_dict(report), Path(args.out).with_suffix(".report.json"))
    print(f"deduplicated {len(kept)}/{len(documents)} documents -> {args.out}")
    return 0


def cmd_split(args) -> int:
    records = load_records(args.in_path)
    policy = SplitPolicy(train=args.train, validation=args.validation, test=args.test, seed=args.seed)
    result = SplitStage(policy).run(records, context=None)
    save_records(result.kept, args.in_path)
    splits = {"train": [], "validation": [], "test": []}
    for record in result.kept:
        splits[record.split].append(record)
    audit = audit_cross_split(splits)
    _write_json({"counts": result.stats["counts"], "audit": audit}, Path(args.in_path).with_suffix(".split.json"))
    print(f"assigned splits: {result.stats['counts']} (audit clean: {audit['clean']})")
    return 0


def cmd_export(args) -> int:
    records = load_records(args.in_path)
    results = ExportBundle(writer=args.writer).export_all(records, args.out_dir)
    for result in results:
        skipped = f" ({len(result.skipped)} skipped)" if result.skipped else ""
        print(f"exported {result.written} {result.dataset_type} records -> {result.path}{skipped}")
    return 0 if results else 1


def cmd_inspect(args) -> int:
    records = load_records(args.in_path)
    families: dict = {}
    languages: dict = {}
    splits: dict = {}
    review: dict = {}
    for record in records:
        families[record.task_family] = families.get(record.task_family, 0) + 1
        language = record.language or "unknown"
        languages[language] = languages.get(language, 0) + 1
        split = record.split or "unassigned"
        splits[split] = splits.get(split, 0) + 1
        status = (record.review or {}).get("status", "unreviewed")
        review[status] = review.get(status, 0) + 1
    print(json.dumps({
        "records": len(records),
        "by_task_family": families,
        "by_language": languages,
        "by_split": splits,
        "by_review_status": review,
    }, indent=2, ensure_ascii=False))
    if args.json:
        _write_json({
            "records": len(records), "by_task_family": families, "by_language": languages,
            "by_split": splits, "by_review_status": review,
        }, args.json)
    return 0


def cmd_manifest(args) -> int:
    records = load_records(args.in_path)
    version = compute_dataset_version(records)
    quality = dataset_quality_report(records)
    manifest = build_manifest(
        records,
        version=version.version,
        quality_report={"dimensions": quality["dimensions"], "duplicate_share": quality["duplicate_share"]},
        split_seed=args.seed,
        known_limitations=quality["limitations"],
    )
    write_manifest(manifest, args.out)
    card_path = Path(args.out).with_name("DATASET_CARD.md")
    card_path.write_text(render_dataset_card(manifest, name=Path(args.out).stem), encoding="utf-8")
    print(f"manifest -> {args.out}\ncard -> {card_path}\nversion {version.version} (content {version.content_hash[:12]})")
    return 0


def cmd_verify(args) -> int:
    """Verify a records file against its manifest (release integrity check)."""
    from .lineage import verify_records_file

    result = verify_records_file(args.in_path, args.manifest)
    if result["verified"]:
        print(f"verified: {len(load_records(args.in_path))} records match manifest version {result['dataset_version']}")
        return 0
    print("MISMATCHES FOUND:")
    for mismatch in result["mismatches"]:
        print(f"  - {mismatch}")
    return 1


def cmd_overlap(args) -> int:
    """Measure 8-gram overlap of records against a reference file.

    Flagged n-grams are evidence of verbatim sharing, not proof of
    contamination; partial checks never certify cleanliness.
    """
    from .deduplication import detect_overlap

    records = load_records(args.in_path)
    reference_docs = load_records(args.reference)

    def texts_of(items):
        out = []
        for item in items:
            parts = [
                getattr(item, field, None) or ""
                for field in ("text", "prompt", "completion", "instruction", "input_text", "output_text", "chosen", "rejected")
            ]
            parts.extend(message.content or "" for message in (item.messages or []))
            out.append(" ".join(parts))
        return out

    report = detect_overlap(texts_of(records), texts_of(reference_docs), n=args.ngram)
    summary = {
        "records": report["documents_a"],
        "flagged": report["documents_flagged"],
        "flag_ratio": report["flag_ratio"],
        "gram_overlap": report["gram_overlap"],
        "note": "n-gram flags are evidence of verbatim sharing, not proof of contamination; a clean result here never certifies cleanliness against paraphrase",
    }
    _write_json(summary, args.out)
    print(f"overlap check -> {args.out}: {summary['flagged']}/{summary['records']} records flagged (gram overlap {summary['gram_overlap']})")
    return 0


def cmd_apply_review(args) -> int:
    """Apply a review log (JSONL) to a records file, in place.

    Verdicts are stamped onto their records; coverage is reported; records
    that were never reviewed keep status unreviewed — nothing is invented.
    """
    from .annotation import ReviewAction, ReviewStore

    records = load_records(args.in_path)
    store = ReviewStore(args.review_log)
    store.apply_to_records(records)

    save_records(records, args.in_path)
    summary = store.summary()
    reviewed = len({action.record_id for action in store.all_actions()})
    coverage = round(reviewed / len(records), 4) if records else 0.0
    print(
        f"applied {summary['total_actions']} review actions over {reviewed} records "
        f"(coverage {coverage:.0%}); {len(summary['disagreements'])} disagreements surfaced"
    )
    if summary["disagreements"]:
        for disagreement in summary["disagreements"][:5]:
            print(f"  disagreement on {disagreement['record_id']}: {disagreement['verdicts_by_reviewer']}")
    return 0


def cmd_quickstart(args) -> int:
    """The no-cost, offline, 13-step quickstart: synthetic corpus to release artifacts."""
    out_dir = Path(args.out_dir)
    corpus = Path(__file__).resolve().parents[1] / "datasets" / "synthetic" / "cleaning"

    with StructuredLogger(sink=out_dir / "run.jsonl", mirror=False) as logger:
        runner = PipelineRunner(
            [
                IngestStage(),
                CleanStage(),
                ExactDedupStage(),
                NearDuplicateDedupStage(),
                GenerationStage(max_examples_per_doc=12),
                QualityStage(),
                SplitStage(),
            ],
            logger=logger,
        )
        documents, report = runner.execute([str(corpus)], context=None)

    records = documents  # after SplitStage the stream holds records
    save_records(records, out_dir / "records.jsonl")
    _write_json(_report_dict(report), out_dir / "pipeline_report.json")

    quality = dataset_quality_report(records)
    _write_json(quality, out_dir / "quality_report.json")

    splits = {"train": [], "validation": [], "test": []}
    for record in records:
        splits[record.split].append(record)
    audit = audit_cross_split(splits)
    _write_json(audit, out_dir / "split_audit.json")

    results = ExportBundle().export_all(records, out_dir / "exports")
    hf_manifest = write_hf_dataset(records, out_dir / "hf_dataset", name="training_data_bot_quickstart")

    version = compute_dataset_version(records)
    manifest = build_manifest(
        records,
        version=version.version,
        sources=[{"source_id": str(path), "license": "mit"} for path in sorted(corpus.glob("*.txt"))],
        filtering_methods=["exact dedup", "minhash near-dedup (threshold 0.8)", "deterministic quality policy"],
        split_seed=0,
        quality_report={"dimensions": quality["dimensions"], "duplicate_share": quality["duplicate_share"]},
        dedup_report={"removals_by_reason": report.removals_by_reason()},
        known_limitations=quality["limitations"],
        reproduction={"command": "training-data-bot quickstart --out-dir runs/quickstart"},
    )
    write_manifest(manifest, out_dir / "manifest.json")
    (out_dir / "DATASET_CARD.md").write_text(render_dataset_card(manifest, name="quickstart"), encoding="utf-8")

    from .governance import export_approval

    approval = export_approval(records, override_reason="quickstart demonstration on synthetic MIT-licensed fixtures", override_by="quickstart")
    _write_json(approval, out_dir / "export_approval.json")

    print(f"quickstart complete -> {out_dir}")
    print(f"  records: {len(records)} | export files: {len(results)} | split audit clean: {audit['clean']}")
    print(f"  approval: {approval['basis']} | version: {version.version}")
    return 0


# ------------------------------------------------------------------ wiring
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="training-data-bot",
        description="Document-to-dataset pipeline for LLM training data (deterministic, offline by default).",
    )
    parser.add_argument("--version", action="version", version=f"training-data-bot {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="read sources (files/directories/URLs) into pipeline documents")
    p.add_argument("sources", nargs="+")
    p.add_argument("--out", default="output/documents.jsonl")
    p.add_argument("--source-permissions", nargs="*", help="pattern=license pairs, e.g. 'docs/*.txt=mit'")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("clean", help="normalize and filter documents")
    p.add_argument("--in-path", dest="in_path", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--min-chars", type=int, default=50)
    p.add_argument("--min-words", type=int, default=5)
    p.add_argument("--allowed-language", nargs="*", help="opt-in language filter (default: keep all languages)")
    p.set_defaults(func=cmd_clean)

    p = sub.add_parser("generate", help="run the deterministic generator suite")
    p.add_argument("--in-path", dest="in_path", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-per-doc", type=int, default=10)
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("evaluate", help="score records on quality dimensions")
    p.add_argument("--in-path", dest="in_path", required=True)
    p.add_argument("--out", help="output for filtered records (required with --filter)")
    p.add_argument("--report", required=True)
    p.add_argument("--filter", dest="filter", action="store_true", help="drop records below thresholds (ledgered)")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("deduplicate", help="exact + near-duplicate removal over documents")
    p.add_argument("--in-path", dest="in_path", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--threshold", type=float, default=0.8)
    p.set_defaults(func=cmd_deduplicate)

    p = sub.add_parser("split", help="source-group-aware train/validation/test assignment")
    p.add_argument("--in-path", dest="in_path", required=True)
    p.add_argument("--train", type=float, default=0.8)
    p.add_argument("--validation", type=float, default=0.1)
    p.add_argument("--test", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_split)

    p = sub.add_parser("export", help="write validated trainer-format files per family")
    p.add_argument("--in-path", dest="in_path", required=True)
    p.add_argument("--out-dir", dest="out_dir", required=True)
    p.add_argument("--writer", default="jsonl", choices=["jsonl", "json", "csv", "parquet"])
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("inspect", help="print composition summary of a records file")
    p.add_argument("--in-path", dest="in_path", required=True)
    p.add_argument("--json", help="also write the summary as JSON")
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser("manifest", help="write dataset manifest + card from records")
    p.add_argument("--in-path", dest="in_path", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_manifest)

    p = sub.add_parser("quickstart", help="run the full no-cost offline pipeline on the synthetic fixtures")
    p.add_argument("--out-dir", dest="out_dir", default="runs/quickstart")
    p.set_defaults(func=cmd_quickstart)

    p = sub.add_parser("apply-review", help="stamp review-log verdicts onto a records file")
    p.add_argument("--in-path", dest="in_path", required=True)
    p.add_argument("--review-log", dest="review_log", required=True)
    p.set_defaults(func=cmd_apply_review)

    p = sub.add_parser("verify", help="verify a records file against its manifest")
    p.add_argument("--in-path", dest="in_path", required=True)
    p.add_argument("--manifest", required=True)
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("overlap", help="measure n-gram overlap against a reference records file")
    p.add_argument("--in-path", dest="in_path", required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--ngram", type=int, default=8)
    p.add_argument("--out", default="output/overlap_report.json")
    p.set_defaults(func=cmd_overlap)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except FileNotFoundError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


def _ledger_summary(removals) -> dict:
    from collections import Counter

    counts = Counter(entry.reason for entry in removals)
    return {"removals_by_reason": dict(counts), "total": len(removals)}


if __name__ == "__main__":
    sys.exit(main())
