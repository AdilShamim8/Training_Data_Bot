"""Tests for the ingestion stage: expansion, ledgering and permissions."""
import pytest

from training_data_bot.core.pipeline import PipelineRunner
from training_data_bot.core.provenance import SourcePermissions
from training_data_bot.sources.directory import walk_directory
from training_data_bot.sources.ingest import IngestStage


class KeepAllDocuments:
    name = "passthrough"
    input_kind = "documents"
    output_kind = "documents"

    def run(self, items, context):
        from training_data_bot.core.pipeline import StageResult

        return StageResult(stage=self.name, kept=list(items), stats={"count": len(items)})


def _write_corpus(tmp_path):
    (tmp_path / "a.txt").write_text("first document", encoding="utf-8")
    (tmp_path / "b.md").write_text("# Second\n\nbody", encoding="utf-8")
    (tmp_path / "broken.zip").write_bytes(b"not really a zip")
    (tmp_path / "empty.txt").write_text("", encoding="utf-8")
    return tmp_path


def test_ingest_expands_directories_and_ledgers_failures(tmp_path):
    corpus = _write_corpus(tmp_path)
    stage = IngestStage()
    result = stage.run([str(corpus)], context=None)

    assert result.stats["sources"] == 4
    assert result.stats["documents"] == 3  # zip fails, empty.txt still ingests (clean stage's job)
    reasons = {entry.reason for entry in result.removed}
    assert reasons == {"load_failed"}
    assert all(entry.evidence.get("error_type") for entry in result.removed)

    formats = sorted(doc.metadata.get("extraction_method", "").split(".")[0] for doc in result.kept)
    assert "TextReader" in formats and "MarkdownReader" in formats

    for document in result.kept:
        assert document.provenance.document_id.startswith("doc_")
        assert document.provenance.content_hash
        assert document.provenance.processing_history[0].stage == "ingest"


def test_duplicate_source_specs_are_ledgered(tmp_path):
    corpus = _write_corpus(tmp_path)
    stage = IngestStage()
    result = stage.run([str(corpus / "a.txt"), str(corpus / "a.txt")], context=None)
    assert len(result.kept) == 1
    assert result.removed[0].reason == "duplicate_source"


def test_permissions_attach_by_exact_and_glob_match(tmp_path):
    corpus = _write_corpus(tmp_path)
    stage = IngestStage(
        source_permissions={
            str(corpus / "a.txt"): SourcePermissions(license="mit", usage=["sft"]),
            "*.md": {"license": "cc-by-4.0", "usage": ["eval"]},
        }
    )
    result = stage.run([str(corpus)], context=None)
    by_location = {doc.provenance.source_location: doc for doc in result.kept}
    exact = by_location[str(corpus / "a.txt")]
    globbed = by_location[str(corpus / "b.md")]
    assert exact.provenance.license == "mit"
    assert exact.provenance.usage_permissions.usage == ["sft"]
    assert globbed.provenance.license == "cc-by-4.0"
    assert globbed.provenance.usage_permissions.usage == ["eval"]


def test_unknown_sources_default_to_unknown_license(tmp_path):
    (tmp_path / "x.txt").write_text("body", encoding="utf-8")
    result = IngestStage().run([str(tmp_path / "x.txt")], context=None)
    provenance = result.kept[0].provenance
    assert provenance.license == "unknown"
    assert provenance.usage_permissions.license == "unknown"


def test_directory_walker_is_deterministic_and_skips_noise(tmp_path):
    (tmp_path / "b.txt").write_text("b", encoding="utf-8")
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    (tmp_path / ".hidden.txt").write_text("hidden", encoding="utf-8")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "c.md").write_text("c", encoding="utf-8")
    cache = tmp_path / "__pycache__"
    cache.mkdir()
    (cache / "junk.txt").write_text("junk", encoding="utf-8")

    found = walk_directory(tmp_path)
    assert [p.name for p in found] == ["a.txt", "b.txt", "c.md"]
    assert found == walk_directory(tmp_path)  # stable order

    assert [p.name for p in walk_directory(tmp_path, recursive=False)] == ["a.txt", "b.txt"]

    with pytest.raises(FileNotFoundError):
        walk_directory(tmp_path / "missing")


def test_ingest_composes_with_document_stages(tmp_path):
    corpus = _write_corpus(tmp_path)

    class DropEmpty:
        name = "drop_empty"
        input_kind = "documents"
        output_kind = "documents"

        def run(self, items, context):
            from training_data_bot.core.pipeline import StageResult, RemovalEntry

            kept, removed = [], []
            for item in items:
                if not item.content.strip():
                    removed.append(RemovalEntry(item_id=item.item_key, stage=self.name, reason="empty_document", detail="blank", evidence={}))
                else:
                    kept.append(item)
            return StageResult(stage=self.name, kept=kept, removed=removed)

    runner = PipelineRunner([IngestStage(), DropEmpty()])
    outputs, report = runner.execute([str(corpus)])
    assert len(outputs) == 2
    summary = {entry["stage"]: entry for entry in report.stage_summaries}
    assert summary["ingest"]["kept"] == 3
    assert summary["drop_empty"]["kept"] == 2
    assert report.removals_by_reason() == {"load_failed": 1, "empty_document": 1}
