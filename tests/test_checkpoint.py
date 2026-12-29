"""Tests for checkpointing: atomic markers, resume and duplicate-safe reruns."""
import pytest

from training_data_bot.core.checkpoint import (
    CheckpointStore,
    CheckpointedStage,
    deserialize_item,
    serialize_item,
)
from training_data_bot.core.pipeline import PipelineDocument, PipelineStage, StageResult


class CountingStage(PipelineStage):
    """Counts invocations so tests can prove what was recomputed."""

    name = "counting"
    input_kind = "documents"
    output_kind = "documents"

    def __init__(self):
        self.calls = 0

    def run(self, items, context):
        self.calls += 1
        kept = []
        for item in items:
            item.metadata.setdefault("touched_by", []).append(self.calls)
            kept.append(item)
        return StageResult(stage=self.name, kept=kept, stats={"batch": len(items)})


class DropEmptyStage(PipelineStage):
    name = "drop_empty"
    input_kind = "documents"
    output_kind = "documents"

    def __init__(self):
        self.calls = 0

    def run(self, items, context):
        self.calls += 1
        from training_data_bot.core.pipeline import RemovalEntry

        kept, removed = [], []
        for item in items:
            if not item.content.strip():
                removed.append(RemovalEntry(item_id=item.item_key, stage=self.name, reason="empty_document", detail="blank", evidence={}))
            else:
                kept.append(item)
        return StageResult(stage=self.name, kept=kept, removed=removed)


def _doc(content, name="src.txt"):
    return PipelineDocument.from_text(content, name)


def test_store_round_trip_and_atomicity(tmp_path):
    store = CheckpointStore(tmp_path / "ckpt")
    assert not store.is_complete("gen", "k1")
    store.mark_complete("gen", "k1", {"outputs": [], "removed": []})
    assert store.is_complete("gen", "k1")
    assert store.load_payload("gen", "k1") == {"outputs": [], "removed": []}
    assert store.load_payload("gen", "missing") is None
    assert store.count() == 1
    assert not list((tmp_path / "ckpt").glob("*.tmp"))  # no temp residue


def test_corrupt_marker_means_recompute(tmp_path):
    store = CheckpointStore(tmp_path / "ckpt")
    store.mark_complete("gen", "k1", {"outputs": []})
    path = next((tmp_path / "ckpt").glob("*.json"))
    path.write_text("{not json", encoding="utf-8")
    assert store.load_payload("gen", "k1") is None


def test_rerun_is_fully_cached_and_duplicate_safe(tmp_path):
    inner = CountingStage()
    stage = CheckpointedStage(inner, CheckpointStore(tmp_path / "ckpt"))
    docs = [_doc("alpha"), _doc("beta")]

    first = stage.run(docs, context=None)
    assert first.stats == {"cache_hits": 0, "computed": 2, "uncached": 0}
    assert inner.calls == 2  # per-item execution
    assert len(first.kept) == 2

    second = stage.run(docs, context=None)
    assert second.stats["cache_hits"] == 2 and second.stats["computed"] == 0
    assert inner.calls == 2  # nothing recomputed
    assert [d.content for d in second.kept] == ["alpha", "beta"]


def test_resume_only_computes_new_items(tmp_path):
    inner = CountingStage()
    stage = CheckpointedStage(inner, CheckpointStore(tmp_path / "ckpt"))

    stage.run([_doc("alpha")], context=None)
    resumed = stage.run([_doc("alpha"), _doc("gamma")], context=None)
    assert resumed.stats["cache_hits"] == 1 and resumed.stats["computed"] == 1
    assert inner.calls == 2
    contents = sorted(d.content for d in resumed.kept)
    assert contents == ["alpha", "gamma"]


def test_cached_removals_replay_into_ledger(tmp_path):
    inner = DropEmptyStage()
    store = CheckpointStore(tmp_path / "ckpt")
    stage = CheckpointedStage(inner, store)

    first = stage.run([_doc("real"), _doc("   ")], context=None)
    assert first.removed[0].reason == "empty_document"
    assert len(first.kept) == 1

    second = stage.run([_doc("real"), _doc("   ")], context=None)
    assert second.stats["cache_hits"] == 2
    assert len(second.removed) == 1 and second.removed[0].reason == "empty_document"
    assert len(second.kept) == 1


def test_item_serialization_round_trip():
    doc = _doc("content", "s.txt")
    restored = deserialize_item(serialize_item(doc))
    assert isinstance(restored, PipelineDocument)
    assert restored.provenance.document_id == doc.provenance.document_id
    assert restored.content == "content"
