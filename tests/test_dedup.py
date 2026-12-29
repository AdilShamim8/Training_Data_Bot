"""Tests for deduplication: stable hashing, MinHash, LSH, clustering, stages, overlap."""
import json
from pathlib import Path

import pytest

from training_data_bot.core.pipeline import PipelineDocument
from training_data_bot.deduplication import (
    ExactDedupStage,
    LSHIndex,
    NearDuplicateDedupStage,
    UnionFind,
    cluster_near_duplicates,
    detect_overlap,
    evaluate_exact_dedup,
    evaluate_minhash_dedup,
    estimated_jaccard,
    exact_jaccard,
    minhash_signature,
    pairs_from_groups,
    shingle_hashes,
    stable_hash64,
    word_shingles,
)

FIXTURES = Path(__file__).resolve().parents[1] / "datasets" / "synthetic" / "dedup"


def _fixture_texts():
    labels = json.loads((FIXTURES / "labels.json").read_text(encoding="utf-8"))
    texts = {
        path.stem: path.read_text(encoding="utf-8")
        for path in sorted(FIXTURES.glob("*.txt"))
    }
    return texts, labels["duplicate_groups"]


# ------------------------------------------------------------- stable hashing
def test_stable_hash_is_deterministic_and_seed_sensitive():
    assert stable_hash64("shingle") == stable_hash64("shingle")
    assert stable_hash64("shingle", seed=1) != stable_hash64("shingle", seed=0)
    assert stable_hash64("a") != stable_hash64("b")


def test_shingles_are_word_ngrams_with_fallback():
    shingles = word_shingles("one two three four five six", k=3)
    assert "one two three" in shingles
    assert len(word_shingles("tiny", k=5)) > 0  # character fallback
    assert word_shingles("", k=5) == set()


def test_minhash_signature_deterministic_and_empty_safe():
    hashes = shingle_hashes(word_shingles("some words to shingle here for the test"))
    a = minhash_signature(hashes, num_perm=64)
    b = minhash_signature(hashes, num_perm=64)
    assert a == b and len(a) == 64
    assert minhash_signature(set(), num_perm=64) != minhash_signature({1}, num_perm=64)


def test_jaccard_estimators_agree_on_the_fixture_pair():
    texts, _ = _fixture_texts()
    original = shingle_hashes(word_shingles(texts["en_pipeline"]))
    edited = shingle_hashes(word_shingles(texts["en_pipeline_edited"]))
    exact = exact_jaccard(original, edited)
    estimate = estimated_jaccard(minhash_signature(original), minhash_signature(edited))
    assert 0.5 < exact <= 1.0
    assert abs(estimate - exact) < 0.25  # MinHash is an estimator, not exact


# ------------------------------------------------------------- LSH + clustering
def test_lsh_finds_near_duplicates_and_ignores_distinct_texts():
    texts, _ = _fixture_texts()
    index = LSHIndex(num_perm=128, num_bands=16)
    for name in ("en_pipeline", "en_pipeline_edited", "en_governance", "bn_pipeline"):
        index.add(name, minhash_signature(shingle_hashes(word_shingles(texts[name]))))
    pairs = index.candidate_pairs()
    assert ("en_pipeline", "en_pipeline_edited") in pairs
    for unrelated in ("en_governance", "bn_pipeline"):
        assert tuple(sorted(("en_pipeline", unrelated))) not in pairs


def test_lsh_validates_configuration():
    with pytest.raises(ValueError):
        LSHIndex(num_perm=100, num_bands=16)  # not divisible


def test_union_find_clusters_with_deterministic_roots():
    uf = UnionFind()
    uf.union("b", "c")
    uf.union("a", "b")
    uf.add("d")
    clusters = uf.clusters()
    assert sorted(clusters) == ["a", "d"]
    assert sorted(clusters["a"]) == ["a", "b", "c"]


def test_clustering_requires_measured_similarity_not_just_band_collision():
    pairs = {("x", "y")}
    clusters = cluster_near_duplicates(pairs, lambda a, b: 0.10, threshold=0.8)
    assert clusters == {}  # a band collision alone must not merge documents


# ------------------------------------------------------------- stages
def _doc(content, name):
    return PipelineDocument.from_text(content, name)


def test_exact_dedup_stage_keeps_first_and_ledgers_the_rest():
    stage = ExactDedupStage()
    first = _doc("same content", "a.txt")
    first.metadata["cleaned_hash"] = "h1"
    duplicate = _doc("same content", "b.txt")
    duplicate.metadata["cleaned_hash"] = "h1"
    unique = _doc("other content", "c.txt")
    unique.metadata["cleaned_hash"] = "h2"

    result = stage.run([first, duplicate, unique], context=None)
    assert len(result.kept) == 2
    assert result.removed[0].reason == "exact_duplicate"
    assert result.removed[0].evidence["kept_by"] == first.item_key
    kept_ids = {d.metadata["exact_group"] for d in result.kept}
    assert kept_ids == {first.item_key, unique.item_key}


def test_near_duplicate_stage_on_labeled_fixture_corpus():
    texts, groups = _fixture_texts()
    documents = [_doc(texts[stem], f"{stem}.txt") for stem in sorted(texts)]
    id_to_stem = {d.item_key: d.provenance.source_location.removesuffix(".txt") for d in documents}

    result = NearDuplicateDedupStage(threshold=0.8).run(documents, context=None)
    kept_stems = {d.provenance.source_location.removesuffix(".txt") for d in result.kept}
    removed_stems = {id_to_stem[e.item_id] for e in result.removed}

    # 8 fixtures: 3 duplicates (1 exact + 2 near) removed, 5 kept
    assert len(result.kept) == 5
    assert len(result.removed) == 3
    # representative policy: first in input order wins
    assert "en_pipeline_copy" in removed_stems and "en_pipeline" in kept_stems
    assert "en_pipeline_edited" in removed_stems
    assert "bn_pipeline_edited" in removed_stems
    # evidence carries the measured similarity
    kept_ids = {d.item_key for d in result.kept}
    for entry in result.removed:
        assert entry.reason == "near_duplicate"
        assert entry.evidence["jaccard"] >= entry.evidence["threshold"]
        assert entry.evidence["kept_by"] in kept_ids
    # survivors carry their cluster for group-aware splitting
    assert all("duplicate_cluster" in d.metadata for d in result.kept)
    assert documents[0].metadata.get("duplicate_cluster") is None  # metadata not mutated in place


# ------------------------------------------------------------- overlap detection
def test_detect_overlap_flags_shared_ngrams_only():
    reference = ["the model was evaluated on held out data with strict separation"]
    overlapping = ["we reuse the sentence: the model was evaluated on held out data with strict separation today"]
    disjoint = ["nothing here matches the reference vocabulary at all whatsoever"]

    report = detect_overlap(overlapping + disjoint, reference, n=8)
    assert report["documents_flagged"] == 1
    assert report["per_document"][0]["flagged"] is True
    assert report["per_document"][1]["flagged"] is False
    assert 0 < report["gram_overlap"] < 1


# ------------------------------------------------------------- evaluation harness
def test_evaluation_harness_measures_exact_vs_minhash_on_labels():
    texts, groups = _fixture_texts()
    exact = evaluate_exact_dedup(texts, groups)
    approx = evaluate_minhash_dedup(texts, groups, threshold=0.8)

    # exact hashing finds the byte-identical pair but misses both near-dup pairs
    assert exact["precision"] == 1.0
    assert exact["recall"] < 1.0

    # minhash finds all labeled groups with no false pairs on this corpus
    assert approx["precision"] == 1.0
    assert approx["recall"] == 1.0
    assert approx["elapsed_ms"] >= 0

    # ground truth arithmetic: 4 labeled pairs total
    # (the copy↔edited transitive pair was initially missing from the labels
    #  and the harness itself surfaced it — recorded in labels.json notes)
    assert len(pairs_from_groups(groups)) == 4
