"""Deduplication pipeline stages and cross-dataset overlap detection.

- :class:`ExactDedupStage` removes documents with identical cleaned content
  (sha256), keeping the first occurrence by input order.
- :class:`NearDuplicateDedupStage` runs MinHash + LSH + verified clustering
  and keeps one representative per cluster. Cluster membership is written
  into document metadata (``duplicate_cluster``) so downstream splitting can
  keep near-duplicates together across splits.
- :func:`detect_overlap` measures n-gram overlap between two text collections
  (cross-dataset contamination checks).
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from ..core.pipeline import PipelineContext, PipelineDocument, PipelineStage, RemovalEntry, StageResult
from ..core.provenance import compute_content_hash
from .clustering import UnionFind, cluster_near_duplicates
from .lsh import LSHIndex
from .minhash import estimated_jaccard, exact_jaccard, minhash_signature, shingle_hashes, word_shingles


class ExactDedupStage(PipelineStage):
    """Remove exact duplicates on cleaned content; first occurrence wins."""

    name = "dedup_exact"
    input_kind = "documents"
    output_kind = "documents"

    def run(self, items: List[PipelineDocument], context: PipelineContext) -> StageResult:
        kept: List[PipelineDocument] = []
        removed: List[RemovalEntry] = []
        seen: Dict[str, str] = {}  # cleaned hash -> kept document id

        for document in items:
            digest = str(document.metadata.get("cleaned_hash") or compute_content_hash(document.content))
            if digest in seen:
                removed.append(
                    RemovalEntry(
                        item_id=document.item_key,
                        stage=self.name,
                        reason="exact_duplicate",
                        detail="identical cleaned content already kept in this run",
                        evidence={"content_hash": digest, "kept_by": seen[digest]},
                    )
                )
                continue
            seen[digest] = document.item_key
            metadata = dict(document.metadata)
            metadata["exact_group"] = document.item_key  # group id = the kept document
            kept.append(PipelineDocument(content=document.content, provenance=document.provenance, metadata=metadata))

        stats = {"kept": len(kept), "removed": len(removed), "unique_hashes": len(seen)}
        return StageResult(stage=self.name, kept=kept, removed=removed, stats=stats)


class NearDuplicateDedupStage(PipelineStage):
    """MinHash + LSH near-duplicate removal with verified clustering."""

    name = "dedup_near"
    input_kind = "documents"
    output_kind = "documents"

    def __init__(
        self,
        threshold: float = 0.8,
        shingle_size: int = 5,
        num_perm: int = 128,
        num_bands: int = 16,
    ):
        self.threshold = threshold
        self.shingle_size = shingle_size
        self.num_perm = num_perm
        self.num_bands = num_bands

    def run(self, items: List[PipelineDocument], context: PipelineContext) -> StageResult:
        ids = [document.item_key for document in items]
        shingle_sets: Dict[str, Set[int]] = {}
        signatures: Dict[str, List[int]] = {}
        index = LSHIndex(num_perm=self.num_perm, num_bands=self.num_bands)
        candidate_pairs: Set[Tuple[str, str]] = set()

        for document in items:
            doc_id = document.item_key
            hashes = shingle_hashes(word_shingles(document.content, k=self.shingle_size))
            signature = minhash_signature(hashes, num_perm=self.num_perm)
            shingle_sets[doc_id] = hashes
            signatures[doc_id] = signature
            for candidate in index.add(doc_id, signature):
                candidate_pairs.add(tuple(sorted((doc_id, candidate))))

        def similarity(a: str, b: str) -> float:
            return exact_jaccard(shingle_sets[a], shingle_sets[b])

        clusters = cluster_near_duplicates(candidate_pairs, similarity, self.threshold)

        # map every member to its cluster root
        member_to_root: Dict[str, str] = {}
        for root, members in clusters.items():
            for member in members:
                member_to_root[member] = root

        # representative per cluster: first occurrence in input order
        order = {doc_id: position for position, doc_id in enumerate(ids)}
        representatives: Dict[str, str] = {}
        for root, members in clusters.items():
            representatives[root] = min(members, key=lambda m: order[m])

        kept: List[PipelineDocument] = []
        removed: List[RemovalEntry] = []
        for document in items:
            doc_id = document.item_key
            root = member_to_root.get(doc_id)
            metadata = dict(document.metadata)
            if root is None:
                metadata["duplicate_cluster"] = doc_id  # singleton cluster: itself
                kept.append(PipelineDocument(content=document.content, provenance=document.provenance, metadata=metadata))
                continue
            kept_id = representatives[root]
            metadata["duplicate_cluster"] = kept_id
            if doc_id == kept_id:
                kept.append(PipelineDocument(content=document.content, provenance=document.provenance, metadata=metadata))
            else:
                removed.append(
                    RemovalEntry(
                        item_id=doc_id,
                        stage=self.name,
                        reason="near_duplicate",
                        detail=f"near-duplicate of kept document (Jaccard {similarity(doc_id, kept_id):.3f} ≥ {self.threshold})",
                        evidence={
                            "jaccard": round(similarity(doc_id, kept_id), 4),
                            "threshold": self.threshold,
                            "kept_by": kept_id,
                            "cluster_size": len(clusters[root]),
                        },
                    )
                )

        stats = {
            "kept": len(kept),
            "removed": len(removed),
            "candidate_pairs": len(candidate_pairs),
            "clusters": len(clusters),
        }
        return StageResult(stage=self.name, kept=kept, removed=removed, stats=stats)


def ngram_set(text: str, n: int = 8) -> Set[str]:
    words = re.findall(r"\S+", text or "")
    if len(words) < n:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def detect_overlap(
    texts_a: Sequence[str],
    texts_b: Sequence[str],
    n: int = 8,
) -> Dict[str, Any]:
    """Measure n-gram overlap between two collections (A against B).

    Used for cross-dataset contamination checks. Honest scope: this detects
    verbatim/long-phrase overlap, not paraphrase overlap, and an n-gram match
    is flagged, not proven, to be contamination.
    """
    reference_grams: Set[str] = set()
    for text in texts_b:
        reference_grams |= ngram_set(text, n)

    flagged = 0
    total_grams = 0
    overlapping_grams = 0
    per_document: List[Dict[str, Any]] = []
    for text in texts_a:
        grams = ngram_set(text, n)
        shared = grams & reference_grams
        total_grams += len(grams)
        overlapping_grams += len(shared)
        is_flagged = bool(shared)
        flagged += int(is_flagged)
        per_document.append(
            {
                "flagged": is_flagged,
                "shared_grams": len(shared),
                "total_grams": len(grams),
                "examples": sorted(shared)[:3],
            }
        )

    return {
        "n": n,
        "documents_a": len(texts_a),
        "documents_flagged": flagged,
        "flag_ratio": round(flagged / len(texts_a), 4) if texts_a else 0.0,
        "gram_overlap": round(overlapping_grams / total_grams, 4) if total_grams else 0.0,
        "per_document": per_document,
    }
