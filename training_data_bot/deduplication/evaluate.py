"""Evaluation harness for duplicate detection (feeds Workstream H experiments).

Treats deduplication as a pair-classification problem against labeled ground
truth, so precision/recall are measurable rather than asserted.
"""
from __future__ import annotations

import time
from typing import Dict, Iterable, List, Sequence, Set, Tuple

from .lsh import LSHIndex
from .minhash import exact_jaccard, minhash_signature, shingle_hashes, word_shingles


def pairs_from_groups(groups: Iterable[Iterable[str]]) -> Set[Tuple[str, str]]:
    """All within-group pairs as normalized tuples."""
    pairs: Set[Tuple[str, str]] = set()
    for group in groups:
        members = sorted(set(group))
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                pairs.add((members[i], members[j]))
    return pairs


def prf(predicted: Set[Tuple[str, str]], truth: Set[Tuple[str, str]]) -> Dict[str, float]:
    tp = len(predicted & truth)
    precision = tp / len(predicted) if predicted else 0.0
    recall = tp / len(truth) if truth else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4), "true_positives": tp}


def evaluate_exact_dedup(
    texts: Dict[str, str],
    truth_groups: Iterable[Iterable[str]],
) -> Dict[str, object]:
    """Exact-hash detection evaluated against labeled duplicate groups."""
    seen: Dict[str, str] = {}
    predicted: Set[Tuple[str, str]] = set()
    for doc_id in sorted(texts):
        digest = shingle_hashes({texts[doc_id]})
        key = next(iter(digest)) if digest else ""
        if key in seen:
            predicted.add(tuple(sorted((seen[key], doc_id))))
        else:
            seen[key] = doc_id

    truth = pairs_from_groups(truth_groups)
    return {"method": "exact_hash", "predicted_pairs": len(predicted), **prf(predicted, truth)}


def evaluate_minhash_dedup(
    texts: Dict[str, str],
    truth_groups: Iterable[Iterable[str]],
    threshold: float = 0.8,
    shingle_size: int = 5,
    num_perm: int = 128,
    num_bands: int = 16,
) -> Dict[str, object]:
    """MinHash+LSH detection evaluated against labeled duplicate groups."""
    started = time.perf_counter()
    shingle_sets = {doc_id: shingle_hashes(word_shingles(text, k=shingle_size)) for doc_id, text in texts.items()}
    index = LSHIndex(num_perm=num_perm, num_bands=num_bands)
    signatures: Dict[str, List[int]] = {}
    candidates: Set[Tuple[str, str]] = set()
    for doc_id in sorted(texts):
        signature = minhash_signature(shingle_sets[doc_id], num_perm=num_perm)
        signatures[doc_id] = signature
        for candidate in index.add(doc_id, signature):
            candidates.add(tuple(sorted((doc_id, candidate))))

    predicted: Set[Tuple[str, str]] = set()
    for a, b in candidates:
        if exact_jaccard(shingle_sets[a], shingle_sets[b]) >= threshold:
            predicted.add((a, b))

    elapsed_ms = (time.perf_counter() - started) * 1000
    truth = pairs_from_groups(truth_groups)
    return {
        "method": "minhash_lsh",
        "threshold": threshold,
        "num_perm": num_perm,
        "num_bands": num_bands,
        "candidates": len(candidates),
        "elapsed_ms": round(elapsed_ms, 1),
        "predicted_pairs": len(predicted),
        **prf(predicted, truth),
    }
