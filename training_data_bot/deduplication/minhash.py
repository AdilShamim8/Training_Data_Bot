"""MinHash signatures over stable-hashed shingles.

Reproducibility rule: Python's built-in ``hash()`` is randomized per process
and must never touch signature computation — all hashing here is keyed
BLAKE2b, stable across runs and machines (verified by tests).
"""
from __future__ import annotations

import hashlib
import re
from typing import Iterable, List, Set

MERSENNE = (1 << 61) - 1


def stable_hash64(value: str, seed: int = 0) -> int:
    """Deterministic 64-bit hash of a string (independent of PYTHONHASHSEED)."""
    digest = hashlib.blake2b(f"{seed}:{value}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def word_shingles(text: str, k: int = 5) -> Set[str]:
    """Word k-gram shingles; short texts fall back to character 8-grams."""
    words = re.findall(r"\S+", text or "")
    if len(words) >= k:
        return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}
    compact = re.sub(r"\s+", " ", (text or "")).strip()
    if not compact:
        return set()
    width = min(8, len(compact))
    return {compact[i : i + width] for i in range(len(compact) - width + 1)}


def shingle_hashes(shingles: Iterable[str]) -> Set[int]:
    return {stable_hash64(shingle) for shingle in shingles}


def _permutation(i: int):
    """Deterministic universal-hashing coefficients for permutation ``i``."""
    a = (stable_hash64(f"perm-a:{i}") % (MERSENNE - 2)) + 1  # 1 .. p-2
    b = stable_hash64(f"perm-b:{i}") % MERSENNE
    return a, b


def minhash_signature(hash_set: Set[int], num_perm: int = 128) -> List[int]:
    """MinHash signature of a set of 64-bit shingle hashes.

    Empty sets yield an all-max signature so they never collide with real
    documents (an empty document dedups against nothing).
    """
    if not hash_set:
        return [MERSENNE] * num_perm
    signature = []
    for i in range(num_perm):
        a, b = _permutation(i)
        signature.append(min(((a * h + b) % MERSENNE) for h in hash_set))
    return signature


def estimated_jaccard(signature_a: List[int], signature_b: List[int]) -> float:
    """Jaccard estimate from matching signature positions."""
    if not signature_a or len(signature_a) != len(signature_b):
        return 0.0
    matches = sum(1 for x, y in zip(signature_a, signature_b) if x == y)
    return matches / len(signature_a)


def exact_jaccard(set_a: Set[int], set_b: Set[int]) -> float:
    """True Jaccard over the hash sets (used to verify LSH candidates)."""
    if not set_a or not set_b:
        return 0.0
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union
