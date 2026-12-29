from .clustering import UnionFind, cluster_near_duplicates
from .evaluate import evaluate_exact_dedup, evaluate_minhash_dedup, pairs_from_groups, prf
from .lsh import LSHIndex
from .minhash import (
    estimated_jaccard,
    exact_jaccard,
    minhash_signature,
    shingle_hashes,
    stable_hash64,
    word_shingles,
)
from .stages import ExactDedupStage, NearDuplicateDedupStage, detect_overlap, ngram_set

__all__ = [
    "UnionFind",
    "cluster_near_duplicates",
    "evaluate_exact_dedup",
    "evaluate_minhash_dedup",
    "pairs_from_groups",
    "prf",
    "LSHIndex",
    "estimated_jaccard",
    "exact_jaccard",
    "minhash_signature",
    "shingle_hashes",
    "stable_hash64",
    "word_shingles",
    "ExactDedupStage",
    "NearDuplicateDedupStage",
    "detect_overlap",
    "ngram_set",
]
