"""LSH banding: candidate generation for near-duplicate detection.

Signature length ``num_perm`` is split into ``num_bands`` bands; documents
sharing an identical band slice become candidates. With 128 permutations and
16 bands, documents with Jaccard ≥ ~0.8 collide with high probability while
dissimilar pairs rarely do — the classic sensitivity/precision trade-off,
tunable via the band count.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple


@dataclass
class LSHIndex:
    num_perm: int = 128
    num_bands: int = 16

    def __post_init__(self) -> None:
        if self.num_perm % self.num_bands != 0:
            raise ValueError(f"num_perm ({self.num_perm}) must be divisible by num_bands ({self.num_bands})")
        self.rows_per_band = self.num_perm // self.num_bands
        self._buckets: Dict[Tuple[int, Tuple[int, ...]], List[str]] = {}
        self._signatures: Dict[str, List[int]] = {}

    def band_keys(self, signature: List[int]):
        for band_index in range(self.num_bands):
            start = band_index * self.rows_per_band
            slice_key = tuple(signature[start : start + self.rows_per_band])
            yield band_index, slice_key

    def add(self, doc_id: str, signature: List[int]) -> List[str]:
        """Index a document; returns its candidates (already-indexed ids)."""
        if len(signature) != self.num_perm:
            raise ValueError(f"signature length {len(signature)} != num_perm {self.num_perm}")
        self._signatures[doc_id] = signature

        candidates: Set[str] = set()
        for band_key in self.band_keys(signature):
            bucket = self._buckets.setdefault(band_key, [])
            for existing_id in bucket:
                if existing_id != doc_id:
                    candidates.add(existing_id)
            bucket.append(doc_id)
        return sorted(candidates)

    def candidate_pairs(self) -> Set[Tuple[str, str]]:
        """All candidate pairs, normalized as (sorted tuple)."""
        pairs: Set[Tuple[str, str]] = set()
        for bucket in self._buckets.values():
            unique = sorted(set(bucket))
            for i in range(len(unique)):
                for j in range(i + 1, len(unique)):
                    pairs.add((unique[i], unique[j]))
        return pairs

    def signature(self, doc_id: str) -> List[int]:
        return self._signatures[doc_id]
