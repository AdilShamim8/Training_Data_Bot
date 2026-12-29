"""Union-find clustering of near-duplicate candidates.

LSH proposes; exact Jaccard disposes. Candidate pairs below the similarity
threshold never merge, so a band collision alone cannot deduplicate two
genuinely different documents (measured in the dedup evaluation harness).
"""
from __future__ import annotations

from typing import Callable, Dict, Hashable, List, Set, Tuple


class UnionFind:
    def __init__(self) -> None:
        self._parent: Dict[Hashable, Hashable] = {}

    def add(self, item: Hashable) -> None:
        self._parent.setdefault(item, item)

    def find(self, item: Hashable) -> Hashable:
        self.add(item)
        root = item
        while self._parent[root] != root:
            root = self._parent[root]
        # path compression
        while self._parent[item] != root:
            self._parent[item], item = root, self._parent[item]
        return root

    def union(self, a: Hashable, b: Hashable) -> None:
        root_a, root_b = self.find(a), self.find(b)
        if root_a != root_b:
            # deterministic: lexicographically smaller root wins
            if str(root_b) < str(root_a):
                root_a, root_b = root_b, root_a
            self._parent[root_b] = root_a

    def clusters(self) -> Dict[Hashable, List[Hashable]]:
        groups: Dict[Hashable, List[Hashable]] = {}
        for item in self._parent:
            groups.setdefault(self.find(item), []).append(item)
        return groups


def cluster_near_duplicates(
    candidate_pairs: Set[Tuple[str, str]],
    similarity: Callable[[str, str], float],
    threshold: float,
) -> Dict[str, List[str]]:
    """Merge candidate pairs whose measured similarity meets ``threshold``.

    Returns {cluster_root: [member ids]}. Singletons (no accepted pair) are
    not included — only actual duplicate clusters.
    """
    uf = UnionFind()
    for a, b in candidate_pairs:
        if a == b:
            continue
        if similarity(a, b) >= threshold:
            uf.add(a)
            uf.add(b)
            uf.union(a, b)
    return {root: members for root, members in uf.clusters().items() if len(members) > 1}
