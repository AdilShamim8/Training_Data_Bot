"""Source-group-aware dataset splitting.

Why this exists (GAP-007): the baseline split examples positionally, so
overlapping chunks of one document landed across train and test — evaluation
then measures memorization, not generalization. Lee et al. (arXiv:2107.06499)
measured over 4% train/validation overlap in standard datasets; we treat
split integrity as a release gate.

Assignment rules:
- every item belongs to a *group* (its near-duplicate cluster when known,
  else its source document); a group lands in exactly one split;
- groups are processed in a seed-deterministic shuffled order;
- split sizes are allocated by largest-remainder over *example* counts so
  proportions come as close as group integrity allows.

A naive random splitter (:func:`naive_random_split`) is also provided — not
for production use, but as the experimental control that *measures* what
group-blind splitting leaks (Workstream H, Experiment 3).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

SPLIT_NAMES = ("train", "validation", "test")


@dataclass
class SplitPolicy:
    train: float = 0.8
    validation: float = 0.1
    test: float = 0.1
    seed: int = 0

    def __post_init__(self) -> None:
        if any(value < 0 for value in (self.train, self.validation, self.test)):
            raise ValueError("split fractions must be non-negative")
        total = self.train + self.validation + self.test
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"split fractions must sum to 1.0 (got {total})")

    def fractions(self) -> Dict[str, float]:
        return {"train": self.train, "validation": self.validation, "test": self.test}


def group_key_of(item: Any) -> str:
    """Deterministic group for an item: duplicate cluster, else source, else id."""
    duplicate_cluster = getattr(item, "metadata", {}).get("duplicate_cluster") if hasattr(item, "metadata") else None
    if duplicate_cluster:
        return f"cluster:{duplicate_cluster}"
    provenance = getattr(item, "provenance", None)
    if provenance is not None and getattr(provenance, "source_id", ""):
        return f"source:{provenance.source_id}"
    evidence = getattr(item, "evidence", None)
    if evidence is not None and evidence.source_ids:
        return f"source:{evidence.source_ids[0]}"
    item_key = getattr(item, "item_key", None) or getattr(item, "record_id", None) or repr(item)
    return f"item:{item_key}"


def _shuffled_group_order(groups: Sequence[str], seed: int) -> List[str]:
    """Deterministic shuffle keyed by sha256(seed:group) — never Python hash()."""
    return sorted(groups, key=lambda group: hashlib.sha256(f"{seed}:{group}".encode("utf-8")).hexdigest())


def assign_splits(
    items: Sequence[Any],
    policy: Optional[SplitPolicy] = None,
    group_key: Callable[[Any], str] = group_key_of,
) -> Dict[str, str]:
    """Return ``{item index -> split name}`` with whole-group integrity.

    Items are identified by their position in the input sequence; the same
    input plus seed always produces the same assignment.
    """
    policy = policy or SplitPolicy()
    groups: Dict[str, List[int]] = {}
    for index, item in enumerate(items):
        groups.setdefault(group_key(item), []).append(index)

    order = _shuffled_group_order(list(groups.keys()), policy.seed)
    fractions = policy.fractions()
    active = [name for name in SPLIT_NAMES if fractions[name] > 0] or ["train"]
    targets = {name: len(items) * fractions[name] for name in SPLIT_NAMES}
    assigned_counts = {name: 0 for name in SPLIT_NAMES}
    assignment: Dict[int, str] = {}

    for group in order:
        members = groups[group]
        # greedy largest-remainder: the split with the biggest remaining
        # deficit takes the group; ties prefer train, then name (deterministic)
        chosen = max(
            active,
            key=lambda name: (targets[name] - assigned_counts[name], name == "train", name),
        )
        for index in members:
            assignment[index] = chosen
        assigned_counts[chosen] += len(members)

    return {str(index): split for index, split in assignment.items()}


def naive_random_split(
    items: Sequence[Any],
    policy: Optional[SplitPolicy] = None,
) -> Dict[str, str]:
    """Group-blind control splitter (experimental baseline; do not ship)."""
    import random

    policy = policy or SplitPolicy()
    rng = random.Random(policy.seed)
    order = list(range(len(items)))
    rng.shuffle(order)
    boundaries = {
        "train": int(len(items) * policy.train),
        "validation": int(len(items) * (policy.train + policy.validation)),
    }
    assignment: Dict[str, str] = {}
    for position, index in enumerate(order):
        if position < boundaries["train"]:
            assignment[str(index)] = "train"
        elif position < boundaries["validation"]:
            assignment[str(index)] = "validation"
        else:
            assignment[str(index)] = "test"
    return assignment


def split_counts(assignment: Dict[str, str]) -> Dict[str, int]:
    counts: Dict[str, int] = {name: 0 for name in SPLIT_NAMES}
    for split in assignment.values():
        counts[split] = counts.get(split, 0) + 1
    return counts
