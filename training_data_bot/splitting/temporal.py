"""Temporal and domain-aware splitting strategies.

- :func:`temporal_split` assigns whole groups by acquisition time: earlier
  sources train, later sources test. This prevents temporal leakage —
  training on the future to predict the past — the mirror image of the
  document-group leakage the main splitter prevents.
- :func:`domain_split` balances domains *across* splits, so every split
  carries the same domain mixture (use when generalization across splits is
  wanted and time is not a factor).

Both return the same ``{index -> split}`` contract as the main splitter and
both keep whole groups together.
"""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence

from .splitter import SplitPolicy, group_key_of


def _parse_ts(value: Any) -> Optional[datetime]:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed
    except ValueError:
        return None


def temporal_split(
    items: Sequence[Any],
    timestamps: Sequence[Any],
    policy: Optional[SplitPolicy] = None,
    group_key: Callable[[Any], str] = group_key_of,
) -> Dict[str, str]:
    """Split by time: earliest groups → train, latest → test.

    Groups (not individual items) are ordered by their earliest timestamp;
    the sorted group list is cut by largest-remainder proportions in
    chronological order.
    """
    policy = policy or SplitPolicy()
    if len(items) != len(timestamps):
        raise ValueError("items and timestamps must align")

    group_times: Dict[str, Optional[datetime]] = {}
    groups: Dict[str, List[int]] = {}
    for index, (item, timestamp) in enumerate(zip(items, timestamps)):
        key = group_key(item)
        groups.setdefault(key, []).append(index)
        parsed = _parse_ts(timestamp)
        current = group_times.get(key)
        if parsed is not None and (current is None or parsed < current):
            group_times[key] = parsed

    def _order_key(key: str):
        time = group_times.get(key)
        # deterministic tie-break: groups without timestamps sort last, by name
        return (time is None, time or datetime.max.replace(tzinfo=timezone.utc), key)

    ordered = sorted(groups, key=_order_key)
    fractions = policy.fractions()
    active = [name for name in ("train", "validation", "test") if fractions[name] > 0] or ["train"]
    targets = {name: len(items) * fractions[name] for name in ("train", "validation", "test")}
    counts = {name: 0 for name in ("train", "validation", "test")}
    # chronological order defines the split boundaries, not the deficit order:
    # earliest chunks to train, then validation, then test
    boundaries = {}
    consumed = 0
    for name in active:
        boundaries[name] = consumed + targets[name]
        consumed += targets[name]

    assignment: Dict[int, str] = {}
    current_split = active[0]
    consumed = 0
    for group in ordered:
        members = groups[group]
        if current_split != active[-1] and consumed >= boundaries[current_split]:
            current_split = active[active.index(current_split) + 1]
        for index in members:
            assignment[index] = current_split
        consumed += len(members)
    return {str(index): split for index, split in assignment.items()}


def domain_split(
    items: Sequence[Any],
    domain_of: Callable[[Any], str],
    policy: Optional[SplitPolicy] = None,
    group_key: Callable[[Any], str] = group_key_of,
) -> Dict[str, str]:
    """Balance domains across splits (each split gets the same domain mix).

    Domains interleave round-robin: in each round every domain contributes
    its next group to the split with the largest remaining deficit, so no
    domain dumps all of its groups into one split before the others appear.
    Whole groups still land in exactly one split.
    """
    policy = policy or SplitPolicy()
    groups: Dict[str, List[int]] = {}
    for index, item in enumerate(items):
        groups.setdefault(group_key(item), []).append(index)

    by_domain: Dict[str, List[str]] = {}
    for group in groups:
        by_domain.setdefault(domain_of(items[groups[group][0]]), []).append(group)

    ordered_domains = {
        domain: sorted(
            domain_groups,
            key=lambda group: hashlib.sha256(f"{policy.seed}:{domain}:{group}".encode("utf-8")).hexdigest(),
        )
        for domain, domain_groups in by_domain.items()
    }

    fractions = policy.fractions()
    active = [name for name in ("train", "validation", "test") if fractions[name] > 0] or ["train"]
    targets = {name: len(items) * fractions[name] for name in ("train", "validation", "test")}
    counts = {name: 0 for name in ("train", "validation", "test")}

    assignment: Dict[int, str] = {}
    max_rounds = max((len(group_list) for group_list in ordered_domains.values()), default=0)
    for round_index in range(max_rounds):
        for domain in sorted(ordered_domains):
            domain_groups = ordered_domains[domain]
            if round_index >= len(domain_groups):
                continue
            group = domain_groups[round_index]
            chosen = max(
                active,
                key=lambda name: (targets[name] - counts[name], name == "train", name),
            )
            for index in groups[group]:
                assignment[index] = chosen
            counts[chosen] += len(groups[group])
    return {str(index): split for index, split in assignment.items()}
