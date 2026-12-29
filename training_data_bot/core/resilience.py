"""Retry, backoff, bounded concurrency and usage budgets.

Deterministic by construction: the default policy sleeps zero and jitter is an
injectable callable, so tests exercise retry logic without ever waiting. Bounded
concurrency caps fan-out (mission §7); usage budgets cap consumption
(OWASP LLM10 — Unbounded Consumption).
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, List, Optional, Sequence, Tuple, Type, TypeVar

T = TypeVar("T")


@dataclass
class RetryPolicy:
    """Exponential backoff with injectable jitter.

    ``max_attempts`` counts total attempts (1 = no retries). ``backoff_seconds``
    is the base delay; attempt *n* waits ``backoff * multiplier ** (n-1) + jitter(n)``
    before the next attempt.
    """

    max_attempts: int = 3
    backoff_seconds: float = 0.0
    multiplier: float = 2.0
    retry_on: Tuple[Type[BaseException], ...] = (Exception,)
    jitter: Optional[Callable[[int], float]] = None
    description: str = "operation"

    def delay_for(self, attempt: int) -> float:
        delay = self.backoff_seconds * (self.multiplier ** max(0, attempt - 1))
        if self.jitter is not None:
            delay += self.jitter(attempt)
        return max(0.0, delay)


def with_retry(operation: Callable[[], T], policy: Optional[RetryPolicy] = None) -> T:
    """Run ``operation`` under ``policy``, re-raising the final failure."""
    policy = policy or RetryPolicy()
    last_error: Optional[BaseException] = None
    for attempt in range(1, policy.max_attempts + 1):
        try:
            return operation()
        except policy.retry_on as error:  # type: ignore[misc]
            last_error = error
            if attempt >= policy.max_attempts:
                break
            delay = policy.delay_for(attempt)
            if delay:
                time.sleep(delay)
    assert last_error is not None
    raise last_error


async def with_retry_async(operation: Callable[[], Any], policy: Optional[RetryPolicy] = None) -> Any:
    """Async variant of :func:`with_retry` (non-blocking delay via asyncio)."""
    import asyncio

    policy = policy or RetryPolicy()
    last_error: Optional[BaseException] = None
    for attempt in range(1, policy.max_attempts + 1):
        try:
            return await operation()
        except policy.retry_on as error:  # type: ignore[misc]
            last_error = error
            if attempt >= policy.max_attempts:
                break
            delay = policy.delay_for(attempt)
            if delay:
                await asyncio.sleep(delay)
    assert last_error is not None
    raise last_error


@dataclass
class _Failure:
    exception: BaseException


def run_bounded(
    items: Sequence[Any],
    fn: Callable[[Any], T],
    max_workers: int = 4,
) -> List[Any]:
    """Map ``fn`` over ``items`` with a bounded thread pool.

    Returns a result list aligned with ``items``; failures are returned as
    ``_Failure`` wrappers instead of aborting the batch (the caller decides
    whether failures are fatal — error classification is policy, not transport).
    """
    if max_workers < 1:
        max_workers = 1
    results: List[Any] = [None] * len(items)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(fn, item): index for index, item in enumerate(items)}
        for future, index in futures.items():
            try:
                results[index] = future.result()
            except BaseException as error:  # noqa: BLE001 — captured, returned
                results[index] = _Failure(error)
    return results


def failures_of(results: Iterable[Any]) -> List[int]:
    """Indices of results that are failures."""
    return [i for i, r in enumerate(results) if isinstance(r, _Failure)]


class BudgetExceededError(RuntimeError):
    pass


@dataclass
class UsageBudget:
    """Hard consumption cap for external calls (default: unlimited)."""

    max_calls: Optional[int] = None
    max_tokens: Optional[int] = None
    _spent_calls: int = field(default=0, repr=False)
    _spent_tokens: int = field(default=0, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def spent_calls(self) -> int:
        return self._spent_calls

    @property
    def spent_tokens(self) -> int:
        return self._spent_tokens

    def can_spend(self, calls: int = 1, tokens: int = 0) -> bool:
        with self._lock:
            if self.max_calls is not None and self._spent_calls + calls > self.max_calls:
                return False
            if self.max_tokens is not None and self._spent_tokens + tokens > self.max_tokens:
                return False
            return True

    def spend(self, calls: int = 1, tokens: int = 0) -> None:
        with self._lock:
            if self.max_calls is not None and self._spent_calls + calls > self.max_calls:
                raise BudgetExceededError(f"call budget exceeded: {self._spent_calls}+{calls} > {self.max_calls}")
            if self.max_tokens is not None and self._spent_tokens + tokens > self.max_tokens:
                raise BudgetExceededError(f"token budget exceeded: {self._spent_tokens}+{tokens} > {self.max_tokens}")
            self._spent_calls += calls
            self._spent_tokens += tokens
