"""Tests for retry, bounded execution and usage budgets (all zero-wait)."""
import pytest

from training_data_bot.core.resilience import (
    BudgetExceededError,
    RetryPolicy,
    UsageBudget,
    failures_of,
    run_bounded,
    with_retry,
)


def test_retry_succeeds_after_transient_failures():
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise ConnectionError("transient")
        return "ok"

    policy = RetryPolicy(max_attempts=5, retry_on=(ConnectionError,))
    assert with_retry(flaky, policy) == "ok"
    assert calls["n"] == 3


def test_retry_raises_last_error_after_exhausting_attempts():
    calls = {"n": 0}

    def always_fails():
        calls["n"] += 1
        raise ValueError(f"failure {calls['n']}")

    with pytest.raises(ValueError) as excinfo:
        with_retry(always_fails, RetryPolicy(max_attempts=3, retry_on=(ValueError,)))
    assert "failure 3" in str(excinfo.value)
    assert calls["n"] == 3


def test_retry_policy_delay_math_with_injected_jitter():
    policy = RetryPolicy(backoff_seconds=1.0, multiplier=2.0, jitter=lambda attempt: 0.5)
    assert policy.delay_for(1) == 1.5  # 1.0 * 1 + 0.5
    assert policy.delay_for(2) == 2.5  # 1.0 * 2 + 0.5
    assert policy.delay_for(3) == 4.5  # 1.0 * 4 + 0.5


def test_non_matching_exception_is_not_retried():
    calls = {"n": 0}

    def raises_wrong_type():
        calls["n"] += 1
        raise KeyError("boom")

    with pytest.raises(KeyError):
        with_retry(raises_wrong_type, RetryPolicy(max_attempts=4, retry_on=(ValueError,)))
    assert calls["n"] == 1


def test_run_bounded_preserves_order_and_captures_failures():
    def fn(item):
        if item == 2:
            raise RuntimeError("bad item")
        return item * 10

    results = run_bounded([0, 1, 2, 3], fn, max_workers=2)
    assert results[0] == 0 and results[1] == 10 and results[3] == 30
    assert failures_of(results) == [2]


def test_usage_budget_enforces_hard_caps():
    budget = UsageBudget(max_calls=3, max_tokens=100)
    assert budget.can_spend(1, 30)
    budget.spend(1, 30)
    budget.spend(1, 30)
    assert budget.can_spend(1, 30)
    assert not budget.can_spend(2, 0)  # only one call left
    budget.spend(1, 30)
    assert not budget.can_spend(1, 10)
    with pytest.raises(BudgetExceededError):
        budget.spend(1, 10)
    assert budget.spent_calls == 3 and budget.spent_tokens == 90
