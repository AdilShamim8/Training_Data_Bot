"""Tests for the GAP-021 compatibility shim."""
import warnings

from training_data_bot.core.compat import utcnow_compat


def test_shim_preserves_naive_utc_values():
    from datetime import datetime, timezone

    value = utcnow_compat()
    assert value.tzinfo is None  # behavior-identical: naive like utcnow()
    delta = abs((datetime.now(timezone.utc) - value.replace(tzinfo=timezone.utc)).total_seconds())
    assert delta < 5  # it really is "now" in UTC


def test_warning_fires_once():
    import importlib

    import training_data_bot.core.compat as compat

    importlib.reload(compat)  # reset the module-level warning latch
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        compat.utcnow_compat()
        compat.utcnow_compat()
        compat.utcnow_compat()
    deprecations = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert len(deprecations) == 1
    assert "timezone-aware" in str(deprecations[0].message)
    assert "utc_now_iso" in str(deprecations[0].message)
