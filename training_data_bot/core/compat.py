"""Compatibility shim for the deprecated ``datetime.utcnow()`` (GAP-021).

Python 3.12 deprecates ``utcnow()`` (naive datetimes). The preserved legacy
API must keep producing the same *values* callers saw before, so this shim
returns the same naive-UTC timestamps while emitting a one-time
``DeprecationWarning`` that names the timezone-aware replacement. New code
uses :func:`training_data_bot.core.provenance.utc_now_iso` instead.
"""
from __future__ import annotations

import warnings
from datetime import datetime

_warned = False


def utcnow_compat() -> datetime:
    """Naive-UTC now, behavior-identical to utcnow(), with a one-time warning.

    Internally uses the documented replacement
    (``datetime.now(timezone.utc).replace(tzinfo=None)``) so the shim itself
    never triggers Python's built-in utcnow deprecation — only this module's
    own one-time migration warning fires.
    """
    global _warned
    if not _warned:
        warnings.warn(
            "datetime.utcnow() is deprecated; Training Data Bot's new code uses "
            "timezone-aware timestamps (core.provenance.utc_now_iso / "
            "datetime.now(timezone.utc)). This call site is preserved legacy "
            "behavior and will migrate in the next minor release.",
            DeprecationWarning,
            stacklevel=2,
        )
        _warned = True
    from datetime import timezone

    return datetime.now(timezone.utc).replace(tzinfo=None)
