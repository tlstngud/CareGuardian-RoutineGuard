"""Calendar helpers (★ v1.3.5 / RAG meta)."""
from __future__ import annotations

from datetime import date


def is_holiday(d: date) -> bool:
    """Capstone prototype always returns False.

    Extension hook: replace with a `holidays`-package-backed lookup or the
    data.go.kr Korean public-holiday API when productionising.
    """
    return False


def is_weekend(d: date) -> bool:
    return d.weekday() >= 5
