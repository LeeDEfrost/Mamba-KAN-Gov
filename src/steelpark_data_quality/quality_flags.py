"""Shared quality-flag labels."""

from __future__ import annotations

VALID_QUALITY_FLAGS = {
    "ok",
    "missing",
    "duplicate_timestamp",
    "non_monotonic_timestamp",
    "constant_run",
    "negative_value",
    "extreme_quantile",
    "unknown",
}


def normalize_quality_flag(flag: str | None) -> str:
    """Normalize a quality flag into the supported vocabulary."""
    if flag is None:
        return "unknown"
    normalized = str(flag).strip().lower()
    if not normalized:
        return "unknown"
    if normalized not in VALID_QUALITY_FLAGS:
        return "unknown"
    return normalized

