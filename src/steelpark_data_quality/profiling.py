"""Lightweight profiling for CSV and Parquet time-series files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from steelpark_data_quality.validation import (
    detect_duplicate_timestamps,
    infer_time_frequency,
    missing_ratio_by_column,
)

TIMESTAMP_CANDIDATES = ("timestamp", "time", "datetime", "date")


def read_table(path: str | Path) -> pd.DataFrame:
    """Read a CSV or Parquet file."""
    resolved_path = Path(path)
    suffix = resolved_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(resolved_path)
    if suffix == ".parquet":
        return pd.read_parquet(resolved_path)
    msg = f"Unsupported file type '{suffix}'. Expected .csv or .parquet."
    raise ValueError(msg)


def infer_timestamp_column(dataframe: pd.DataFrame) -> str | None:
    """Infer the most likely timestamp column."""
    lowercase_map = {column.lower(): column for column in dataframe.columns}
    for candidate in TIMESTAMP_CANDIDATES:
        if candidate in lowercase_map:
            return lowercase_map[candidate]

    best_column: str | None = None
    best_valid_ratio = 0.0
    for column in dataframe.columns:
        if pd.api.types.is_numeric_dtype(dataframe[column]):
            continue
        parsed = pd.to_datetime(dataframe[column], errors="coerce")
        valid_ratio = float(parsed.notna().mean())
        if valid_ratio > best_valid_ratio and valid_ratio >= 0.8:
            best_column = column
            best_valid_ratio = valid_ratio
    return best_column


def profile_time_series_file(
    path: str | Path,
    timestamp_column: str | None = None,
) -> dict[str, Any]:
    """Profile a CSV or Parquet time-series file."""
    dataframe = read_table(path)
    inferred_timestamp_column = timestamp_column or infer_timestamp_column(dataframe)

    duplicate_timestamp_count = 0
    inferred_frequency: str | None = None
    if inferred_timestamp_column is not None:
        parsed_timestamps = pd.to_datetime(dataframe[inferred_timestamp_column], errors="coerce")
        timestamp_frame = pd.DataFrame({"timestamp": parsed_timestamps})
        duplicate_timestamp_count = int(
            len(detect_duplicate_timestamps(timestamp_frame, "timestamp"))
        )
        inferred_frequency = infer_time_frequency(parsed_timestamps)

    return {
        "path": str(Path(path)),
        "row_count": int(len(dataframe)),
        "columns": list(dataframe.columns),
        "inferred_timestamp_column": inferred_timestamp_column,
        "missing_ratios": missing_ratio_by_column(dataframe),
        "duplicate_timestamp_count": duplicate_timestamp_count,
        "inferred_frequency": inferred_frequency,
        "numeric_statistics": numeric_statistics(dataframe),
    }


def numeric_statistics(dataframe: pd.DataFrame) -> dict[str, dict[str, float | int | None]]:
    """Return JSON-serializable numeric summary statistics."""
    numeric = dataframe.select_dtypes(include=np.number)
    if numeric.empty:
        return {}
    description = numeric.describe().to_dict()
    cleaned: dict[str, dict[str, float | int | None]] = {}
    for column, stats in description.items():
        cleaned[column] = {name: _to_json_number(value) for name, value in stats.items()}
    return cleaned


def _to_json_number(value: Any) -> float | int | None:
    if pd.isna(value):
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, int | float):
        return value
    return float(value)

