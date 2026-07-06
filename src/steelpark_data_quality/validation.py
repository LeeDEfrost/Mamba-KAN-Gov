"""Baseline time-series validation utilities."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd


def _timestamp_series(data: pd.DataFrame, timestamp_column: str = "timestamp") -> pd.Series:
    if timestamp_column in data.columns:
        return pd.Series(data[timestamp_column], index=data.index)
    if isinstance(data.index, pd.DatetimeIndex):
        return pd.Series(data.index, index=data.index, name=timestamp_column)
    msg = f"Timestamp column '{timestamp_column}' is missing and index is not a DatetimeIndex."
    raise KeyError(msg)


def detect_duplicate_timestamps(
    data: pd.DataFrame,
    timestamp_column: str = "timestamp",
    keep: str | bool = False,
) -> pd.DataFrame:
    """Return rows with duplicate timestamps."""
    timestamps = _timestamp_series(data, timestamp_column)
    duplicate_mask = timestamps.duplicated(keep=keep)
    return data.loc[duplicate_mask].copy()


def check_timestamp_monotonicity(timestamps: Iterable[object]) -> bool:
    """Return True when timestamps are monotonically increasing."""
    parsed = pd.Series(pd.to_datetime(list(timestamps), errors="coerce")).dropna()
    if parsed.empty:
        return True
    return bool(parsed.is_monotonic_increasing)


def infer_time_frequency(timestamps: Iterable[object]) -> str | None:
    """Infer a timestamp frequency using pandas and a median-delta fallback."""
    parsed = pd.to_datetime(pd.Series(list(timestamps)).dropna(), errors="coerce").dropna()
    if parsed.empty:
        return None
    index = pd.DatetimeIndex(parsed).sort_values().unique()
    if len(index) < 3:
        return None

    inferred = pd.infer_freq(index)
    if inferred is not None:
        return inferred

    deltas = pd.Series(index).diff().dropna()
    if deltas.empty:
        return None
    median_delta = deltas.median()
    if pd.isna(median_delta) or median_delta <= pd.Timedelta(0):
        return None
    return pd.tseries.frequencies.to_offset(median_delta).freqstr


def missing_ratio_by_column(data: pd.DataFrame) -> dict[str, float]:
    """Calculate missing-value ratios for every column."""
    return {column: float(value) for column, value in data.isna().mean().items()}


def detect_constant_value_runs(
    data: pd.DataFrame,
    columns: Sequence[str] | None = None,
    min_run_length: int = 6,
) -> pd.DataFrame:
    """Detect runs where a column repeats the same non-missing value."""
    if min_run_length < 2:
        msg = "min_run_length must be at least 2."
        raise ValueError(msg)
    selected_columns = list(columns) if columns is not None else list(data.select_dtypes("number"))
    runs: list[dict[str, object]] = []

    for column in selected_columns:
        series = data[column]
        run_ids = series.ne(series.shift()).cumsum()
        for _, run in series.groupby(run_ids, sort=False):
            if len(run) < min_run_length or run.isna().all():
                continue
            first_value = run.iloc[0]
            if run.notna().all() and bool((run == first_value).all()):
                runs.append(
                    {
                        "column": column,
                        "start_index": run.index[0],
                        "end_index": run.index[-1],
                        "length": int(len(run)),
                        "value": first_value,
                    }
                )
    return pd.DataFrame(runs, columns=["column", "start_index", "end_index", "length", "value"])


def detect_extreme_quantile_outliers(
    data: pd.DataFrame,
    columns: Sequence[str] | None = None,
    lower_quantile: float = 0.001,
    upper_quantile: float = 0.999,
) -> pd.DataFrame:
    """Detect simple extreme quantile outliers in numeric columns."""
    if not 0 <= lower_quantile < upper_quantile <= 1:
        msg = "Quantiles must satisfy 0 <= lower < upper <= 1."
        raise ValueError(msg)

    selected_columns = list(columns) if columns is not None else list(data.select_dtypes("number"))
    records: list[dict[str, object]] = []
    for column in selected_columns:
        series = pd.to_numeric(data[column], errors="coerce")
        non_missing = series.dropna()
        if non_missing.empty:
            continue
        lower_bound = float(non_missing.quantile(lower_quantile))
        upper_bound = float(non_missing.quantile(upper_quantile))
        mask = series.notna() & ((series < lower_bound) | (series > upper_bound))
        for index, value in series[mask].items():
            records.append(
                {
                    "index": index,
                    "column": column,
                    "value": float(value),
                    "lower_bound": lower_bound,
                    "upper_bound": upper_bound,
                }
            )
    return pd.DataFrame(
        records,
        columns=["index", "column", "value", "lower_bound", "upper_bound"],
    )


def negative_value_warnings(
    data: pd.DataFrame,
    variable_keywords: Sequence[str] = ("power", "energy", "generation", "load"),
) -> pd.DataFrame:
    """Return negative values in numeric columns whose names match target keywords."""
    keyword_tuple = tuple(keyword.lower() for keyword in variable_keywords)
    candidate_columns = [
        column
        for column in data.select_dtypes(include=np.number).columns
        if any(keyword in column.lower() for keyword in keyword_tuple)
    ]
    records: list[dict[str, object]] = []
    for column in candidate_columns:
        negative_values = data.loc[data[column] < 0, column]
        for index, value in negative_values.items():
            records.append({"index": index, "column": column, "value": float(value)})
    return pd.DataFrame(records, columns=["index", "column", "value"])

