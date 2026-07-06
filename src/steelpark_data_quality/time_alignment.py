"""Timestamp parsing, timezone normalization, resampling, and alignment."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence

import pandas as pd


def parse_timestamps(values: Sequence[object] | pd.Series, errors: str = "coerce") -> pd.Series:
    """Parse timestamp-like values into a pandas Series."""
    return pd.Series(pd.to_datetime(values, errors=errors))


def normalize_timezone(
    timestamps: Sequence[object] | pd.Series | pd.DatetimeIndex,
    timezone: str = "UTC",
    assume_timezone: str = "UTC",
) -> pd.DatetimeIndex:
    """Normalize timestamps to a target timezone.

    Naive timestamps are localized to `assume_timezone` with an explicit warning.
    """
    parsed = pd.DatetimeIndex(pd.to_datetime(timestamps, errors="coerce"))
    if parsed.tz is None:
        warnings.warn(
            f"Timestamp timezone is missing; assuming {assume_timezone} before conversion.",
            UserWarning,
            stacklevel=2,
        )
        parsed = parsed.tz_localize(assume_timezone)
    return parsed.tz_convert(timezone)


def resample_time_series(
    data: pd.DataFrame,
    target_frequency: str,
    timestamp_column: str | None = None,
    agg: str | dict[str, str] = "mean",
) -> pd.DataFrame:
    """Resample a time-series DataFrame to the target frequency."""
    dataframe = data.copy()
    if timestamp_column is not None:
        dataframe[timestamp_column] = pd.to_datetime(dataframe[timestamp_column], errors="coerce")
        dataframe = dataframe.set_index(timestamp_column)
    if not isinstance(dataframe.index, pd.DatetimeIndex):
        msg = "Data must have a DatetimeIndex or a timestamp_column must be provided."
        raise TypeError(msg)
    dataframe = dataframe.sort_index()
    return dataframe.resample(target_frequency).agg(agg)


def align_time_indices(
    frames: Mapping[str, pd.DataFrame] | Sequence[pd.DataFrame],
    join: str = "inner",
) -> pd.DataFrame:
    """Align time-indexed DataFrames with inner, left, or outer join semantics."""
    if join not in {"inner", "left", "outer"}:
        msg = "join must be one of: inner, left, outer."
        raise ValueError(msg)

    if isinstance(frames, Mapping):
        prepared = [_prepare_frame(frame, prefix=name) for name, frame in frames.items()]
    else:
        prepared = [_prepare_frame(frame) for frame in frames]

    if not prepared:
        return pd.DataFrame()

    concat_join = "outer" if join == "left" else join
    aligned = pd.concat(prepared, axis=1, join=concat_join).sort_index()
    if join == "left":
        aligned = aligned.reindex(prepared[0].index)
    return aligned


def _prepare_frame(dataframe: pd.DataFrame, prefix: str | None = None) -> pd.DataFrame:
    if not isinstance(dataframe.index, pd.DatetimeIndex):
        msg = "All frames must use a DatetimeIndex before alignment."
        raise TypeError(msg)
    prepared = dataframe.sort_index().copy()
    if prefix is not None:
        prepared = prepared.add_prefix(f"{prefix}__")
    return prepared
