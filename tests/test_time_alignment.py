from __future__ import annotations

import pandas as pd

from steelpark_data_quality.time_alignment import align_time_indices, resample_time_series


def test_resampling_to_hourly_mean():
    data = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=4, freq="30min"),
            "generation_mw": [1.0, 3.0, 5.0, 7.0],
        }
    )

    resampled = resample_time_series(data, target_frequency="1h", timestamp_column="timestamp")

    assert list(resampled["generation_mw"]) == [2.0, 6.0]


def test_alignment_join_modes():
    left = pd.DataFrame(
        {"load_mw": [10.0, 11.0]},
        index=pd.to_datetime(["2024-01-01 00:00", "2024-01-01 01:00"]),
    )
    right = pd.DataFrame(
        {"generation_mw": [1.0, 2.0]},
        index=pd.to_datetime(["2024-01-01 01:00", "2024-01-01 02:00"]),
    )

    inner = align_time_indices({"load": left, "generation": right}, join="inner")
    left_joined = align_time_indices({"load": left, "generation": right}, join="left")
    outer = align_time_indices({"load": left, "generation": right}, join="outer")

    assert len(inner) == 1
    assert len(left_joined) == 2
    assert len(outer) == 3
    assert "load__load_mw" in inner.columns
    assert "generation__generation_mw" in inner.columns

