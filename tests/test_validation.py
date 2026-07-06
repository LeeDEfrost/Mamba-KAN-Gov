from __future__ import annotations

import pandas as pd
import pytest

from steelpark_data_quality.validation import (
    check_timestamp_monotonicity,
    detect_duplicate_timestamps,
    infer_time_frequency,
    missing_ratio_by_column,
)


def test_detect_duplicate_timestamps():
    data = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2024-01-01 00:00", "2024-01-01 00:00", "2024-01-01 01:00"]
            ),
            "load_mw": [10.0, 11.0, 12.0],
        }
    )

    duplicates = detect_duplicate_timestamps(data)

    assert len(duplicates) == 2
    assert duplicates["load_mw"].tolist() == [10.0, 11.0]


def test_missing_ratio_calculation():
    data = pd.DataFrame({"a": [1.0, None, 3.0], "b": [None, None, 1.0]})

    ratios = missing_ratio_by_column(data)

    assert ratios["a"] == pytest.approx(1 / 3)
    assert ratios["b"] == pytest.approx(2 / 3)


def test_frequency_inference_and_monotonicity():
    timestamps = pd.date_range("2024-01-01", periods=4, freq="1h")

    inferred = infer_time_frequency(timestamps)

    assert inferred is not None
    assert inferred.lower() in {"h", "1h", "60min"}
    assert check_timestamp_monotonicity(timestamps)
    assert not check_timestamp_monotonicity(list(reversed(timestamps)))

