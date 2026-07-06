from __future__ import annotations

import numpy as np
import pandas as pd

from steelpark_data_quality.mkd_gov.anomaly_injection import build_anomaly_injection
from steelpark_data_quality.mkd_gov.missing_masks import (
    MASK_VARIABLES,
    build_missing_masks,
)
from tests.test_mkd_gov_anomaly_injection import _feature_dataframe


def test_missing_mask_shape():
    anomaly_result = build_anomaly_injection(_feature_dataframe())
    result = build_missing_masks(anomaly_result.injected_test, anomaly_result.labels)

    for mask in result.masks.values():
        assert mask.shape == (700, len(MASK_VARIABLES))
    assert result.summary["checks"]["each_missing_mask_has_correct_shape"]


def test_missing_mask_rate():
    anomaly_result = build_anomaly_injection(_feature_dataframe())
    result = build_missing_masks(anomaly_result.injected_test, anomaly_result.labels)
    metadata = result.metadata.set_index("mask_id")

    assert metadata.loc["random_p05", "actual_missing_rate"] == np.round(
        0.05 * 700 * len(MASK_VARIABLES),
    ) / (700 * len(MASK_VARIABLES))
    assert metadata.loc["random_p40", "actual_missing_rate"] == np.round(
        0.40 * 700 * len(MASK_VARIABLES),
    ) / (700 * len(MASK_VARIABLES))
    assert result.summary["checks"][
        "actual_missing_rate_matches_configured_rate_within_tolerance"
    ]


def test_missing_mask_reproducibility():
    anomaly_result = build_anomaly_injection(_feature_dataframe())

    first = build_missing_masks(anomaly_result.injected_test, anomaly_result.labels, seed=123)
    second = build_missing_masks(anomaly_result.injected_test, anomaly_result.labels, seed=123)

    assert first.masks.keys() == second.masks.keys()
    for mask_id in first.masks:
        assert np.array_equal(first.masks[mask_id], second.masks[mask_id])


def test_mask_convention_is_one_for_missing():
    anomaly_result = build_anomaly_injection(_feature_dataframe())
    result = build_missing_masks(anomaly_result.injected_test, anomaly_result.labels)

    for mask in result.masks.values():
        assert set(np.unique(mask)).issubset({0, 1})
        assert mask.sum() > 0
    assert result.summary["checks"]["mask_convention_is_one_for_missing_or_repair"]


def test_oracle_repair_mask_is_raw_or_true_anomaly_projection():
    anomaly_result = build_anomaly_injection(_feature_dataframe())
    result = build_missing_masks(anomaly_result.injected_test, anomaly_result.labels)

    raw = result.masks["random_p05"]
    repair = result.masks["oracle_repair_random_p05"]
    true_anomaly = _true_anomaly_mask(anomaly_result.injected_test, anomaly_result.labels)

    assert np.array_equal(repair, np.maximum(raw, true_anomaly))


def _true_anomaly_mask(test_frame: pd.DataFrame, labels: pd.DataFrame) -> np.ndarray:
    timestamp_to_row = {
        timestamp: row
        for row, timestamp in enumerate(pd.to_datetime(test_frame["timestamp"]))
    }
    variable_to_col = {variable: col for col, variable in enumerate(MASK_VARIABLES)}
    mask = np.zeros((len(test_frame), len(MASK_VARIABLES)), dtype=np.uint8)
    for label in labels[labels["is_anomaly"]].to_dict("records"):
        if label["target_variable"] not in variable_to_col:
            continue
        mask[timestamp_to_row[label["timestamp"]], variable_to_col[label["target_variable"]]] = 1
    return mask
