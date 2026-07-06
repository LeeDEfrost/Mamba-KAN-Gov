from __future__ import annotations

import numpy as np
import pandas as pd

from steelpark_data_quality.mkd_gov.anomaly_metrics import (
    add_timestamp_scores,
    apply_residual_scores,
    binary_metrics,
    event_f1,
    fit_residual_scoring_state,
)


def test_binary_metrics_known_values():
    truth = np.array([False, False, True, True])
    score = np.array([0.1, 0.4, 0.35, 0.8])
    pred = score > 0.3

    metrics = binary_metrics(truth, score, pred)

    assert round(metrics["AUROC"], 3) == 0.75
    assert round(metrics["AUPRC"], 3) == 0.833
    assert round(metrics["F1"], 3) == 0.8
    assert round(metrics["FAR"], 3) == 0.5


def test_robust_group_sigma_fallback():
    validation = pd.DataFrame(
        {
            "Load_Type": ["A", "A", "B", "B"],
            "hour_of_day": [1, 1, 1, 1],
            "target_variable": ["P", "P", "P", "P"],
            "residual_obs": [0.0, 2.0, 10.0, 12.0],
        },
    )
    state = fit_residual_scoring_state(validation)
    test_scores = pd.DataFrame(
        {
            "Load_Type": ["missing"],
            "hour_of_day": [1],
            "target_variable": ["P"],
            "residual_obs": [2.0],
        },
    )

    scored = apply_residual_scores(test_scores, state)

    assert np.isfinite(scored["z_residual"].iloc[0])
    assert scored["score_variable"].iloc[0] >= 0.0


def test_timestamp_l2_score():
    scores = pd.DataFrame(
        {
            "timestamp": [pd.Timestamp("2018-01-01"), pd.Timestamp("2018-01-01")],
            "gamma": [0.0, 0.0],
            "z_residual": [3.0, 4.0],
        },
    )

    scored = add_timestamp_scores(scores, threshold=4.0)

    assert scored["score_mamba"].iloc[0] == 5.0
    assert scored["is_pred_anomaly"].iloc[0]


def test_event_f1_interval_overlap():
    predicted = pd.DataFrame(
        {
            "timestamp": pd.date_range("2018-01-01", periods=6, freq="15min"),
            "is_pred_anomaly": [False, True, True, False, True, False],
        },
    )
    events = pd.DataFrame(
        {
            "start_time": [pd.Timestamp("2018-01-01 00:15"), pd.Timestamp("2018-01-01 01:30")],
            "end_time": [pd.Timestamp("2018-01-01 00:30"), pd.Timestamp("2018-01-01 01:45")],
        },
    )

    metrics = event_f1(predicted, events)

    assert metrics["Event_Precision"] == 0.5
    assert metrics["Event_Recall"] == 0.5
    assert metrics["Event_F1"] == 0.5
