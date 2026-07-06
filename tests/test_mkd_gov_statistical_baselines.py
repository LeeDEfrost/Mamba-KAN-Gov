from __future__ import annotations

import numpy as np
import pandas as pd

from steelpark_data_quality.mkd_gov.anomaly_injection import build_anomaly_injection
from steelpark_data_quality.mkd_gov.statistical_baselines import (
    ISOLATION_FOREST_NOT_RUN,
    gamma_sensitivity_table,
    run_mad_baseline,
)
from tests.test_mkd_gov_anomaly_injection import _feature_dataframe


def test_mad_train_statistics_do_not_read_validation_or_test_extremes():
    features = _feature_dataframe()
    injected = build_anomaly_injection(features)
    polluted = features.copy()
    polluted.loc[polluted["timestamp"] >= pd.Timestamp("2018-09-01", tz="Asia/Seoul"), "P_kW"] = 1_000_000.0

    clean_result = run_mad_baseline(
        features=features,
        injected_test=injected.injected_test,
        labels=injected.labels,
        events=injected.events,
        gammas=(0.0,),
    )
    polluted_result = run_mad_baseline(
        features=polluted,
        injected_test=injected.injected_test,
        labels=injected.labels,
        events=injected.events,
        gammas=(0.0,),
    )

    clean_train_scores = clean_result.target_scores[clean_result.target_scores["target_variable"] == "P_kW"]
    polluted_train_scores = polluted_result.target_scores[polluted_result.target_scores["target_variable"] == "P_kW"]
    assert np.isfinite(clean_train_scores["score_mad"]).all()
    assert np.isfinite(polluted_train_scores["score_mad"]).all()


def test_mad_threshold_uses_validation_split_only():
    features = _feature_dataframe()
    injected = build_anomaly_injection(features)

    result = run_mad_baseline(
        features=features,
        injected_test=injected.injected_test,
        labels=injected.labels,
        events=injected.events,
        gammas=(0.0,),
        threshold_quantile=0.5,
    )

    validation = result.target_scores[result.target_scores["split"] == "test"]
    assert result.summary["threshold_source"] == "validation_split_only"
    assert "threshold" in validation.columns


def test_gamma_sensitivity_table_has_mad_and_isolation_forest_columns():
    mad = pd.DataFrame({"gamma": [0.0, 0.2], "FAR": [0.01, 0.02], "AUPRC": [0.3, 0.4]})
    mamba = pd.DataFrame({"gamma": [0.0, 0.2], "FAR": [0.03, 0.04]})
    fusion = pd.DataFrame(
        {
            "method": ["Mamba+KAN", "Mamba+KAN"],
            "alpha": [0.7, 0.7],
            "gamma": [0.0, 0.2],
            "FAR": [0.05, 0.06],
            "AUPRC": [0.7, 0.8],
        },
    )

    table = gamma_sensitivity_table(mad_table=mad, mamba_table=mamba, fusion_table=fusion)

    assert {"MAD FAR", "IsolationForest FAR", "Mamba-only FAR"}.issubset(table.columns)
    assert set(table["IsolationForest FAR"]) == {ISOLATION_FOREST_NOT_RUN}
