from __future__ import annotations

import numpy as np
import pandas as pd

from steelpark_data_quality.benchmarks.splits import ChronologicalSplit
from steelpark_data_quality.mkd_gov.features import (
    GAMMAS,
    build_acceptance_report,
    build_mkd_features,
    compute_wind_proxy,
    make_mkd_split_masks,
)


def test_build_mkd_features_computes_core_formulas_from_train_split():
    dataframe = _sample_dataframe()
    split = _split()

    result = build_mkd_features(dataframe, split, expected_rows=len(dataframe))
    features = result.dataframe

    assert len(features) == len(dataframe)
    for gamma in GAMMAS:
        assert f"P_net_gamma_{gamma:.1f}" in features.columns

    assert np.allclose(features["P_kW"], features["Usage_kWh"] * 4.0)
    assert np.allclose(
        features["Q_eff_kVar"],
        4.0
        * (
            features["Lagging_Current_Reactive.Power_kVarh"]
            - features["Leading_Current_Reactive_Power_kVarh"]
        ),
    )
    assert np.allclose(
        features["PF"],
        features[["Lagging_Current_Power_Factor", "Leading_Current_Power_Factor"]].min(axis=1),
    )

    split_masks = make_mkd_split_masks(dataframe.sort_values("timestamp")["timestamp"])
    train_rows = int(split_masks.train.sum())
    train = dataframe.sort_values("timestamp").loc[split_masks.train]
    q99_sr = train["solar_radiation_wh_m2"].clip(lower=0.0).quantile(0.99)
    q95_p = (train["Usage_kWh"] * 4.0).quantile(0.95)
    q05_p = (train["Usage_kWh"] * 4.0).quantile(0.05)
    p_scale = q95_p - q05_p

    assert result.summary["split_profile"]["train_rows"] == train_rows
    assert result.summary["split_profile"]["validation_rows"] == 2
    assert result.summary["split_profile"]["test_rows"] == 2
    assert result.summary["train_quantiles"]["Q0.99_SR_train"] == q99_sr
    assert result.summary["train_quantiles"]["Q0.95_P_train"] == q95_p
    assert result.summary["train_quantiles"]["Q0.05_P_train"] == q05_p

    pv_proxy = (features["solar_radiation_wh_m2"].clip(lower=0.0) / (q99_sr + 1e-9)).clip(0.0, 1.0)
    wind_proxy = compute_wind_proxy(features["wind_speed_10m"])
    expected_net = features["P_kW"] - 1.0 * p_scale * (0.6 * pv_proxy + 0.4 * wind_proxy)

    assert np.allclose(features["PV_proxy"], pv_proxy)
    assert np.allclose(features["Wind_proxy"], wind_proxy)
    assert np.allclose(features["P_net_gamma_1.0"], expected_net)
    assert features["PV_proxy"].between(0.0, 1.0).all()
    assert features["Wind_proxy"].between(0.0, 1.0).all()


def test_train_quantiles_ignore_validation_and_test_extremes():
    dataframe = _sample_dataframe()
    dataframe.loc[dataframe.index[-1], "solar_radiation_wh_m2"] = 100_000.0
    dataframe.loc[dataframe.index[-1], "Usage_kWh"] = 100_000.0

    result = build_mkd_features(dataframe, _split(), expected_rows=len(dataframe))
    sorted_frame = dataframe.sort_values("timestamp")
    train = sorted_frame.loc[make_mkd_split_masks(sorted_frame["timestamp"]).train]

    assert result.summary["train_quantiles"]["Q0.99_SR_train"] == train[
        "solar_radiation_wh_m2"
    ].clip(lower=0.0).quantile(0.99)
    assert result.summary["train_quantiles"]["Q0.95_P_train"] == (
        train["Usage_kWh"] * 4.0
    ).quantile(0.95)


def test_acceptance_summary_detects_timestamp_continuity_and_duplicates():
    dataframe = _sample_dataframe()
    dataframe.loc[5, "timestamp"] = dataframe.loc[4, "timestamp"]

    result = build_mkd_features(dataframe, _split(), expected_rows=len(dataframe))

    assert result.summary["duplicate_timestamps"] == 1
    assert not result.summary["timestamp_continuous_15min"]
    assert not result.summary["checks"]["accepted"]


def test_acceptance_report_contains_required_sections():
    result = build_mkd_features(_sample_dataframe(), _split(), expected_rows=10)

    report = build_acceptance_report(result.summary)

    assert "Train-Split Quantiles" in report
    assert "Quantile policy: train split only." in report
    assert "Validation rows: 2" in report
    assert "Test rows: 2" in report
    assert "Key Missing Rates" in report
    assert "Proxy Quantiles" in report
    assert "Negative ratio" in report
    assert "P_net Statistics by Gamma" in report


def test_fixed_date_split_counts_are_reported():
    result = build_mkd_features(_sample_dataframe(), _split(), expected_rows=10)

    assert result.summary["split_profile"]["train_rows"] == 6
    assert result.summary["split_profile"]["validation_rows"] == 2
    assert result.summary["split_profile"]["test_rows"] == 2
    assert result.summary["split_profile"]["train_start"] == "2018-01-01"
    assert result.summary["split_profile"]["validation_start"] == "2018-09-01"
    assert result.summary["split_profile"]["test_start"] == "2018-11-01"
    assert "negative_ratio" in result.summary["p_net_stats"]["1.0"]
    assert "ramp_99" in result.summary["p_net_stats"]["1.0"]


def _split() -> ChronologicalSplit:
    return ChronologicalSplit(
        method="chronological_fraction",
        train=0.6,
        validation=0.2,
        test=0.2,
        leakage_policy="no_future_information",
    )


def _sample_dataframe() -> pd.DataFrame:
    timestamp = pd.DatetimeIndex(
        [
            "2018-01-01 00:00",
            "2018-01-01 00:15",
            "2018-02-01 00:00",
            "2018-03-01 00:00",
            "2018-04-01 00:00",
            "2018-08-31 23:45",
            "2018-09-01 00:00",
            "2018-10-31 23:45",
            "2018-11-01 00:00",
            "2018-12-31 23:45",
        ],
        tz="Asia/Seoul",
    )
    return pd.DataFrame(
        {
            "timestamp": timestamp,
            "Usage_kWh": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 20.0, 30.0, 40.0, 50.0],
            "Lagging_Current_Reactive.Power_kVarh": [
                1.0,
                1.2,
                1.4,
                1.6,
                1.8,
                2.0,
                2.2,
                2.4,
                2.6,
                2.8,
            ],
            "Leading_Current_Reactive_Power_kVarh": [
                0.0,
                0.1,
                0.2,
                0.3,
                0.4,
                0.5,
                0.6,
                0.7,
                0.8,
                0.9,
            ],
            "CO2(tCO2)": [0.1] * 10,
            "Lagging_Current_Power_Factor": [90.0, 91.0, 92.0, 93.0, 94.0] * 2,
            "Leading_Current_Power_Factor": [100.0, 99.0, 98.0, 97.0, 96.0] * 2,
            "solar_radiation_wh_m2": [0.0, 10.0, 100.0, 200.0, 500.0, 900.0, 1200.0, 0.0, -5.0, 50.0],
            "wind_speed_10m": [0.0, 2.0, 3.0, 6.0, 12.0, 20.0, 26.0, 4.0, 8.0, 10.0],
            "temperature_c": [20.0] * 10,
            "relative_humidity_percent": [50.0] * 10,
        },
    )
