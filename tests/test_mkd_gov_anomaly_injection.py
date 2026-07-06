from __future__ import annotations

import numpy as np
import pandas as pd

from steelpark_data_quality.mkd_gov.anomaly_injection import (
    BLOCK_LENGTH_SUBTYPES,
    CORE_TARGETS,
    POINT_RATE_K_PAIRS,
    build_anomaly_injection,
)
from steelpark_data_quality.mkd_gov.features import GAMMAS, PV_WEIGHT, WIND_WEIGHT


def test_split_counts_are_correct():
    features = _feature_dataframe()

    result = build_anomaly_injection(features)

    assert result.summary["train_rows"] == 1200
    assert result.summary["validation_rows"] == 200
    assert result.summary["test_rows"] == 700
    assert result.injected_test.shape[0] == 700


def test_point_anomaly_count():
    result = build_anomaly_injection(_feature_dataframe())
    expected = (len(CORE_TARGETS) + 1) * sum(
        round(rate * 700)
        for rate, _ in POINT_RATE_K_PAIRS
    )

    labels = result.labels[result.labels["anomaly_type"] == "point"]

    assert labels.shape[0] == expected
    assert result.events[result.events["anomaly_type"] == "point"].shape[0] == (
        len(CORE_TARGETS) * sum(round(rate * 700) for rate, _ in POINT_RATE_K_PAIRS)
    )


def test_block_anomaly_contiguity():
    result = build_anomaly_injection(_feature_dataframe())
    block_events = result.events[result.events["anomaly_type"] == "block"]

    assert block_events.shape[0] == len(CORE_TARGETS) * len(BLOCK_LENGTH_SUBTYPES)
    for event in block_events.to_dict("records"):
        labels = result.labels[result.labels["event_id"] == event["event_id"]].sort_values(
            "timestamp",
        )
        assert labels.shape[0] == event["n_points"]
        assert labels["timestamp"].min() == event["start_time"]
        assert labels["timestamp"].max() == event["end_time"]
        unique_timestamps = labels["timestamp"].drop_duplicates().sort_values()
        assert (unique_timestamps.diff().dropna() == pd.Timedelta(minutes=15)).all()


def test_context_anomaly_keeps_original_load_type_label():
    features = _feature_dataframe()
    result = build_anomaly_injection(features)
    test_features = features[
        (features["timestamp"] >= pd.Timestamp("2018-11-01", tz="Asia/Seoul"))
        & (features["timestamp"] < pd.Timestamp("2019-01-01", tz="Asia/Seoul"))
    ].reset_index(drop=True)

    assert result.injected_test["Load_Type"].equals(test_features["Load_Type"])
    context_labels = result.labels[result.labels["anomaly_type"] == "load_type_context"]
    assert not context_labels.empty


def test_pf_anomaly_changes_pf_only():
    result = build_anomaly_injection(_feature_dataframe())
    pf_labels = result.labels[
        result.labels["anomaly_type"] == "pf_electrical_inconsistency"
    ]
    affected_timestamps = set(pf_labels["timestamp"])
    affected = result.injected_test[result.injected_test["timestamp"].isin(affected_timestamps)]

    assert (affected["PF_obs"] != affected["PF_clean"]).all()
    assert np.allclose(affected["P_kW_obs"], affected["P_kW_clean"])
    assert np.allclose(affected["Q_eff_kVar_obs"], affected["Q_eff_kVar_clean"])


def test_renewable_anomaly_occurs_under_high_proxy_condition():
    features = _feature_dataframe()
    result = build_anomaly_injection(features)
    train = features[features["timestamp"] < pd.Timestamp("2018-09-01", tz="Asia/Seoul")]
    pv_threshold = train["PV_proxy"].quantile(0.8)
    wind_threshold = train["Wind_proxy"].quantile(0.8)
    renewable_labels = result.labels[
        result.labels["anomaly_type"] == "renewable_proxy_coupling"
    ]

    assert not renewable_labels.empty
    merged = renewable_labels.merge(
        result.injected_test[["timestamp", "PV_proxy", "Wind_proxy"]],
        on="timestamp",
        how="left",
    )
    pv_rows = merged[merged["anomaly_subtype"] == "pv_high_netload_shift"]
    wind_rows = merged[merged["anomaly_subtype"] == "wind_high_netload_shift"]
    assert (pv_rows["PV_proxy"] > pv_threshold).all()
    assert (wind_rows["Wind_proxy"] > wind_threshold).all()


def test_labels_have_required_fields_and_no_unintended_overlap():
    result = build_anomaly_injection(_feature_dataframe())
    anomaly_labels = result.labels[result.labels["is_anomaly"]]

    assert anomaly_labels["event_id"].astype(str).str.len().gt(0).all()
    assert anomaly_labels["anomaly_type"].astype(str).str.len().gt(0).all()
    assert not anomaly_labels.duplicated(["timestamp", "target_variable"]).any()
    assert result.summary["checks"]["no_unintended_overlap"]
    assert result.summary["checks"]["event_table_matches_injected_intervals"]


def test_pnet_gamma_zero_is_synced_and_labeled_with_p_kw():
    result = build_anomaly_injection(_feature_dataframe())

    assert np.allclose(result.injected_test["P_net_gamma_0_0_clean"], result.injected_test["P_kW_clean"])
    assert np.allclose(result.injected_test["P_net_gamma_0_0_obs"], result.injected_test["P_kW_obs"])

    p_kw_labels = result.labels[
        (result.labels["target_variable"] == "P_kW") & result.labels["is_anomaly"]
    ]
    pnet0_labels = result.labels[
        (result.labels["target_variable"] == "P_net_gamma_0_0") & result.labels["is_anomaly"]
    ]
    assert set(p_kw_labels["event_id"]) == set(pnet0_labels["event_id"])


def _feature_dataframe() -> pd.DataFrame:
    train_ts = pd.date_range("2018-01-01", periods=1200, freq="15min", tz="Asia/Seoul")
    val_ts = pd.date_range("2018-09-01", periods=200, freq="15min", tz="Asia/Seoul")
    test_ts = pd.date_range("2018-11-01", periods=700, freq="15min", tz="Asia/Seoul")
    timestamp = train_ts.append(val_ts).append(test_ts)
    frame = pd.DataFrame({"timestamp": timestamp})
    frame["hour_of_day"] = frame["timestamp"].dt.hour
    load_types = np.array(["Light_Load", "Medium_Load", "Maximum_Load"])
    frame["Load_Type"] = load_types[np.arange(len(frame)) % len(load_types)]
    load_offset = frame["Load_Type"].map(
        {"Light_Load": 20.0, "Medium_Load": 80.0, "Maximum_Load": 160.0},
    )
    cycle = np.sin(np.arange(len(frame)) / 8.0)
    frame["P_kW"] = load_offset.to_numpy() + 20.0 + 8.0 * cycle
    frame["Q_eff_kVar"] = frame["P_kW"] * 0.25 + 2.0 * np.cos(np.arange(len(frame)) / 5.0)
    frame["PF"] = 92.0 - 4.0 * np.sin(np.arange(len(frame)) / 11.0)
    frame["CO2"] = frame["P_kW"] * 0.01
    solar_cycle = np.clip(np.sin((frame["hour_of_day"].to_numpy() - 6) / 12.0 * np.pi), 0, None)
    frame["solar_radiation_wh_m2"] = solar_cycle * 950.0
    frame["wind_speed_10m"] = 2.0 + (np.arange(len(frame)) % 20) * 0.35
    frame["PV_proxy"] = (frame["solar_radiation_wh_m2"] / 900.0).clip(0.0, 1.0)
    frame["Wind_proxy"] = ((frame["wind_speed_10m"] - 3.0) / 8.0).clip(0.0, 1.0)
    frame["temperature_c"] = 15.0 + 10.0 * np.sin(np.arange(len(frame)) / 96.0)
    combo = PV_WEIGHT * frame["PV_proxy"] + WIND_WEIGHT * frame["Wind_proxy"]
    for gamma in GAMMAS:
        frame[f"P_net_gamma_{gamma:.1f}"] = frame["P_kW"] - gamma * 100.0 * combo
    return frame
