from __future__ import annotations

import numpy as np

from scripts.eval_mkd_gov_mamba import _prediction_records
from steelpark_data_quality.mkd_gov.anomaly_injection import build_anomaly_injection
from steelpark_data_quality.mkd_gov.mamba_residual import (
    BASE_TARGETS,
    prepare_gamma_data,
    target_spec_for_gamma,
)
from tests.test_mkd_gov_anomaly_injection import _feature_dataframe


def test_mamba_split_counts_are_correct():
    features = _feature_dataframe()
    injected = build_anomaly_injection(features).injected_test

    prepared = prepare_gamma_data(features, injected, gamma=0.0, sequence_length=96, horizon=1)

    assert prepared.train.metadata.shape[0] == 1200 - 96
    assert prepared.validation.metadata.shape[0] == 200
    assert prepared.test.metadata.shape[0] == 700


def test_sequence_shape_for_l96_h1():
    features = _feature_dataframe()
    injected = build_anomaly_injection(features).injected_test

    prepared = prepare_gamma_data(features, injected, gamma=0.0, sequence_length=96, horizon=1)

    assert prepared.train.x.shape == (1104, 96, len(prepared.input_columns))
    assert prepared.train.y.shape == (1104, len(BASE_TARGETS))


def test_train_scaler_does_not_read_val_or_test():
    features = _feature_dataframe()
    injected = build_anomaly_injection(features).injected_test
    baseline = prepare_gamma_data(features, injected, gamma=0.0, sequence_length=96, horizon=1)

    polluted = features.copy()
    polluted.loc[polluted["timestamp"] >= "2018-09-01", "P_kW"] = 1_000_000.0
    polluted_injected = injected.copy()
    shifted = prepare_gamma_data(polluted, polluted_injected, gamma=0.0, sequence_length=96, horizon=1)

    assert np.allclose(baseline.x_scaler.mean, shifted.x_scaler.mean)
    assert np.allclose(baseline.y_scaler.mean, shifted.y_scaler.mean)


def test_test_residual_inputs_use_obs_and_eval_keeps_clean():
    features = _feature_dataframe()
    anomaly_result = build_anomaly_injection(features)

    prepared = prepare_gamma_data(
        features,
        anomaly_result.injected_test,
        gamma=0.0,
        sequence_length=96,
        horizon=1,
    )
    changed = prepared.test.metadata[
        prepared.test.metadata["P_kW_clean_eval"] != prepared.test.metadata["P_kW_obs_eval"]
    ]

    assert not changed.empty
    assert "P_kW" in prepared.input_columns


def test_gamma_zero_active_target_maps_to_p_kw():
    spec = target_spec_for_gamma(0.0)

    assert spec.target_variables[0] == "P_kW"
    assert spec.injected_obs_columns[0] == "P_kW_obs"
    assert spec.injected_clean_columns[0] == "P_kW_clean"


def test_gamma_net_active_target_uses_safe_pnet_name():
    spec = target_spec_for_gamma(0.8)

    assert spec.target_variables[0] == "P_net_gamma_0_8"
    assert spec.clean_feature_columns[0] == "P_net_gamma_0.8"
    assert spec.injected_obs_columns[0] == "P_net_gamma_0_8_obs"


def test_cross_boundary_warmup_keeps_targets_split_local():
    features = _feature_dataframe()
    injected = build_anomaly_injection(features).injected_test

    prepared = prepare_gamma_data(features, injected, gamma=0.0, sequence_length=96, horizon=1)

    assert prepared.validation.metadata["timestamp"].iloc[0] == features[
        features["timestamp"] >= "2018-09-01"
    ]["timestamp"].iloc[0]
    assert prepared.test.metadata["timestamp"].iloc[0] == injected["timestamp"].iloc[0]


def test_residual_bank_records_keep_split_and_context_semantics():
    features = _feature_dataframe()
    injected = build_anomaly_injection(features).injected_test
    prepared = prepare_gamma_data(features, injected, gamma=0.0, sequence_length=96, horizon=1)
    predictions = np.zeros(
        (prepared.validation.metadata.shape[0], len(prepared.spec.target_variables)),
        dtype=float,
    )

    records = _prediction_records(
        prepared.validation,
        prepared.spec.target_variables,
        predictions,
        gamma=0.0,
        split="val",
    )

    assert set(records["split"]) == {"val"}
    assert np.allclose(records["residual_clean"], records["y_clean"])
    assert np.allclose(records["residual_obs"], records["y_obs"])
    assert {"temperature_c", "PV_proxy", "Wind_proxy"}.issubset(records.columns)
