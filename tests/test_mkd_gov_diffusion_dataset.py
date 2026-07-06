from __future__ import annotations

import numpy as np

from steelpark_data_quality.mkd_gov.diffusion_dataset import (
    TARGET_VARIABLES,
    DiffusionWindowDataset,
    diffusion_context_columns,
    enforce_derived_condition_mask,
    load_diffusion_config,
    prepare_diffusion_data,
)
from tests.test_mkd_gov_anomaly_injection import _feature_dataframe


def test_diffusion_scaler_fit_train_only():
    config = _config()
    features = _feature_dataframe()
    baseline = prepare_diffusion_data(features, config)

    polluted = features.copy()
    polluted.loc[polluted["timestamp"] >= "2018-09-01", "P_kW"] = 1_000_000.0
    shifted = prepare_diffusion_data(polluted, config)

    assert np.allclose(baseline.scaler.mean, shifted.scaler.mean)
    assert np.allclose(baseline.scaler.scale, shifted.scaler.scale)


def test_missing_mask_convention():
    mask = np.zeros((8, len(TARGET_VARIABLES)), dtype=np.uint8)
    mask[1, 0] = 1
    mask[2, 1] = 1

    assert set(np.unique(mask)).issubset({0, 1})
    assert mask[1, 0] == 1
    assert mask[0, 0] == 0


def test_derived_proxy_mask_consistency():
    index = {variable: idx for idx, variable in enumerate(TARGET_VARIABLES)}
    mask = np.zeros((3, len(TARGET_VARIABLES)), dtype=np.uint8)
    mask[0, index["solar_radiation_wh_m2"]] = 1
    mask[1, index["wind_speed_10m"]] = 1

    effective = enforce_derived_condition_mask(mask)

    assert effective[0, index["PV_proxy"]] == 1
    assert effective[1, index["Wind_proxy"]] == 1
    assert effective[2].sum() == 0


def test_pnet_absent_from_diffusion_targets_and_context():
    config = _config()
    prepared = prepare_diffusion_data(_feature_dataframe(), config)

    assert all(not column.startswith("P_net_gamma_") for column in prepared.target_variables)
    assert all(not column.startswith("P_net_gamma_") for column in prepared.context_columns)


def test_diffusion_dataset_window_shape():
    config = _config()
    prepared = prepare_diffusion_data(_feature_dataframe(), config)
    dataset = DiffusionWindowDataset(
        prepared.train_values,
        prepared.train_context,
        window_length=32,
        stride=8,
        seed=123,
    )

    item = dataset[0]

    assert item["x0"].shape == (32, len(TARGET_VARIABLES))
    assert item["raw_mask"].shape == (32, len(TARGET_VARIABLES))
    assert item["effective_mask"].shape == (32, len(TARGET_VARIABLES))
    assert item["context"].shape == (32, len(diffusion_context_columns()))


def _config():
    config = load_diffusion_config()
    config["window"] = {**config["window"], "length": 32, "stride_train": 8}
    return config
