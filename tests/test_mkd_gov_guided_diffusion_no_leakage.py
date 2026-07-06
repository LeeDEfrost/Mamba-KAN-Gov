from __future__ import annotations

from pathlib import Path

import numpy as np

from steelpark_data_quality.mkd_gov.diffusion_dataset import load_diffusion_config, prepare_diffusion_data
from tests.test_mkd_gov_anomaly_injection import _feature_dataframe


def test_guided_scaler_fit_train_only():
    config = load_diffusion_config()
    features = _feature_dataframe()
    baseline = prepare_diffusion_data(features, config)

    polluted = features.copy()
    polluted.loc[polluted["timestamp"] >= "2018-09-01", "P_kW"] = 1_000_000.0
    shifted = prepare_diffusion_data(polluted, config)

    assert np.allclose(baseline.scaler.mean, shifted.scaler.mean)
    assert np.allclose(baseline.scaler.scale, shifted.scaler.scale)


def test_guided_training_script_does_not_load_score_files_as_conditions():
    source = Path("scripts/train_mkd_gov_guided_diffusion.py").read_text(encoding="utf-8")

    assert "mamba_scores" not in source
    assert "kan_scores" not in source
    assert "fused_timestamp_scores" not in source
    assert "injection_labels" not in source


def test_guided_dataset_and_imputer_have_no_physical_projection_path():
    dataset_source = Path("src/steelpark_data_quality/mkd_gov/guided_diffusion_dataset.py").read_text(
        encoding="utf-8",
    )
    imputer_source = Path("src/steelpark_data_quality/mkd_gov/guided_diffusion_imputer.py").read_text(
        encoding="utf-8",
    )
    combined = f"{dataset_source}\n{imputer_source}".lower()

    assert "projection" not in dataset_source.lower()
    assert "clip(" not in combined
    assert "p_net_gamma" not in combined


def test_guided_conditions_use_fused_scores_only_for_predicted_repair_masks():
    source = Path("src/steelpark_data_quality/mkd_gov/guided_conditions.py").read_text(encoding="utf-8")

    assert "build_predicted_repair_masks" in source
    assert "score_kan" not in source
    assert "score_mamba" not in source
    assert "kan_unexplained_residual" not in source
    assert "residual_obs" not in source


def test_test_clean_values_are_not_in_guided_condition_storage_terms():
    source = Path("src/steelpark_data_quality/mkd_gov/guided_conditions.py").read_text(encoding="utf-8")

    assert "_clean_eval" not in source
    assert "_obs_eval" not in source
    assert "injected_test" not in source
