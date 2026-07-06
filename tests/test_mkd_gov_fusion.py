from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from steelpark_data_quality.mkd_gov.fusion import (
    apply_empirical_cdf,
    build_fused_timestamp_scores,
    empirical_cdf_from_validation,
    run_fusion,
    validate_timestamp_alignment,
)


def test_timestamp_alignment_requires_split_timestamp_gamma_keys():
    mamba, kan, _, _ = _fusion_inputs()
    broken = kan.iloc[:-1].copy()

    with pytest.raises(ValueError, match="not aligned"):
        validate_timestamp_alignment(mamba, broken)


def test_ecdf_normalization_uses_validation_split_only():
    mamba, _, _, _ = _fusion_inputs()

    refs = empirical_cdf_from_validation(mamba, score_column="score_mamba")
    transformed = apply_empirical_cdf(np.array([0.0, 0.5, 10.0]), refs[0.0])

    assert np.allclose(transformed, np.array([0.0, 0.5, 1.0]))


def test_fused_threshold_uses_validation_split_and_fixed_alpha():
    mamba, kan, _, _ = _fusion_inputs()
    config = _config()

    fused = build_fused_timestamp_scores(mamba, kan, config)
    val_threshold = fused[
        (fused["split"] == "val")
        & (fused["method"] == "Mamba+KAN")
        & (fused["alpha"] == 0.7)
        & (fused["gamma"] == 0.0)
    ]["score_fused"].quantile(config["threshold_quantile"])
    test_threshold = fused[
        (fused["split"] == "test")
        & (fused["method"] == "Mamba+KAN")
        & (fused["alpha"] == 0.7)
        & (fused["gamma"] == 0.0)
    ]["threshold"].iloc[0]

    assert test_threshold == val_threshold
    assert set(fused[fused["method"] == "Mamba+KAN"]["alpha"]) == {0.5, 0.7, 0.9}


def test_run_fusion_outputs_required_tables_and_metrics():
    mamba, kan, mamba_scores, events = _fusion_inputs()

    result = run_fusion(
        mamba_timestamp_scores=mamba,
        kan_timestamp_scores=kan,
        mamba_scores=mamba_scores,
        events=events,
        config=_config(),
    )

    assert result.summary["accepted"]
    assert {"Mamba-only", "KAN-only", "Mamba+KAN"}.issubset(
        set(result.timestamp_scores["method"]),
    )
    assert {"F1", "AUPRC"}.issubset(result.table_by_type.columns)
    assert "FAR" in result.table_by_gamma.columns
    assert "Event_F1" in result.table_by_gamma.columns


def test_fusion_module_does_not_import_diffusion():
    source = Path("src/steelpark_data_quality/mkd_gov/fusion.py").read_text(encoding="utf-8")

    lowered = source.lower()
    assert "import diffusion" not in lowered
    assert "diffusion." not in lowered


def _config() -> dict:
    return {
        "alphas": [0.5, 0.7, 0.9],
        "primary_alpha": 0.7,
        "threshold_quantile": 0.5,
    }


def _fusion_inputs():
    timestamps = pd.to_datetime(
        [
            "2018-09-01 00:00",
            "2018-09-01 00:15",
            "2018-11-01 00:00",
            "2018-11-01 00:15",
        ],
    )
    split = ["val", "val", "test", "test"]
    truth = [False, False, True, False]
    anomaly_types = [[], [], ["point"], []]
    mamba = pd.DataFrame(
        {
            "split": split,
            "timestamp": timestamps,
            "gamma": [0.0, 0.0, 0.0, 0.0],
            "score_mamba": [0.2, 0.8, 1.2, 0.1],
            "threshold": [0.0, 0.0, 0.0, 0.0],
            "is_pred_anomaly": [False, False, False, False],
            "is_true_anomaly_any": truth,
            "anomaly_types_at_timestamp": anomaly_types,
        },
    )
    kan = pd.DataFrame(
        {
            "split": split,
            "timestamp": timestamps,
            "gamma": [0.0, 0.0, 0.0, 0.0],
            "score_kan": [0.3, 0.7, 0.9, 0.2],
            "threshold": [0.0, 0.0, 0.0, 0.0],
            "is_pred_anomaly": [False, False, False, False],
            "is_true_anomaly_any": truth,
            "anomaly_types_at_timestamp": anomaly_types,
        },
    )
    mamba_scores = pd.DataFrame(
        {
            "timestamp": timestamps[2:],
            "split": ["test", "test"],
            "gamma": [0.0, 0.0],
            "target_variable": ["P_kW", "P_kW"],
            "score_mamba": [1.2, 0.1],
            "is_true_anomaly": [True, False],
            "anomaly_type": ["point", ""],
            "anomaly_subtype": ["spike", ""],
            "event_id": ["E1", ""],
        },
    )
    events = pd.DataFrame(
        {
            "start_time": [timestamps[2]],
            "end_time": [timestamps[2]],
            "anomaly_type": ["point"],
        },
    )
    return mamba, kan, mamba_scores, events
