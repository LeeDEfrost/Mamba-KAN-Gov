from __future__ import annotations

import numpy as np
import pandas as pd

from steelpark_data_quality.mkd_gov.diffusion_dataset import TARGET_VARIABLES
from steelpark_data_quality.mkd_gov.guided_conditions import (
    CORE_GUIDANCE_VARIABLES,
    GuidedConditionBundle,
    build_predicted_repair_masks,
    guided_condition_checks,
    mask_aware_forward_fill,
)


def test_mask_aware_forward_fill_never_uses_clean_masked_value():
    values = np.array([[1.0, 10.0], [999.0, 11.0], [9999.0, 12.0]], dtype=np.float32)
    mask = np.array([[0, 0], [1, 0], [1, 0]], dtype=np.uint8)
    train_medians = np.array([5.0, 50.0], dtype=np.float32)

    filled = mask_aware_forward_fill(values, mask, train_medians=train_medians)

    assert filled[1, 0] == 1.0
    assert filled[2, 0] == 1.0
    assert filled[1, 0] != 999.0
    assert filled[2, 0] != 9999.0


def test_mask_aware_forward_fill_uses_train_median_before_first_observation():
    values = np.array([[100.0], [2.0]], dtype=np.float32)
    mask = np.array([[1], [0]], dtype=np.uint8)

    filled = mask_aware_forward_fill(values, mask, train_medians=np.array([7.5], dtype=np.float32))

    assert filled[0, 0] == 7.5
    assert filled[1, 0] == 2.0


def test_mamba_guidance_flags_only_core_four_variables():
    n_masks, n_rows, n_vars = 2, 4, len(TARGET_VARIABLES)
    available = np.zeros((n_masks, n_rows, n_vars), dtype=np.float32)
    core_indices = [TARGET_VARIABLES.index(variable) for variable in CORE_GUIDANCE_VARIABLES]
    available[:, :, core_indices] = 1.0
    bundle = GuidedConditionBundle(
        mask_ids=("raw_a", "oracle_repair_raw_a"),
        mask_types=("random_10", "oracle_repair_random_10"),
        mask_families=("raw", "oracle_repair"),
        variables=TARGET_VARIABLES,
        timestamps=pd.Series(pd.date_range("2018-11-01", periods=n_rows, freq="15min")),
        raw_masks=np.zeros((n_masks, n_rows, n_vars), dtype=np.uint8),
        mamba_yhat=np.zeros((n_masks, n_rows, n_vars), dtype=np.float32),
        mamba_available=available,
    )
    mk_bundle = GuidedConditionBundle(
        mask_ids=("raw_a", "oracle_repair_raw_a", "predicted_repair_raw_a"),
        mask_types=("random_10", "oracle_repair_random_10", "predicted_repair_random_10"),
        mask_families=("raw", "oracle_repair", "predicted_repair"),
        variables=TARGET_VARIABLES,
        timestamps=bundle.timestamps,
        raw_masks=np.zeros((3, n_rows, n_vars), dtype=np.uint8),
        mamba_yhat=np.zeros((3, n_rows, n_vars), dtype=np.float32),
        mamba_available=np.pad(available[:1], ((0, 2), (0, 0), (0, 0))),
        kan_rhat=np.zeros((3, n_rows, n_vars), dtype=np.float32),
        kan_available=np.zeros((3, n_rows, n_vars), dtype=np.float32),
    )

    checks = guided_condition_checks(
        mamba_bundle=mk_bundle,
        mamba_kan_bundle=mk_bundle,
        guided_config={"guidance": {"fill_strategy": "forward_fill_train_median"}},
    )

    assert checks["mamba_guidance_only_covers_core_four_variables"]
    assert checks["kan_guidance_uses_predicted_residual_not_observed_residual"]


def test_predicted_repair_mask_uses_fused_prediction_not_true_labels(tmp_path):
    timestamps = pd.date_range("2018-11-01", periods=4, freq="15min")
    fused = pd.DataFrame(
        {
            "split": ["test"] * 4,
            "timestamp": timestamps,
            "gamma": [0.0] * 4,
            "method": ["Mamba+KAN"] * 4,
            "alpha": [0.7] * 4,
            "is_pred_anomaly": [False, True, False, True],
            "is_true_anomaly_any": [True, False, True, False],
        },
    )
    fused_path = tmp_path / "fused.parquet"
    fused.to_parquet(fused_path)
    base_mask = np.zeros((4, len(TARGET_VARIABLES)), dtype=np.uint8)

    repaired = build_predicted_repair_masks(
        base_masks={"random_p10": base_mask},
        test_timestamps=pd.Series(timestamps),
        guided_config={
            "guidance": {
                "fused_timestamp_scores": str(fused_path),
                "primary_method": "Mamba+KAN",
                "primary_alpha": 0.7,
                "gamma": 0.0,
                "predicted_repair_project_variables": list(CORE_GUIDANCE_VARIABLES),
            },
        },
    )

    mask = repaired["predicted_repair_random_p10"]
    core_indices = [TARGET_VARIABLES.index(variable) for variable in CORE_GUIDANCE_VARIABLES]
    assert mask[1, core_indices].all()
    assert mask[3, core_indices].all()
    assert mask[0, core_indices].sum() == 0
    assert mask[2, core_indices].sum() == 0


def test_guided_condition_checks_reject_pnet_reconstruction_variable():
    bundle = GuidedConditionBundle(
        mask_ids=("raw_a",),
        mask_types=("random_10",),
        mask_families=("raw",),
        variables=("P_net_gamma_0_0",),
        timestamps=pd.Series(pd.date_range("2018-11-01", periods=1, freq="15min")),
        raw_masks=np.zeros((1, 1, 1), dtype=np.uint8),
        mamba_yhat=np.zeros((1, 1, 1), dtype=np.float32),
        mamba_available=np.zeros((1, 1, 1), dtype=np.float32),
        kan_rhat=np.zeros((1, 1, 1), dtype=np.float32),
        kan_available=np.zeros((1, 1, 1), dtype=np.float32),
    )

    checks = guided_condition_checks(
        mamba_bundle=bundle,
        mamba_kan_bundle=bundle,
        guided_config={"guidance": {"fill_strategy": "forward_fill_train_median"}},
    )

    assert not checks["p_net_gamma_not_used_as_reconstruction_variable"]
