from __future__ import annotations

import numpy as np

from steelpark_data_quality.mkd_gov.diffusion_dataset import TARGET_VARIABLES
from steelpark_data_quality.mkd_gov.guided_conditions import GuidedConditionBundle
from steelpark_data_quality.mkd_gov.guided_diffusion_dataset import (
    GuidedDiffusionWindowDataset,
    build_guided_eval_windows,
    bundle_guidance_for_mode,
    guidance_dim_for_mode,
)


def test_guided_dataset_window_shapes_mamba():
    values = np.random.default_rng(1).normal(size=(80, len(TARGET_VARIABLES))).astype(np.float32)
    context = np.zeros((80, 10), dtype=np.float32)
    dataset = GuidedDiffusionWindowDataset(
        values,
        context,
        window_length=32,
        stride=8,
        seed=123,
        guidance_mode="mamba",
    )

    item = dataset[0]

    assert item["x0"].shape == (32, len(TARGET_VARIABLES))
    assert item["guidance"].shape == (32, guidance_dim_for_mode("mamba"))
    assert item["context"].shape == (32, 10)


def test_guided_dataset_window_shapes_mamba_kan():
    values = np.random.default_rng(2).normal(size=(80, len(TARGET_VARIABLES))).astype(np.float32)
    context = np.zeros((80, 10), dtype=np.float32)
    dataset = GuidedDiffusionWindowDataset(
        values,
        context,
        window_length=32,
        stride=8,
        seed=123,
        guidance_mode="mamba_kan",
    )

    item = dataset[0]

    assert item["guidance"].shape == (32, guidance_dim_for_mode("mamba_kan"))


def test_bundle_guidance_for_modes_uses_identical_masks():
    bundle = _bundle()

    mamba = bundle_guidance_for_mode(bundle, guidance_mode="mamba")
    mamba_kan = bundle_guidance_for_mode(bundle, guidance_mode="mamba_kan")

    assert np.array_equal(bundle.raw_masks[0], bundle.raw_masks[1])
    assert mamba.shape == (2, 5, len(TARGET_VARIABLES) * 2)
    assert mamba_kan.shape == (2, 5, len(TARGET_VARIABLES) * 4)


def test_guided_eval_windows_align_with_step6_window_coverage():
    values = np.random.default_rng(3).normal(size=(10, len(TARGET_VARIABLES))).astype(np.float32)
    context = np.zeros((10, 10), dtype=np.float32)
    raw_mask = np.zeros((10, len(TARGET_VARIABLES)), dtype=np.uint8)
    guidance = np.ones((10, guidance_dim_for_mode("mamba")), dtype=np.float32)

    windows = build_guided_eval_windows(
        values,
        context,
        raw_mask,
        guidance,
        window_length=6,
    )

    assert len(windows) == 2
    assert windows[0].valid_length == 6
    assert windows[1].valid_length == 4
    assert windows[1].guidance.shape == (6, guidance_dim_for_mode("mamba"))


def test_target_order_has_no_pnet_columns():
    assert all(not variable.startswith("P_net_gamma_") for variable in TARGET_VARIABLES)


def _bundle() -> GuidedConditionBundle:
    n_masks, n_rows, n_vars = 2, 5, len(TARGET_VARIABLES)
    raw = np.zeros((n_masks, n_rows, n_vars), dtype=np.uint8)
    raw[1] = raw[0]
    return GuidedConditionBundle(
        mask_ids=("raw_a", "raw_b"),
        mask_types=("random_10", "random_10"),
        mask_families=("raw", "raw"),
        variables=TARGET_VARIABLES,
        timestamps=None,
        raw_masks=raw,
        mamba_yhat=np.zeros((n_masks, n_rows, n_vars), dtype=np.float32),
        mamba_available=np.zeros((n_masks, n_rows, n_vars), dtype=np.float32),
        kan_rhat=np.zeros((n_masks, n_rows, n_vars), dtype=np.float32),
        kan_available=np.zeros((n_masks, n_rows, n_vars), dtype=np.float32),
    )
