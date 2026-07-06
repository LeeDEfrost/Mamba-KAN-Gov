from __future__ import annotations

import numpy as np
import pandas as pd

from steelpark_data_quality.mkd_gov.imputation_metrics import (
    build_imputation_result_frame,
    compute_metric_summary,
    empirical_crps,
    smape,
)


def test_mae_rmse_smape_match_known_arrays():
    rows = _rows()
    summary = compute_metric_summary(
        rows,
        train_ranges={"P_kW": 10.0, "PF": 10.0},
        groupby=["target_variable"],
    ).set_index("target_variable")

    p_errors = rows[(rows["target_variable"] == "P_kW") & rows["is_missing"]]
    assert summary.loc["P_kW", "MAE"] == p_errors["absolute_error"].mean()
    assert summary.loc["P_kW", "RMSE"] == np.sqrt(p_errors["squared_error"].mean())
    assert summary.loc["P_kW", "SMAPE"] == smape(p_errors["x_clean"], p_errors["recon_median"])


def test_picp_pinaw_metric_bounds():
    summary = compute_metric_summary(
        _rows(),
        train_ranges={"P_kW": 10.0, "PF": 10.0},
        groupby=["mask_type"],
    )

    assert summary["PICP"].between(0.0, 1.0).all()
    assert (summary["PINAW"] >= 0.0).all()


def test_empirical_crps_is_non_negative():
    samples = np.array(
        [
            [[1.0, 3.0], [2.0, 4.0]],
            [[1.5, 2.5], [2.5, 3.5]],
            [[0.5, 3.5], [1.5, 4.5]],
        ],
    )
    truth = np.array([[1.0, 3.0], [2.0, 4.0]])

    crps = empirical_crps(samples, truth)

    assert crps.shape == truth.shape
    assert (crps >= 0.0).all()


def test_metrics_ignore_non_missing_rows():
    rows = _rows()
    all_count = rows.shape[0]
    missing_count = int(rows["is_missing"].sum())
    summary = compute_metric_summary(
        rows,
        train_ranges={"P_kW": 10.0, "PF": 10.0},
        groupby=["mask_type"],
    )

    assert missing_count < all_count
    assert int(summary["n_missing"].sum()) == missing_count


def test_tables_group_by_mask_type_and_target_variable():
    rows = _rows()
    by_mask = compute_metric_summary(
        rows,
        train_ranges={"P_kW": 10.0, "PF": 10.0},
        groupby=["mask_type"],
    )
    by_variable = compute_metric_summary(
        rows,
        train_ranges={"P_kW": 10.0, "PF": 10.0},
        groupby=["target_variable"],
    )

    assert set(by_mask["mask_type"]) == {"random_5"}
    assert set(by_variable["target_variable"]) == {"P_kW", "PF"}


def _rows() -> pd.DataFrame:
    clean = np.array([[10.0, 90.0], [20.0, 80.0], [30.0, 70.0]])
    samples = np.stack(
        [
            clean + 1.0,
            clean - 1.0,
            clean,
        ],
        axis=0,
    )
    mask = np.array([[1, 0], [1, 1], [0, 1]], dtype=np.uint8)
    observed = np.where(mask.astype(bool), np.nan, clean)
    return build_imputation_result_frame(
        timestamps=pd.Series(pd.date_range("2018-11-01", periods=3, freq="15min")),
        mask_id="random_p05",
        mask_type="random_5",
        missing_rate=0.5,
        block_length=None,
        target_variables=("P_kW", "PF"),
        clean_values=clean,
        observed_masked=observed,
        raw_mask=mask,
        samples=samples,
    )
