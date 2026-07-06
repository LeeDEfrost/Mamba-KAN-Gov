from __future__ import annotations

import numpy as np

from steelpark_data_quality.mkd_gov.physics_metrics import (
    bound_violation_rate,
    compute_projection_summary,
    pf_error_summary,
    physics_violation_rate,
    proxy_consistency_errors,
    ramp_violation_rate,
)
from steelpark_data_quality.mkd_gov.physical_projection import PhysicalProjectionParams
from tests.test_mkd_gov_physical_projection import _rows


def test_bound_violation_rate_known_values():
    rows = _rows()
    rows.loc[(rows["target_variable"] == "PF") & rows["is_missing"], "recon_median"] = 150.0
    rows.loc[(rows["target_variable"] == "P_kW") & rows["is_missing"], "recon_median"] = 10.0

    rate = bound_violation_rate(rows)

    assert 0.0 < rate < 1.0


def test_ramp_violation_rate_known_values():
    rows = _rows()
    p_rows = rows["target_variable"] == "P_kW"
    rows.loc[p_rows, "recon_median"] = [0.0, 100.0, 200.0]

    rate = ramp_violation_rate(rows, _params(ramp_global=5.0))

    assert rate == 1.0


def test_pf_error_metrics_nonnegative():
    metrics = pf_error_summary(_rows(), _params())

    assert metrics["PFError_mean"] >= 0.0
    assert metrics["PFError_median"] >= 0.0
    assert metrics["PFError_p95"] >= 0.0


def test_proxy_consistency_error_known_values():
    rows = _rows()
    rows.loc[rows["target_variable"] == "solar_radiation_wh_m2", "recon_median"] = 50.0
    rows.loc[rows["target_variable"] == "PV_proxy", "recon_median"] = 0.40

    metrics = proxy_consistency_errors(rows, _params(sr_q99_train=100.0))

    assert np.isclose(metrics["PVConsistencyError"], 0.1, atol=0.1)
    assert metrics["ProxyConsistencyError"] >= metrics["PVConsistencyError"]


def test_physics_violation_rate_uses_train_pf_threshold():
    rows = _rows()
    rows.loc[rows["target_variable"] == "PF", "recon_median"] = 0.0

    low_threshold = physics_violation_rate(rows, _params(pf_error_threshold=0.1), proxy_tolerance=10.0)
    high_threshold = physics_violation_rate(rows, _params(pf_error_threshold=1_000.0), proxy_tolerance=10.0)

    assert low_threshold >= high_threshold


def test_physics_tables_include_before_after_projection():
    rows = _rows()
    projected = rows.copy()
    projected["projection"] = "projected"
    combined = __import__("pandas").concat([rows, projected], ignore_index=True)

    table = compute_projection_summary(
        combined,
        _params(),
        train_ranges={variable: 1.0 for variable in combined["target_variable"].unique()},
        groupby=["method", "projection"],
        proxy_tolerance=1e-6,
    )

    assert {"none", "projected"}.issubset(set(table["projection"]))


def test_physics_summary_handles_multiple_mask_ids_with_same_timestamps():
    rows_a = _rows()
    rows_b = _rows()
    rows_a["mask_id"] = "mask_a"
    rows_b["mask_id"] = "mask_b"
    rows_b.loc[rows_b["target_variable"] == "PF", "recon_median"] = 120.0
    combined = __import__("pandas").concat([rows_a, rows_b], ignore_index=True)

    table = compute_projection_summary(
        combined,
        _params(),
        train_ranges={variable: 1.0 for variable in combined["target_variable"].unique()},
        groupby=["method", "projection"],
        proxy_tolerance=1e-6,
    )

    assert len(table) == 1
    assert table["BoundViolationRate"].iloc[0] >= 0.0


def test_imputation_metrics_reported_with_physics_metrics():
    table = compute_projection_summary(
        _rows(),
        _params(),
        train_ranges={variable: 1.0 for variable in _rows()["target_variable"].unique()},
        groupby=["method", "projection"],
        proxy_tolerance=1e-6,
    )

    assert {"MAE", "RMSE", "PICP", "PINAW"}.issubset(table.columns)
    assert {"BoundViolationRate", "RampViolationRate", "PhysicsViolationRate"}.issubset(table.columns)


def _params(
    *,
    sr_q99_train: float = 100.0,
    ramp_global: float = 5.0,
    pf_error_threshold: float = 10.0,
) -> PhysicalProjectionParams:
    return PhysicalProjectionParams(
        sr_q99_train=sr_q99_train,
        p_scale=100.0,
        ramp_by_load_hour={},
        ramp_by_hour={0: ramp_global},
        ramp_global=ramp_global,
        pf_error_threshold=pf_error_threshold,
    )
