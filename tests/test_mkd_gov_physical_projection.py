from __future__ import annotations

import numpy as np

from steelpark_data_quality.mkd_gov.diffusion_dataset import TARGET_VARIABLES
from steelpark_data_quality.mkd_gov.physical_projection import (
    PhysicalProjectionParams,
    fit_physical_projection_params,
    project_imputation_results,
)
from tests.test_mkd_gov_anomaly_injection import _feature_dataframe


def test_projection_preserves_observed_values():
    rows = _rows()
    rows.loc[~rows["is_missing"], "recon_median"] = -999.0

    projected = project_imputation_results(rows, params=_params(), config=_config())
    observed = projected[~projected["is_missing"]]

    assert np.allclose(observed["recon_median"], observed["x_observed_masked"])


def test_projection_applies_only_to_missing_positions():
    rows = _rows()
    rows.loc[~rows["is_missing"], ["recon_p05", "recon_median", "recon_p95"]] = -100.0

    projected = project_imputation_results(rows, params=_params(), config=_config())
    observed = projected[~projected["is_missing"]]

    for column in ["recon_p05", "recon_median", "recon_p95"]:
        assert np.allclose(observed[column], observed["x_observed_masked"])


def test_projection_enforces_bounds():
    rows = _rows()
    bad_values = {
        "P_kW": -10.0,
        "PF": 150.0,
        "CO2": -1.0,
        "solar_radiation_wh_m2": -20.0,
        "wind_speed_10m": -2.0,
        "PV_proxy": 2.0,
        "Wind_proxy": -1.0,
    }
    for variable, value in bad_values.items():
        mask = (rows["target_variable"] == variable) & rows["is_missing"]
        rows.loc[mask, ["recon_p05", "recon_median", "recon_p95"]] = value

    projected = project_imputation_results(rows, params=_params(), config=_config())
    missing = projected[projected["is_missing"]]

    assert (missing.loc[missing["target_variable"] == "P_kW", "recon_median"] >= 0).all()
    assert (missing.loc[missing["target_variable"] == "PF", "recon_median"].between(0, 100)).all()
    assert (missing.loc[missing["target_variable"] == "CO2", "recon_median"] >= 0).all()
    assert (missing.loc[missing["target_variable"] == "solar_radiation_wh_m2", "recon_median"] >= 0).all()
    assert (missing.loc[missing["target_variable"] == "wind_speed_10m", "recon_median"] >= 0).all()
    assert (missing.loc[missing["target_variable"] == "PV_proxy", "recon_median"].between(0, 1)).all()
    assert (missing.loc[missing["target_variable"] == "Wind_proxy", "recon_median"].between(0, 1)).all()


def test_projection_recomputes_proxy_consistency():
    rows = _rows()
    timestamp = rows["timestamp"].min()
    rows.loc[(rows["timestamp"] == timestamp) & (rows["target_variable"] == "solar_radiation_wh_m2"), "is_missing"] = True
    rows.loc[(rows["timestamp"] == timestamp) & (rows["target_variable"] == "PV_proxy"), "is_missing"] = True
    rows.loc[(rows["timestamp"] == timestamp) & (rows["target_variable"] == "solar_radiation_wh_m2"), ["recon_p05", "recon_median", "recon_p95"]] = 500.0
    rows.loc[(rows["timestamp"] == timestamp) & (rows["target_variable"] == "PV_proxy"), ["recon_p05", "recon_median", "recon_p95"]] = 0.99

    projected = project_imputation_results(rows, params=_params(sr_q99_train=1000.0), config=_config())
    pv = projected[
        (projected["timestamp"] == timestamp) & (projected["target_variable"] == "PV_proxy")
    ]["recon_median"].iloc[0]

    assert np.isclose(pv, 0.5)


def test_ramp_thresholds_fit_train_only():
    features = _feature_dataframe()
    baseline = fit_physical_projection_params(features, _config())
    polluted = features.copy()
    polluted.loc[polluted["timestamp"] >= "2018-09-01", "P_kW"] = 1_000_000.0

    shifted = fit_physical_projection_params(polluted, _config())

    assert baseline.ramp_global == shifted.ramp_global
    assert baseline.ramp_by_hour == shifted.ramp_by_hour


def test_projection_does_not_use_test_clean_values():
    rows_a = _rows()
    rows_b = rows_a.copy()
    rows_a.loc[rows_a["is_missing"], "x_clean"] = 9999.0
    rows_b.loc[rows_b["is_missing"], "x_clean"] = -9999.0

    projected_a = project_imputation_results(rows_a, params=_params(), config=_config())
    projected_b = project_imputation_results(rows_b, params=_params(), config=_config())

    assert np.allclose(projected_a["recon_median"], projected_b["recon_median"])


def test_pnet_derived_after_projection():
    projected = project_imputation_results(_rows(), params=_params(p_scale=10.0), config=_config())

    assert "P_net_gamma_0_0_projected" in projected.columns
    assert "P_net_gamma_1_0_projected" in projected.columns
    p_rows = projected[projected["target_variable"] == "P_kW"]
    assert np.allclose(p_rows["P_net_gamma_0_0_projected"], p_rows["recon_median"])


def test_projection_quantile_order():
    rows = _rows()
    rows.loc[rows["is_missing"], "recon_p05"] = 100.0
    rows.loc[rows["is_missing"], "recon_median"] = 50.0
    rows.loc[rows["is_missing"], "recon_p95"] = 25.0

    projected = project_imputation_results(rows, params=_params(), config=_config())
    missing = projected[projected["is_missing"]]

    assert (missing["recon_p05"] <= missing["recon_median"]).all()
    assert (missing["recon_median"] <= missing["recon_p95"]).all()


def _rows():
    timestamps = np.array(["2018-11-01 00:00", "2018-11-01 00:15", "2018-11-01 00:30"], dtype=object)
    base = {
        "P_kW": 10.0,
        "Q_eff_kVar": 2.0,
        "PF": 95.0,
        "CO2": 0.1,
        "temperature_c": 20.0,
        "solar_radiation_wh_m2": 100.0,
        "wind_speed_10m": 5.0,
        "PV_proxy": 0.1,
        "Wind_proxy": 0.05,
    }
    records = []
    for timestamp in timestamps:
        for variable in TARGET_VARIABLES:
            missing = variable in {
                "P_kW",
                "PF",
                "CO2",
                "solar_radiation_wh_m2",
                "wind_speed_10m",
                "PV_proxy",
                "Wind_proxy",
            }
            clean = base[variable]
            observed = np.nan if missing else clean
            records.append(
                {
                    "timestamp": timestamp,
                    "mask_id": "mask_a",
                    "mask_type": "random_10",
                    "mask_family": "raw",
                    "mask_source": "raw",
                    "method": "Unit",
                    "target_variable": variable,
                    "x_clean": clean,
                    "x_observed_masked": observed,
                    "is_missing": missing,
                    "recon_mean": clean,
                    "recon_median": clean,
                    "recon_p05": clean - 1.0,
                    "recon_p95": clean + 1.0,
                    "uncertainty_width": 2.0,
                    "absolute_error": 0.0,
                    "squared_error": 0.0,
                    "covered_by_90_interval": True,
                    "crps": 0.0,
                    "projection": "none",
                    "pf_rho": np.nan,
                },
            )
    import pandas as pd

    return pd.DataFrame(records)


def _params(sr_q99_train: float = 1000.0, p_scale: float = 100.0) -> PhysicalProjectionParams:
    return PhysicalProjectionParams(
        sr_q99_train=sr_q99_train,
        p_scale=p_scale,
        ramp_by_load_hour={},
        ramp_by_hour={0: 5.0},
        ramp_global=5.0,
        pf_error_threshold=10.0,
    )


def _config():
    return {
        "projection": {
            "bounds_enabled": True,
            "proxy_recompute_enabled": True,
            "ramp_projection_enabled": True,
            "pf_projection_enabled": True,
            "pf_rho_primary": 0.5,
            "pf_rho_values": [0.0, 0.25, 0.5, 1.0],
            "proxy_tolerance": 1e-6,
            "epsilon": 1e-9,
        },
        "train_quantiles": {
            "solar_radiation_q": 0.99,
            "ramp_q": 0.99,
            "pf_error_q": 0.95,
        },
    }
