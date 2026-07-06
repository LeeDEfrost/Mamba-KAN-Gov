"""Physical projection utilities for MKD-Gov imputation outputs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import warnings

import numpy as np
import pandas as pd

from steelpark_data_quality.config import CONFIG_DIR, load_yaml
from steelpark_data_quality.mkd_gov.diffusion_dataset import TARGET_VARIABLES
from steelpark_data_quality.mkd_gov.features import (
    EPSILON,
    GAMMAS,
    PV_WEIGHT,
    WIND_WEIGHT,
    SOLAR_RADIATION_COLUMN,
    WIND_CUT_IN,
    WIND_CUT_OUT,
    WIND_RATED,
    WIND_SPEED_COLUMN,
    compute_wind_proxy,
    make_mkd_split_masks,
)

DEFAULT_CONFIG_PATH = CONFIG_DIR / "mkd_gov_physics.yaml"
PROJECTED_COLUMNS = ("recon_mean", "recon_median", "recon_p05", "recon_p95")
CORE_SERIES_COLUMNS = (
    "P_kW",
    "Q_eff_kVar",
    "PF",
    "CO2",
    "solar_radiation_wh_m2",
    "wind_speed_10m",
    "PV_proxy",
    "Wind_proxy",
)
BOUNDS: dict[str, tuple[float | None, float | None]] = {
    "P_kW": (0.0, None),
    "CO2": (0.0, None),
    "PF": (0.0, 100.0),
    "solar_radiation_wh_m2": (0.0, None),
    "wind_speed_10m": (0.0, None),
    "PV_proxy": (0.0, 1.0),
    "Wind_proxy": (0.0, 1.0),
}


@dataclass(frozen=True)
class PhysicalProjectionParams:
    """Train-only physical projection parameters."""

    sr_q99_train: float
    p_scale: float
    ramp_by_load_hour: dict[tuple[str, int], float]
    ramp_by_hour: dict[int, float]
    ramp_global: float
    pf_error_threshold: float
    scaler_fit_split: str = "train"
    threshold_fit_split: str = "train"


def load_physics_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load Step-8 physical projection configuration."""
    return load_yaml(path)


def fit_physical_projection_params(
    features: pd.DataFrame,
    config: dict[str, Any],
) -> PhysicalProjectionParams:
    """Fit all projection thresholds from the MKD-Gov train split only."""
    frame = features.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce", format="mixed")
    if "hour_of_day" not in frame:
        frame["hour_of_day"] = frame["timestamp"].dt.hour
    split_masks = make_mkd_split_masks(frame["timestamp"])
    train = frame.loc[split_masks.train].sort_values("timestamp").reset_index(drop=True)
    if train.empty:
        msg = "Physical projection parameter fitting requires non-empty train split."
        raise ValueError(msg)
    sr_q = float(config["train_quantiles"]["solar_radiation_q"])
    ramp_q = float(config["train_quantiles"]["ramp_q"])
    pf_q = float(config["train_quantiles"]["pf_error_q"])
    sr_q99_train = float(train[SOLAR_RADIATION_COLUMN].astype(float).clip(lower=0.0).quantile(sr_q))
    p_values = train["P_kW"].astype(float)
    p_scale = float(p_values.quantile(0.95) - p_values.quantile(0.05))
    ramp_frame = train[["timestamp", "Load_Type", "hour_of_day", "P_kW"]].copy()
    ramp_frame["abs_ramp"] = ramp_frame["P_kW"].astype(float).diff().abs()
    ramp_frame = ramp_frame.dropna(subset=["abs_ramp"])
    ramp_global = _stable_quantile(ramp_frame["abs_ramp"], ramp_q, fallback=1.0)
    ramp_by_hour = {
        int(hour): _stable_quantile(group["abs_ramp"], ramp_q, fallback=ramp_global)
        for hour, group in ramp_frame.groupby("hour_of_day", dropna=False)
    }
    ramp_by_load_hour = {
        (str(load_type), int(hour)): _stable_quantile(group["abs_ramp"], ramp_q, fallback=ramp_by_hour.get(int(hour), ramp_global))
        for (load_type, hour), group in ramp_frame.groupby(["Load_Type", "hour_of_day"], dropna=False)
    }
    pf_error = pf_error_values(
        train["P_kW"].to_numpy(dtype=float),
        train["Q_eff_kVar"].to_numpy(dtype=float),
        train["PF"].to_numpy(dtype=float),
        epsilon=float(config["projection"]["epsilon"]),
    )
    pf_error_threshold = _stable_quantile(pd.Series(pf_error), pf_q, fallback=1.0)
    return PhysicalProjectionParams(
        sr_q99_train=sr_q99_train,
        p_scale=p_scale,
        ramp_by_load_hour=ramp_by_load_hour,
        ramp_by_hour=ramp_by_hour,
        ramp_global=ramp_global,
        pf_error_threshold=pf_error_threshold,
    )


def project_imputation_results(
    rows: pd.DataFrame,
    *,
    params: PhysicalProjectionParams,
    config: dict[str, Any],
    pf_rho: float | None = None,
) -> pd.DataFrame:
    """Project one method's long-format imputation rows."""
    rho = float(config["projection"]["pf_rho_primary"] if pf_rho is None else pf_rho)
    projected_parts = []
    for (_method, mask_id), group in rows.groupby(["method", "mask_id"], sort=False):
        projected_parts.append(
            _project_one_mask(group.copy(), params=params, config=config, pf_rho=rho),
        )
    return pd.concat(projected_parts, ignore_index=True)


def derive_p_net_columns(
    p_kw: np.ndarray,
    pv_proxy: np.ndarray,
    wind_proxy: np.ndarray,
    *,
    p_scale: float,
) -> dict[str, np.ndarray]:
    """Derive projected P_net gamma columns from P/PV/Wind proxy."""
    renewable = PV_WEIGHT * np.asarray(pv_proxy, dtype=float) + WIND_WEIGHT * np.asarray(
        wind_proxy,
        dtype=float,
    )
    return {
        f"P_net_gamma_{str(f'{gamma:.1f}').replace('.', '_')}_projected": np.asarray(p_kw, dtype=float)
        - float(gamma) * float(p_scale) * renewable
        for gamma in GAMMAS
    }


def pv_proxy_from_solar(
    solar_radiation: np.ndarray | pd.Series,
    *,
    sr_q99_train: float,
    epsilon: float = EPSILON,
) -> np.ndarray:
    """Compute PV proxy from solar radiation using train-only q99 normalization."""
    sr = np.asarray(solar_radiation, dtype=float)
    return np.clip(np.maximum(sr, 0.0) / (float(sr_q99_train) + float(epsilon)), 0.0, 1.0)


def wind_proxy_from_speed(wind_speed: np.ndarray | pd.Series) -> np.ndarray:
    """Compute wind proxy from wind speed using the MKD-Gov turbine curve."""
    return compute_wind_proxy(pd.Series(np.asarray(wind_speed, dtype=float))).to_numpy(dtype=float)


def pf_calc_values(
    p_kw: np.ndarray,
    q_kvar: np.ndarray,
    *,
    epsilon: float = EPSILON,
) -> np.ndarray:
    """Compute PF from active/reactive power magnitudes."""
    p = np.asarray(p_kw, dtype=float)
    q = np.asarray(q_kvar, dtype=float)
    return 100.0 * np.abs(p) / np.sqrt(p**2 + q**2 + float(epsilon))


def pf_error_values(
    p_kw: np.ndarray,
    q_kvar: np.ndarray,
    pf: np.ndarray,
    *,
    epsilon: float = EPSILON,
) -> np.ndarray:
    """Return absolute PF consistency error."""
    return np.abs(np.asarray(pf, dtype=float) - pf_calc_values(p_kw, q_kvar, epsilon=epsilon))


def ramp_threshold_for_row(
    params: PhysicalProjectionParams,
    *,
    load_type: str,
    hour_of_day: int,
) -> float:
    """Return train-only ramp threshold with group fallback."""
    hour = int(hour_of_day)
    return float(
        params.ramp_by_load_hour.get(
            (str(load_type), hour),
            params.ramp_by_hour.get(hour, params.ramp_global),
        ),
    )


def _project_one_mask(
    group: pd.DataFrame,
    *,
    params: PhysicalProjectionParams,
    config: dict[str, Any],
    pf_rho: float,
) -> pd.DataFrame:
    group = group.sort_values(["timestamp", "target_variable"]).reset_index(drop=True)
    timestamps = pd.Index(pd.to_datetime(group["timestamp"].drop_duplicates(), errors="coerce", format="mixed"))
    observed = _wide(group, "x_observed_masked", timestamps)
    missing = _wide(group, "is_missing", timestamps).astype(bool)
    projected_wide: dict[str, pd.DataFrame] = {}
    for column in PROJECTED_COLUMNS:
        candidate = _candidate_wide(group, column, observed, missing, timestamps)
        projected_wide[column] = _project_candidate_wide(
            candidate,
            observed,
            missing,
            group,
            params=params,
            config=config,
            pf_rho=pf_rho,
        )
    _enforce_quantile_order(projected_wide, missing)
    base = group.copy()
    for column in PROJECTED_COLUMNS:
        base[column] = _long_values(projected_wide[column], base)
    base["projection"] = "projected"
    base["pf_rho"] = float(pf_rho)
    base["uncertainty_width"] = base["recon_p95"] - base["recon_p05"]
    base["absolute_error"] = np.abs(base["recon_median"] - base["x_clean"])
    base["squared_error"] = np.square(base["recon_median"] - base["x_clean"])
    base["covered_by_90_interval"] = (
        (base["x_clean"] >= base["recon_p05"]) & (base["x_clean"] <= base["recon_p95"])
    )
    p_net = derive_p_net_columns(
        projected_wide["recon_median"]["P_kW"].to_numpy(dtype=float),
        projected_wide["recon_median"]["PV_proxy"].to_numpy(dtype=float),
        projected_wide["recon_median"]["Wind_proxy"].to_numpy(dtype=float),
        p_scale=params.p_scale,
    )
    timestamp_position = {timestamp: idx for idx, timestamp in enumerate(timestamps)}
    parsed_timestamp = pd.to_datetime(base["timestamp"], errors="coerce", format="mixed")
    positions = parsed_timestamp.map(timestamp_position).to_numpy(dtype=int)
    for column, values in p_net.items():
        base[column] = values[positions]
    return base


def _project_candidate_wide(
    candidate: pd.DataFrame,
    observed: pd.DataFrame,
    missing: pd.DataFrame,
    group: pd.DataFrame,
    *,
    params: PhysicalProjectionParams,
    config: dict[str, Any],
    pf_rho: float,
) -> pd.DataFrame:
    result = candidate.copy()
    if bool(config["projection"]["bounds_enabled"]):
        for variable, (lower, upper) in BOUNDS.items():
            if variable not in result:
                continue
            values = result[variable].to_numpy(dtype=float)
            values = _clip(values, lower, upper)
            mask = missing[variable].to_numpy(dtype=bool)
            result.loc[mask, variable] = values[mask]
    if bool(config["projection"]["ramp_projection_enabled"]) and "P_kW" in result:
        result["P_kW"] = _project_p_ramp(result["P_kW"], observed["P_kW"], missing["P_kW"], group, params)
    if bool(config["projection"]["proxy_recompute_enabled"]):
        _project_proxies(result, missing, params=params, epsilon=float(config["projection"]["epsilon"]))
    if bool(config["projection"]["pf_projection_enabled"]) and {"P_kW", "Q_eff_kVar", "PF"}.issubset(result.columns):
        pf_calc = pf_calc_values(
            result["P_kW"].to_numpy(dtype=float),
            result["Q_eff_kVar"].to_numpy(dtype=float),
            epsilon=float(config["projection"]["epsilon"]),
        )
        pf_values = np.clip((1.0 - pf_rho) * result["PF"].to_numpy(dtype=float) + pf_rho * pf_calc, 0.0, 100.0)
        mask = missing["PF"].to_numpy(dtype=bool)
        result.loc[mask, "PF"] = pf_values[mask]
    return result


def _project_p_ramp(
    p_candidate: pd.Series,
    p_observed: pd.Series,
    p_missing: pd.Series,
    group: pd.DataFrame,
    params: PhysicalProjectionParams,
) -> np.ndarray:
    load_types = _context_series(group, "Load_Type", default="unknown")
    hours = _context_series(group, "hour_of_day", default=None)
    if hours.isna().any():
        hours = pd.Series(pd.to_datetime(p_candidate.index, errors="coerce", format="mixed").hour, index=p_candidate.index)
    values = p_candidate.to_numpy(dtype=float).copy()
    observed_values = p_observed.to_numpy(dtype=float)
    missing_values = p_missing.to_numpy(dtype=bool)
    for idx in range(len(values)):
        if not missing_values[idx]:
            values[idx] = observed_values[idx]
            continue
        if idx == 0:
            values[idx] = max(values[idx], 0.0)
            continue
        threshold = ramp_threshold_for_row(
            params,
            load_type=str(load_types.iloc[idx]),
            hour_of_day=int(hours.iloc[idx]),
        )
        values[idx] = np.clip(values[idx], values[idx - 1] - threshold, values[idx - 1] + threshold)
        values[idx] = max(values[idx], 0.0)
    return values


def _project_proxies(
    result: pd.DataFrame,
    missing: pd.DataFrame,
    *,
    params: PhysicalProjectionParams,
    epsilon: float,
) -> None:
    if {"PV_proxy", "solar_radiation_wh_m2"}.issubset(result.columns):
        mask = missing["PV_proxy"].to_numpy(dtype=bool) | missing["solar_radiation_wh_m2"].to_numpy(dtype=bool)
        values = pv_proxy_from_solar(
            result["solar_radiation_wh_m2"].to_numpy(dtype=float),
            sr_q99_train=params.sr_q99_train,
            epsilon=epsilon,
        )
        result.loc[mask, "PV_proxy"] = values[mask]
    if {"Wind_proxy", "wind_speed_10m"}.issubset(result.columns):
        mask = missing["Wind_proxy"].to_numpy(dtype=bool) | missing["wind_speed_10m"].to_numpy(dtype=bool)
        values = wind_proxy_from_speed(result["wind_speed_10m"].to_numpy(dtype=float))
        result.loc[mask, "Wind_proxy"] = values[mask]


def _candidate_wide(
    group: pd.DataFrame,
    value_column: str,
    observed: pd.DataFrame,
    missing: pd.DataFrame,
    timestamps: pd.Index,
) -> pd.DataFrame:
    recon = _wide(group, value_column, timestamps)
    return observed.where(~missing, recon).astype(float)


def _wide(group: pd.DataFrame, value_column: str, timestamps: pd.Index) -> pd.DataFrame:
    frame = group.pivot(index="timestamp", columns="target_variable", values=value_column)
    frame.index = pd.to_datetime(frame.index, errors="coerce", format="mixed")
    frame = frame.reindex(timestamps)
    return frame.loc[:, TARGET_VARIABLES]


def _long_values(wide: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    parsed_timestamp = pd.to_datetime(rows["timestamp"], errors="coerce", format="mixed")
    row_index = pd.MultiIndex.from_arrays([parsed_timestamp, rows["target_variable"]])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning, message=".*implementation of stack.*")
        stacked = wide.stack(dropna=False)
    return stacked.reindex(row_index).to_numpy(dtype=float)


def _enforce_quantile_order(projected_wide: dict[str, pd.DataFrame], missing: pd.DataFrame) -> None:
    p05 = projected_wide["recon_p05"].to_numpy(dtype=float)
    median = projected_wide["recon_median"].to_numpy(dtype=float)
    p95 = projected_wide["recon_p95"].to_numpy(dtype=float)
    stacked = np.stack([p05, median, p95], axis=0)
    ordered = np.sort(stacked, axis=0)
    mask = missing.to_numpy(dtype=bool)
    for key, values in [
        ("recon_p05", ordered[0]),
        ("recon_median", ordered[1]),
        ("recon_p95", ordered[2]),
    ]:
        current = projected_wide[key].to_numpy(dtype=float)
        current[mask] = values[mask]
        projected_wide[key].iloc[:, :] = current


def _context_series(group: pd.DataFrame, column: str, *, default: Any) -> pd.Series:
    subset = group[group["target_variable"] == "P_kW"].sort_values("timestamp")
    if column in subset:
        return subset[column].reset_index(drop=True)
    if column == "hour_of_day":
        return pd.Series(pd.to_datetime(subset["timestamp"], errors="coerce", format="mixed").dt.hour)
    return pd.Series([default] * subset.shape[0])


def _clip(values: np.ndarray, lower: float | None, upper: float | None) -> np.ndarray:
    result = np.asarray(values, dtype=float)
    if lower is not None:
        result = np.maximum(result, float(lower))
    if upper is not None:
        result = np.minimum(result, float(upper))
    return result


def _stable_quantile(series: pd.Series, quantile: float, *, fallback: float) -> float:
    clean = pd.Series(series, dtype=float).replace([np.inf, -np.inf], np.nan).dropna()
    if clean.empty:
        return float(fallback)
    value = float(clean.quantile(float(quantile)))
    if not np.isfinite(value) or value <= 0.0:
        return float(fallback)
    return value
