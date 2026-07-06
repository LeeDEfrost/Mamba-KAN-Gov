"""Physics consistency metrics for MKD-Gov projected imputations."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from steelpark_data_quality.mkd_gov.diffusion_dataset import TARGET_VARIABLES
from steelpark_data_quality.mkd_gov.imputation_metrics import compute_metric_summary
from steelpark_data_quality.mkd_gov.physical_projection import (
    BOUNDS,
    PhysicalProjectionParams,
    pf_error_values,
    pv_proxy_from_solar,
    ramp_threshold_for_row,
    wind_proxy_from_speed,
)

PHYSICS_METRIC_COLUMNS = (
    "BoundViolationRate",
    "RampViolationRate",
    "PFError_mean",
    "PFError_median",
    "PFError_p95",
    "PVConsistencyError",
    "WindConsistencyError",
    "ProxyConsistencyError",
    "PhysicsViolationRate",
)


def bound_violation_rate(rows: pd.DataFrame) -> float:
    """Compute bound violation rate on reconstructed missing cells."""
    missing = rows[rows["is_missing"] & rows["target_variable"].isin(BOUNDS)].copy()
    if missing.empty:
        return 0.0
    violation = np.zeros(missing.shape[0], dtype=bool)
    values = missing["recon_median"].to_numpy(dtype=float)
    for variable, (lower, upper) in BOUNDS.items():
        mask = missing["target_variable"].astype(str).to_numpy() == variable
        if lower is not None:
            violation[mask] |= values[mask] < float(lower)
        if upper is not None:
            violation[mask] |= values[mask] > float(upper)
    return float(violation.mean())


def ramp_violation_rate(rows: pd.DataFrame, params: PhysicalProjectionParams) -> float:
    """Compute ramp violation rate for the assembled P_kW series."""
    wide, missing = _wide_series(rows)
    if "P_kW" not in wide or wide.shape[0] <= 1:
        return 0.0
    p = wide["P_kW"].to_numpy(dtype=float)
    load_types = _load_type_series(rows, wide.index)
    hours = pd.Series(wide.index).dt.hour.to_numpy(dtype=int)
    violations = []
    for idx in range(1, len(p)):
        threshold = ramp_threshold_for_row(
            params,
            load_type=str(load_types[idx]),
            hour_of_day=int(hours[idx]),
        )
        violations.append(abs(float(p[idx] - p[idx - 1])) > threshold)
    return float(np.mean(violations)) if violations else 0.0


def pf_error_summary(rows: pd.DataFrame, params: PhysicalProjectionParams) -> dict[str, float]:
    """Compute PF consistency error summary."""
    wide, missing = _wide_series(rows)
    if not {"P_kW", "Q_eff_kVar", "PF"}.issubset(wide.columns):
        return {"PFError_mean": 0.0, "PFError_median": 0.0, "PFError_p95": 0.0}
    relevant = (
        missing[["P_kW", "Q_eff_kVar", "PF"]].any(axis=1).to_numpy(dtype=bool)
        if {"P_kW", "Q_eff_kVar", "PF"}.issubset(missing.columns)
        else np.ones(wide.shape[0], dtype=bool)
    )
    if not relevant.any():
        relevant = np.ones(wide.shape[0], dtype=bool)
    errors = pf_error_values(
        wide["P_kW"].to_numpy(dtype=float),
        wide["Q_eff_kVar"].to_numpy(dtype=float),
        wide["PF"].to_numpy(dtype=float),
    )[relevant]
    return {
        "PFError_mean": float(np.mean(errors)) if len(errors) else 0.0,
        "PFError_median": float(np.median(errors)) if len(errors) else 0.0,
        "PFError_p95": float(np.quantile(errors, 0.95)) if len(errors) else 0.0,
    }


def proxy_consistency_errors(
    rows: pd.DataFrame,
    params: PhysicalProjectionParams,
) -> dict[str, float]:
    """Compute PV and wind proxy consistency errors."""
    wide, missing = _wide_series(rows)
    pv_error = 0.0
    wind_error = 0.0
    if {"PV_proxy", "solar_radiation_wh_m2"}.issubset(wide.columns):
        relevant = missing[["PV_proxy", "solar_radiation_wh_m2"]].any(axis=1).to_numpy(dtype=bool)
        if not relevant.any():
            relevant = np.ones(wide.shape[0], dtype=bool)
        expected = pv_proxy_from_solar(
            wide["solar_radiation_wh_m2"].to_numpy(dtype=float),
            sr_q99_train=params.sr_q99_train,
        )
        pv_error = float(np.mean(np.abs(wide["PV_proxy"].to_numpy(dtype=float)[relevant] - expected[relevant])))
    if {"Wind_proxy", "wind_speed_10m"}.issubset(wide.columns):
        relevant = missing[["Wind_proxy", "wind_speed_10m"]].any(axis=1).to_numpy(dtype=bool)
        if not relevant.any():
            relevant = np.ones(wide.shape[0], dtype=bool)
        expected = wind_proxy_from_speed(wide["wind_speed_10m"].to_numpy(dtype=float))
        wind_error = float(
            np.mean(np.abs(wide["Wind_proxy"].to_numpy(dtype=float)[relevant] - expected[relevant])),
        )
    return {
        "PVConsistencyError": pv_error,
        "WindConsistencyError": wind_error,
        "ProxyConsistencyError": float(max(pv_error, wind_error)),
    }


def physics_violation_rate(
    rows: pd.DataFrame,
    params: PhysicalProjectionParams,
    *,
    proxy_tolerance: float,
) -> float:
    """Compute timestamp-level composite physical violation rate."""
    wide, missing = _wide_series(rows)
    if wide.empty:
        return 0.0
    violation = np.zeros(wide.shape[0], dtype=bool)
    for variable, (lower, upper) in BOUNDS.items():
        if variable not in wide.columns or variable not in missing.columns:
            continue
        relevant = missing[variable].to_numpy(dtype=bool)
        values = wide[variable].to_numpy(dtype=float)
        if lower is not None:
            violation |= relevant & (values < float(lower))
        if upper is not None:
            violation |= relevant & (values > float(upper))
    if "P_kW" in wide and wide.shape[0] > 1:
        p = wide["P_kW"].to_numpy(dtype=float)
        load_types = _load_type_series(rows, wide.index)
        hours = pd.Series(wide.index).dt.hour.to_numpy(dtype=int)
        for idx in range(1, len(p)):
            threshold = ramp_threshold_for_row(
                params,
                load_type=str(load_types[idx]),
                hour_of_day=int(hours[idx]),
            )
            violation[idx] |= abs(float(p[idx] - p[idx - 1])) > threshold
    if {"P_kW", "Q_eff_kVar", "PF"}.issubset(wide.columns):
        pf_errors = pf_error_values(
            wide["P_kW"].to_numpy(dtype=float),
            wide["Q_eff_kVar"].to_numpy(dtype=float),
            wide["PF"].to_numpy(dtype=float),
        )
        violation |= pf_errors > float(params.pf_error_threshold)
    if {"PV_proxy", "solar_radiation_wh_m2"}.issubset(wide.columns):
        expected = pv_proxy_from_solar(
            wide["solar_radiation_wh_m2"].to_numpy(dtype=float),
            sr_q99_train=params.sr_q99_train,
        )
        violation |= np.abs(wide["PV_proxy"].to_numpy(dtype=float) - expected) > float(proxy_tolerance)
    if {"Wind_proxy", "wind_speed_10m"}.issubset(wide.columns):
        expected = wind_proxy_from_speed(wide["wind_speed_10m"].to_numpy(dtype=float))
        violation |= np.abs(wide["Wind_proxy"].to_numpy(dtype=float) - expected) > float(proxy_tolerance)
    return float(violation.mean())


def compute_physics_metrics(
    rows: pd.DataFrame,
    params: PhysicalProjectionParams,
    *,
    proxy_tolerance: float,
) -> dict[str, float]:
    """Compute all physics metrics for one group of long-format rows."""
    pf = pf_error_summary(rows, params)
    proxy = proxy_consistency_errors(rows, params)
    return {
        "BoundViolationRate": bound_violation_rate(rows),
        "RampViolationRate": ramp_violation_rate(rows, params),
        **pf,
        **proxy,
        "PhysicsViolationRate": physics_violation_rate(
            rows,
            params,
            proxy_tolerance=proxy_tolerance,
        ),
    }


def compute_physics_summary(
    rows: pd.DataFrame,
    params: PhysicalProjectionParams,
    *,
    groupby: list[str],
    proxy_tolerance: float,
) -> pd.DataFrame:
    """Compute grouped physics consistency metrics."""
    if "target_variable" in groupby:
        return _compute_variable_physics_summary(rows, groupby=groupby)

    summaries: list[dict[str, Any]] = []
    for keys, group in rows.groupby(groupby, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        metrics = _compute_group_physics_metrics(
            group,
            params,
            proxy_tolerance=proxy_tolerance,
        )
        summaries.append(
            {
                **dict(zip(groupby, keys, strict=True)),
                **metrics,
            },
        )
    if not summaries:
        return pd.DataFrame(columns=[*groupby, *PHYSICS_METRIC_COLUMNS])
    return pd.DataFrame(summaries).sort_values(groupby).reset_index(drop=True)


def _compute_variable_physics_summary(rows: pd.DataFrame, *, groupby: list[str]) -> pd.DataFrame:
    """Compute variable-level physics metrics without cross-variable pivots."""
    summaries: list[dict[str, Any]] = []
    for keys, group in rows.groupby(groupby, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {column: 0.0 for column in PHYSICS_METRIC_COLUMNS}
        row["BoundViolationRate"] = bound_violation_rate(group)
        row["PhysicsViolationRate"] = row["BoundViolationRate"]
        summaries.append({**dict(zip(groupby, keys, strict=True)), **row})
    if not summaries:
        return pd.DataFrame(columns=[*groupby, *PHYSICS_METRIC_COLUMNS])
    return pd.DataFrame(summaries).sort_values(groupby).reset_index(drop=True)


def _compute_group_physics_metrics(
    group: pd.DataFrame,
    params: PhysicalProjectionParams,
    *,
    proxy_tolerance: float,
) -> dict[str, float]:
    """Compute physics metrics for one reporting group.

    Reporting groups such as ``method/projection`` contain many mask_id-specific
    complete time series. Physics checks must run inside each mask series before
    aggregation, otherwise timestamp-target pairs are duplicated during pivot.
    """
    duplicate_pairs = group.duplicated(["timestamp", "target_variable"]).any()
    if not duplicate_pairs:
        return compute_physics_metrics(group, params, proxy_tolerance=proxy_tolerance)
    if "mask_id" not in group.columns:
        deduped = group.drop_duplicates(["timestamp", "target_variable"], keep="last")
        return compute_physics_metrics(deduped, params, proxy_tolerance=proxy_tolerance)

    per_mask = [
        compute_physics_metrics(mask_group, params, proxy_tolerance=proxy_tolerance)
        for _, mask_group in group.groupby("mask_id", dropna=False)
    ]
    if not per_mask:
        return {column: 0.0 for column in PHYSICS_METRIC_COLUMNS}
    return {
        column: float(np.mean([metrics[column] for metrics in per_mask]))
        for column in PHYSICS_METRIC_COLUMNS
    }


def compute_projection_summary(
    rows: pd.DataFrame,
    params: PhysicalProjectionParams,
    *,
    train_ranges: dict[str, float],
    groupby: list[str],
    proxy_tolerance: float,
) -> pd.DataFrame:
    """Combine imputation and physics metrics by group."""
    imputation = compute_metric_summary(rows, train_ranges=train_ranges, groupby=groupby)
    physics = compute_physics_summary(
        rows,
        params,
        groupby=groupby,
        proxy_tolerance=proxy_tolerance,
    )
    if imputation.empty:
        return physics
    return imputation.merge(physics, on=groupby, how="left")


def variable_bound_violation_summary(rows: pd.DataFrame, *, groupby: list[str]) -> pd.DataFrame:
    """Compute variable-level bound violation rates on missing cells."""
    summaries = []
    for keys, group in rows.groupby(groupby, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        missing = group[group["is_missing"]].copy()
        rate = 0.0
        variable = str(group["target_variable"].iloc[0]) if "target_variable" in group else ""
        if not missing.empty and variable in BOUNDS:
            lower, upper = BOUNDS[variable]
            values = missing["recon_median"].to_numpy(dtype=float)
            violation = np.zeros(len(values), dtype=bool)
            if lower is not None:
                violation |= values < float(lower)
            if upper is not None:
                violation |= values > float(upper)
            rate = float(violation.mean())
        summaries.append({**dict(zip(groupby, keys, strict=True)), "BoundViolationRate": rate})
    return pd.DataFrame(summaries).sort_values(groupby).reset_index(drop=True)


def _wide_series(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = rows.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce", format="mixed")
    observed = frame.pivot(index="timestamp", columns="target_variable", values="x_observed_masked")
    recon = frame.pivot(index="timestamp", columns="target_variable", values="recon_median")
    missing = frame.pivot(index="timestamp", columns="target_variable", values="is_missing").astype(bool)
    observed = observed.reindex(columns=TARGET_VARIABLES)
    recon = recon.reindex(columns=TARGET_VARIABLES)
    missing = pd.DataFrame(
        missing.reindex(columns=TARGET_VARIABLES).to_numpy(dtype=bool, na_value=False),
        index=missing.index,
        columns=TARGET_VARIABLES,
    )
    wide = observed.where(~missing, recon).astype(float)
    return wide, missing


def _load_type_series(rows: pd.DataFrame, timestamps: pd.Index) -> np.ndarray:
    if "Load_Type" not in rows.columns:
        return np.asarray(["unknown"] * len(timestamps), dtype=object)
    frame = rows[["timestamp", "Load_Type"]].drop_duplicates("timestamp")
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce", format="mixed")
    return frame.set_index("timestamp").reindex(timestamps)["Load_Type"].fillna("unknown").to_numpy(
        dtype=object,
    )
