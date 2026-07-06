"""Imputation metrics for MKD-Gov diffusion-only reconstruction."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


METRIC_COLUMNS = ("MAE", "RMSE", "SMAPE", "PICP", "PINAW", "CRPS", "n_missing")


def build_imputation_result_frame(
    *,
    timestamps: pd.Series,
    mask_id: str,
    mask_type: str,
    missing_rate: float,
    block_length: int | float | None,
    target_variables: tuple[str, ...],
    clean_values: np.ndarray,
    observed_masked: np.ndarray,
    raw_mask: np.ndarray,
    samples: np.ndarray,
) -> pd.DataFrame:
    """Build long-format imputation rows for one mask."""
    mean = samples.mean(axis=0)
    median = np.quantile(samples, 0.5, axis=0)
    p05 = np.quantile(samples, 0.05, axis=0)
    p95 = np.quantile(samples, 0.95, axis=0)
    crps = empirical_crps(samples, clean_values)
    n_rows, n_variables = clean_values.shape
    timestamp_values = np.repeat(pd.to_datetime(timestamps.iloc[:n_rows]).to_numpy(), n_variables)
    variable_values = np.tile(np.asarray(target_variables, dtype=object), n_rows)
    clean_flat = clean_values.reshape(-1)
    median_flat = median.reshape(-1)
    p05_flat = p05.reshape(-1)
    p95_flat = p95.reshape(-1)
    return pd.DataFrame(
        {
            "timestamp": timestamp_values,
            "mask_id": mask_id,
            "mask_type": mask_type,
            "missing_rate": float(missing_rate),
            "block_length": _none_to_nan(block_length),
            "target_variable": variable_values,
            "x_clean": clean_flat,
            "x_observed_masked": observed_masked.reshape(-1),
            "is_missing": raw_mask.reshape(-1).astype(bool),
            "recon_mean": mean.reshape(-1),
            "recon_median": median_flat,
            "recon_p05": p05_flat,
            "recon_p95": p95_flat,
            "uncertainty_width": p95_flat - p05_flat,
            "absolute_error": np.abs(median_flat - clean_flat),
            "squared_error": np.square(median_flat - clean_flat),
            "covered_by_90_interval": (clean_flat >= p05_flat) & (clean_flat <= p95_flat),
            "crps": crps.reshape(-1),
        },
    )


def empirical_crps(samples: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Compute empirical CRPS for ensemble samples."""
    sample_values = np.asarray(samples, dtype=float)
    truth_values = np.asarray(truth, dtype=float)
    term1 = np.mean(np.abs(sample_values - truth_values[None, :, :]), axis=0)
    sorted_samples = np.sort(sample_values, axis=0)
    k = sorted_samples.shape[0]
    weights = (2 * np.arange(1, k + 1, dtype=float) - k - 1).reshape(k, 1, 1)
    pair_mean = 2.0 * np.sum(weights * sorted_samples, axis=0) / float(k * k)
    return term1 - 0.5 * pair_mean


def compute_metric_summary(
    rows: pd.DataFrame,
    *,
    train_ranges: dict[str, float],
    groupby: list[str],
) -> pd.DataFrame:
    """Compute point and probabilistic imputation metrics on missing cells only."""
    missing = rows.loc[rows["is_missing"]].copy()
    if missing.empty:
        return pd.DataFrame(columns=[*groupby, *METRIC_COLUMNS])
    summaries: list[dict[str, Any]] = []
    for keys, group in missing.groupby(groupby, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        pinaw_values = [
            float(width) / max(float(train_ranges.get(str(variable), 1.0)), 1e-8)
            for width, variable in zip(group["uncertainty_width"], group["target_variable"], strict=False)
        ]
        summaries.append(
            {
                **dict(zip(groupby, keys, strict=True)),
                "MAE": float(group["absolute_error"].mean()),
                "RMSE": float(np.sqrt(group["squared_error"].mean())),
                "SMAPE": smape(group["x_clean"], group["recon_median"]),
                "PICP": float(group["covered_by_90_interval"].mean()),
                "PINAW": float(np.mean(pinaw_values)) if pinaw_values else 0.0,
                "CRPS": float(group["crps"].mean()),
                "n_missing": int(group.shape[0]),
            },
        )
    return pd.DataFrame(summaries).sort_values(groupby).reset_index(drop=True)


def smape(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> float:
    """Compute symmetric mean absolute percentage error."""
    truth = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    denominator = np.abs(truth) + np.abs(pred)
    values = np.zeros_like(denominator, dtype=float)
    np.divide(
        2.0 * np.abs(pred - truth),
        denominator,
        out=values,
        where=denominator > 1e-12,
    )
    return float(np.mean(values))


def train_variable_ranges(
    train_frame: pd.DataFrame,
    target_variables: tuple[str, ...],
) -> dict[str, float]:
    """Return train max-min ranges with stable fallback."""
    ranges = {}
    for variable in target_variables:
        value_range = float(train_frame[variable].max() - train_frame[variable].min())
        ranges[variable] = value_range if value_range >= 1e-8 else 1.0
    return ranges


def _none_to_nan(value: int | float | None) -> float:
    if value is None or pd.isna(value):
        return float("nan")
    return float(value)
