"""Feature engineering for the MKD-Gov closed-loop benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from steelpark_data_quality.benchmarks.splits import ChronologicalSplit

ACTIVE_ENERGY_COLUMN = "Usage_kWh"
Q_LAG_ENERGY_COLUMN = "Lagging_Current_Reactive.Power_kVarh"
Q_LEAD_ENERGY_COLUMN = "Leading_Current_Reactive_Power_kVarh"
LAGGING_PF_COLUMN = "Lagging_Current_Power_Factor"
LEADING_PF_COLUMN = "Leading_Current_Power_Factor"
CO2_COLUMN = "CO2(tCO2)"
SOLAR_RADIATION_COLUMN = "solar_radiation_wh_m2"
WIND_SPEED_COLUMN = "wind_speed_10m"
TIMESTAMP_COLUMN = "timestamp"

EPSILON = 1e-9
EXPECTED_ROWS = 35_040
TRAIN_START = "2018-01-01"
VAL_START = "2018-09-01"
TEST_START = "2018-11-01"
TEST_END = "2019-01-01"
GAMMAS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
PV_WEIGHT = 0.6
WIND_WEIGHT = 0.4
WIND_CUT_IN = 3.0
WIND_RATED = 12.0
WIND_CUT_OUT = 25.0

REQUIRED_INPUT_COLUMNS = (
    TIMESTAMP_COLUMN,
    ACTIVE_ENERGY_COLUMN,
    Q_LAG_ENERGY_COLUMN,
    Q_LEAD_ENERGY_COLUMN,
    LAGGING_PF_COLUMN,
    LEADING_PF_COLUMN,
    CO2_COLUMN,
    SOLAR_RADIATION_COLUMN,
    WIND_SPEED_COLUMN,
)

REPORT_WEATHER_COLUMNS = (
    "temperature_c",
    "relative_humidity_percent",
    WIND_SPEED_COLUMN,
    SOLAR_RADIATION_COLUMN,
)
PROXY_QUANTILES = (0.0, 0.1, 0.25, 0.5, 0.75, 0.8, 0.9, 0.99, 1.0)


@dataclass(frozen=True)
class MkdFeatureResult:
    """Feature engineering output and acceptance summary."""

    dataframe: pd.DataFrame
    summary: dict[str, Any]


@dataclass(frozen=True)
class MkdSplitMasks:
    """Boolean masks for the fixed MKD-Gov date windows."""

    train: pd.Series
    validation: pd.Series
    test: pd.Series


def build_mkd_features(
    dataframe: pd.DataFrame,
    split: ChronologicalSplit,
    *,
    expected_rows: int = EXPECTED_ROWS,
    gammas: tuple[float, ...] = GAMMAS,
) -> MkdFeatureResult:
    """Build MKD-Gov features from the aligned Benchmark A wide dataset."""
    _validate_required_columns(dataframe)
    if split.method != "chronological_fraction":
        msg = f"MKD-Gov features require a chronological split, got {split.method}."
        raise ValueError(msg)

    features = dataframe.copy()
    features[TIMESTAMP_COLUMN] = pd.to_datetime(
        features[TIMESTAMP_COLUMN],
        errors="coerce",
        format="mixed",
    )
    features = features.sort_values(TIMESTAMP_COLUMN).reset_index(drop=True)

    split_masks = make_mkd_split_masks(features[TIMESTAMP_COLUMN])
    train_rows = int(split_masks.train.sum())
    validation_rows = int(split_masks.validation.sum())
    test_rows = int(split_masks.test.sum())
    if train_rows <= 0:
        msg = "Training split must contain at least one row."
        raise ValueError(msg)
    train = features.loc[split_masks.train]

    features["P_kW"] = 4.0 * features[ACTIVE_ENERGY_COLUMN].astype(float)
    features["Q_lag_kVar"] = 4.0 * features[Q_LAG_ENERGY_COLUMN].astype(float)
    features["Q_lead_kVar"] = 4.0 * features[Q_LEAD_ENERGY_COLUMN].astype(float)
    features["Q_eff_kVar"] = features["Q_lag_kVar"] - features["Q_lead_kVar"]
    features["PF_lagging"] = features[LAGGING_PF_COLUMN].astype(float)
    features["PF_leading"] = features[LEADING_PF_COLUMN].astype(float)
    features["PF"] = features[["PF_lagging", "PF_leading"]].min(axis=1)
    features["CO2"] = features[CO2_COLUMN].astype(float)

    train_p_kw = 4.0 * train[ACTIVE_ENERGY_COLUMN].astype(float)
    train_sr_nonnegative = train[SOLAR_RADIATION_COLUMN].astype(float).clip(lower=0.0)
    q99_sr_train = float(train_sr_nonnegative.quantile(0.99))
    q95_p_train = float(train_p_kw.quantile(0.95))
    q05_p_train = float(train_p_kw.quantile(0.05))
    p_scale = q95_p_train - q05_p_train

    sr_nonnegative = features[SOLAR_RADIATION_COLUMN].astype(float).clip(lower=0.0)
    features["PV_proxy"] = (sr_nonnegative / (q99_sr_train + EPSILON)).clip(lower=0.0, upper=1.0)
    features["Wind_proxy"] = compute_wind_proxy(features[WIND_SPEED_COLUMN].astype(float))

    renewable_proxy = PV_WEIGHT * features["PV_proxy"] + WIND_WEIGHT * features["Wind_proxy"]
    for gamma in gammas:
        features[_p_net_column(gamma)] = features["P_kW"] - gamma * p_scale * renewable_proxy

    summary = summarize_mkd_features(
        features,
        split=split,
        train_rows=train_rows,
        validation_rows=validation_rows,
        test_rows=test_rows,
        q99_sr_train=q99_sr_train,
        q95_p_train=q95_p_train,
        q05_p_train=q05_p_train,
        p_scale=p_scale,
        expected_rows=expected_rows,
        gammas=gammas,
    )
    return MkdFeatureResult(dataframe=features, summary=summary)


def make_mkd_split_masks(timestamp: pd.Series) -> MkdSplitMasks:
    """Return fixed date-window split masks for MKD-Gov."""
    parsed = pd.to_datetime(timestamp, errors="coerce", format="mixed")
    train_start = _split_bound(parsed, TRAIN_START)
    val_start = _split_bound(parsed, VAL_START)
    test_start = _split_bound(parsed, TEST_START)
    test_end = _split_bound(parsed, TEST_END)
    return MkdSplitMasks(
        train=(parsed >= train_start) & (parsed < val_start),
        validation=(parsed >= val_start) & (parsed < test_start),
        test=(parsed >= test_start) & (parsed < test_end),
    )


def compute_wind_proxy(wind_speed: pd.Series) -> pd.Series:
    """Compute a clipped wind-power proxy from wind speed in m/s."""
    speed = wind_speed.astype(float)
    proxy = pd.Series(np.nan, index=speed.index, dtype=float)
    proxy.loc[speed < WIND_CUT_IN] = 0.0

    ramp_mask = (speed >= WIND_CUT_IN) & (speed < WIND_RATED)
    proxy.loc[ramp_mask] = (
        (speed.loc[ramp_mask] ** 3 - WIND_CUT_IN**3)
        / (WIND_RATED**3 - WIND_CUT_IN**3)
    )

    rated_mask = (speed >= WIND_RATED) & (speed <= WIND_CUT_OUT)
    proxy.loc[rated_mask] = 1.0
    proxy.loc[speed > WIND_CUT_OUT] = 0.0
    return proxy.clip(lower=0.0, upper=1.0)


def summarize_mkd_features(
    features: pd.DataFrame,
    *,
    split: ChronologicalSplit,
    train_rows: int,
    validation_rows: int,
    test_rows: int,
    q99_sr_train: float,
    q95_p_train: float,
    q05_p_train: float,
    p_scale: float,
    expected_rows: int = EXPECTED_ROWS,
    gammas: tuple[float, ...] = GAMMAS,
) -> dict[str, Any]:
    """Summarize feature quality and acceptance checks."""
    timestamp = features[TIMESTAMP_COLUMN]
    duplicate_timestamps = int(timestamp.duplicated().sum())
    timestamp_deltas = timestamp.diff().dropna()
    is_timestamp_continuous = bool(
        timestamp.notna().all()
        and len(timestamp_deltas) == max(len(features) - 1, 0)
        and (timestamp_deltas == pd.Timedelta(minutes=15)).all()
    )

    key_columns = [
        "P_kW",
        "Q_eff_kVar",
        "PF",
        "CO2",
        "PV_proxy",
        "Wind_proxy",
        *[_p_net_column(gamma) for gamma in gammas],
        *[column for column in REPORT_WEATHER_COLUMNS if column in features.columns],
    ]
    missing_rates = {
        column: float(features[column].isna().mean())
        for column in key_columns
        if column in features.columns
    }
    proxy_stats = {
        "PV_proxy": _series_stats(features["PV_proxy"]),
        "Wind_proxy": _series_stats(features["Wind_proxy"]),
    }
    proxy_quantiles = {
        "PV_proxy": _series_quantiles(features["PV_proxy"]),
        "Wind_proxy": _series_quantiles(features["Wind_proxy"]),
    }
    p_net_stats = {
        f"{gamma:.1f}": _p_net_stats(features[_p_net_column(gamma)])
        for gamma in gammas
    }

    checks = {
        "row_count_is_35040": len(features) == expected_rows,
        "timestamp_is_15min_continuous": is_timestamp_continuous,
        "has_no_duplicate_timestamps": duplicate_timestamps == 0,
        "core_missing_rates_are_zero": all(rate == 0.0 for rate in missing_rates.values()),
        "pv_proxy_in_unit_interval": _is_unit_interval(features["PV_proxy"]),
        "wind_proxy_in_unit_interval": _is_unit_interval(features["Wind_proxy"]),
    }
    checks["accepted"] = all(checks.values())

    return {
        "rows": int(len(features)),
        "expected_rows": int(expected_rows),
        "timestamp_start": timestamp.iloc[0].isoformat() if len(timestamp) else "",
        "timestamp_end": timestamp.iloc[-1].isoformat() if len(timestamp) else "",
        "timestamp_continuous_15min": is_timestamp_continuous,
        "duplicate_timestamps": duplicate_timestamps,
        "split_profile": {
            "method": split.method,
            "policy": "fixed_date_windows",
            "train_start": TRAIN_START,
            "validation_start": VAL_START,
            "test_start": TEST_START,
            "test_end": TEST_END,
            "train_rows": int(train_rows),
            "validation_rows": int(validation_rows),
            "test_rows": int(test_rows),
            "quantile_policy": "train split only",
        },
        "train_quantiles": {
            "Q0.99_SR_train": q99_sr_train,
            "Q0.95_P_train": q95_p_train,
            "Q0.05_P_train": q05_p_train,
            "S_P": p_scale,
        },
        "missing_rates": missing_rates,
        "proxy_stats": proxy_stats,
        "proxy_quantiles": proxy_quantiles,
        "p_net_stats": p_net_stats,
        "checks": checks,
    }


def build_acceptance_report(summary: dict[str, Any]) -> str:
    """Build the Markdown acceptance report."""
    checks = summary["checks"]
    lines = [
        "# MKD-Gov Feature Acceptance Report",
        "",
        "## Status",
        "",
        f"- Accepted: {_yes_no(checks['accepted'])}",
        f"- Rows: {summary['rows']} / expected {summary['expected_rows']}",
        f"- Timestamp start: {summary['timestamp_start']}",
        f"- Timestamp end: {summary['timestamp_end']}",
        f"- 15-minute continuous timestamp: {_yes_no(summary['timestamp_continuous_15min'])}",
        f"- Duplicate timestamps: {summary['duplicate_timestamps']}",
        "",
        "## Train-Split Quantiles",
        "",
        "- Quantile policy: train split only.",
        f"- Split method: {summary['split_profile']['method']}",
        f"- Split policy: {summary['split_profile']['policy']}",
        f"- Train window: {summary['split_profile']['train_start']} <= timestamp < {summary['split_profile']['validation_start']}",
        f"- Validation window: {summary['split_profile']['validation_start']} <= timestamp < {summary['split_profile']['test_start']}",
        f"- Test window: {summary['split_profile']['test_start']} <= timestamp < {summary['split_profile']['test_end']}",
        f"- Train rows: {summary['split_profile']['train_rows']}",
        f"- Validation rows: {summary['split_profile']['validation_rows']}",
        f"- Test rows: {summary['split_profile']['test_rows']}",
        "",
        "| Quantity | Value |",
        "| --- | ---: |",
    ]
    for name, value in summary["train_quantiles"].items():
        lines.append(f"| `{name}` | {value:.12g} |")

    lines.extend(
        [
            "",
            "## Key Missing Rates",
            "",
            "| Variable | Missing rate |",
            "| --- | ---: |",
        ],
    )
    for column, rate in summary["missing_rates"].items():
        lines.append(f"| `{column}` | {rate:.6f} |")

    lines.extend(
        [
            "",
            "## Proxy Statistics",
            "",
            "| Proxy | Min | Max | Mean |",
            "| --- | ---: | ---: | ---: |",
        ],
    )
    for proxy, stats in summary["proxy_stats"].items():
        lines.append(
            f"| `{proxy}` | {stats['min']:.12g} | {stats['max']:.12g} | {stats['mean']:.12g} |",
        )

    lines.extend(
        [
            "",
            "## Proxy Quantiles",
            "",
            "| Proxy | Quantile | Value |",
            "| --- | ---: | ---: |",
        ],
    )
    for proxy, quantiles in summary["proxy_quantiles"].items():
        for quantile, value in quantiles.items():
            lines.append(f"| `{proxy}` | {quantile} | {value:.12g} |")

    lines.extend(
        [
            "",
            "## P_net Statistics by Gamma",
            "",
            "| Gamma | Mean | Std | Min | Negative ratio | Ramp 99% |",
            "| ---: | ---: | ---: | ---: | ---: | ---: |",
        ],
    )
    for gamma, stats in summary["p_net_stats"].items():
        lines.append(
            "| "
            f"{gamma} | {stats['mean']:.12g} | {stats['std']:.12g} | "
            f"{stats['min']:.12g} | {stats['negative_ratio']:.12g} | "
            f"{stats['ramp_99']:.12g} |",
        )

    lines.extend(
        [
            "",
            "## Acceptance Checks",
            "",
            "| Check | Passed |",
            "| --- | --- |",
        ],
    )
    for check, passed in checks.items():
        if check == "accepted":
            continue
        lines.append(f"| `{check}` | {_yes_no(bool(passed))} |")
    return "\n".join(lines) + "\n"


def write_acceptance_report(path: str | Path, summary: dict[str, Any]) -> None:
    """Write the Markdown acceptance report."""
    report_path = Path(path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(build_acceptance_report(summary), encoding="utf-8")


def _validate_required_columns(dataframe: pd.DataFrame) -> None:
    missing = [column for column in REQUIRED_INPUT_COLUMNS if column not in dataframe.columns]
    if missing:
        msg = "Missing required MKD-Gov input columns: " + ", ".join(missing)
        raise ValueError(msg)


def _p_net_column(gamma: float) -> str:
    return f"P_net_gamma_{gamma:.1f}"


def _series_stats(series: pd.Series) -> dict[str, float]:
    return {
        "min": float(series.min()),
        "max": float(series.max()),
        "mean": float(series.mean()),
    }


def _series_quantiles(series: pd.Series) -> dict[str, float]:
    return {
        f"q{quantile:g}": float(series.quantile(quantile))
        for quantile in PROXY_QUANTILES
    }


def _p_net_stats(series: pd.Series) -> dict[str, float]:
    return {
        "mean": float(series.mean()),
        "std": float(series.std()),
        "min": float(series.min()),
        "negative_ratio": float((series < 0.0).mean()),
        "ramp_99": float(series.diff().abs().quantile(0.99)),
    }


def _is_unit_interval(series: pd.Series) -> bool:
    clean = series.dropna()
    return bool(not clean.empty and (clean >= 0.0).all() and (clean <= 1.0).all())


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


def _split_bound(timestamp: pd.Series, date: str) -> pd.Timestamp:
    tz = getattr(timestamp.dt, "tz", None)
    if tz is None:
        return pd.Timestamp(date)
    return pd.Timestamp(date, tz=tz)
