"""Statistical baselines for MKD-Gov formal experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from steelpark_data_quality.mkd_gov.anomaly_metrics import (
    binary_metrics,
    event_f1,
)
from steelpark_data_quality.mkd_gov.features import GAMMAS, TIMESTAMP_COLUMN, make_mkd_split_masks

BASE_TARGETS = ("P_kW", "Q_eff_kVar", "PF", "CO2")
MAD_THRESHOLD_QUANTILE = 0.995
ISOLATION_FOREST_NOT_RUN = "not_run_no_new_model_scope"


@dataclass(frozen=True)
class MadStatisticState:
    """Train-only robust location and scale for the MAD baseline."""

    group_stats: dict[tuple[str, int, str], tuple[float, float]]
    fallback_stats: dict[tuple[int, str], tuple[float, float]]
    global_stats: dict[str, tuple[float, float]]


@dataclass(frozen=True)
class MadBaselineResult:
    """MAD baseline artifacts."""

    target_scores: pd.DataFrame
    timestamp_scores: pd.DataFrame
    table_by_gamma: pd.DataFrame
    summary: dict[str, Any]


def run_mad_baseline(
    *,
    features: pd.DataFrame,
    injected_test: pd.DataFrame,
    labels: pd.DataFrame,
    events: pd.DataFrame,
    gammas: tuple[float, ...] = GAMMAS,
    threshold_quantile: float = MAD_THRESHOLD_QUANTILE,
) -> MadBaselineResult:
    """Run the MAD statistical anomaly baseline."""
    feature_frame = _prepare_feature_frame(features)
    injected_frame = _prepare_injected_frame(injected_test, feature_frame)
    split_masks = make_mkd_split_masks(feature_frame[TIMESTAMP_COLUMN])
    train_source = feature_frame.loc[split_masks.train].reset_index(drop=True)
    validation_source = feature_frame.loc[split_masks.validation].reset_index(drop=True)

    target_parts = []
    timestamp_parts = []
    table_rows = []
    for gamma in gammas:
        spec = target_spec_for_gamma(gamma)
        train_long = _clean_long_frame(train_source, spec, gamma=gamma, split="train")
        validation_long = _clean_long_frame(validation_source, spec, gamma=gamma, split="val")
        test_long = _test_long_frame(injected_frame, spec, gamma=gamma)
        state = fit_mad_state(train_long)
        train_scored = score_mad_frame(train_long, state)
        validation_scored = score_mad_frame(validation_long, state)
        test_scored = score_mad_frame(test_long, state)

        validation_ts = validation_scored.drop_duplicates(["split", "timestamp", "gamma"])
        threshold = float(validation_ts["score_mad"].quantile(float(threshold_quantile)))
        for frame in [train_scored, validation_scored, test_scored]:
            frame["threshold"] = threshold
            frame["threshold_source"] = f"validation_clean_score_q{threshold_quantile:g}"
            frame["is_pred_anomaly"] = frame["score_mad"] > threshold
        train_scored = _attach_empty_labels(train_scored)
        validation_scored = _attach_empty_labels(validation_scored)
        test_scored = _attach_labels(test_scored, labels)

        timestamp_scores = pd.concat(
            [
                build_mad_timestamp_table(train_scored),
                build_mad_timestamp_table(validation_scored),
                build_mad_timestamp_table(test_scored),
            ],
            ignore_index=True,
        )
        test_timestamp_scores = timestamp_scores[timestamp_scores["split"] == "test"]
        metrics = binary_metrics(
            test_timestamp_scores["is_true_anomaly_any"],
            test_timestamp_scores["score_mad"],
            test_timestamp_scores["is_pred_anomaly"],
        )
        event_metrics = event_f1(
            test_timestamp_scores[["timestamp", "is_pred_anomaly"]],
            events,
        )
        table_rows.append({"gamma": float(gamma), **metrics, **event_metrics})
        target_parts.append(test_scored)
        timestamp_parts.append(timestamp_scores)

    target_scores = pd.concat(target_parts, ignore_index=True)
    timestamp_scores = pd.concat(timestamp_parts, ignore_index=True)
    table_by_gamma = pd.DataFrame(table_rows).sort_values("gamma").reset_index(drop=True)
    summary = {
        "train_statistics_source": "train_split_only",
        "threshold_source": "validation_split_only",
        "test_labels_used_only_for_evaluation": True,
        "gammas": [float(gamma) for gamma in gammas],
        "target_score_rows": int(target_scores.shape[0]),
        "timestamp_score_rows": int(timestamp_scores.shape[0]),
        "table_by_gamma_rows": int(table_by_gamma.shape[0]),
        "accepted": bool(not table_by_gamma.empty and "FAR" in table_by_gamma.columns),
    }
    return MadBaselineResult(
        target_scores=target_scores,
        timestamp_scores=timestamp_scores,
        table_by_gamma=table_by_gamma,
        summary=summary,
    )


def fit_mad_state(train_long: pd.DataFrame) -> MadStatisticState:
    """Fit robust median/MAD statistics from train rows only."""
    group_stats = {}
    fallback_stats = {}
    global_stats = {}
    for (load_type, hour, variable), group in train_long.groupby(
        ["Load_Type", "hour_of_day", "target_variable"],
        dropna=False,
    ):
        group_stats[(str(load_type), int(hour), str(variable))] = _median_mad(group["y_obs"])
    for (hour, variable), group in train_long.groupby(["hour_of_day", "target_variable"], dropna=False):
        fallback_stats[(int(hour), str(variable))] = _median_mad(group["y_obs"])
    for variable, group in train_long.groupby("target_variable", dropna=False):
        global_stats[str(variable)] = _median_mad(group["y_obs"])
    return MadStatisticState(
        group_stats=group_stats,
        fallback_stats=fallback_stats,
        global_stats=global_stats,
    )


def score_mad_frame(frame: pd.DataFrame, state: MadStatisticState) -> pd.DataFrame:
    """Add MAD z-score and timestamp-level robust L2 score to long rows."""
    result = frame.copy()
    z_values = []
    for row in result.to_dict("records"):
        location, scale = _lookup_stats(state, row)
        z_values.append((float(row["y_obs"]) - location) / scale)
    result["z_mad"] = z_values
    result["score_variable"] = np.abs(result["z_mad"].to_numpy(dtype=float))
    result = add_mad_timestamp_scores(result)
    return result


def add_mad_timestamp_scores(frame: pd.DataFrame) -> pd.DataFrame:
    """Add timestamp-level MAD score to long rows."""
    l2 = (
        frame.groupby(["split", "timestamp", "gamma"], as_index=False)["z_mad"]
        .apply(lambda values: float(np.sqrt(np.mean(np.square(values.to_numpy(dtype=float))))))
        .rename(columns={"z_mad": "score_mad"})
    )
    return frame.merge(l2, on=["split", "timestamp", "gamma"], how="left")


def build_mad_timestamp_table(scores: pd.DataFrame) -> pd.DataFrame:
    """Build timestamp-level MAD score table."""
    table = scores.groupby(["split", "timestamp", "gamma"], as_index=False).agg(
        score_mad=("score_mad", "first"),
        threshold=("threshold", "first"),
        is_pred_anomaly=("is_pred_anomaly", "first"),
        is_true_anomaly_any=("is_true_anomaly", "max"),
    )
    types = (
        scores.loc[scores["is_true_anomaly"]]
        .groupby(["split", "timestamp", "gamma"])["anomaly_type"]
        .apply(lambda values: sorted(set(str(value) for value in values if str(value))))
        .reset_index(name="anomaly_types_at_timestamp")
    )
    table = table.merge(types, on=["split", "timestamp", "gamma"], how="left")
    table["anomaly_types_at_timestamp"] = table["anomaly_types_at_timestamp"].apply(
        lambda value: value if isinstance(value, list) else [],
    )
    table["is_pred_anomaly"] = table["is_pred_anomaly"].astype(bool)
    table["is_true_anomaly_any"] = table["is_true_anomaly_any"].astype(bool)
    return table


def gamma_sensitivity_table(
    *,
    mad_table: pd.DataFrame,
    mamba_table: pd.DataFrame | None = None,
    fusion_table: pd.DataFrame | None = None,
    primary_alpha: float = 0.7,
    isolation_forest_value: str = ISOLATION_FOREST_NOT_RUN,
) -> pd.DataFrame:
    """Build paper-facing gamma sensitivity table."""
    rows = []
    gammas = sorted(set(float(value) for value in mad_table["gamma"].dropna().unique()))
    for gamma in gammas:
        mad_row = _first_row(mad_table, gamma=gamma)
        mamba_row = _first_row(mamba_table, gamma=gamma) if mamba_table is not None else {}
        fusion_row = {}
        if fusion_table is not None and not fusion_table.empty:
            scoped = fusion_table[
                (fusion_table["method"].astype(str) == "Mamba+KAN")
                & np.isclose(fusion_table["alpha"].astype(float), float(primary_alpha))
                & np.isclose(fusion_table["gamma"].astype(float), gamma)
            ]
            fusion_row = scoped.iloc[0].to_dict() if not scoped.empty else {}
        rows.append(
            {
                "gamma": gamma,
                "MAD FAR": mad_row.get("FAR", np.nan),
                "IsolationForest FAR": isolation_forest_value,
                "Mamba-only FAR": mamba_row.get("FAR", np.nan),
                "Mamba+KAN FAR": fusion_row.get("FAR", np.nan),
                "Mamba+KAN AUPRC": fusion_row.get("AUPRC", np.nan),
            },
        )
    return pd.DataFrame(rows)


def target_spec_for_gamma(gamma: float) -> tuple[str, ...]:
    """Return active target names for one gamma."""
    if abs(float(gamma)) < 1e-12:
        return BASE_TARGETS
    return (safe_gamma_name(gamma), "Q_eff_kVar", "PF", "CO2")


def safe_gamma_suffix(gamma: float) -> str:
    """Return filename/column-safe gamma suffix."""
    return f"{float(gamma):.1f}".replace(".", "_")


def safe_gamma_name(gamma: float) -> str:
    """Return Step-2-safe net-load variable name."""
    return f"P_net_gamma_{safe_gamma_suffix(gamma)}"


def raw_gamma_name(gamma: float) -> str:
    """Return Step-1 feature net-load variable name."""
    return f"P_net_gamma_{float(gamma):.1f}"


def write_mad_outputs(
    result: MadBaselineResult,
    *,
    scores_dir: str | Path,
    table_dir: str | Path,
) -> dict[str, str]:
    """Write MAD scores and table."""
    scores_path = Path(scores_dir)
    table_path = Path(table_dir)
    scores_path.mkdir(parents=True, exist_ok=True)
    table_path.mkdir(parents=True, exist_ok=True)
    target_file = scores_path / "mad_scores.parquet"
    timestamp_file = scores_path / "mad_timestamp_scores.parquet"
    table_file = table_path / "table_mad_by_gamma.csv"
    result.target_scores.to_parquet(target_file, index=False)
    result.timestamp_scores.to_parquet(timestamp_file, index=False)
    result.table_by_gamma.to_csv(table_file, index=False)
    return {
        "mad_scores": str(target_file),
        "mad_timestamp_scores": str(timestamp_file),
        "table_mad_by_gamma": str(table_file),
    }


def _prepare_feature_frame(features: pd.DataFrame) -> pd.DataFrame:
    frame = features.copy()
    frame[TIMESTAMP_COLUMN] = pd.to_datetime(frame[TIMESTAMP_COLUMN], errors="coerce", format="mixed")
    frame = frame.sort_values(TIMESTAMP_COLUMN).reset_index(drop=True)
    if "hour_of_day" not in frame:
        frame["hour_of_day"] = frame[TIMESTAMP_COLUMN].dt.hour
    if "WeekStatus" not in frame and "is_weekend" in frame:
        frame["WeekStatus"] = np.where(frame["is_weekend"].astype(bool), "Weekend", "Weekday")
    for gamma in GAMMAS:
        safe = safe_gamma_name(gamma)
        raw = raw_gamma_name(gamma)
        if safe not in frame.columns and raw in frame.columns:
            frame[safe] = frame[raw].astype(float)
    return frame


def _prepare_injected_frame(injected_test: pd.DataFrame, feature_frame: pd.DataFrame) -> pd.DataFrame:
    injected = injected_test.copy()
    injected[TIMESTAMP_COLUMN] = pd.to_datetime(
        injected[TIMESTAMP_COLUMN],
        errors="coerce",
        format="mixed",
    )
    context_columns = [
        column
        for column in [
            TIMESTAMP_COLUMN,
            "Load_Type",
            "WeekStatus",
            "hour_of_day",
            "month",
            "is_weekend",
            "temperature_c",
            "relative_humidity_percent",
            "wind_speed_10m",
            "solar_radiation_wh_m2",
            "PV_proxy",
            "Wind_proxy",
        ]
        if column in feature_frame.columns
    ]
    if not {"Load_Type", "hour_of_day"}.issubset(injected.columns):
        injected = injected.merge(
            feature_frame[context_columns],
            on=TIMESTAMP_COLUMN,
            how="left",
            suffixes=("", "_feature"),
        )
    if "hour_of_day" not in injected:
        injected["hour_of_day"] = injected[TIMESTAMP_COLUMN].dt.hour
    return injected.sort_values(TIMESTAMP_COLUMN).reset_index(drop=True)


def _clean_long_frame(
    frame: pd.DataFrame,
    targets: tuple[str, ...],
    *,
    gamma: float,
    split: str,
) -> pd.DataFrame:
    rows = []
    for row in frame.to_dict("records"):
        for target in targets:
            rows.append(_base_record(row, target, gamma=gamma, split=split, y_clean=row[target], y_obs=row[target]))
    return pd.DataFrame(rows)


def _test_long_frame(injected: pd.DataFrame, targets: tuple[str, ...], *, gamma: float) -> pd.DataFrame:
    rows = []
    for row in injected.to_dict("records"):
        for target in targets:
            clean_column = f"{target}_clean"
            obs_column = f"{target}_obs"
            if clean_column not in row or obs_column not in row:
                raw = raw_gamma_name(gamma) if target == safe_gamma_name(gamma) else target
                clean_column = f"{raw}_clean"
                obs_column = f"{raw}_obs"
            rows.append(
                _base_record(
                    row,
                    target,
                    gamma=gamma,
                    split="test",
                    y_clean=row[clean_column],
                    y_obs=row[obs_column],
                ),
            )
    return pd.DataFrame(rows)


def _base_record(
    row: dict[str, Any],
    target: str,
    *,
    gamma: float,
    split: str,
    y_clean: Any,
    y_obs: Any,
) -> dict[str, Any]:
    return {
        "timestamp": row[TIMESTAMP_COLUMN],
        "split": split,
        "gamma": float(gamma),
        "target_variable": str(target),
        "y_clean": float(y_clean),
        "y_obs": float(y_obs),
        "Load_Type": row.get("Load_Type", ""),
        "WeekStatus": row.get("WeekStatus", ""),
        "hour_of_day": int(row.get("hour_of_day", pd.Timestamp(row[TIMESTAMP_COLUMN]).hour)),
        "month": row.get("month", pd.Timestamp(row[TIMESTAMP_COLUMN]).month),
        "temperature_c": row.get("temperature_c", np.nan),
        "relative_humidity_percent": row.get("relative_humidity_percent", np.nan),
        "wind_speed_10m": row.get("wind_speed_10m", np.nan),
        "solar_radiation_wh_m2": row.get("solar_radiation_wh_m2", np.nan),
        "PV_proxy": row.get("PV_proxy", np.nan),
        "Wind_proxy": row.get("Wind_proxy", np.nan),
    }


def _attach_labels(scores: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    label_columns = [
        "timestamp",
        "target_variable",
        "event_id",
        "is_anomaly",
        "anomaly_type",
        "anomaly_subtype",
        "severity",
        "start_time",
        "end_time",
        "root_cause_feature_set",
    ]
    available = [column for column in label_columns if column in labels.columns]
    label_frame = labels[available].copy()
    if "timestamp" in label_frame:
        label_frame["timestamp"] = pd.to_datetime(
            label_frame["timestamp"],
            errors="coerce",
            format="mixed",
        )
    merged = scores.merge(label_frame, on=["timestamp", "target_variable"], how="left")
    merged["is_true_anomaly"] = merged.get("is_anomaly", False)
    merged["is_true_anomaly"] = merged["is_true_anomaly"].fillna(False).astype(bool)
    for column in ["event_id", "anomaly_type", "anomaly_subtype"]:
        if column not in merged:
            merged[column] = ""
        merged[column] = merged[column].fillna("")
    if "root_cause_feature_set" not in merged:
        merged["root_cause_feature_set"] = [[] for _ in range(len(merged))]
    return merged.drop(columns=["is_anomaly"], errors="ignore")


def _attach_empty_labels(scores: pd.DataFrame) -> pd.DataFrame:
    result = scores.copy()
    result["event_id"] = ""
    result["is_true_anomaly"] = False
    result["anomaly_type"] = ""
    result["anomaly_subtype"] = ""
    result["severity"] = np.nan
    result["start_time"] = pd.NaT
    result["end_time"] = pd.NaT
    result["root_cause_feature_set"] = [[] for _ in range(len(result))]
    return result


def _lookup_stats(state: MadStatisticState, row: dict[str, Any]) -> tuple[float, float]:
    group_key = (str(row["Load_Type"]), int(row["hour_of_day"]), str(row["target_variable"]))
    if group_key in state.group_stats:
        return state.group_stats[group_key]
    fallback_key = (int(row["hour_of_day"]), str(row["target_variable"]))
    if fallback_key in state.fallback_stats:
        return state.fallback_stats[fallback_key]
    return state.global_stats.get(str(row["target_variable"]), (0.0, 1.0))


def _median_mad(series: pd.Series) -> tuple[float, float]:
    values = series.astype(float).dropna()
    if values.empty:
        return 0.0, 1.0
    median = float(values.median())
    mad = float((values - median).abs().median())
    scale = 1.4826 * mad
    if scale < 1e-8:
        std = float(values.std())
        scale = std if std >= 1e-8 else 1.0
    return median, scale


def _first_row(dataframe: pd.DataFrame | None, *, gamma: float) -> dict[str, Any]:
    if dataframe is None or dataframe.empty or "gamma" not in dataframe.columns:
        return {}
    scoped = dataframe[np.isclose(dataframe["gamma"].astype(float), float(gamma))]
    return scoped.iloc[0].to_dict() if not scoped.empty else {}
