"""Anomaly scoring and metrics for MKD-Gov baselines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ResidualScoringState:
    """Validation residual statistics for robust z-scoring."""

    group_stats: dict[tuple[str, int, str], tuple[float, float]]
    fallback_stats: dict[tuple[int, str], tuple[float, float]]
    global_stats: dict[str, tuple[float, float]]


def fit_residual_scoring_state(validation_scores: pd.DataFrame) -> ResidualScoringState:
    """Fit robust residual location/scale from validation residuals only."""
    group_stats = {}
    fallback_stats = {}
    global_stats = {}
    for (load_type, hour, variable), group in validation_scores.groupby(
        ["Load_Type", "hour_of_day", "target_variable"],
        dropna=False,
    ):
        group_stats[(str(load_type), int(hour), str(variable))] = _median_mad(group["residual_obs"])
    for (hour, variable), group in validation_scores.groupby(
        ["hour_of_day", "target_variable"],
        dropna=False,
    ):
        fallback_stats[(int(hour), str(variable))] = _median_mad(group["residual_obs"])
    for variable, group in validation_scores.groupby("target_variable", dropna=False):
        global_stats[str(variable)] = _median_mad(group["residual_obs"])
    return ResidualScoringState(
        group_stats=group_stats,
        fallback_stats=fallback_stats,
        global_stats=global_stats,
    )


def apply_residual_scores(
    scores: pd.DataFrame,
    state: ResidualScoringState,
) -> pd.DataFrame:
    """Add z-residual and per-variable score columns."""
    result = scores.copy()
    z_values = []
    for row in result.to_dict("records"):
        location, scale = _lookup_stats(state, row)
        z_values.append((float(row["residual_obs"]) - location) / scale)
    result["z_residual"] = z_values
    result["score_variable"] = np.abs(result["z_residual"].to_numpy(dtype=float))
    return result


def add_timestamp_scores(scores: pd.DataFrame, *, threshold: float | None = None) -> pd.DataFrame:
    """Add timestamp-level L2 scores and optional predictions to long-format rows."""
    l2 = (
        scores.groupby(["timestamp", "gamma"], as_index=False)["z_residual"]
        .apply(lambda values: float(np.sqrt(np.sum(np.square(values.to_numpy(dtype=float))))))
        .rename(columns={"z_residual": "score_mamba"})
    )
    result = scores.merge(l2, on=["timestamp", "gamma"], how="left")
    if threshold is not None:
        result["threshold"] = float(threshold)
        result["is_pred_anomaly"] = result["score_mamba"] > float(threshold)
    return result


def build_timestamp_score_table(scores: pd.DataFrame) -> pd.DataFrame:
    """Build timestamp-level score table from target-level scores."""
    keys = ["timestamp", "gamma"]
    if "split" in scores.columns:
        keys = ["split", *keys]
    grouped = scores.groupby(keys, as_index=False)
    table = grouped.agg(
        score_mamba=("score_mamba", "first"),
        threshold=("threshold", "first"),
        is_pred_anomaly=("is_pred_anomaly", "first"),
        is_true_anomaly_any=("is_true_anomaly", "max"),
    )
    types = (
        scores.loc[scores["is_true_anomaly"]]
        .groupby(keys)["anomaly_type"]
        .apply(lambda values: sorted(set(str(value) for value in values if str(value))))
        .reset_index(name="anomaly_types_at_timestamp")
    )
    table = table.merge(types, on=keys, how="left")
    table["anomaly_types_at_timestamp"] = table["anomaly_types_at_timestamp"].apply(
        lambda value: value if isinstance(value, list) else [],
    )
    table["is_true_anomaly_any"] = table["is_true_anomaly_any"].astype(bool)
    table["is_pred_anomaly"] = table["is_pred_anomaly"].astype(bool)
    return table


def binary_metrics(
    y_true: np.ndarray | pd.Series,
    y_score: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Compute AUROC, AUPRC, precision, recall, F1, and FAR."""
    truth = np.asarray(y_true, dtype=bool)
    score = np.asarray(y_score, dtype=float)
    pred = np.asarray(y_pred, dtype=bool)
    tp = float(np.sum(pred & truth))
    fp = float(np.sum(pred & ~truth))
    fn = float(np.sum(~pred & truth))
    tn = float(np.sum(~pred & ~truth))
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    return {
        "AUROC": _auroc(truth, score),
        "AUPRC": _average_precision(truth, score),
        "Precision": precision,
        "Recall": recall,
        "F1": _safe_div(2.0 * precision * recall, precision + recall),
        "FAR": _safe_div(fp, fp + tn),
    }


def table_by_gamma(timestamp_scores: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Build timestamp-level metrics by gamma."""
    rows = []
    for gamma, group in timestamp_scores.groupby("gamma", dropna=False):
        metrics = binary_metrics(
            group["is_true_anomaly_any"],
            group["score_mamba"],
            group["is_pred_anomaly"],
        )
        event_metrics = event_f1(
            group[["timestamp", "is_pred_anomaly"]],
            events,
        )
        rows.append({"gamma": float(gamma), **metrics, **event_metrics})
    return pd.DataFrame(rows).sort_values("gamma").reset_index(drop=True)


def table_by_anomaly_type(scores: pd.DataFrame) -> pd.DataFrame:
    """Build target-level metrics by anomaly type."""
    rows = []
    for anomaly_type in sorted(scores.loc[scores["is_true_anomaly"], "anomaly_type"].unique()):
        truth = scores["anomaly_type"] == anomaly_type
        metrics = binary_metrics(truth, scores["score_mamba"], scores["is_pred_anomaly"])
        rows.append({"anomaly_type": anomaly_type, **metrics})
    return pd.DataFrame(rows)


def event_f1(predicted_timestamps: pd.DataFrame, events: pd.DataFrame) -> dict[str, float]:
    """Compute interval-overlap Event-F1 from timestamp predictions."""
    predicted_events = _predicted_event_intervals(predicted_timestamps)
    true_events = [
        (row["start_time"], row["end_time"])
        for row in events.to_dict("records")
    ]
    matched_true = set()
    matched_pred = set()
    for pred_index, pred in enumerate(predicted_events):
        for true_index, true in enumerate(true_events):
            if true_index in matched_true:
                continue
            if _intervals_overlap(pred, true):
                matched_pred.add(pred_index)
                matched_true.add(true_index)
                break
    tp = float(len(matched_pred))
    fp = float(len(predicted_events) - len(matched_pred))
    fn = float(len(true_events) - len(matched_true))
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    return {
        "Event_Precision": precision,
        "Event_Recall": recall,
        "Event_F1": _safe_div(2.0 * precision * recall, precision + recall),
    }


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


def _lookup_stats(state: ResidualScoringState, row: dict[str, Any]) -> tuple[float, float]:
    group_key = (str(row["Load_Type"]), int(row["hour_of_day"]), str(row["target_variable"]))
    if group_key in state.group_stats:
        return state.group_stats[group_key]
    fallback_key = (int(row["hour_of_day"]), str(row["target_variable"]))
    if fallback_key in state.fallback_stats:
        return state.fallback_stats[fallback_key]
    return state.global_stats.get(str(row["target_variable"]), (0.0, 1.0))


def _auroc(truth: np.ndarray, score: np.ndarray) -> float:
    positives = int(np.sum(truth))
    negatives = int(len(truth) - positives)
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(score)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(score) + 1, dtype=float)
    pos_rank_sum = float(np.sum(ranks[truth]))
    return (pos_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def _average_precision(truth: np.ndarray, score: np.ndarray) -> float:
    positives = int(np.sum(truth))
    if positives == 0:
        return float("nan")
    order = np.argsort(-score)
    sorted_truth = truth[order]
    tp = np.cumsum(sorted_truth)
    precision = tp / np.arange(1, len(sorted_truth) + 1)
    return float(np.sum(precision[sorted_truth]) / positives)


def _predicted_event_intervals(predicted_timestamps: pd.DataFrame) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    table = predicted_timestamps.sort_values("timestamp").reset_index(drop=True)
    events = []
    current_start = None
    previous = None
    for row in table.to_dict("records"):
        timestamp = row["timestamp"]
        if bool(row["is_pred_anomaly"]):
            if current_start is None:
                current_start = timestamp
            previous = timestamp
        elif current_start is not None:
            events.append((current_start, previous))
            current_start = None
            previous = None
    if current_start is not None:
        events.append((current_start, previous))
    return events


def _intervals_overlap(
    left: tuple[pd.Timestamp, pd.Timestamp],
    right: tuple[pd.Timestamp, pd.Timestamp],
) -> bool:
    return left[0] <= right[1] and right[0] <= left[1]


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0
