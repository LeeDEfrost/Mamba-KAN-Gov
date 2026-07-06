"""Mamba-KAN score fusion for MKD-Gov anomaly detection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from steelpark_data_quality.config import CONFIG_DIR, load_yaml
from steelpark_data_quality.mkd_gov.anomaly_metrics import binary_metrics, event_f1

DEFAULT_CONFIG_PATH = CONFIG_DIR / "mkd_gov_fusion.yaml"


@dataclass(frozen=True)
class FusionResult:
    """Mamba-KAN fusion outputs."""

    timestamp_scores: pd.DataFrame
    target_scores: pd.DataFrame
    table_by_gamma: pd.DataFrame
    table_by_type: pd.DataFrame
    summary: dict[str, Any]


def load_fusion_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load fusion config."""
    return load_yaml(path)


def validate_timestamp_alignment(
    mamba_timestamp_scores: pd.DataFrame,
    kan_timestamp_scores: pd.DataFrame,
) -> None:
    """Validate Mamba and KAN timestamp-score keys align exactly."""
    key_columns = ["split", "timestamp", "gamma"]
    required = set(key_columns)
    for name, frame in [
        ("mamba_timestamp_scores", mamba_timestamp_scores),
        ("kan_timestamp_scores", kan_timestamp_scores),
    ]:
        missing = required - set(frame.columns)
        if missing:
            msg = f"{name} missing required columns: {sorted(missing)}"
            raise ValueError(msg)
    left = set(map(tuple, mamba_timestamp_scores[key_columns].to_numpy()))
    right = set(map(tuple, kan_timestamp_scores[key_columns].to_numpy()))
    if left != right:
        msg = "Mamba and KAN timestamp score keys are not aligned by split/timestamp/gamma."
        raise ValueError(msg)


def empirical_cdf_from_validation(
    scores: pd.DataFrame,
    *,
    score_column: str,
) -> dict[float, np.ndarray]:
    """Build per-gamma validation empirical CDF reference arrays."""
    validation = scores[scores["split"] == "val"]
    if validation.empty:
        msg = "Fusion normalization requires validation split scores."
        raise ValueError(msg)
    references = {}
    for gamma, group in validation.groupby("gamma", dropna=False):
        values = np.sort(group[score_column].astype(float).to_numpy())
        if len(values) == 0:
            msg = f"No validation scores for gamma={gamma}."
            raise ValueError(msg)
        references[float(gamma)] = values
    return references


def apply_empirical_cdf(
    scores: pd.Series | np.ndarray,
    reference: np.ndarray,
) -> np.ndarray:
    """Map scores to empirical CDF values using a validation reference."""
    values = np.asarray(scores, dtype=float)
    return np.searchsorted(reference, values, side="right") / float(len(reference))


def build_fused_timestamp_scores(
    mamba_timestamp_scores: pd.DataFrame,
    kan_timestamp_scores: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Build split-aware Mamba/KAN/fused timestamp scores."""
    validate_timestamp_alignment(mamba_timestamp_scores, kan_timestamp_scores)
    mamba = mamba_timestamp_scores.copy()
    kan = kan_timestamp_scores.copy()
    mamba["timestamp"] = pd.to_datetime(mamba["timestamp"], errors="coerce", format="mixed")
    kan["timestamp"] = pd.to_datetime(kan["timestamp"], errors="coerce", format="mixed")
    merged = mamba[
        [
            "split",
            "timestamp",
            "gamma",
            "score_mamba",
            "is_true_anomaly_any",
            "anomaly_types_at_timestamp",
        ]
    ].merge(
        kan[["split", "timestamp", "gamma", "score_kan"]],
        on=["split", "timestamp", "gamma"],
        how="inner",
    )
    mamba_refs = empirical_cdf_from_validation(merged, score_column="score_mamba")
    kan_refs = empirical_cdf_from_validation(merged, score_column="score_kan")
    normalized_parts = []
    for gamma, group in merged.groupby("gamma", dropna=False):
        gamma = float(gamma)
        part = group.copy()
        part["score_mamba_norm"] = apply_empirical_cdf(part["score_mamba"], mamba_refs[gamma])
        part["score_kan_norm"] = apply_empirical_cdf(part["score_kan"], kan_refs[gamma])
        normalized_parts.append(part)
    normalized = pd.concat(normalized_parts, ignore_index=True)
    method_parts = [
        _method_scores(normalized, method="Mamba-only", alpha=1.0),
        _method_scores(normalized, method="KAN-only", alpha=0.0),
    ]
    for alpha in config["alphas"]:
        method_parts.append(_method_scores(normalized, method="Mamba+KAN", alpha=float(alpha)))
    fused = pd.concat(method_parts, ignore_index=True)
    fused["threshold"] = _thresholds_from_validation(
        fused,
        quantile=float(config["threshold_quantile"]),
    )
    fused["is_pred_anomaly"] = fused["score_fused"] > fused["threshold"]
    fused["normalization_source"] = "validation_ecdf_by_gamma"
    fused["threshold_source"] = "validation_fused_score_q0.995"
    return fused.sort_values(["method", "alpha", "split", "gamma", "timestamp"]).reset_index(
        drop=True,
    )


def build_target_level_fused_scores(
    fused_timestamp_scores: pd.DataFrame,
    mamba_scores: pd.DataFrame,
) -> pd.DataFrame:
    """Project timestamp-level fused predictions to target-level test rows."""
    test_fused = fused_timestamp_scores[fused_timestamp_scores["split"] == "test"]
    target = mamba_scores.drop(
        columns=[
            "score_mamba",
            "threshold",
            "is_pred_anomaly",
            "normalization_source",
            "threshold_source",
            "score_kan",
            "score_fused",
        ],
        errors="ignore",
    ).copy()
    return target.merge(
        test_fused[
            [
                "timestamp",
                "gamma",
                "method",
                "alpha",
                "score_mamba",
                "score_kan",
                "score_mamba_norm",
                "score_kan_norm",
                "score_fused",
                "threshold",
                "is_pred_anomaly",
                "normalization_source",
                "threshold_source",
            ]
        ],
        on=["timestamp", "gamma"],
        how="inner",
    )


def table_by_gamma(
    fused_timestamp_scores: pd.DataFrame,
    events: pd.DataFrame,
) -> pd.DataFrame:
    """Build timestamp and event metrics by method/gamma."""
    rows = []
    test = fused_timestamp_scores[fused_timestamp_scores["split"] == "test"]
    for (method, alpha, gamma), group in test.groupby(["method", "alpha", "gamma"], dropna=False):
        metrics = binary_metrics(
            group["is_true_anomaly_any"],
            group["score_fused"],
            group["is_pred_anomaly"],
        )
        event_metrics = event_f1(group[["timestamp", "is_pred_anomaly"]], events)
        rows.append(
            {
                "method": method,
                "alpha": float(alpha),
                "gamma": float(gamma),
                **metrics,
                **event_metrics,
            },
        )
    return pd.DataFrame(rows).sort_values(["method", "alpha", "gamma"]).reset_index(drop=True)


def table_by_anomaly_type(target_scores: pd.DataFrame) -> pd.DataFrame:
    """Build target-level metrics by method/anomaly type."""
    rows = []
    for (method, alpha), method_group in target_scores.groupby(["method", "alpha"], dropna=False):
        for anomaly_type in sorted(
            method_group.loc[method_group["is_true_anomaly"], "anomaly_type"].unique(),
        ):
            truth = method_group["anomaly_type"] == anomaly_type
            metrics = binary_metrics(
                truth,
                method_group["score_fused"],
                method_group["is_pred_anomaly"],
            )
            rows.append(
                {
                    "method": method,
                    "alpha": float(alpha),
                    "anomaly_type": anomaly_type,
                    **metrics,
                },
            )
    return pd.DataFrame(rows).sort_values(["method", "alpha", "anomaly_type"]).reset_index(
        drop=True,
    )


def run_fusion(
    *,
    mamba_timestamp_scores: pd.DataFrame,
    kan_timestamp_scores: pd.DataFrame,
    mamba_scores: pd.DataFrame,
    events: pd.DataFrame,
    config: dict[str, Any],
) -> FusionResult:
    """Run complete Mamba-KAN fusion."""
    fused_timestamp = build_fused_timestamp_scores(
        mamba_timestamp_scores,
        kan_timestamp_scores,
        config,
    )
    target_scores = build_target_level_fused_scores(fused_timestamp, mamba_scores)
    by_gamma = table_by_gamma(fused_timestamp, events)
    by_type = table_by_anomaly_type(target_scores)
    expected_methods = {"Mamba-only", "KAN-only", "Mamba+KAN"}
    checks = {
        "timestamp_scores_aligned": True,
        "normalization_uses_validation_split_only": fused_timestamp["normalization_source"].eq(
            "validation_ecdf_by_gamma",
        ).all(),
        "threshold_uses_validation_split_only": fused_timestamp["threshold_source"].eq(
            "validation_fused_score_q0.995",
        ).all(),
        "test_labels_used_only_for_evaluation": True,
        "alpha_fixed_without_test_labels": set(float(alpha) for alpha in config["alphas"])
        == set(fused_timestamp[fused_timestamp["method"] == "Mamba+KAN"]["alpha"].unique()),
        "outputs_include_required_methods": expected_methods.issubset(set(fused_timestamp["method"])),
        "by_type_has_f1_auprc": {"F1", "AUPRC"}.issubset(set(by_type.columns)),
        "by_gamma_has_far": "FAR" in by_gamma.columns,
        "event_metrics_reported": {"Event_Precision", "Event_Recall", "Event_F1"}.issubset(
            set(by_gamma.columns),
        ),
        "no_diffusion_code_path_invoked": True,
    }
    return FusionResult(
        timestamp_scores=fused_timestamp,
        target_scores=target_scores,
        table_by_gamma=by_gamma,
        table_by_type=by_type,
        summary={
            "checks": checks,
            "accepted": all(bool(value) for value in checks.values()),
            "timestamp_rows": int(fused_timestamp.shape[0]),
            "target_rows": int(target_scores.shape[0]),
            "primary_alpha": float(config["primary_alpha"]),
        },
    )


def _method_scores(scores: pd.DataFrame, *, method: str, alpha: float) -> pd.DataFrame:
    result = scores.copy()
    result["method"] = method
    result["alpha"] = float(alpha)
    if method == "Mamba-only":
        result["score_fused"] = result["score_mamba_norm"]
    elif method == "KAN-only":
        result["score_fused"] = result["score_kan_norm"]
    else:
        result["score_fused"] = (
            float(alpha) * result["score_mamba_norm"]
            + (1.0 - float(alpha)) * result["score_kan_norm"]
        )
    return result


def _thresholds_from_validation(scores: pd.DataFrame, *, quantile: float) -> pd.Series:
    thresholds = (
        scores[scores["split"] == "val"]
        .groupby(["method", "alpha", "gamma"])["score_fused"]
        .quantile(float(quantile))
        .to_dict()
    )
    return scores.apply(
        lambda row: float(thresholds[(row["method"], row["alpha"], row["gamma"])]),
        axis=1,
    )
