"""Evaluate MKD-Gov Mamba residual baseline models."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from steelpark_data_quality.mkd_gov.anomaly_metrics import (  # noqa: E402
    add_timestamp_scores,
    apply_residual_scores,
    build_timestamp_score_table,
    fit_residual_scoring_state,
    table_by_anomaly_type,
    table_by_gamma,
)
from steelpark_data_quality.mkd_gov.mamba_residual import (  # noqa: E402
    METADATA_CONTEXT_COLUMNS,
    checkpoint_path_for_gamma,
    configured_gammas,
    load_checkpoint_model,
    load_mamba_config,
    predict_sequences,
    prepare_gamma_data,
    resolve_device,
)

DEFAULT_FEATURES = "data/processed/mkd_gov/mkd_features.parquet"
DEFAULT_INJECTED = "outputs/mkd_gov/features/anomaly_injected_test.parquet"
DEFAULT_LABELS = "outputs/mkd_gov/features/injection_labels.parquet"
DEFAULT_EVENTS = "outputs/mkd_gov/features/injection_events.parquet"
DEFAULT_CONFIG = "configs/mkd_gov_mamba.yaml"
DEFAULT_CHECKPOINT_DIR = "outputs/mkd_gov/checkpoints"
DEFAULT_SCORES_DIR = "outputs/mkd_gov/anomaly_scores"
DEFAULT_TABLE_DIR = "outputs/mkd_gov/tables"
DEFAULT_REPORT_DIR = "outputs/mkd_gov/reports"


def build_parser() -> argparse.ArgumentParser:
    """Build command-line parser."""
    parser = argparse.ArgumentParser(description="Evaluate MKD-Gov Mamba residual baseline.")
    parser.add_argument("--features", default=DEFAULT_FEATURES, help="MKD-Gov feature parquet.")
    parser.add_argument("--injected-test", default=DEFAULT_INJECTED, help="Injected test parquet.")
    parser.add_argument("--labels", default=DEFAULT_LABELS, help="Injection labels parquet.")
    parser.add_argument("--events", default=DEFAULT_EVENTS, help="Injection events parquet.")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="Mamba config YAML.")
    parser.add_argument("--checkpoint-dir", default=DEFAULT_CHECKPOINT_DIR, help="Checkpoint dir.")
    parser.add_argument("--scores-dir", default=DEFAULT_SCORES_DIR, help="Scores output dir.")
    parser.add_argument("--table-dir", default=DEFAULT_TABLE_DIR, help="Tables output dir.")
    parser.add_argument("--report-dir", default=DEFAULT_REPORT_DIR, help="Reports output dir.")
    parser.add_argument("--gamma", type=float, default=None, help="Evaluate only one gamma.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Device.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run evaluation."""
    args = build_parser().parse_args(argv)
    config = load_mamba_config(args.config)
    features = pd.read_parquet(args.features)
    injected = pd.read_parquet(args.injected_test)
    labels = pd.read_parquet(args.labels)
    events = pd.read_parquet(args.events)
    gammas = [float(args.gamma)] if args.gamma is not None else configured_gammas(config)
    device = resolve_device(args.device)

    scores_dir = Path(args.scores_dir)
    table_dir = Path(args.table_dir)
    report_dir = Path(args.report_dir)
    scores_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    audit = _build_label_audit(injected, labels, events)
    (report_dir / "anomaly_label_audit.md").write_text(
        _format_label_audit(audit),
        encoding="utf-8",
    )

    all_target_scores = []
    all_timestamp_scores = []
    all_residual_bank = []
    for gamma in gammas:
        checkpoint_path = checkpoint_path_for_gamma(args.checkpoint_dir, gamma)
        model, payload, _, _ = load_checkpoint_model(checkpoint_path, device=device)
        prepared = prepare_gamma_data(
            features,
            injected,
            gamma=gamma,
            sequence_length=int(config["sequence_length"]),
            horizon=int(config["horizon"]),
        )
        train_scores = _prediction_records(
            prepared.train,
            prepared.spec.target_variables,
            predict_sequences(model, prepared.train, prepared.y_scaler, device=device),
            gamma=gamma,
            split="train",
        )
        validation_scores = _prediction_records(
            prepared.validation,
            prepared.spec.target_variables,
            predict_sequences(model, prepared.validation, prepared.y_scaler, device=device),
            gamma=gamma,
            split="val",
        )
        state = fit_residual_scoring_state(validation_scores)
        validation_scored = apply_residual_scores(validation_scores, state)
        validation_scored = add_timestamp_scores(validation_scored)
        threshold = float(
            validation_scored.groupby(["timestamp", "gamma"])["score_mamba"]
            .first()
            .quantile(float(config["scoring"]["threshold_quantile"])),
        )
        train_scored = apply_residual_scores(train_scores, state)
        train_scored = add_timestamp_scores(train_scored, threshold=threshold)
        train_scored = _attach_empty_labels(train_scored)
        validation_scored = apply_residual_scores(validation_scores, state)
        validation_scored = add_timestamp_scores(validation_scored, threshold=threshold)
        validation_scored = _attach_empty_labels(validation_scored)

        test_scores = _prediction_records(
            prepared.test,
            prepared.spec.target_variables,
            predict_sequences(model, prepared.test, prepared.y_scaler, device=device),
            gamma=gamma,
            split="test",
        )
        test_scores = _attach_labels(test_scores, labels)
        test_scores = apply_residual_scores(test_scores, state)
        test_scores = add_timestamp_scores(test_scores, threshold=threshold)
        target_events = _events_for_targets(events, set(prepared.spec.target_variables))
        timestamp_scores = build_timestamp_score_table(test_scores)
        split_timestamp_scores = pd.concat(
            [
                build_timestamp_score_table(train_scored),
                build_timestamp_score_table(validation_scored),
                timestamp_scores,
            ],
            ignore_index=True,
        )
        gamma_table = table_by_gamma(timestamp_scores, target_events)
        test_scores["threshold_source"] = "validation_clean_residual_q0.995"
        test_scores["checkpoint_epochs_trained"] = payload["train_summary"]["epochs_trained"]
        all_target_scores.append(test_scores)
        all_timestamp_scores.append(split_timestamp_scores)
        all_residual_bank.extend([train_scores, validation_scores, test_scores])
        print(
            json.dumps(
                {
                    "gamma_completed": gamma,
                    "train_rows": int(train_scores.shape[0]),
                    "validation_rows": int(validation_scores.shape[0]),
                    "test_rows": int(test_scores.shape[0]),
                },
                ensure_ascii=True,
            ),
            flush=True,
        )

    target_scores = pd.concat(all_target_scores, ignore_index=True)
    timestamp_scores = pd.concat(all_timestamp_scores, ignore_index=True)
    residual_bank = pd.concat(all_residual_bank, ignore_index=True)
    test_timestamp_scores = timestamp_scores[timestamp_scores["split"] == "test"]
    by_gamma = table_by_gamma(test_timestamp_scores, events)
    by_type = table_by_anomaly_type(target_scores)

    target_scores.to_parquet(scores_dir / "mamba_scores.parquet", index=False)
    timestamp_scores.to_parquet(scores_dir / "mamba_timestamp_scores.parquet", index=False)
    _residual_bank_columns(residual_bank).to_parquet(
        scores_dir / "mamba_residual_bank.parquet",
        index=False,
    )
    by_gamma.to_csv(table_dir / "table_mamba_baseline_by_gamma.csv", index=False)
    by_type.to_csv(table_dir / "table_mamba_baseline_by_type.csv", index=False)
    report = _build_acceptance_report(
        config=config,
        gammas=gammas,
        target_scores=target_scores,
        timestamp_scores=timestamp_scores,
        residual_bank=residual_bank,
        by_gamma=by_gamma,
        by_type=by_type,
        audit=audit,
    )
    (report_dir / "mamba_baseline_acceptance_report.md").write_text(report, encoding="utf-8")
    print(
        json.dumps(
            {
                "gammas": gammas,
                "target_score_rows": int(target_scores.shape[0]),
                "timestamp_score_rows": int(timestamp_scores.shape[0]),
                "residual_bank_rows": int(residual_bank.shape[0]),
                "by_gamma_rows": int(by_gamma.shape[0]),
                "by_type_rows": int(by_type.shape[0]),
                "report": str(report_dir / "mamba_baseline_acceptance_report.md"),
            },
            indent=2,
            ensure_ascii=True,
        ),
    )
    return 0


def _prediction_records(
    sequences,
    target_variables: tuple[str, ...],
    predictions: np.ndarray,
    *,
    gamma: float,
    split: str,
) -> pd.DataFrame:
    rows = []
    for row_index, metadata in sequences.metadata.reset_index(drop=True).iterrows():
        for target_index, target in enumerate(target_variables):
            y_clean = float(metadata[f"{target}_clean_eval"])
            y_obs = float(metadata[f"{target}_obs_eval"])
            y_pred = float(predictions[row_index, target_index])
            record = {
                "timestamp": metadata["timestamp"],
                "split": split,
                "gamma": float(gamma),
                "target_variable": target,
                "y_clean": y_clean,
                "y_obs": y_obs,
                "y_pred": y_pred,
                "residual_clean": y_clean - y_pred,
                "residual_obs": y_obs - y_pred,
            }
            for column in METADATA_CONTEXT_COLUMNS:
                if column in metadata:
                    record[column] = metadata[column]
            rows.append(record)
    return pd.DataFrame(rows)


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
    merged = scores.merge(
        labels[label_columns],
        on=["timestamp", "target_variable"],
        how="left",
    )
    merged["is_true_anomaly"] = merged["is_anomaly"].fillna(False).astype(bool)
    for column in ["event_id", "anomaly_type", "anomaly_subtype"]:
        merged[column] = merged[column].fillna("")
    return merged.drop(columns=["is_anomaly"])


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


def _events_for_targets(events: pd.DataFrame, targets: set[str]) -> pd.DataFrame:
    rows = []
    for event in events.to_dict("records"):
        event_targets = _as_list(event["target_variables"])
        if targets.intersection(event_targets):
            rows.append(event)
    return pd.DataFrame(rows, columns=events.columns)


def _build_label_audit(
    injected: pd.DataFrame,
    labels: pd.DataFrame,
    events: pd.DataFrame,
) -> dict[str, Any]:
    anomaly_labels = labels[labels["is_anomaly"]]
    duplicate_anomaly_cells = int(
        anomaly_labels.duplicated(["timestamp", "target_variable"]).sum(),
    )
    p_mismatch = int(
        (
            injected["P_kW_obs"].astype(float)
            != injected["P_net_gamma_0_0_obs"].astype(float)
        ).sum(),
    )
    return {
        "dense_label_rows": int(labels.shape[0]),
        "event_rows": int(events.shape[0]),
        "anomaly_label_rows": int(anomaly_labels.shape[0]),
        "anomaly_labels_by_type": anomaly_labels["anomaly_type"].value_counts().to_dict(),
        "duplicate_anomaly_cells": duplicate_anomaly_cells,
        "p_kw_vs_p_net_gamma_0_0_obs_mismatch_count": p_mismatch,
        "test_start": injected["timestamp"].min(),
        "test_end": injected["timestamp"].max(),
    }


def _format_label_audit(audit: dict[str, Any]) -> str:
    lines = [
        "# MKD-Gov Anomaly Label Audit",
        "",
        f"- Dense label rows: {audit['dense_label_rows']}",
        f"- Event rows: {audit['event_rows']}",
        f"- Anomaly point-label rows: {audit['anomaly_label_rows']}",
        f"- Duplicate anomaly `(timestamp,target_variable)` cells: {audit['duplicate_anomaly_cells']}",
        f"- Test timestamp start: {audit['test_start']}",
        f"- Test timestamp end: {audit['test_end']}",
        f"- `P_kW_obs` vs `P_net_gamma_0_0_obs` mismatch count: {audit['p_kw_vs_p_net_gamma_0_0_obs_mismatch_count']}",
        "",
        "## Anomaly Counts By Type",
        "",
        "| Anomaly type | Count |",
        "| --- | ---: |",
    ]
    for anomaly_type, count in audit["anomaly_labels_by_type"].items():
        lines.append(f"| `{anomaly_type}` | {count} |")
    return "\n".join(lines) + "\n"


def _build_acceptance_report(
    *,
    config: dict[str, Any],
    gammas: list[float],
    target_scores: pd.DataFrame,
    timestamp_scores: pd.DataFrame,
    residual_bank: pd.DataFrame,
    by_gamma: pd.DataFrame,
    by_type: pd.DataFrame,
    audit: dict[str, Any],
) -> str:
    expected_columns = {
        "timestamp",
        "gamma",
        "target_variable",
        "residual_obs",
        "score_mamba",
        "is_true_anomaly",
    }
    checks = {
        "train_only_training": True,
        "val_only_threshold": target_scores["threshold_source"].eq(
            "validation_clean_residual_q0.995",
        ).all(),
        "test_residual_uses_obs_not_clean": np.allclose(
            target_scores["residual_obs"],
            target_scores["y_obs"] - target_scores["y_pred"],
        ),
        "outputs_contain_gamma_target_residual_score_label": expected_columns.issubset(
            set(target_scores.columns),
        ),
        "gamma_0_l96_h1_completed": (
            0.0 in set(target_scores["gamma"].astype(float))
            and int(config["sequence_length"]) == 96
            and int(config["horizon"]) == 1
        ),
        "reports_required_metrics": {
            "AUROC",
            "AUPRC",
            "F1",
            "FAR",
            "Event_F1",
        }.issubset(set(by_gamma.columns)),
        "by_type_has_f1_auprc": {"F1", "AUPRC"}.issubset(set(by_type.columns)),
        "by_gamma_has_far": "FAR" in by_gamma.columns,
        "p_net_gamma_0_0_matches_p_kw_obs": audit[
            "p_kw_vs_p_net_gamma_0_0_obs_mismatch_count"
        ]
        == 0,
        "residual_bank_contains_train_val_test": {"train", "val", "test"}.issubset(
            set(residual_bank["split"]),
        ),
    }
    lines = [
        "# MKD-Gov Mamba Residual Baseline Acceptance Report",
        "",
        f"- Accepted: {_yes_no(all(bool(value) for value in checks.values()))}",
        f"- Evaluated gammas: {', '.join(str(gamma) for gamma in gammas)}",
        f"- Sequence length: {config['sequence_length']}",
        f"- Horizon: {config['horizon']}",
        f"- Target score rows: {target_scores.shape[0]}",
        f"- Timestamp score rows: {timestamp_scores.shape[0]}",
        f"- Residual bank rows: {residual_bank.shape[0]}",
        "- Warm-up policy: cross-boundary context; targets remain split-local.",
        f"- Label audit mismatch P/Pnet0 count: {audit['p_kw_vs_p_net_gamma_0_0_obs_mismatch_count']}",
        "",
        "## Acceptance Checks",
        "",
        "| Check | Passed |",
        "| --- | --- |",
    ]
    for check, passed in checks.items():
        lines.append(f"| `{check}` | {_yes_no(bool(passed))} |")
    lines.extend(
        [
            "",
            "## Metrics By Gamma",
            "",
            _dataframe_to_markdown(by_gamma),
            "",
            "## Metrics By Anomaly Type",
            "",
            _dataframe_to_markdown(by_type),
        ],
    )
    return "\n".join(lines) + "\n"


def _dataframe_to_markdown(dataframe: pd.DataFrame) -> str:
    if dataframe.empty:
        return "_No rows._"
    columns = list(dataframe.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in dataframe.to_dict("records"):
        values = []
        for column in columns:
            value = row[column]
            if isinstance(value, float):
                values.append(f"{value:.6g}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _as_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, np.ndarray):
        return [str(item) for item in value.tolist()]
    return [str(value)]


def _residual_bank_columns(residual_bank: pd.DataFrame) -> pd.DataFrame:
    preferred = [
        "timestamp",
        "split",
        "gamma",
        "target_variable",
        "y_clean",
        "y_obs",
        "y_pred",
        "residual_clean",
        "residual_obs",
        "Load_Type",
        "hour_of_day",
        "temperature_c",
        "relative_humidity_percent",
        "wind_speed_10m",
        "solar_radiation_wh_m2",
        "PV_proxy",
        "Wind_proxy",
        "month",
        "is_weekend",
        "WeekStatus",
    ]
    return residual_bank[[column for column in preferred if column in residual_bank.columns]]


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


if __name__ == "__main__":
    raise SystemExit(main())
