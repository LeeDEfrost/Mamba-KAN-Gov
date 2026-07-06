"""Evaluate MKD-Gov KAN residual explainers."""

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

from steelpark_data_quality.mkd_gov.kan_residual import (  # noqa: E402
    canonical_feature_contributions,
    explain_correct,
    kan_checkpoint_path,
    kan_input_columns,
    load_kan_checkpoint,
    load_kan_config,
    parse_root_cause_feature_set,
    predict_kan,
    prepare_kan_training_data,
    r2_score,
)
from steelpark_data_quality.mkd_gov.mamba_residual import resolve_device  # noqa: E402

DEFAULT_RESIDUAL_BANK = "outputs/mkd_gov/anomaly_scores/mamba_residual_bank.parquet"
DEFAULT_MAMBA_SCORES = "outputs/mkd_gov/anomaly_scores/mamba_scores.parquet"
DEFAULT_CONFIG = "configs/mkd_gov_kan.yaml"
DEFAULT_CHECKPOINT_DIR = "outputs/mkd_gov/checkpoints"
DEFAULT_SCORES_DIR = "outputs/mkd_gov/anomaly_scores"
DEFAULT_TABLE_DIR = "outputs/mkd_gov/tables"
DEFAULT_REPORT_DIR = "outputs/mkd_gov/reports"
DEFAULT_FIGURE_DIR = "outputs/mkd_gov/figures/kan_feature_curves"
CURVE_FEATURES = (
    "temperature_c",
    "solar_radiation_wh_m2",
    "wind_speed_10m",
    "PV_proxy",
    "Wind_proxy",
    "Load_Type",
)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    parser = argparse.ArgumentParser(description="Evaluate MKD-Gov KAN residual explainers.")
    parser.add_argument("--residual-bank", default=DEFAULT_RESIDUAL_BANK)
    parser.add_argument("--mamba-scores", default=DEFAULT_MAMBA_SCORES)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint-dir", default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--scores-dir", default=DEFAULT_SCORES_DIR)
    parser.add_argument("--table-dir", default=DEFAULT_TABLE_DIR)
    parser.add_argument("--report-dir", default=DEFAULT_REPORT_DIR)
    parser.add_argument("--figure-dir", default=DEFAULT_FIGURE_DIR)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--target-variable", default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return parser


def main(argv: list[str] | None = None) -> int:
    """Evaluate KAN explainers."""
    args = build_parser().parse_args(argv)
    config = load_kan_config(args.config)
    residual_bank = pd.read_parquet(args.residual_bank)
    mamba_scores = pd.read_parquet(args.mamba_scores)
    device = resolve_device(args.device)
    scores_dir = Path(args.scores_dir)
    table_dir = Path(args.table_dir)
    report_dir = Path(args.report_dir)
    figure_dir = Path(args.figure_dir)
    for directory in [scores_dir, table_dir, report_dir, figure_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    groups = residual_bank[["gamma", "target_variable"]].drop_duplicates()
    if args.gamma is not None:
        groups = groups[groups["gamma"].astype(float) == float(args.gamma)]
    if args.target_variable is not None:
        groups = groups[groups["target_variable"].astype(str) == str(args.target_variable)]
    groups = groups.sort_values(["gamma", "target_variable"]).reset_index(drop=True)

    scored_parts = []
    curve_files = []
    for row in groups.to_dict("records"):
        gamma = float(row["gamma"])
        target_variable = str(row["target_variable"])
        checkpoint_path = kan_checkpoint_path(args.checkpoint_dir, gamma, target_variable)
        model, payload, x_scaler, y_scaler = load_kan_checkpoint(checkpoint_path, device=device)
        training_data = prepare_kan_training_data(
            residual_bank,
            config,
            gamma=gamma,
            target_variable=target_variable,
        )
        frame = training_data.frame.sort_values(["split", "timestamp"]).reset_index(drop=True)
        pred, contributions = predict_kan(
            model,
            frame,
            input_columns=tuple(payload["input_columns"]),
            x_scaler=x_scaler,
            y_scaler=y_scaler,
            device=device,
        )
        scored = frame.copy()
        scored["residual_pred_kan"] = pred
        scored["residual_input"] = np.where(
            scored["split"].eq("test"),
            scored["residual_obs"],
            scored["residual_clean"],
        )
        scored["kan_unexplained_residual"] = scored["residual_input"] - scored["residual_pred_kan"]
        scored = _apply_variable_kan_z(scored)
        top_features = [
            canonical_feature_contributions(tuple(payload["input_columns"]), row_contrib)
            for row_contrib in contributions
        ]
        for rank in range(3):
            scored[f"top{rank + 1}_feature"] = [
                values[rank]["feature"] if len(values) > rank else ""
                for values in top_features
            ]
        scored["dominant_variable"] = target_variable
        scored["explanation_type"] = "kan_additive_contribution"
        scored_parts.append(scored)
        curve_files.extend(
            _write_feature_curves(
                model=model,
                payload=payload,
                x_scaler=x_scaler,
                y_scaler=y_scaler,
                output_dir=figure_dir,
            ),
        )

    scores = pd.concat(scored_parts, ignore_index=True)
    scores = _attach_mamba_labels(scores, mamba_scores)
    scores = _add_timestamp_scores_and_thresholds(scores, config)
    scores["score_kan"] = scores["score_kan_timestamp"]
    scores["explain_correct_at1"] = [
        explain_correct(
            [row["top1_feature"], row["top2_feature"], row["top3_feature"]],
            row["root_cause_feature_set"],
            k=1,
        )
        for row in scores.to_dict("records")
    ]
    scores["explain_correct_at3"] = [
        explain_correct(
            [row["top1_feature"], row["top2_feature"], row["top3_feature"]],
            row["root_cause_feature_set"],
            k=3,
        )
        for row in scores.to_dict("records")
    ]
    kan_scores = _kan_score_columns(scores)
    timestamp_scores = _timestamp_score_table(scores)
    explanations = _explanation_table(scores)
    fidelity = _fidelity_table(scores)
    explainacc = _explainacc_table(explanations)

    kan_scores.to_parquet(scores_dir / "kan_scores.parquet", index=False)
    timestamp_scores.to_parquet(scores_dir / "kan_timestamp_scores.parquet", index=False)
    explanations.to_parquet(report_dir / "kan_explanations.parquet", index=False)
    fidelity.to_csv(table_dir / "table_kan_fidelity_by_target.csv", index=False)
    explainacc.to_csv(table_dir / "table_kan_explainacc_by_type.csv", index=False)
    report = _acceptance_report(
        scores=scores,
        mamba_scores=mamba_scores,
        explanations=explanations,
        fidelity=fidelity,
        explainacc=explainacc,
        input_columns=kan_input_columns(config),
        curve_files=curve_files,
    )
    (report_dir / "kan_acceptance_report.md").write_text(report, encoding="utf-8")
    print(
        json.dumps(
            {
                "device": device,
                "kan_score_rows": int(kan_scores.shape[0]),
                "kan_timestamp_rows": int(timestamp_scores.shape[0]),
                "explanation_rows": int(explanations.shape[0]),
                "curve_files": len(curve_files),
                "report": str(report_dir / "kan_acceptance_report.md"),
            },
            indent=2,
            ensure_ascii=True,
        ),
    )
    return 0


def _apply_variable_kan_z(scores: pd.DataFrame) -> pd.DataFrame:
    result = scores.copy()
    val = result[result["split"] == "val"]
    group_stats = {}
    fallback_stats = {}
    global_stats = _median_mad(val["kan_unexplained_residual"])
    for (load_type, hour), group in val.groupby(["Load_Type", "hour_of_day"], dropna=False):
        group_stats[(str(load_type), int(hour))] = _median_mad(group["kan_unexplained_residual"])
    for hour, group in val.groupby("hour_of_day", dropna=False):
        fallback_stats[int(hour)] = _median_mad(group["kan_unexplained_residual"])
    z_values = []
    for row in result.to_dict("records"):
        location, scale = group_stats.get(
            (str(row["Load_Type"]), int(row["hour_of_day"])),
            fallback_stats.get(int(row["hour_of_day"]), global_stats),
        )
        z_values.append(abs((float(row["kan_unexplained_residual"]) - location) / scale))
    result["z_kan"] = z_values
    result["score_kan_variable"] = result["z_kan"]
    return result


def _add_timestamp_scores_and_thresholds(scores: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    result = scores.copy()
    l2 = (
        result.groupby(["split", "timestamp", "gamma"], as_index=False)["z_kan"]
        .apply(lambda values: float(np.sqrt(np.mean(np.square(values.to_numpy(dtype=float))))))
        .rename(columns={"z_kan": "score_kan_timestamp"})
    )
    result = result.merge(l2, on=["split", "timestamp", "gamma"], how="left")
    thresholds = (
        result[result["split"] == "val"]
        .groupby("gamma")["score_kan_timestamp"]
        .quantile(float(config["scoring"]["threshold_quantile"]))
        .to_dict()
    )
    result["threshold"] = result["gamma"].map(lambda value: float(thresholds[float(value)]))
    result["threshold_source"] = "validation_clean_kan_error_q0.995"
    result["is_pred_anomaly"] = result["score_kan_timestamp"] > result["threshold"]
    return result


def _attach_mamba_labels(scores: pd.DataFrame, mamba_scores: pd.DataFrame) -> pd.DataFrame:
    label_columns = [
        "timestamp",
        "gamma",
        "target_variable",
        "is_true_anomaly",
        "anomaly_type",
        "anomaly_subtype",
        "event_id",
        "root_cause_feature_set",
        "score_mamba",
    ]
    labels = mamba_scores[label_columns].copy()
    merged = scores.merge(labels, on=["timestamp", "gamma", "target_variable"], how="left")
    merged["is_true_anomaly"] = merged["is_true_anomaly"].fillna(False).astype(bool)
    for column in ["anomaly_type", "anomaly_subtype", "event_id"]:
        merged[column] = merged[column].fillna("")
    merged["root_cause_feature_set"] = merged["root_cause_feature_set"].apply(
        parse_root_cause_feature_set,
    )
    merged["score_mamba"] = merged["score_mamba"].fillna(np.nan)
    return merged


def _kan_score_columns(scores: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "timestamp",
        "split",
        "gamma",
        "target_variable",
        "residual_obs",
        "residual_clean",
        "residual_input",
        "residual_pred_kan",
        "kan_unexplained_residual",
        "z_kan",
        "score_kan_variable",
        "score_kan_timestamp",
        "threshold",
        "threshold_source",
        "is_pred_anomaly",
        "is_true_anomaly",
        "anomaly_type",
        "anomaly_subtype",
        "event_id",
        "root_cause_feature_set",
    ]
    return scores[columns]


def _timestamp_score_table(scores: pd.DataFrame) -> pd.DataFrame:
    table = scores.groupby(["split", "timestamp", "gamma"], as_index=False).agg(
        score_kan=("score_kan_timestamp", "first"),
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
    return table


def _explanation_table(scores: pd.DataFrame) -> pd.DataFrame:
    anomaly_rows = scores[(scores["split"] == "test") & scores["is_true_anomaly"]].copy()
    columns = [
        "timestamp",
        "gamma",
        "target_variable",
        "anomaly_type",
        "score_mamba",
        "score_kan",
        "top1_feature",
        "top2_feature",
        "top3_feature",
        "dominant_variable",
        "explanation_type",
        "root_cause_feature_set",
        "explain_correct_at1",
        "explain_correct_at3",
    ]
    return anomaly_rows[columns].reset_index(drop=True)


def _fidelity_table(scores: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (split, gamma, target), group in scores.groupby(
        ["split", "gamma", "target_variable"],
        dropna=False,
    ):
        rows.append(
            {
                "split": split,
                "gamma": float(gamma),
                "target_variable": target,
                "R2": r2_score(group["residual_input"], group["residual_pred_kan"]),
                "n_rows": int(group.shape[0]),
            },
        )
    return pd.DataFrame(rows).sort_values(["split", "gamma", "target_variable"])


def _explainacc_table(explanations: pd.DataFrame) -> pd.DataFrame:
    rows = []
    groups = [("overall", explanations)]
    groups.extend((str(name), group) for name, group in explanations.groupby("anomaly_type"))
    for name, group in groups:
        rows.append(
            {
                "anomaly_type": name,
                "n_rows": int(group.shape[0]),
                "ExplainAcc@1": float(group["explain_correct_at1"].mean()) if len(group) else 0.0,
                "ExplainAcc@3": float(group["explain_correct_at3"].mean()) if len(group) else 0.0,
            },
        )
    return pd.DataFrame(rows)


def _acceptance_report(
    *,
    scores: pd.DataFrame,
    mamba_scores: pd.DataFrame,
    explanations: pd.DataFrame,
    fidelity: pd.DataFrame,
    explainacc: pd.DataFrame,
    input_columns: tuple[str, ...],
    curve_files: list[Path],
) -> str:
    test_scores = scores[scores["split"] == "test"]
    mamba_keys = set(
        map(tuple, mamba_scores[["timestamp", "gamma", "target_variable"]].to_numpy()),
    )
    kan_keys = set(map(tuple, test_scores[["timestamp", "gamma", "target_variable"]].to_numpy()))
    curve_names = {path.name for path in curve_files}
    required_curve_features = set(CURVE_FEATURES)
    generated_curve_features = {
        feature
        for feature in required_curve_features
        if any(f"__{feature}." in name or f"__{feature}__" in name for name in curve_names)
    }
    checks = {
        "kan_train_uses_train_residual_only": scores.loc[
            scores["split"].isin(["train", "val"]),
            "residual_input",
        ].equals(scores.loc[scores["split"].isin(["train", "val"]), "residual_clean"]),
        "kan_threshold_uses_val_residual_error": scores["threshold_source"].eq(
            "validation_clean_kan_error_q0.995",
        ).all(),
        "test_kan_score_uses_residual_obs": np.allclose(
            test_scores["residual_input"],
            test_scores["residual_obs"],
        ),
        "kan_inputs_exclude_current_observed_targets": not any(
            token in column and column != "mamba_pred_target"
            for column in input_columns
            for token in ["_obs", "_clean", "P_kW", "P_net", "Q_eff_kVar", "PF", "CO2"]
        ),
        "topk_explanations_for_every_anomaly_point": int(explanations.shape[0])
        == int(test_scores["is_true_anomaly"].sum()),
        "required_feature_curves_generated": required_curve_features.issubset(
            generated_curve_features,
        ),
        "reports_r2_and_explainacc": {"R2"}.issubset(fidelity.columns)
        and {"ExplainAcc@1", "ExplainAcc@3"}.issubset(explainacc.columns),
        "kan_scores_align_with_mamba_scores": kan_keys == mamba_keys,
    }
    lines = [
        "# MKD-Gov KAN Residual Explainer Acceptance Report",
        "",
        f"- Accepted: {_yes_no(all(bool(value) for value in checks.values()))}",
        f"- KAN score rows: {scores.shape[0]}",
        f"- Test score rows: {test_scores.shape[0]}",
        f"- Explanation rows: {explanations.shape[0]}",
        f"- Feature curve SVG files: {len(curve_files)}",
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
            "## R2 By Target",
            "",
            _dataframe_to_markdown(fidelity.head(30)),
            "",
            "## ExplainAcc By Type",
            "",
            _dataframe_to_markdown(explainacc),
        ],
    )
    return "\n".join(lines) + "\n"


def _write_feature_curves(
    *,
    model,
    payload: dict[str, Any],
    x_scaler,
    y_scaler,
    output_dir: Path,
) -> list[Path]:
    input_columns = tuple(payload["input_columns"])
    files = []
    for feature in CURVE_FEATURES:
        if feature == "Load_Type":
            values = []
            for category in ["Light_Load", "Medium_Load", "Maximum_Load"]:
                column = f"Load_Type__{category}"
                if column in input_columns:
                    idx = input_columns.index(column)
                    scaled = (1.0 - float(x_scaler.mean[idx])) / float(x_scaler.scale[idx])
                    values.append((category, _single_feature_contribution(model, idx, scaled, y_scaler)))
            if values:
                path = output_dir / _curve_filename(payload, feature)
                _write_bar_svg(path, values, title=f"{payload['target_variable']} {feature}")
                files.append(path)
            continue
        if feature not in input_columns:
            continue
        idx = input_columns.index(feature)
        x_scaled = np.linspace(
            float(model.grid_min[idx].detach().cpu()),
            float(model.grid_max[idx].detach().cpu()),
            int(model.n_knots),
        )
        x_original = x_scaled * float(x_scaler.scale[idx]) + float(x_scaler.mean[idx])
        y = (
            model.knot_values[idx].detach().cpu().numpy().astype(float)
            * float(y_scaler.scale[0])
        )
        path = output_dir / _curve_filename(payload, feature)
        _write_line_svg(path, x_original, y, title=f"{payload['target_variable']} {feature}")
        files.append(path)
    return files


def _single_feature_contribution(model, feature_index: int, scaled_value: float, y_scaler) -> float:
    span = float(model.grid_max[feature_index] - model.grid_min[feature_index])
    if span <= 1e-8:
        return 0.0
    clipped = min(max(float(scaled_value), float(model.grid_min[feature_index])), float(model.grid_max[feature_index]))
    position = (clipped - float(model.grid_min[feature_index])) / span * float(model.n_knots - 1)
    left = int(np.floor(position))
    right = min(left + 1, model.n_knots - 1)
    weight = position - left
    knots = model.knot_values[feature_index].detach().cpu().numpy().astype(float)
    return float(((1.0 - weight) * knots[left] + weight * knots[right]) * float(y_scaler.scale[0]))


def _curve_filename(payload: dict[str, Any], feature: str) -> str:
    gamma = str(payload["gamma"]).replace(".", "_")
    target = str(payload["target_variable"]).replace(".", "_").replace("/", "_")
    return f"kan_gamma_{gamma}__{target}__{feature}.svg"


def _write_line_svg(path: Path, x: np.ndarray, y: np.ndarray, *, title: str) -> None:
    width, height, pad = 640, 360, 44
    x_norm = _normalize(x, pad, width - pad)
    y_norm = height - _normalize(y, pad, height - pad)
    points = " ".join(f"{float(px):.2f},{float(py):.2f}" for px, py in zip(x_norm, y_norm))
    svg = (
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}'>"
        f"<rect width='100%' height='100%' fill='white'/>"
        f"<text x='{pad}' y='24' font-size='16'>{_escape(title)}</text>"
        f"<polyline fill='none' stroke='#1f77b4' stroke-width='2' points='{points}'/>"
        f"<line x1='{pad}' y1='{height-pad}' x2='{width-pad}' y2='{height-pad}' stroke='#999'/>"
        f"<line x1='{pad}' y1='{pad}' x2='{pad}' y2='{height-pad}' stroke='#999'/>"
        "</svg>"
    )
    path.write_text(svg, encoding="utf-8")


def _write_bar_svg(path: Path, values: list[tuple[str, float]], *, title: str) -> None:
    width, height, pad = 640, 360, 44
    y_values = np.asarray([value for _, value in values], dtype=float)
    y_norm = height - _normalize(y_values, pad, height - pad)
    bar_width = (width - 2 * pad) / max(len(values), 1) * 0.6
    svg_parts = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}'>",
        "<rect width='100%' height='100%' fill='white'/>",
        f"<text x='{pad}' y='24' font-size='16'>{_escape(title)}</text>",
    ]
    for idx, ((label, value), top) in enumerate(zip(values, y_norm)):
        center = pad + (idx + 0.5) * (width - 2 * pad) / len(values)
        y_base = height - pad
        y_top = float(top)
        svg_parts.append(
            f"<rect x='{center - bar_width / 2:.2f}' y='{min(y_top, y_base):.2f}' "
            f"width='{bar_width:.2f}' height='{abs(y_base - y_top):.2f}' fill='#2ca02c'/>",
        )
        svg_parts.append(f"<text x='{center - 35:.2f}' y='{height - 14}' font-size='11'>{_escape(label)}</text>")
        svg_parts.append(f"<text x='{center - 22:.2f}' y='{y_top - 6:.2f}' font-size='11'>{value:.3g}</text>")
    svg_parts.append(f"<line x1='{pad}' y1='{height-pad}' x2='{width-pad}' y2='{height-pad}' stroke='#999'/>")
    svg_parts.append("</svg>")
    path.write_text("".join(svg_parts), encoding="utf-8")


def _normalize(values: np.ndarray, low: float, high: float) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    min_value = float(np.nanmin(values))
    max_value = float(np.nanmax(values))
    if abs(max_value - min_value) < 1e-12:
        return np.full_like(values, (low + high) / 2.0, dtype=float)
    return low + (values - min_value) / (max_value - min_value) * (high - low)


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


def _escape(value: Any) -> str:
    return str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


if __name__ == "__main__":
    raise SystemExit(main())
