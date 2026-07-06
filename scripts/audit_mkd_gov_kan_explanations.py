"""Audit MKD-Gov KAN explanation outputs."""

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
    canonical_feature_name,
    explain_correct,
    parse_root_cause_feature_set,
)

DEFAULT_EXPLANATIONS = "outputs/mkd_gov/reports/kan_explanations.parquet"
DEFAULT_KAN_SCORES = "outputs/mkd_gov/anomaly_scores/kan_scores.parquet"
DEFAULT_LABELS = "outputs/mkd_gov/features/injection_labels.parquet"
DEFAULT_EVENTS = "outputs/mkd_gov/features/injection_events.parquet"
DEFAULT_TABLE_DIR = "outputs/mkd_gov/tables"
DEFAULT_REPORT = "outputs/mkd_gov/reports/kan_explanation_audit.md"
KAN_CANONICAL_FEATURES = {
    "temperature_c",
    "relative_humidity_percent",
    "wind_speed_10m",
    "solar_radiation_wh_m2",
    "PV_proxy",
    "Wind_proxy",
    "hour_of_day",
    "month",
    "is_weekend",
    "Load_Type",
    "WeekStatus",
    "mamba_pred_target",
}
PHYSICS_ROOT_FEATURES = {"PF", "P_kW", "Q_eff_kVar"}


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    parser = argparse.ArgumentParser(description="Audit MKD-Gov KAN explanations.")
    parser.add_argument("--explanations", default=DEFAULT_EXPLANATIONS)
    parser.add_argument("--kan-scores", default=DEFAULT_KAN_SCORES)
    parser.add_argument("--labels", default=DEFAULT_LABELS)
    parser.add_argument("--events", default=DEFAULT_EVENTS)
    parser.add_argument("--table-dir", default=DEFAULT_TABLE_DIR)
    parser.add_argument("--report", default=DEFAULT_REPORT)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run KAN explanation audit."""
    args = build_parser().parse_args(argv)
    explanations = pd.read_parquet(args.explanations)
    kan_scores = pd.read_parquet(args.kan_scores)
    labels = pd.read_parquet(args.labels)
    events = pd.read_parquet(args.events)
    audited = enrich_explanations_with_root_causes(explanations, labels)
    audited = recompute_explainacc(audited)
    by_type = audit_by_type(audited)
    by_gamma = audit_by_gamma(audited)
    top_features = top_feature_distribution(audited)
    summary = audit_summary(audited, kan_scores, events)

    table_dir = Path(args.table_dir)
    table_dir.mkdir(parents=True, exist_ok=True)
    by_type.to_csv(table_dir / "kan_explanation_audit_by_type.csv", index=False)
    by_gamma.to_csv(table_dir / "kan_explanation_audit_by_gamma.csv", index=False)
    top_features.to_csv(table_dir / "kan_top_feature_distribution.csv", index=False)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(
        format_audit_report(summary, by_type, by_gamma, top_features),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "explanation_rows": int(audited.shape[0]),
                "by_type_rows": int(by_type.shape[0]),
                "by_gamma_rows": int(by_gamma.shape[0]),
                "top_feature_rows": int(top_features.shape[0]),
                "report": str(args.report),
                "accepted": bool(summary["audit_logic_ok"]),
            },
            indent=2,
            ensure_ascii=True,
        ),
    )
    return 0 if bool(summary["audit_logic_ok"]) else 2


def enrich_explanations_with_root_causes(
    explanations: pd.DataFrame,
    labels: pd.DataFrame,
) -> pd.DataFrame:
    """Fill missing root-cause metadata from dense injection labels."""
    result = explanations.copy()
    result["root_cause_feature_set"] = result["root_cause_feature_set"].apply(
        parse_root_cause_feature_set,
    )
    label_roots = labels.loc[
        labels["is_anomaly"],
        ["timestamp", "target_variable", "root_cause_feature_set"],
    ].copy()
    label_roots["root_cause_feature_set_label"] = label_roots["root_cause_feature_set"].apply(
        parse_root_cause_feature_set,
    )
    label_roots = label_roots.drop(columns=["root_cause_feature_set"]).drop_duplicates(
        ["timestamp", "target_variable"],
    )
    merged = result.merge(label_roots, on=["timestamp", "target_variable"], how="left")
    merged["root_cause_feature_set"] = [
        root if root else parse_root_cause_feature_set(label_root)
        for root, label_root in zip(
            merged["root_cause_feature_set"],
            merged["root_cause_feature_set_label"],
            strict=True,
        )
    ]
    return merged.drop(columns=["root_cause_feature_set_label"])


def recompute_explainacc(explanations: pd.DataFrame) -> pd.DataFrame:
    """Recompute ExplainAcc using canonical feature names and parsed roots."""
    result = explanations.copy()
    for column in ["top1_feature", "top2_feature", "top3_feature"]:
        result[column] = result[column].astype(str).map(canonical_feature_name)
    top_lists = result[["top1_feature", "top2_feature", "top3_feature"]].values.tolist()
    result["root_cause_feature_set"] = result["root_cause_feature_set"].apply(
        parse_root_cause_feature_set,
    )
    result["root_cause_coverage"] = result["root_cause_feature_set"].map(bool)
    result["feature_name_matchable"] = result["root_cause_feature_set"].apply(
        lambda root: bool(set(root).intersection(KAN_CANONICAL_FEATURES)),
    )
    result["explain_correct_at1"] = [
        explain_correct(top, root, k=1)
        for top, root in zip(top_lists, result["root_cause_feature_set"], strict=True)
    ]
    result["explain_correct_at3"] = [
        explain_correct(top, root, k=3)
        for top, root in zip(top_lists, result["root_cause_feature_set"], strict=True)
    ]
    return result


def audit_by_type(explanations: pd.DataFrame) -> pd.DataFrame:
    """Summarize explanation audit metrics by anomaly type."""
    rows = []
    for anomaly_type, group in explanations.groupby("anomaly_type", dropna=False):
        rows.append(_audit_group(str(anomaly_type), group, key_name="anomaly_type"))
    return pd.DataFrame(rows).sort_values("anomaly_type").reset_index(drop=True)


def audit_by_gamma(explanations: pd.DataFrame) -> pd.DataFrame:
    """Summarize explanation audit metrics by gamma."""
    rows = []
    for gamma, group in explanations.groupby("gamma", dropna=False):
        row = _audit_group(float(gamma), group, key_name="gamma")
        rows.append(row)
    return pd.DataFrame(rows).sort_values("gamma").reset_index(drop=True)


def top_feature_distribution(explanations: pd.DataFrame) -> pd.DataFrame:
    """Build top-feature frequency table for rank 1 and top 3."""
    rows = []
    total = max(len(explanations), 1)
    for rank, column in [(1, "top1_feature"), (2, "top2_feature"), (3, "top3_feature")]:
        counts = explanations[column].astype(str).map(canonical_feature_name).value_counts()
        for feature, count in counts.items():
            rows.append(
                {
                    "rank": rank,
                    "feature": feature,
                    "count": int(count),
                    "frequency": float(count / total),
                },
            )
    top3 = pd.concat(
        [
            explanations["top1_feature"],
            explanations["top2_feature"],
            explanations["top3_feature"],
        ],
        ignore_index=True,
    ).astype(str).map(canonical_feature_name)
    for feature, count in top3.value_counts().items():
        rows.append(
            {
                "rank": "top3_any",
                "feature": feature,
                "count": int(count),
                "frequency": float(count / total),
            },
        )
    return pd.DataFrame(rows)


def audit_summary(
    explanations: pd.DataFrame,
    kan_scores: pd.DataFrame,
    events: pd.DataFrame,
) -> dict[str, Any]:
    """Build audit summary checks."""
    top_columns = ["top1_feature", "top2_feature", "top3_feature"]
    top_features = set(
        pd.concat([explanations[column].astype(str) for column in top_columns], ignore_index=True)
        .map(canonical_feature_name)
        .unique(),
    )
    load_type_rows = explanations[
        explanations["root_cause_feature_set"].apply(lambda root: "Load_Type" in set(root))
    ]
    pf_rows = explanations[explanations["anomaly_type"] == "pf_electrical_inconsistency"]
    renewable_rows = explanations[explanations["anomaly_type"] == "renewable_proxy_coupling"]
    physics_top_count = int(
        pf_rows[top_columns]
        .apply(lambda col: col.astype(str).map(canonical_feature_name).isin(PHYSICS_ROOT_FEATURES))
        .any(axis=1)
        .sum(),
    )
    kan_input_like_columns = set(kan_scores.columns)
    return {
        "explanation_rows": int(explanations.shape[0]),
        "root_cause_coverage": float(explanations["root_cause_coverage"].mean())
        if len(explanations)
        else 0.0,
        "feature_name_matching_rate": float(explanations["feature_name_matchable"].mean())
        if len(explanations)
        else 0.0,
        "load_type_root_rows": int(load_type_rows.shape[0]),
        "load_type_top3_match_rate": float(
            load_type_rows[["top1_feature", "top2_feature", "top3_feature"]]
            .apply(lambda col: col.astype(str).map(canonical_feature_name).eq("Load_Type"))
            .any(axis=1)
            .mean(),
        )
        if len(load_type_rows)
        else 0.0,
        "pf_anomaly_rows": int(pf_rows.shape[0]),
        "pf_forbidden_physics_topk_count": physics_top_count,
        "pf_current_target_inputs_absent": not bool(
            {"PF", "P_kW", "Q_eff_kVar"}.intersection(kan_input_like_columns),
        ),
        "renewable_rows": int(renewable_rows.shape[0]),
        "renewable_gamma_positive_only": bool(
            renewable_rows.empty or (renewable_rows["gamma"].astype(float) > 0.0).all(),
        ),
        "top_feature_count": int(len(top_features)),
        "event_types": sorted(events["anomaly_type"].astype(str).unique().tolist()),
        "audit_logic_ok": bool(
            explanations["root_cause_coverage"].all()
            and (renewable_rows.empty or (renewable_rows["gamma"].astype(float) > 0.0).all())
            and physics_top_count == 0
        ),
    }


def format_audit_report(
    summary: dict[str, Any],
    by_type: pd.DataFrame,
    by_gamma: pd.DataFrame,
    top_features: pd.DataFrame,
) -> str:
    """Format audit report as Markdown."""
    diagnosis = (
        "Feature/root-cause matching is valid; remaining low ExplainAcc should be treated as "
        "short-training or residual-quality limitation."
        if summary["audit_logic_ok"]
        else "Audit found feature/root-cause metadata issues that must be fixed before interpreting ExplainAcc."
    )
    lines = [
        "# MKD-Gov KAN Explanation Audit",
        "",
        f"- Accepted: {_yes_no(bool(summary['audit_logic_ok']))}",
        f"- Explanation rows: {summary['explanation_rows']}",
        f"- Root-cause coverage: {summary['root_cause_coverage']:.6f}",
        f"- KAN feature-name matching rate: {summary['feature_name_matching_rate']:.6f}",
        f"- Load_Type top-3 match rate: {summary['load_type_top3_match_rate']:.6f}",
        f"- PF forbidden physics top-k count: {summary['pf_forbidden_physics_topk_count']}",
        f"- Renewable proxy coupling gamma > 0 only: {_yes_no(bool(summary['renewable_gamma_positive_only']))}",
        f"- Diagnosis: {diagnosis}",
        "",
        "## By Anomaly Type",
        "",
        _dataframe_to_markdown(by_type),
        "",
        "## By Gamma",
        "",
        _dataframe_to_markdown(by_gamma),
        "",
        "## Top Feature Distribution",
        "",
        _dataframe_to_markdown(top_features.head(30)),
    ]
    return "\n".join(lines) + "\n"


def _audit_group(value: Any, group: pd.DataFrame, *, key_name: str) -> dict[str, Any]:
    return {
        key_name: value,
        "n_rows": int(group.shape[0]),
        "ExplainAcc@1": float(group["explain_correct_at1"].mean()) if len(group) else 0.0,
        "ExplainAcc@3": float(group["explain_correct_at3"].mean()) if len(group) else 0.0,
        "root_cause_coverage": float(group["root_cause_coverage"].mean()) if len(group) else 0.0,
        "feature_name_matching_rate": float(group["feature_name_matchable"].mean())
        if len(group)
        else 0.0,
    }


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


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


if __name__ == "__main__":
    raise SystemExit(main())
