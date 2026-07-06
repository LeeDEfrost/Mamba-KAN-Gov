"""Evaluate MKD-Gov Mamba-KAN fused anomaly scores."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from steelpark_data_quality.mkd_gov.fusion import (  # noqa: E402
    load_fusion_config,
    run_fusion,
)

DEFAULT_MAMBA_TS = "outputs/mkd_gov/anomaly_scores/mamba_timestamp_scores.parquet"
DEFAULT_KAN_TS = "outputs/mkd_gov/anomaly_scores/kan_timestamp_scores.parquet"
DEFAULT_MAMBA_SCORES = "outputs/mkd_gov/anomaly_scores/mamba_scores.parquet"
DEFAULT_KAN_SCORES = "outputs/mkd_gov/anomaly_scores/kan_scores.parquet"
DEFAULT_LABELS = "outputs/mkd_gov/features/injection_labels.parquet"
DEFAULT_EVENTS = "outputs/mkd_gov/features/injection_events.parquet"
DEFAULT_CONFIG = "configs/mkd_gov_fusion.yaml"
DEFAULT_SCORES_DIR = "outputs/mkd_gov/anomaly_scores"
DEFAULT_TABLE_DIR = "outputs/mkd_gov/tables"
DEFAULT_REPORT_DIR = "outputs/mkd_gov/reports"


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    parser = argparse.ArgumentParser(description="Evaluate MKD-Gov Mamba-KAN fusion.")
    parser.add_argument("--mamba-timestamp-scores", default=DEFAULT_MAMBA_TS)
    parser.add_argument("--kan-timestamp-scores", default=DEFAULT_KAN_TS)
    parser.add_argument("--mamba-scores", default=DEFAULT_MAMBA_SCORES)
    parser.add_argument("--kan-scores", default=DEFAULT_KAN_SCORES)
    parser.add_argument("--labels", default=DEFAULT_LABELS)
    parser.add_argument("--events", default=DEFAULT_EVENTS)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--scores-dir", default=DEFAULT_SCORES_DIR)
    parser.add_argument("--table-dir", default=DEFAULT_TABLE_DIR)
    parser.add_argument("--report-dir", default=DEFAULT_REPORT_DIR)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run fusion evaluation."""
    args = build_parser().parse_args(argv)
    config = load_fusion_config(args.config)
    mamba_ts = pd.read_parquet(args.mamba_timestamp_scores)
    kan_ts = pd.read_parquet(args.kan_timestamp_scores)
    mamba_scores = pd.read_parquet(args.mamba_scores)
    _kan_scores = pd.read_parquet(args.kan_scores)
    labels = pd.read_parquet(args.labels)
    events = pd.read_parquet(args.events)

    result = run_fusion(
        mamba_timestamp_scores=mamba_ts,
        kan_timestamp_scores=kan_ts,
        mamba_scores=mamba_scores,
        events=events,
        config=config,
    )
    scores_dir = Path(args.scores_dir)
    table_dir = Path(args.table_dir)
    report_dir = Path(args.report_dir)
    for directory in [scores_dir, table_dir, report_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    result.target_scores.to_parquet(
        scores_dir / "mamba_kan_fused_scores.parquet",
        index=False,
    )
    result.timestamp_scores.to_parquet(
        scores_dir / "mamba_kan_fused_timestamp_scores.parquet",
        index=False,
    )
    result.table_by_type.to_csv(table_dir / "table_mamba_kan_ablation_by_type.csv", index=False)
    result.table_by_gamma.to_csv(table_dir / "table_mamba_kan_ablation_by_gamma.csv", index=False)
    report = format_acceptance_report(
        result=result,
        label_rows=int(labels.shape[0]),
        event_rows=int(events.shape[0]),
    )
    (report_dir / "mamba_kan_fusion_acceptance_report.md").write_text(
        report,
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "accepted": bool(result.summary["accepted"]),
                "timestamp_rows": int(result.timestamp_scores.shape[0]),
                "target_rows": int(result.target_scores.shape[0]),
                "by_type_rows": int(result.table_by_type.shape[0]),
                "by_gamma_rows": int(result.table_by_gamma.shape[0]),
                "report": str(report_dir / "mamba_kan_fusion_acceptance_report.md"),
            },
            indent=2,
            ensure_ascii=True,
        ),
    )
    return 0 if bool(result.summary["accepted"]) else 2


def format_acceptance_report(*, result, label_rows: int, event_rows: int) -> str:
    """Format fusion acceptance report."""
    checks = result.summary["checks"]
    primary = result.table_by_gamma[
        (result.table_by_gamma["method"] == "Mamba+KAN")
        & (result.table_by_gamma["alpha"] == result.summary["primary_alpha"])
    ]
    lines = [
        "# MKD-Gov Mamba-KAN Fusion Acceptance Report",
        "",
        f"- Accepted: {_yes_no(bool(result.summary['accepted']))}",
        f"- Timestamp score rows: {result.summary['timestamp_rows']}",
        f"- Target score rows: {result.summary['target_rows']}",
        f"- Label rows loaded for evaluation: {label_rows}",
        f"- Event rows loaded for Event-F1: {event_rows}",
        f"- Primary alpha: {result.summary['primary_alpha']}",
        "- Conclusion: KAN improves / does not improve detection under short-training validation; formal conclusion requires full training.",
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
            "## Primary Alpha By Gamma",
            "",
            _dataframe_to_markdown(primary),
            "",
            "## Ablation By Type",
            "",
            _dataframe_to_markdown(result.table_by_type.head(40)),
            "",
            "## Ablation By Gamma",
            "",
            _dataframe_to_markdown(result.table_by_gamma.head(40)),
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


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


if __name__ == "__main__":
    raise SystemExit(main())
