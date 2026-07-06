"""Evaluate the MKD-Gov MAD statistical anomaly baseline."""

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

from steelpark_data_quality.config import load_yaml  # noqa: E402
from steelpark_data_quality.mkd_gov.features import GAMMAS  # noqa: E402
from steelpark_data_quality.mkd_gov.formal_metadata import (  # noqa: E402
    build_formal_metadata,
    metadata_markdown,
    write_metadata,
)
from steelpark_data_quality.mkd_gov.statistical_baselines import (  # noqa: E402
    MAD_THRESHOLD_QUANTILE,
    run_mad_baseline,
    write_mad_outputs,
)

DEFAULT_FEATURES = "data/processed/mkd_gov/mkd_features.parquet"
DEFAULT_INJECTED = "outputs/mkd_gov/features/anomaly_injected_test.parquet"
DEFAULT_LABELS = "outputs/mkd_gov/features/injection_labels.parquet"
DEFAULT_EVENTS = "outputs/mkd_gov/features/injection_events.parquet"
DEFAULT_CONFIG = "configs/mkd_gov_formal.yaml"
DEFAULT_SCORES_DIR = "outputs/mkd_gov/formal/combined/anomaly_scores"
DEFAULT_TABLE_DIR = "outputs/mkd_gov/formal/combined/tables"
DEFAULT_REPORT_DIR = "outputs/mkd_gov/formal/combined/reports"


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    parser = argparse.ArgumentParser(description="Evaluate MKD-Gov MAD baseline.")
    parser.add_argument("--features", default=DEFAULT_FEATURES)
    parser.add_argument("--injected-test", default=DEFAULT_INJECTED)
    parser.add_argument("--labels", default=DEFAULT_LABELS)
    parser.add_argument("--events", default=DEFAULT_EVENTS)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--scores-dir", default=DEFAULT_SCORES_DIR)
    parser.add_argument("--table-dir", default=DEFAULT_TABLE_DIR)
    parser.add_argument("--report-dir", default=DEFAULT_REPORT_DIR)
    parser.add_argument("--threshold-quantile", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="not_applicable")
    parser.add_argument("--paper-level-result", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run MAD baseline evaluation."""
    args = build_parser().parse_args(argv)
    config = load_yaml(args.config)
    threshold_quantile = float(
        args.threshold_quantile
        if args.threshold_quantile is not None
        else config.get("mad_baseline", {}).get("threshold_quantile", MAD_THRESHOLD_QUANTILE),
    )
    gammas = tuple(float(value) for value in config.get("mamba", {}).get("gamma_values", GAMMAS))
    features = pd.read_parquet(args.features)
    injected = pd.read_parquet(args.injected_test)
    labels = pd.read_parquet(args.labels)
    events = pd.read_parquet(args.events)
    result = run_mad_baseline(
        features=features,
        injected_test=injected,
        labels=labels,
        events=events,
        gammas=gammas,
        threshold_quantile=threshold_quantile,
    )
    outputs = write_mad_outputs(result, scores_dir=args.scores_dir, table_dir=args.table_dir)
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    metadata = build_formal_metadata(
        stage="mad_baseline",
        training_mode="train_median_mad_val_threshold_test_eval",
        paper_level_result=bool(args.paper_level_result),
        random_seed=args.seed,
        max_epochs=0,
        best_epoch=0,
        early_stopping_metric="not_applicable",
        device=args.device,
        input_files=[args.features, args.injected_test, args.labels, args.events, args.config],
        output_files=list(outputs.values()),
        accepted=bool(result.summary["accepted"]),
        extra={"threshold_quantile": threshold_quantile},
    )
    report_path = report_dir / "mad_baseline_acceptance_report.md"
    report_path.write_text(_format_report(result.summary, result.table_by_gamma, metadata), encoding="utf-8")
    metadata_path = report_dir / "mad_baseline_acceptance_report.json"
    write_metadata(metadata_path, metadata)
    print(
        json.dumps(
            {
                "accepted": bool(result.summary["accepted"]),
                "outputs": outputs,
                "report": str(report_path),
                "metadata": str(metadata_path),
            },
            indent=2,
            ensure_ascii=True,
        ),
    )
    return 0 if bool(result.summary["accepted"]) else 2


def _format_report(summary: dict, table_by_gamma: pd.DataFrame, metadata: dict) -> str:
    lines = [
        "# MKD-Gov MAD Baseline Acceptance Report",
        "",
        f"- Accepted: {_yes_no(bool(summary['accepted']))}",
        "- Train statistics source: train split only.",
        "- Threshold source: validation split only.",
        "- Test labels are used only for evaluation.",
        "",
        "## Metrics By Gamma",
        "",
        _dataframe_to_markdown(table_by_gamma),
        "",
        metadata_markdown(metadata),
    ]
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
