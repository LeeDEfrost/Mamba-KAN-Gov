"""Build MKD-Gov feature artifacts from Benchmark A + weather aligned data."""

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

from steelpark_data_quality.benchmarks.splits import load_benchmark_splits  # noqa: E402
from steelpark_data_quality.mkd_gov.features import (  # noqa: E402
    build_mkd_features,
    write_acceptance_report,
)

DEFAULT_INPUT = "data/processed/benchmark_a_steel_weather/steel_weather_aligned_wide.parquet"
DEFAULT_OUTPUT = "data/processed/mkd_gov/mkd_features.parquet"
DEFAULT_REPORT = "reports/mkd_gov/mkd_feature_acceptance_report.md"
DEFAULT_SPLIT_PROFILE = "steel_chronological"


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(description="Build MKD-Gov feature artifacts.")
    parser.add_argument("--input", default=DEFAULT_INPUT, help="Aligned wide Parquet input.")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="MKD-Gov feature Parquet output.")
    parser.add_argument("--report", default=DEFAULT_REPORT, help="Feature acceptance Markdown report.")
    parser.add_argument(
        "--split-profile",
        default=DEFAULT_SPLIT_PROFILE,
        help="Chronological split profile used for train-only quantiles.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run MKD-Gov feature generation."""
    args = build_parser().parse_args(argv)
    input_path = Path(args.input)
    output_path = Path(args.output)
    report_path = Path(args.report)

    splits = load_benchmark_splits()
    if args.split_profile not in splits:
        available = ", ".join(sorted(splits))
        msg = f"Unknown split profile '{args.split_profile}'. Available: {available}."
        raise KeyError(msg)
    split = splits[args.split_profile]

    dataframe = pd.read_parquet(input_path)
    result = build_mkd_features(dataframe, split)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.dataframe.to_parquet(output_path, index=False)
    write_acceptance_report(report_path, result.summary)

    payload = {
        "accepted": result.summary["checks"]["accepted"],
        "rows": result.summary["rows"],
        "input": str(input_path),
        "output": str(output_path),
        "report": str(report_path),
        "split_profile": args.split_profile,
        "train_rows": result.summary["split_profile"]["train_rows"],
        "validation_rows": result.summary["split_profile"]["validation_rows"],
        "test_rows": result.summary["split_profile"]["test_rows"],
    }
    print(json.dumps(payload, indent=2, ensure_ascii=True))
    return 0 if result.summary["checks"]["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
