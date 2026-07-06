"""Minimal command-line interface for the data-quality package."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from steelpark_data_quality.profiling import profile_time_series_file
from steelpark_data_quality.registry import write_inventory_reports


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(prog="steelpark-dq")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inventory_parser = subparsers.add_parser("inventory", help="Build dataset inventory reports.")
    inventory_parser.add_argument(
        "--registry",
        default="configs/datasets.yaml",
        help="Path to the dataset registry YAML file.",
    )
    inventory_parser.add_argument(
        "--reports-dir",
        default="reports",
        help="Directory where inventory reports will be written.",
    )

    profile_parser = subparsers.add_parser("profile", help="Profile a CSV or Parquet time-series.")
    profile_parser.add_argument("--input", required=True, help="Input CSV or Parquet file.")
    profile_parser.add_argument(
        "--timestamp-column",
        default=None,
        help="Optional timestamp column.",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "inventory":
        reports_dir = Path(args.reports_dir)
        dataframe = write_inventory_reports(
            registry_path=args.registry,
            output_csv=reports_dir / "dataset_inventory.csv",
            output_md=reports_dir / "dataset_inventory.md",
        )
        print(f"Wrote dataset inventory with {len(dataframe)} registered dataset(s).")
        return 0

    if args.command == "profile":
        profile = profile_time_series_file(args.input, timestamp_column=args.timestamp_column)
        print(json.dumps(profile, indent=2, sort_keys=True))
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
