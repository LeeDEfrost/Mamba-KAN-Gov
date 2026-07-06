"""Profile a user-provided CSV or Parquet time-series file."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from steelpark_data_quality.profiling import profile_time_series_file  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Build the script argument parser."""
    parser = argparse.ArgumentParser(description="Profile a CSV or Parquet time-series file.")
    parser.add_argument("--input", required=True, help="Input CSV or Parquet file.")
    parser.add_argument("--timestamp-column", default=None, help="Optional timestamp column.")
    parser.add_argument("--output", default=None, help="Optional JSON output path.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Profile the input file and print JSON output."""
    args = build_parser().parse_args(argv)
    profile = profile_time_series_file(args.input, timestamp_column=args.timestamp_column)
    output_text = json.dumps(profile, indent=2, sort_keys=True)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(output_text + "\n", encoding="utf-8")
    print(output_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
