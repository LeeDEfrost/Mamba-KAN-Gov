"""Prepare or dry-run Benchmark A - Steel Load Data Quality."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from steelpark_data_quality.benchmarks.benchmark_builder import prepare_benchmark_a  # noqa: E402
from steelpark_data_quality.config import CONFIG_DIR  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(description="Prepare Benchmark A.")
    parser.add_argument(
        "--paths",
        default=str(CONFIG_DIR / "dataset_paths.example.yaml"),
        help="Dataset paths YAML file.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Check inputs without writing data.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run Benchmark A preparation."""
    args = build_parser().parse_args(argv)
    manifest = prepare_benchmark_a(paths_path=args.paths, dry_run=args.dry_run)
    print(json.dumps(manifest, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

