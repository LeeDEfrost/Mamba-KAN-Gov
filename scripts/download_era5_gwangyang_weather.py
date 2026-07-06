"""Prepare or download the small-area ERA5 Gwangyang weather subset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from steelpark_data_quality.config import CONFIG_DIR  # noqa: E402
from steelpark_data_quality.weather.era5_downloader import download_era5_gwangyang  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Build command-line parser."""
    parser = argparse.ArgumentParser(description="Prepare or download Gwangyang ERA5 weather.")
    parser.add_argument(
        "--paths",
        default=str(CONFIG_DIR / "dataset_paths.local.example.yaml"),
        help="Dataset paths YAML file.",
    )
    parser.add_argument(
        "--config",
        default=str(CONFIG_DIR / "weather_era5_gwangyang.yaml"),
        help="ERA5 weather configuration YAML.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Write request manifest only.")
    parser.add_argument("--force", action="store_true", help="Replace an existing raw ERA5 file.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the ERA5 Gwangyang preparation or download workflow."""
    args = build_parser().parse_args(argv)
    result = download_era5_gwangyang(
        config_path=args.config,
        paths_path=args.paths,
        dry_run=args.dry_run,
        force=args.force,
    )
    print(json.dumps(result, indent=2, ensure_ascii=True))
    return 1 if result.get("status") == "blocked" else 0


if __name__ == "__main__":
    raise SystemExit(main())
