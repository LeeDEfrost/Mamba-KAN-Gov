"""Prepare Benchmark A + Gwangyang weather alignment outputs."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from steelpark_data_quality.config import CONFIG_DIR, load_yaml  # noqa: E402
from steelpark_data_quality.local.data_layout import create_local_data_layout  # noqa: E402
from steelpark_data_quality.local.storage import expand_path_template, get_data_root  # noqa: E402
from steelpark_data_quality.weather.weather_alignment import (  # noqa: E402
    align_uci_load_with_weather,
    load_table,
    write_alignment_outputs,
)


def build_parser() -> argparse.ArgumentParser:
    """Build command-line parser."""
    parser = argparse.ArgumentParser(description="Prepare Benchmark A + weather alignment.")
    parser.add_argument(
        "--paths",
        default=str(CONFIG_DIR / "dataset_paths.local.example.yaml"),
        help="Dataset paths YAML file.",
    )
    parser.add_argument(
        "--config",
        default=str(CONFIG_DIR / "benchmark_a_weather_alignment.yaml"),
        help="Alignment configuration YAML.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check paths without writing Parquet.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run dry-run checks or prepare aligned Benchmark A + weather outputs."""
    args = build_parser().parse_args(argv)
    data_root = get_data_root()
    create_local_data_layout(data_root, dry_run=False)
    config = load_yaml(args.config)
    paths = load_yaml(args.paths)
    status = _path_status(config, paths)
    result: dict[str, Any] = {
        "benchmark_id": config["benchmark_id"],
        "dry_run": args.dry_run,
        "data_root": str(data_root),
        "path_status": status,
        "created_at_utc": _utc_now(),
    }

    if args.dry_run:
        result["status"] = "dry_run_complete"
        result["message"] = "Path checks completed. No aligned data was generated."
        _write_dry_run_report(config, result)
        print(json.dumps(result, indent=2, ensure_ascii=True))
        return 0

    if not status["load_input_exists"]:
        result["status"] = "blocked"
        result["message"] = (
            "UCI Steel input is missing. Run Benchmark A preparation or place "
            "Steel_industry_data.csv under the configured local raw directory."
        )
        _write_dry_run_report(config, result)
        print(json.dumps(result, indent=2, ensure_ascii=True))
        return 1
    if not status["weather_hourly_exists"]:
        result["status"] = "blocked"
        result["message"] = (
            "ERA5 weather Parquet is missing. Run download_era5_gwangyang_weather.py."
        )
        _write_dry_run_report(config, result)
        print(json.dumps(result, indent=2, ensure_ascii=True))
        return 1

    load_df = load_table(Path(status["load_input"]))
    weather_df = load_table(Path(status["weather_hourly"]))
    wide_df, long_df, metadata = align_uci_load_with_weather(load_df, weather_df, config)
    metadata.update({"path_status": status})
    outputs = write_alignment_outputs(wide_df, long_df, metadata, config["outputs"])
    result.update({"status": "prepared", "outputs": outputs, "metadata": metadata})
    print(json.dumps(result, indent=2, ensure_ascii=True))
    return 0


def _path_status(config: dict[str, Any], paths: dict[str, Any]) -> dict[str, Any]:
    uci_raw = expand_path_template(paths["uci_steel"]["raw_dir"]) / "Steel_industry_data.csv"
    clean_load = expand_path_template(config["outputs"]["clean_load_long"])
    weather_hourly = expand_path_template(config["outputs"]["weather_hourly"])
    load_input = uci_raw if uci_raw.exists() else clean_load
    return {
        "uci_raw_csv": str(uci_raw),
        "uci_raw_exists": uci_raw.exists(),
        "clean_load_long": str(clean_load),
        "clean_load_long_exists": clean_load.exists(),
        "load_input": str(load_input),
        "load_input_exists": load_input.exists(),
        "weather_hourly": str(weather_hourly),
        "weather_hourly_exists": weather_hourly.exists(),
        "aligned_wide": str(expand_path_template(config["outputs"]["aligned_wide"])),
        "aligned_long": str(expand_path_template(config["outputs"]["aligned_long"])),
    }


def _write_dry_run_report(config: dict[str, Any], result: dict[str, Any]) -> None:
    report_path = expand_path_template(config["outputs"]["report"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Benchmark A + Weather Preparation Report",
        "",
        f"- Status: {result.get('status', 'unknown')}",
        f"- Dry run: {result.get('dry_run')}",
        f"- Data root: {result.get('data_root')}",
        "",
        "## Path Status",
        "",
        "```json",
        json.dumps(result["path_status"], indent=2, ensure_ascii=True),
        "```",
    ]
    if result.get("message"):
        lines.extend(["", "## Message", "", str(result["message"])])
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    result["report"] = str(report_path)


def _utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


if __name__ == "__main__":
    raise SystemExit(main())
