"""Profile a prepared Benchmark A + weather aligned dataset."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from steelpark_data_quality.config import CONFIG_DIR, load_yaml  # noqa: E402
from steelpark_data_quality.local.storage import expand_path_template  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Build command-line parser."""
    parser = argparse.ArgumentParser(description="Profile Benchmark A + weather alignment.")
    parser.add_argument(
        "--config",
        default=str(CONFIG_DIR / "benchmark_a_weather_alignment.yaml"),
        help="Alignment configuration YAML.",
    )
    parser.add_argument("--input", default=None, help="Aligned wide Parquet path.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Profile aligned wide Parquet and write Markdown/JSON reports."""
    args = build_parser().parse_args(argv)
    config = load_yaml(args.config)
    input_path = Path(args.input).expanduser().resolve() if args.input else expand_path_template(
        config["outputs"]["aligned_wide"],
    )
    report_path = expand_path_template(config["outputs"]["report"]).parent / "profile_report.md"
    json_path = report_path.with_name("profile.json")

    if not input_path.exists():
        result = {
            "status": "blocked",
            "reason": f"Aligned wide dataset not found: {input_path}",
            "input": str(input_path),
            "created_at_utc": _utc_now(),
        }
        report_path.parent.mkdir(parents=True, exist_ok=True)
        _write_profile_report(report_path, result)
        json_path.write_text(
            json.dumps(result, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(result, indent=2, ensure_ascii=True))
        return 1

    dataframe = pd.read_parquet(input_path)
    result = _profile_dataframe(dataframe)
    result["status"] = "profiled"
    result["input"] = str(input_path)
    result["created_at_utc"] = _utc_now()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    _write_profile_report(report_path, result)
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=True))
    return 0


def _profile_dataframe(dataframe: pd.DataFrame) -> dict:
    timestamp = pd.to_datetime(dataframe["timestamp"], errors="coerce", format="mixed")
    load_column = "Usage_kWh" if "Usage_kWh" in dataframe.columns else "usage_kwh"
    weather_columns = [
        column
        for column in [
            "temperature_c",
            "dewpoint_c",
            "wind_speed_10m",
            "relative_humidity_percent",
            "precipitation_mm",
            "cloud_cover_fraction",
            "solar_radiation_wh_m2",
        ]
        if column in dataframe.columns
    ]
    correlations = {}
    if load_column in dataframe.columns:
        for column in weather_columns:
            correlations[column] = dataframe[[load_column, column]].corr().iloc[0, 1]
    weather_missing = dataframe.get("is_weather_missing", pd.Series([False] * len(dataframe)))
    return {
        "rows": int(len(dataframe)),
        "timestamp_start": timestamp.min().isoformat() if timestamp.notna().any() else "",
        "timestamp_end": timestamp.max().isoformat() if timestamp.notna().any() else "",
        "load_frequency": pd.infer_freq(timestamp.dropna()) or "unknown",
        "weather_missing_rows": int(weather_missing.sum()),
        "weather_missing_ratio": float(weather_missing.mean()) if len(weather_missing) else 0.0,
        "weather_columns": weather_columns,
        "load_weather_correlations": correlations,
    }


def _write_profile_report(path: Path, result: dict) -> None:
    lines = [
        "# Benchmark A + Weather Profile Report",
        "",
        f"- Status: {result.get('status', 'unknown')}",
        f"- Input: {result.get('input', '')}",
    ]
    if result.get("reason"):
        lines.extend(["", "## Blocker", "", str(result["reason"])])
    else:
        lines.extend(
            [
                f"- Rows: {result.get('rows', 0)}",
                f"- Timestamp start: {result.get('timestamp_start', '')}",
                f"- Timestamp end: {result.get('timestamp_end', '')}",
                f"- Load frequency: {result.get('load_frequency', '')}",
                f"- Weather missing rows: {result.get('weather_missing_rows', 0)}",
                f"- Weather missing ratio: {result.get('weather_missing_ratio', 0.0):.6f}",
                "",
                "## Load-Weather Correlations",
                "",
                "```json",
                json.dumps(result.get("load_weather_correlations", {}), indent=2),
                "```",
            ],
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


if __name__ == "__main__":
    raise SystemExit(main())
