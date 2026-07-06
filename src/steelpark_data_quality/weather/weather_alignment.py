"""Weather-load alignment for Benchmark A plus Gwangyang ERA5 weather."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from steelpark_data_quality.benchmarks.schema_mapping import UNIFIED_LONG_COLUMNS
from steelpark_data_quality.local.storage import expand_path_template
from steelpark_data_quality.weather.weather_features import add_era5_derived_features


def align_uci_load_with_weather(
    load_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Align 15-minute UCI Steel load rows with hourly weather using bounded forward fill."""
    timezone = config.get("timezone", "Asia/Seoul")
    alignment = config.get("alignment", {})
    tolerance = _parse_timedelta(
        alignment.get("weather_resampling_to_15min", "forward_fill_within_1h"),
        default="1h",
    )
    max_weather_gap = _parse_timedelta(alignment.get("max_weather_gap", "3h"), default="3h")

    load = _prepare_load_dataframe(load_df, timezone)
    weather = _prepare_weather_dataframe(weather_df, timezone)
    if "weather_timestamp" not in weather:
        msg = "Weather dataframe must contain a parseable timestamp, time, or valid_time column."
        raise ValueError(msg)

    load = load.sort_values("timestamp").reset_index(drop=True)
    weather = (
        add_era5_derived_features(weather)
        .sort_values("weather_timestamp")
        .reset_index(drop=True)
    )

    aligned = pd.merge_asof(
        load,
        weather,
        left_on="timestamp",
        right_on="weather_timestamp",
        direction="backward",
        tolerance=tolerance,
        suffixes=("", "_weather"),
    )
    aligned["weather_gap_minutes"] = (
        (aligned["timestamp"] - aligned["weather_timestamp"]).dt.total_seconds() / 60.0
    )
    aligned["is_weather_missing"] = aligned["weather_timestamp"].isna() | (
        aligned["weather_gap_minutes"] > (max_weather_gap.total_seconds() / 60.0)
    )

    long_format = _wide_to_long(aligned, timezone)
    report = {
        "status": "aligned",
        "row_count": int(len(aligned)),
        "long_row_count": int(len(long_format)),
        "timezone": timezone,
        "load_start": _iso_or_empty(aligned["timestamp"].min()),
        "load_end": _iso_or_empty(aligned["timestamp"].max()),
        "weather_missing_rows": int(aligned["is_weather_missing"].sum()),
        "weather_missing_ratio": _mean_or_zero(aligned["is_weather_missing"]),
        "tolerance": str(tolerance),
        "max_weather_gap": str(max_weather_gap),
        "created_at_utc": _utc_now(),
    }
    return aligned, long_format, report


def write_alignment_outputs(
    wide_df: pd.DataFrame,
    long_df: pd.DataFrame,
    metadata: dict[str, Any],
    outputs: dict[str, str],
) -> dict[str, str]:
    """Write aligned wide/long Parquet files, metadata JSON, and a Markdown report."""
    wide_path = expand_path_template(outputs["aligned_wide"])
    long_path = expand_path_template(outputs["aligned_long"])
    metadata_path = expand_path_template(outputs["metadata"])
    report_path = expand_path_template(outputs["report"])
    for path in [wide_path, long_path, metadata_path, report_path]:
        path.parent.mkdir(parents=True, exist_ok=True)
    wide_df.to_parquet(wide_path, index=False)
    long_df.to_parquet(long_path, index=False)
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    _write_alignment_report(report_path, metadata)
    return {
        "aligned_wide": str(wide_path),
        "aligned_long": str(long_path),
        "metadata": str(metadata_path),
        "report": str(report_path),
    }


def load_table(path: Path) -> pd.DataFrame:
    """Load a CSV or Parquet table."""
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    msg = f"Unsupported table format: {path}"
    raise ValueError(msg)


def _prepare_load_dataframe(dataframe: pd.DataFrame, timezone: str) -> pd.DataFrame:
    result = dataframe.copy()
    timestamp_column = _first_existing(result, ["timestamp", "date"])
    if timestamp_column is None:
        msg = "Load dataframe must contain a timestamp or date column."
        raise ValueError(msg)
    result["load_timestamp_original"] = result[timestamp_column].astype(str)
    result["timestamp"] = _to_timezone(result[timestamp_column], timezone)
    return result


def _prepare_weather_dataframe(dataframe: pd.DataFrame, timezone: str) -> pd.DataFrame:
    result = dataframe.copy()
    timestamp_column = _first_existing(
        result,
        ["weather_timestamp", "timestamp", "time", "valid_time"],
    )
    if timestamp_column is None:
        return result
    result["weather_timestamp_original"] = result[timestamp_column].astype(str)
    result["weather_timestamp"] = _to_timezone(result[timestamp_column], timezone)
    return result


def _to_timezone(values: pd.Series, timezone: str) -> pd.Series:
    parsed = pd.to_datetime(values, errors="coerce", format="mixed")
    if parsed.dt.tz is None:
        return parsed.dt.tz_localize(ZoneInfo(timezone))
    return parsed.dt.tz_convert(ZoneInfo(timezone))


def _wide_to_long(wide_df: pd.DataFrame, timezone: str) -> pd.DataFrame:
    excluded = {
        "timestamp",
        "load_timestamp_original",
        "weather_timestamp",
        "weather_timestamp_original",
        "weather_gap_minutes",
        "is_weather_missing",
    }
    value_columns = [
        column
        for column in wide_df.columns
        if column not in excluded and pd.api.types.is_numeric_dtype(wide_df[column])
    ]
    records = []
    for column in value_columns:
        records.append(
            pd.DataFrame(
                {
                    "timestamp": wide_df["timestamp"],
                    "entity_id": "daewoo_steel_gwangyang",
                    "entity_type": "steel_plant_weather_load",
                    "dataset_id": "benchmark_a_steel_weather",
                    "variable": column,
                    "value": wide_df[column],
                    "unit": _unit_for_column(column),
                    "quality_flag": "observed",
                    "is_missing_observed": wide_df[column].isna(),
                    "is_missing_injected": False,
                    "is_anomaly_observed": False,
                    "is_anomaly_injected": False,
                    "event_label": "",
                    "timezone": timezone,
                    "source_file": "",
                },
            ),
        )
    if not records:
        return pd.DataFrame(columns=UNIFIED_LONG_COLUMNS)
    return pd.concat(records, ignore_index=True)[UNIFIED_LONG_COLUMNS]


def _parse_timedelta(value: str, default: str) -> pd.Timedelta:
    if value.startswith("forward_fill_within_"):
        value = value.replace("forward_fill_within_", "", 1)
    try:
        return pd.Timedelta(value)
    except ValueError:
        return pd.Timedelta(default)


def _first_existing(dataframe: pd.DataFrame, columns: list[str]) -> str | None:
    for column in columns:
        if column in dataframe.columns:
            return column
    return None


def _unit_for_column(column: str) -> str:
    units = {
        "Usage_kWh": "kWh",
        "usage_kwh": "kWh",
        "temperature_c": "degC",
        "dewpoint_c": "degC",
        "wind_speed_10m": "m/s",
        "wind_direction_10m_deg": "degree",
        "relative_humidity_percent": "percent",
        "precipitation_mm": "mm",
        "cloud_cover_fraction": "fraction",
        "solar_radiation_wh_m2": "Wh/m2",
        "surface_pressure": "Pa",
    }
    return units.get(column, "unknown")


def _write_alignment_report(path: Path, metadata: dict[str, Any]) -> None:
    lines = [
        "# Benchmark A + Weather Alignment Report",
        "",
        f"- Status: {metadata.get('status', 'unknown')}",
        f"- Rows: {metadata.get('row_count', 0)}",
        f"- Long rows: {metadata.get('long_row_count', 0)}",
        f"- Timezone: {metadata.get('timezone', '')}",
        f"- Load start: {metadata.get('load_start', '')}",
        f"- Load end: {metadata.get('load_end', '')}",
        f"- Weather missing rows: {metadata.get('weather_missing_rows', 0)}",
        f"- Weather missing ratio: {metadata.get('weather_missing_ratio', 0.0):.6f}",
        "",
        "This report is generated from local UCI Steel and local ERA5 Gwangyang files only.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _iso_or_empty(value: Any) -> str:
    if pd.isna(value):
        return ""
    return value.isoformat()


def _utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _mean_or_zero(series: pd.Series) -> float:
    return float(series.mean()) if len(series) else 0.0
