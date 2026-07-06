"""ERA5 Gwangyang configuration validation and request construction."""

from __future__ import annotations

import calendar
import warnings
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from steelpark_data_quality.config import CONFIG_DIR, load_yaml

DEFAULT_ERA5_CONFIG_PATH = CONFIG_DIR / "weather_era5_gwangyang.yaml"
DEFAULT_SITE_LOCATIONS_PATH = CONFIG_DIR / "site_locations.yaml"


class DateRangeInferenceError(ValueError):
    """Raised when a UCI Steel timestamp range cannot be inferred safely."""


class SiteLocation(BaseModel):
    """Validated local site metadata."""

    model_config = ConfigDict(extra="forbid")

    site_name: str
    dataset_id: str
    country: str
    city: str
    latitude: float
    longitude: float
    coordinate_quality: str
    timezone: str
    notes: list[str] = Field(default_factory=list)

    @field_validator("latitude")
    @classmethod
    def latitude_must_be_valid(cls, value: float) -> float:
        if not -90 <= value <= 90:
            msg = "Latitude must be between -90 and 90 degrees."
            raise ValueError(msg)
        return value

    @field_validator("longitude")
    @classmethod
    def longitude_must_be_valid(cls, value: float) -> float:
        if not -180 <= value <= 180:
            msg = "Longitude must be between -180 and 180 degrees."
            raise ValueError(msg)
        return value


class Era5Area(BaseModel):
    """ERA5 request area in CDS north, west, south, east order."""

    model_config = ConfigDict(extra="forbid")

    north: float
    south: float
    west: float
    east: float

    @model_validator(mode="after")
    def validate_area(self) -> Era5Area:
        if self.north <= self.south:
            msg = "ERA5 area north must be greater than south."
            raise ValueError(msg)
        if self.east <= self.west:
            msg = "ERA5 area east must be greater than west."
            raise ValueError(msg)
        return self


class Era5DownloadConfig(BaseModel):
    """ERA5 download settings."""

    model_config = ConfigDict(extra="forbid")

    provider: str
    requires_credentials: bool
    credentials_note: str
    output_format: str
    raw_filename: str
    parquet_filename: str
    max_expected_size_mb: float
    fail_if_estimated_size_above_mb: float

    @field_validator("output_format")
    @classmethod
    def output_format_must_be_supported(cls, value: str) -> str:
        if value not in {"netcdf", "grib"}:
            msg = "ERA5 output_format must be 'netcdf' or 'grib'."
            raise ValueError(msg)
        return value


class Era5DateRangeConfig(BaseModel):
    """ERA5 date range inference settings."""

    model_config = ConfigDict(extra="forbid")

    infer_from_dataset: str
    timestamp_column: str
    fallback: str | None = None


class Era5PostprocessingConfig(BaseModel):
    """ERA5 postprocessing configuration."""

    model_config = ConfigDict(extra="forbid")

    spatial_reduction: str
    target_frequency: str
    output_timezone: str
    derived_features: list[str]


class Era5GwangyangConfig(BaseModel):
    """Validated ERA5 Gwangyang configuration."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    source: str
    site_id: str
    target_dataset: str
    timezone: str
    area: Era5Area
    variables: list[str]
    download: Era5DownloadConfig
    date_range: Era5DateRangeConfig
    postprocessing: Era5PostprocessingConfig

    @field_validator("variables")
    @classmethod
    def variables_must_not_be_empty(cls, value: list[str]) -> list[str]:
        if not value:
            msg = "At least one ERA5 variable must be configured."
            raise ValueError(msg)
        return value


class UciDateRange(BaseModel):
    """Date range inferred from a UCI Steel timestamp column."""

    start: datetime
    end: datetime
    years: list[str]
    months: list[str]
    days: list[str]
    row_count: int
    parsed_count: int
    timestamp_column: str
    parser: str


def load_site_locations(
    path: str | Path = DEFAULT_SITE_LOCATIONS_PATH,
) -> dict[str, SiteLocation]:
    """Load and validate configured site locations."""
    payload = load_yaml(path)
    return {site_id: SiteLocation.model_validate(data) for site_id, data in payload.items()}


def load_era5_config(path: str | Path = DEFAULT_ERA5_CONFIG_PATH) -> Era5GwangyangConfig:
    """Load and validate the ERA5 Gwangyang configuration."""
    return Era5GwangyangConfig.model_validate(load_yaml(path))


def infer_uci_date_range(
    csv_path: str | Path,
    timestamp_column: str = "date",
) -> UciDateRange:
    """Infer a safe timestamp range from a local UCI Steel CSV file."""
    source = Path(csv_path)
    if not source.exists():
        msg = f"UCI Steel CSV not found: {source}"
        raise DateRangeInferenceError(msg)

    try:
        series = pd.read_csv(source, usecols=[timestamp_column])[timestamp_column]
    except ValueError as exc:
        msg = f"Timestamp column '{timestamp_column}' was not found in {source}."
        raise DateRangeInferenceError(msg) from exc

    candidates = [
        ("format_mixed_dayfirst_true", {"format": "mixed", "dayfirst": True}),
        ("format_mixed_dayfirst_false", {"format": "mixed", "dayfirst": False}),
        ("default_dayfirst_true", {"dayfirst": True}),
        ("default_dayfirst_false", {"dayfirst": False}),
    ]
    results: list[tuple[str, pd.Series, int]] = []
    for name, options in candidates:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            parsed = pd.to_datetime(series, errors="coerce", **options)
        results.append((name, parsed, int(parsed.notna().sum())))

    best_count = max(count for _, _, count in results)
    if best_count == 0:
        msg = f"No parseable timestamps found in '{timestamp_column}' from {source}."
        raise DateRangeInferenceError(msg)

    best_results = [(name, parsed) for name, parsed, count in results if count == best_count]
    unique_ranges = {
        (
            parsed.dropna().min().to_pydatetime(),
            parsed.dropna().max().to_pydatetime(),
        )
        for _, parsed in best_results
    }
    if len(unique_ranges) > 1:
        parsers = ", ".join(name for name, _ in best_results)
        msg = (
            f"Ambiguous timestamp parsing for '{timestamp_column}' in {source}; "
            f"candidate parsers produce different date ranges: {parsers}."
        )
        raise DateRangeInferenceError(msg)

    parser, best = best_results[0]
    parsed_non_null = best.dropna()
    start = parsed_non_null.min().to_pydatetime()
    end = parsed_non_null.max().to_pydatetime()
    days = _days_between(start.date(), end.date())
    return UciDateRange(
        start=start,
        end=end,
        years=sorted({f"{day.year:04d}" for day in days}),
        months=sorted({f"{day.month:02d}" for day in days}),
        days=sorted({f"{day.day:02d}" for day in days}),
        row_count=int(len(series)),
        parsed_count=best_count,
        timestamp_column=timestamp_column,
        parser=parser,
    )


def build_era5_request(
    config: Era5GwangyangConfig,
    date_range: UciDateRange,
) -> dict[str, Any]:
    """Build a CDS API request for the configured small Gwangyang ERA5 subset."""
    return {
        "dataset": "reanalysis-era5-single-levels",
        "request": {
            "product_type": "reanalysis",
            "variable": config.variables,
            "year": date_range.years,
            "month": date_range.months,
            "day": date_range.days,
            "time": [f"{hour:02d}:00" for hour in range(24)],
            "area": [
                config.area.north,
                config.area.west,
                config.area.south,
                config.area.east,
            ],
            "data_format": config.download.output_format,
            "download_format": "unarchived",
        },
    }


def estimate_era5_request_size_mb(
    config: Era5GwangyangConfig,
    date_range: UciDateRange,
) -> float:
    """Estimate request size from hours, variables, and grid cells."""
    days = _days_between(date_range.start.date(), date_range.end.date())
    hours = len(days) * 24
    lat_points = _grid_point_count(config.area.south, config.area.north)
    lon_points = _grid_point_count(config.area.west, config.area.east)
    values = hours * len(config.variables) * lat_points * lon_points
    bytes_estimate = values * 4 * 2.5
    return bytes_estimate / (1024**2)


def date_range_summary(date_range: UciDateRange) -> dict[str, Any]:
    """Return a compact JSON-serializable date range summary."""
    return {
        "start": date_range.start.isoformat(),
        "end": date_range.end.isoformat(),
        "years": date_range.years,
        "months": date_range.months,
        "days": date_range.days,
        "row_count": date_range.row_count,
        "parsed_count": date_range.parsed_count,
        "timestamp_column": date_range.timestamp_column,
        "parser": date_range.parser,
    }


def _days_between(start: date, end: date) -> list[date]:
    if end < start:
        return []
    count = (end - start).days + 1
    return [start + timedelta(days=offset) for offset in range(count)]


def _grid_point_count(min_value: float, max_value: float, resolution: float = 0.25) -> int:
    return int((max_value - min_value) / resolution) + 2


def month_day_pairs_for_request(date_range: UciDateRange) -> dict[str, list[str]]:
    """Return requested days by month for human-readable reports."""
    pairs: dict[str, list[str]] = {}
    for year in date_range.years:
        for month in date_range.months:
            month_int = int(month)
            year_int = int(year)
            max_day = calendar.monthrange(year_int, month_int)[1]
            requested_days = [day for day in date_range.days if int(day) <= max_day]
            pairs[f"{year}-{month}"] = requested_days
    return pairs
