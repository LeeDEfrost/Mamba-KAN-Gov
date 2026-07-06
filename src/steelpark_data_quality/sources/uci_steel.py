"""UCI Steel Industry Energy Consumption download and normalization helpers."""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

import pandas as pd

from steelpark_data_quality.config import DATA_DIR, REPORTS_DIR, ensure_directory
from steelpark_data_quality.profiling import profile_time_series_file
from steelpark_data_quality.sources.catalog import UCI_STEEL_EXPECTED_CSV


def extract_uci_steel_zip(zip_path: str | Path, raw_dir: str | Path | None = None) -> Path:
    """Extract the expected UCI Steel CSV from a ZIP archive."""
    zip_path = Path(zip_path)
    raw_dir = Path(raw_dir) if raw_dir is not None else DATA_DIR / "raw" / "uci_steel"
    ensure_directory(raw_dir)
    with zipfile.ZipFile(zip_path) as archive:
        matching_names = [
            name
            for name in archive.namelist()
            if Path(name).name.lower() == UCI_STEEL_EXPECTED_CSV.lower()
        ]
        if not matching_names:
            msg = f"Expected {UCI_STEEL_EXPECTED_CSV} was not found in {zip_path}."
            raise FileNotFoundError(msg)
        member_name = matching_names[0]
        output_path = raw_dir / UCI_STEEL_EXPECTED_CSV
        with archive.open(member_name) as source:
            output_path.write_bytes(source.read())
    return output_path


def normalize_uci_steel_csv(
    csv_path: str | Path,
    output_dir: str | Path | None = None,
) -> Path:
    """Normalize the UCI Steel CSV and write a Parquet file."""
    csv_path = Path(csv_path)
    output_dir = Path(output_dir) if output_dir is not None else DATA_DIR / "interim" / "uci_steel"
    ensure_directory(output_dir)

    dataframe = pd.read_csv(csv_path)
    dataframe.columns = [_normalize_column_name(column) for column in dataframe.columns]
    timestamp_column = _find_timestamp_column(dataframe)
    dataframe["timestamp"] = _parse_uci_timestamps(dataframe[timestamp_column])
    if timestamp_column != "timestamp":
        dataframe = dataframe.drop(columns=[timestamp_column])
    dataframe.insert(0, "dataset_id", "uci_steel")
    dataframe = dataframe.sort_values("timestamp").reset_index(drop=True)

    output_path = output_dir / "uci_steel_normalized.parquet"
    dataframe.to_parquet(output_path, index=False)
    return output_path


def write_uci_quality_profile(
    parquet_path: str | Path,
    output_path: str | Path | None = None,
) -> dict[str, object]:
    """Profile the normalized UCI Steel Parquet file and write a Markdown report."""
    output_path = (
        Path(output_path)
        if output_path is not None
        else REPORTS_DIR / "uci_steel_quality_profile.md"
    )
    ensure_directory(output_path.parent)
    profile = profile_time_series_file(parquet_path, timestamp_column="timestamp")
    lines = [
        "# UCI Steel Quality Profile",
        "",
        f"- Rows: {profile['row_count']}",
        f"- Columns: {', '.join(profile['columns'])}",
        f"- Inferred timestamp column: {profile['inferred_timestamp_column']}",
        f"- Duplicate timestamp count: {profile['duplicate_timestamp_count']}",
        f"- Inferred frequency: {profile['inferred_frequency']}",
        "",
        "## Missing Ratios",
        "",
    ]
    for column, ratio in profile["missing_ratios"].items():
        lines.append(f"- `{column}`: {ratio:.6f}")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return profile


def _normalize_column_name(column: object) -> str:
    normalized = str(column).strip().lower()
    normalized = re.sub(r"[^a-z0-9]+", "_", normalized)
    normalized = re.sub(r"_+", "_", normalized).strip("_")
    return normalized or "unnamed"


def _find_timestamp_column(dataframe: pd.DataFrame) -> str:
    for candidate in ("date", "timestamp", "time", "datetime"):
        if candidate in dataframe.columns:
            return candidate
    msg = "Could not infer UCI Steel timestamp column."
    raise KeyError(msg)


def _parse_uci_timestamps(values: pd.Series) -> pd.Series:
    """Parse UCI timestamps using the interpretation with the fewest missing values."""
    candidates = [
        pd.to_datetime(values, errors="coerce", format="mixed", dayfirst=True),
        pd.to_datetime(values, errors="coerce", format="mixed", dayfirst=False),
        pd.to_datetime(values, errors="coerce"),
    ]
    return max(candidates, key=lambda parsed: int(parsed.notna().sum()))
