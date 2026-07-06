"""Dataset collection report writers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from steelpark_data_quality.config import DATA_DIR, REPORTS_DIR, ensure_directory
from steelpark_data_quality.metadata import (
    DatasetMetadataRecord,
    metadata_from_entry,
    read_metadata_json,
    write_metadata_json,
)
from steelpark_data_quality.registry import (
    iter_dataset_entries,
    load_dataset_registry,
    registry_to_dataframe,
)
from steelpark_data_quality.sources.catalog import (
    IMMEDIATE_ALGORITHM_BENCHMARK_IDS,
    KNOWLEDGE_GRAPH_METADATA_IDS,
    SOURCE_RENEWABLE_WEATHER_BENCHMARK_IDS,
)


def write_metadata_files(registry_path: str | Path) -> list[DatasetMetadataRecord]:
    """Create or refresh per-dataset metadata JSON files."""
    registry = load_dataset_registry(registry_path)
    records: list[DatasetMetadataRecord] = []
    metadata_dir = ensure_directory(DATA_DIR / "metadata")
    for entry in iter_dataset_entries(registry):
        record = metadata_from_entry(entry)
        output_path = metadata_dir / f"{record.dataset_id}.json"
        if output_path.exists():
            existing = read_metadata_json(output_path)
            if existing.local_status == "downloaded":
                records.append(existing)
                continue
        write_metadata_json(record, output_path)
        records.append(record)
    return records


def write_collection_reports(registry_path: str | Path) -> None:
    """Write license, manifest, and collection summary reports."""
    registry = load_dataset_registry(registry_path)
    dataframe = registry_to_dataframe(registry)
    records = _read_existing_metadata_records()
    status_by_id = {record.dataset_id: record for record in records}
    ensure_directory(REPORTS_DIR)

    license_matrix = dataframe[
        [
            "dataset_id",
            "name",
            "domain",
            "license",
            "access_type",
            "default_download",
            "local_status",
            "notes",
        ]
    ].copy()
    license_matrix["metadata_status"] = license_matrix["dataset_id"].map(
        lambda dataset_id: status_by_id.get(dataset_id, None).local_status
        if dataset_id in status_by_id
        else ""
    )
    license_matrix.to_csv(REPORTS_DIR / "license_matrix.csv", index=False)

    _write_download_manifest(dataframe, status_by_id)
    _write_data_collection_report(dataframe, status_by_id)


def _read_existing_metadata_records() -> list[DatasetMetadataRecord]:
    metadata_dir = DATA_DIR / "metadata"
    if not metadata_dir.exists():
        return []
    records: list[DatasetMetadataRecord] = []
    for path in sorted(metadata_dir.glob("*.json")):
        records.append(read_metadata_json(path))
    return records


def _write_download_manifest(
    dataframe: pd.DataFrame,
    status_by_id: dict[str, DatasetMetadataRecord],
) -> None:
    lines = [
        "# Download Manifest",
        "",
        (
            "| dataset_id | default_download | access_type | configured_status | "
            "metadata_status | max_default_download_size_mb | primary_url |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in dataframe.to_dict(orient="records"):
        dataset_id = str(row["dataset_id"])
        metadata_status = status_by_id.get(dataset_id, None)
        lines.append(
            "| "
            + " | ".join(
                [
                    dataset_id,
                    str(row["default_download"]),
                    str(row["access_type"]),
                    str(row["local_status"]),
                    metadata_status.local_status if metadata_status else "",
                    _display_value(row["max_default_download_size_mb"]),
                    str(row["primary_url"]),
                ]
            )
            + " |"
        )
    (REPORTS_DIR / "download_manifest.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_data_collection_report(
    dataframe: pd.DataFrame,
    status_by_id: dict[str, DatasetMetadataRecord],
) -> None:
    downloaded = [
        record for record in status_by_id.values() if record.local_status == "downloaded"
    ]
    skipped_rows = [
        row
        for row in dataframe.to_dict(orient="records")
        if status_by_id.get(str(row["dataset_id"]), None) is None
        or status_by_id[str(row["dataset_id"])].local_status != "downloaded"
    ]
    access_limited = dataframe[
        dataframe["access_type"].isin(
            [
                "api_key_required",
                "registration_required",
                "manual_download",
                "paid_or_restricted",
                "non_commercial_only",
                "unknown",
            ]
        )
    ]
    license_limited = dataframe[
        dataframe["license"].str.contains("Unknown|terms|verify|non-commercial", case=False)
    ]

    lines = [
        "# Data Collection Report",
        "",
        f"- Datasets registered: {len(dataframe)}",
        f"- Datasets downloaded: {len(downloaded)}",
        "",
        "## Downloaded Datasets",
        "",
    ]
    if downloaded:
        for record in downloaded:
            lines.append(f"- `{record.dataset_id}`: {record.local_files}")
    else:
        lines.append("- None.")

    lines.extend(["", "## Skipped Or Metadata-Only Datasets", ""])
    for row in skipped_rows:
        dataset_id = str(row["dataset_id"])
        record = status_by_id.get(dataset_id)
        status = record.local_status if record else row["local_status"]
        notes = record.notes if record else row["notes"]
        lines.append(f"- `{dataset_id}`: {status}. {notes}")

    lines.extend(["", "## Access Limitations", ""])
    for row in access_limited.to_dict(orient="records"):
        lines.append(f"- `{row['dataset_id']}`: {row['access_type']}. {row['notes']}")

    lines.extend(["", "## License Limitations", ""])
    for row in license_limited.to_dict(orient="records"):
        lines.append(f"- `{row['dataset_id']}`: {row['license']}")

    lines.extend(["", "## Recommended Immediate Subtask 1 Benchmarks", ""])
    _append_dataset_group(lines, dataframe, IMMEDIATE_ALGORITHM_BENCHMARK_IDS, status_by_id)
    lines.extend(["", "## Recommended Source-Side Renewable And Weather Benchmarks", ""])
    _append_dataset_group(
        lines,
        dataframe,
        SOURCE_RENEWABLE_WEATHER_BENCHMARK_IDS,
        status_by_id,
    )
    lines.extend(["", "## Recommended Knowledge-Graph Metadata Sources", ""])
    _append_dataset_group(lines, dataframe, KNOWLEDGE_GRAPH_METADATA_IDS, status_by_id)
    lines.extend(
        [
            "",
            "## Next Step",
            "",
            (
                "Map downloaded and selected metadata-only datasets into the unified "
                "long-format schema, starting with UCI Steel normalization checks and "
                "explicit timestamp, unit, entity, and quality-flag fields."
            ),
            "",
        ]
    )
    (REPORTS_DIR / "data_collection_report.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def _append_dataset_group(
    lines: list[str],
    dataframe: pd.DataFrame,
    dataset_ids: list[str],
    status_by_id: dict[str, DatasetMetadataRecord],
) -> None:
    indexed = dataframe.set_index("dataset_id")
    for dataset_id in dataset_ids:
        if dataset_id not in indexed.index:
            continue
        row = indexed.loc[dataset_id]
        status = status_by_id.get(dataset_id, None)
        local_status = status.local_status if status is not None else row["local_status"]
        lines.append(f"- `{dataset_id}`: {row['name']} ({local_status})")


def _display_value(value: object) -> str:
    if value is None:
        return ""
    if pd.isna(value):
        return ""
    return str(value)
