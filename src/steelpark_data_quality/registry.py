"""Dataset registry loading, validation, and inventory export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from steelpark_data_quality.config import (
    DEFAULT_REGISTRY_PATH,
    REPORTS_DIR,
    ensure_directory,
    load_yaml,
)
from steelpark_data_quality.metadata import DatasetRegistryEntry

REGISTRY_COLUMNS = [
    "dataset_id",
    "name",
    "domain",
    "priority",
    "primary_url",
    "secondary_urls",
    "doi",
    "license",
    "access_type",
    "expected_time_resolution",
    "spatial_scope",
    "expected_variables",
    "task1_relevance",
    "supports_outlier_detection",
    "supports_missing_value_reconstruction",
    "supports_time_alignment",
    "has_quality_labels",
    "has_event_labels",
    "has_equipment_metadata",
    "default_download",
    "max_default_download_size_mb",
    "local_status",
    "notes",
]


def validate_registry_structure(registry: dict[str, Any]) -> dict[str, Any]:
    """Validate the dataset registry structure.

    The current schema stores datasets as a mapping keyed by dataset ID. The
    initial empty-list scaffold remains valid for backwards-compatible tests and
    first-run bootstrapping.
    """
    if not isinstance(registry, dict):
        msg = "Dataset registry must be a mapping."
        raise ValueError(msg)
    if "version" not in registry:
        msg = "Dataset registry must contain a top-level 'version' field."
        raise ValueError(msg)
    if "datasets" not in registry:
        msg = "Dataset registry must contain a top-level 'datasets' field."
        raise ValueError(msg)

    datasets = registry["datasets"]
    if isinstance(datasets, list):
        for index, dataset in enumerate(datasets):
            if not isinstance(dataset, dict):
                msg = f"Dataset entry at index {index} must be a mapping."
                raise ValueError(msg)
            if not dataset.get("dataset_id"):
                msg = f"Dataset entry at index {index} must contain 'dataset_id'."
                raise ValueError(msg)
            DatasetRegistryEntry.model_validate(dataset)
        return registry

    if isinstance(datasets, dict):
        for dataset_id, dataset in datasets.items():
            if not isinstance(dataset, dict):
                msg = f"Dataset entry '{dataset_id}' must be a mapping."
                raise ValueError(msg)
            payload = {"dataset_id": dataset_id, **dataset}
            DatasetRegistryEntry.model_validate(payload)
        return registry

    msg = "Dataset registry field 'datasets' must be a mapping or a list."
    raise ValueError(msg)


def load_dataset_registry(path: str | Path = DEFAULT_REGISTRY_PATH) -> dict[str, Any]:
    """Load and validate a dataset registry YAML file."""
    registry = load_yaml(path)
    return validate_registry_structure(registry)


def iter_dataset_entries(registry: dict[str, Any]) -> list[DatasetRegistryEntry]:
    """Return validated registry entries sorted by dataset ID."""
    validate_registry_structure(registry)
    datasets = registry.get("datasets", {})
    if isinstance(datasets, list):
        return [DatasetRegistryEntry.model_validate(dataset) for dataset in datasets]
    entries = [
        DatasetRegistryEntry.model_validate({"dataset_id": dataset_id, **dataset})
        for dataset_id, dataset in datasets.items()
    ]
    return sorted(entries, key=lambda entry: entry.dataset_id)


def registry_to_dataframe(registry: dict[str, Any]) -> pd.DataFrame:
    """Convert a dataset registry mapping to a stable pandas DataFrame."""
    entries = iter_dataset_entries(registry)
    if not entries:
        return pd.DataFrame(columns=REGISTRY_COLUMNS)
    rows = [
        {column: entry.model_dump().get(column, "") for column in REGISTRY_COLUMNS}
        for entry in entries
    ]
    return pd.DataFrame(rows, columns=REGISTRY_COLUMNS)


def load_registry_dataframe(path: str | Path = DEFAULT_REGISTRY_PATH) -> pd.DataFrame:
    """Load a registry YAML file and return it as a DataFrame."""
    return registry_to_dataframe(load_dataset_registry(path))


def _format_markdown_value(value: Any) -> str:
    if isinstance(value, list | dict):
        return json.dumps(value, ensure_ascii=True)
    if value is None:
        return ""
    if pd.isna(value):
        return ""
    return str(value).replace("\n", " ")


def dataframe_to_markdown_table(dataframe: pd.DataFrame) -> str:
    """Render a small DataFrame as a GitHub-flavored Markdown table."""
    columns = list(dataframe.columns)
    if not columns:
        columns = REGISTRY_COLUMNS
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    lines = [header, separator]
    for _, row in dataframe.iterrows():
        values = [_format_markdown_value(row.get(column, "")) for column in columns]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_inventory_reports(
    registry_path: str | Path = DEFAULT_REGISTRY_PATH,
    output_csv: str | Path = REPORTS_DIR / "dataset_inventory.csv",
    output_md: str | Path = REPORTS_DIR / "dataset_inventory.md",
) -> pd.DataFrame:
    """Write dataset inventory reports and return the inventory DataFrame."""
    dataframe = load_registry_dataframe(registry_path)
    output_csv = Path(output_csv)
    output_md = Path(output_md)
    ensure_directory(output_csv.parent)
    ensure_directory(output_md.parent)

    dataframe.to_csv(output_csv, index=False)
    markdown_lines = [
        "# Dataset Inventory",
        "",
        "This inventory is generated from `configs/datasets.yaml`.",
        "",
    ]
    if dataframe.empty:
        markdown_lines.extend(
            [
                "No datasets are registered yet.",
                "",
                dataframe_to_markdown_table(dataframe),
                "",
            ]
        )
    else:
        markdown_lines.extend([dataframe_to_markdown_table(dataframe), ""])
    output_md.write_text("\n".join(markdown_lines), encoding="utf-8")
    return dataframe
