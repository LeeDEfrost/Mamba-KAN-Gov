"""Schema mapping loaders and long-format standardization."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from steelpark_data_quality.config import CONFIG_DIR, load_yaml

UNIFIED_LONG_COLUMNS = [
    "timestamp",
    "entity_id",
    "entity_type",
    "dataset_id",
    "variable",
    "value",
    "unit",
    "quality_flag",
    "is_missing_observed",
    "is_missing_injected",
    "is_anomaly_observed",
    "is_anomaly_injected",
    "event_label",
    "timezone",
    "source_file",
]


class StandardFieldMapping(BaseModel):
    """Mapping from one raw column to one standardized variable."""

    model_config = ConfigDict(extra="allow")

    variable: str
    unit: str


class TimestampConstruction(BaseModel):
    """Timestamp parsing instructions."""

    model_config = ConfigDict(extra="forbid")

    method: str
    datetime_column: str
    fallback_columns: list[str] = Field(default_factory=list)
    timezone: str = "dataset_local_or_explicit_unknown"


class EntityMapping(BaseModel):
    """Entity mapping instructions."""

    model_config = ConfigDict(extra="allow")

    entity_id: str | None = None
    entity_id_column: str | None = None
    entity_id_template: str | None = None
    entity_type: str


class SchemaMapping(BaseModel):
    """Validated dataset schema mapping."""

    model_config = ConfigDict(extra="allow")

    dataset_id: str
    keep_unmapped: bool = False
    raw_timestamp_columns: list[str] = Field(default_factory=list)
    timestamp_construction: TimestampConstruction
    entity: EntityMapping
    raw_to_standard: dict[str, StandardFieldMapping]
    quality_flags: dict[str, str] = Field(default_factory=lambda: {"default": "observed"})


def load_schema_mapping(path: str | Path) -> SchemaMapping:
    """Load and validate one schema mapping YAML file."""
    return SchemaMapping.model_validate(load_yaml(path))


def load_all_schema_mappings(
    mappings_dir: str | Path = CONFIG_DIR / "schema_mappings",
) -> dict[str, SchemaMapping]:
    """Load all schema mappings in a directory."""
    mapping_dir = Path(mappings_dir)
    mappings: dict[str, SchemaMapping] = {}
    for path in sorted(mapping_dir.glob("*.yaml")):
        mapping = load_schema_mapping(path)
        mappings[mapping.dataset_id] = mapping
    return mappings


def standardize_dataframe(
    dataframe: pd.DataFrame,
    mapping_config: SchemaMapping | dict[str, Any],
    source_file: str | None = None,
) -> pd.DataFrame:
    """Convert a tabular dataset to the unified long-format schema."""
    mapping = (
        mapping_config
        if isinstance(mapping_config, SchemaMapping)
        else SchemaMapping.model_validate(mapping_config)
    )
    timestamp_series = _build_timestamp_series(dataframe, mapping)
    entity_ids = _build_entity_ids(dataframe, mapping)
    default_flag = mapping.quality_flags.get("default", "observed")
    timezone = mapping.timestamp_construction.timezone

    records: list[pd.DataFrame] = []
    for raw_column, standard in mapping.raw_to_standard.items():
        if raw_column not in dataframe.columns:
            continue
        variable_frame = pd.DataFrame(
            {
                "timestamp": timestamp_series,
                "entity_id": entity_ids,
                "entity_type": mapping.entity.entity_type,
                "dataset_id": mapping.dataset_id,
                "variable": standard.variable,
                "value": dataframe[raw_column],
                "unit": standard.unit,
                "quality_flag": default_flag,
                "is_missing_observed": dataframe[raw_column].isna(),
                "is_missing_injected": False,
                "is_anomaly_observed": False,
                "is_anomaly_injected": False,
                "event_label": "",
                "timezone": timezone,
                "source_file": source_file or "",
            }
        )
        records.append(variable_frame)

    if mapping.keep_unmapped:
        mapped_columns = set(mapping.raw_to_standard) | set(mapping.raw_timestamp_columns)
        for column in dataframe.columns:
            if column in mapped_columns:
                continue
            records.append(
                pd.DataFrame(
                    {
                        "timestamp": timestamp_series,
                        "entity_id": entity_ids,
                        "entity_type": mapping.entity.entity_type,
                        "dataset_id": mapping.dataset_id,
                        "variable": column,
                        "value": dataframe[column],
                        "unit": "unknown",
                        "quality_flag": default_flag,
                        "is_missing_observed": dataframe[column].isna(),
                        "is_missing_injected": False,
                        "is_anomaly_observed": False,
                        "is_anomaly_injected": False,
                        "event_label": "",
                        "timezone": timezone,
                        "source_file": source_file or "",
                    }
                )
            )

    if not records:
        return pd.DataFrame(columns=UNIFIED_LONG_COLUMNS)
    long_format = pd.concat(records, ignore_index=True)
    return long_format[UNIFIED_LONG_COLUMNS]


def _build_timestamp_series(dataframe: pd.DataFrame, mapping: SchemaMapping) -> pd.Series:
    columns = [
        mapping.timestamp_construction.datetime_column,
        *mapping.timestamp_construction.fallback_columns,
        *mapping.raw_timestamp_columns,
    ]
    for column in dict.fromkeys(columns):
        if column in dataframe.columns:
            return pd.to_datetime(dataframe[column], errors="coerce", format="mixed")
    msg = f"No timestamp column found for mapping '{mapping.dataset_id}'. Tried: {columns}."
    raise KeyError(msg)


def _build_entity_ids(dataframe: pd.DataFrame, mapping: SchemaMapping) -> pd.Series:
    entity = mapping.entity
    if entity.entity_id is not None:
        return pd.Series(entity.entity_id, index=dataframe.index)
    if entity.entity_id_column and entity.entity_id_column in dataframe.columns:
        return dataframe[entity.entity_id_column].astype(str)
    if entity.entity_id_template is not None:
        return dataframe.apply(
            lambda row: entity.entity_id_template.format(**row.to_dict()),
            axis=1,
        )
    return pd.Series(mapping.dataset_id, index=dataframe.index)

