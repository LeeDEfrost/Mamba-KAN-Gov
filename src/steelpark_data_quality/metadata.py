"""Dataset registry and local metadata models."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

DatasetDomain = Literal[
    "renewable_generation",
    "weather",
    "steel_load",
    "industrial_load",
    "industrial_park_load",
    "grid_operation",
    "metadata_topology",
    "benchmark_proxy",
]

AccessType = Literal[
    "direct_download",
    "api_key_required",
    "registration_required",
    "manual_download",
    "paid_or_restricted",
    "non_commercial_only",
    "unknown",
]

LocalStatus = Literal[
    "downloaded",
    "metadata_only",
    "skipped_large",
    "skipped_requires_credentials",
    "skipped_manual",
    "blocked",
    "not_attempted",
]

REQUIRED_DATASET_FIELDS = [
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


class DatasetRegistryEntry(BaseModel):
    """Validated dataset registry entry."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    name: str
    domain: DatasetDomain
    priority: str
    primary_url: str
    secondary_urls: list[str] = Field(default_factory=list)
    doi: str = ""
    license: str
    access_type: AccessType
    expected_time_resolution: str
    spatial_scope: str
    expected_variables: list[str] = Field(default_factory=list)
    task1_relevance: str
    supports_outlier_detection: bool
    supports_missing_value_reconstruction: bool
    supports_time_alignment: bool
    has_quality_labels: bool
    has_event_labels: bool
    has_equipment_metadata: bool
    default_download: bool
    max_default_download_size_mb: int | None = None
    local_status: LocalStatus
    notes: str


class DatasetRegistry(BaseModel):
    """Dataset registry container."""

    version: int = 2
    datasets: dict[str, DatasetRegistryEntry] = Field(default_factory=dict)


class DatasetMetadataRecord(BaseModel):
    """Local metadata JSON record for one dataset."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    name: str
    source_url: str
    doi: str = ""
    license: str
    access_type: AccessType
    retrieved_at_utc: str
    local_status: LocalStatus
    local_files: list[str] = Field(default_factory=list)
    file_size_bytes: int | None = None
    sha256: str | None = None
    time_resolution: str
    variables: list[str] = Field(default_factory=list)
    task1_relevance: str
    citation_hint: str = ""
    notes: str = ""


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO 8601 format."""
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def metadata_from_entry(
    entry: DatasetRegistryEntry,
    *,
    local_status: LocalStatus | None = None,
    local_files: list[str] | None = None,
    file_size_bytes: int | None = None,
    sha256: str | None = None,
    notes: str | None = None,
) -> DatasetMetadataRecord:
    """Build a metadata JSON record from a registry entry."""
    citation_hint = entry.doi if entry.doi else entry.primary_url
    return DatasetMetadataRecord(
        dataset_id=entry.dataset_id,
        name=entry.name,
        source_url=entry.primary_url,
        doi=entry.doi,
        license=entry.license,
        access_type=entry.access_type,
        retrieved_at_utc=utc_now_iso(),
        local_status=local_status or entry.local_status,
        local_files=local_files or [],
        file_size_bytes=file_size_bytes,
        sha256=sha256,
        time_resolution=entry.expected_time_resolution,
        variables=entry.expected_variables,
        task1_relevance=entry.task1_relevance,
        citation_hint=citation_hint,
        notes=notes if notes is not None else entry.notes,
    )


def write_metadata_json(record: DatasetMetadataRecord, path: str | Path) -> Path:
    """Write a dataset metadata record as JSON."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(record.model_dump(), indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return output_path


def read_metadata_json(path: str | Path) -> DatasetMetadataRecord:
    """Read a dataset metadata JSON record."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return DatasetMetadataRecord.model_validate(payload)
