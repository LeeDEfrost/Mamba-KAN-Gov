from __future__ import annotations

import pytest
from pydantic import ValidationError

from steelpark_data_quality.config import DEFAULT_REGISTRY_PATH
from steelpark_data_quality.metadata import REQUIRED_DATASET_FIELDS, DatasetRegistryEntry
from steelpark_data_quality.registry import iter_dataset_entries, load_dataset_registry


def test_registry_entries_have_required_fields():
    registry = load_dataset_registry(DEFAULT_REGISTRY_PATH)
    entries = iter_dataset_entries(registry)

    assert len(entries) == 32
    for entry in entries:
        payload = entry.model_dump()
        for field in REQUIRED_DATASET_FIELDS:
            assert field in payload


def test_invalid_access_type_fails_validation():
    payload = {
        "dataset_id": "bad_access",
        "name": "Bad Access Dataset",
        "domain": "steel_load",
        "priority": "test",
        "primary_url": "https://example.com",
        "secondary_urls": [],
        "doi": "",
        "license": "Unknown",
        "access_type": "open_without_terms",
        "expected_time_resolution": "Hourly",
        "spatial_scope": "Synthetic",
        "expected_variables": ["load"],
        "task1_relevance": "Test invalid access type.",
        "supports_outlier_detection": True,
        "supports_missing_value_reconstruction": True,
        "supports_time_alignment": True,
        "has_quality_labels": False,
        "has_event_labels": False,
        "has_equipment_metadata": False,
        "default_download": False,
        "max_default_download_size_mb": None,
        "local_status": "metadata_only",
        "notes": "Synthetic invalid entry.",
    }

    with pytest.raises(ValidationError):
        DatasetRegistryEntry.model_validate(payload)
