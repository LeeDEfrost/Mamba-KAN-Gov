from __future__ import annotations

from steelpark_data_quality.registry import (
    REGISTRY_COLUMNS,
    load_dataset_registry,
    registry_to_dataframe,
)


def test_empty_dataset_registry_loading(tmp_path):
    registry_path = tmp_path / "datasets.yaml"
    registry_path.write_text("version: 1\ndatasets: []\n", encoding="utf-8")

    registry = load_dataset_registry(registry_path)
    dataframe = registry_to_dataframe(registry)

    assert registry["version"] == 1
    assert registry["datasets"] == []
    assert dataframe.empty
    assert list(dataframe.columns) == REGISTRY_COLUMNS
