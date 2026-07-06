from __future__ import annotations

from steelpark_data_quality.benchmarks.path_resolver import resolve_dataset_path_status
from steelpark_data_quality.benchmarks.splits import (
    ChronologicalSplit,
    DomainAwareSplit,
    load_benchmark_splits,
)


def test_benchmark_split_configuration_validates():
    splits = load_benchmark_splits()

    assert isinstance(splits["steel_chronological"], ChronologicalSplit)
    assert isinstance(splits["source_weather_chronological"], ChronologicalSplit)
    assert isinstance(splits["pretrain_transfer_chronological"], DomainAwareSplit)


def test_chronological_split_fractions_sum_to_one():
    split = load_benchmark_splits()["steel_chronological"]

    assert split.train + split.validation + split.test == 1.0
    assert split.leakage_policy == "no_future_information"


def test_path_resolver_reports_missing_required_files(tmp_path):
    paths_path = tmp_path / "dataset_paths.yaml"
    paths_path.write_text(
        """
synthetic_dataset:
  raw_dir: "data/raw/synthetic_dataset"
  interim_dir: "data/interim/synthetic_dataset"
  processed_dir: "data/processed/synthetic_dataset"
  required_files:
    - "missing.csv"
  optional_files:
    - "optional.csv"
""",
        encoding="utf-8",
    )

    status = resolve_dataset_path_status("synthetic_dataset", paths_path)

    assert not status.is_ready
    assert len(status.required_files_missing) == 1
    assert len(status.optional_files_missing) == 1

