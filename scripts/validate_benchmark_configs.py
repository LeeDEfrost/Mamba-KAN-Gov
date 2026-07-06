"""Validate benchmark suite configuration files."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from steelpark_data_quality.benchmarks.path_resolver import load_dataset_paths  # noqa: E402
from steelpark_data_quality.benchmarks.schema_mapping import (  # noqa: E402
    load_all_schema_mappings,
)
from steelpark_data_quality.benchmarks.splits import load_benchmark_splits  # noqa: E402
from steelpark_data_quality.benchmarks.suite_config import (  # noqa: E402
    load_benchmark_suites,
)
from steelpark_data_quality.config import CONFIG_DIR, load_yaml  # noqa: E402


def main() -> int:
    """Validate benchmark configuration syntax and required fields."""
    suites = load_benchmark_suites()
    mappings = load_all_schema_mappings()
    splits = load_benchmark_splits()
    paths = load_dataset_paths()
    missingness_profiles = load_yaml(CONFIG_DIR / "missingness_profiles.yaml")
    anomaly_profiles = load_yaml(CONFIG_DIR / "anomaly_profiles.yaml")
    physical_constraints = load_yaml(CONFIG_DIR / "physical_constraints.yaml")
    alignment_profiles = load_yaml(CONFIG_DIR / "alignment_profiles.yaml")

    required_mappings = {
        dataset_id
        for suite in suites.values()
        for dataset_id in suite.datasets
        if dataset_id in paths
    }
    missing_mapping_ids = sorted(required_mappings - set(mappings))
    if missing_mapping_ids:
        raise ValueError(f"Missing schema mappings: {missing_mapping_ids}")

    required_splits = {suite.split_profile for suite in suites.values()}
    missing_split_ids = sorted(required_splits - set(splits))
    if missing_split_ids:
        raise ValueError(f"Missing split profiles: {missing_split_ids}")

    print("Benchmark configuration validation passed.")
    print(f"- Suites: {len(suites)}")
    print(f"- Schema mappings: {len(mappings)}")
    print(f"- Split profiles: {len(splits)}")
    print(f"- Dataset path entries: {len(paths)}")
    print(f"- Alignment profiles: {len(alignment_profiles)}")
    print(f"- Missingness profiles: {len(missingness_profiles)}")
    print(f"- Anomaly profiles: {len(anomaly_profiles)}")
    print(f"- Physical constraints: {len(physical_constraints)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

