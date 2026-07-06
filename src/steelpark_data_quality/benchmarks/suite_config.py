"""Benchmark suite configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from steelpark_data_quality.config import CONFIG_DIR, load_yaml

DEFAULT_BENCHMARK_SUITES_PATH = CONFIG_DIR / "benchmark_suites.yaml"


class BenchmarkSuite(BaseModel):
    """Validated benchmark suite configuration."""

    model_config = ConfigDict(extra="forbid")

    suite_id: str
    name: str
    description: str
    task_type: list[str] = Field(min_length=1)
    datasets: list[str] = Field(min_length=1)
    primary_dataset: str | None = None
    pretraining_datasets: list[str] = Field(default_factory=list)
    target_dataset: str | None = None
    target_frequency: str
    timezone_policy: str
    output_dir: str
    report_dir: str
    schema_mapping: str | None = None
    split_profile: str
    missingness_profiles: list[str] = Field(default_factory=list)
    anomaly_profiles: list[str] = Field(default_factory=list)
    physical_constraints: list[str] = Field(default_factory=list)
    expected_outputs: list[str] = Field(default_factory=list)


def load_benchmark_suites(
    config_path: str | Path = DEFAULT_BENCHMARK_SUITES_PATH,
) -> dict[str, BenchmarkSuite]:
    """Load all benchmark suite configurations."""
    payload = load_yaml(config_path)
    suites: dict[str, BenchmarkSuite] = {}
    for suite_id, suite_config in payload.items():
        if not isinstance(suite_config, dict):
            msg = f"Benchmark suite '{suite_id}' must be a mapping."
            raise ValueError(msg)
        suites[suite_id] = BenchmarkSuite.model_validate(
            {"suite_id": suite_id, **suite_config}
        )
    return suites


def load_benchmark_suite(
    suite_id: str,
    config_path: str | Path = DEFAULT_BENCHMARK_SUITES_PATH,
) -> BenchmarkSuite:
    """Load one benchmark suite by ID."""
    suites = load_benchmark_suites(config_path)
    if suite_id not in suites:
        available = ", ".join(sorted(suites))
        msg = f"Unknown benchmark suite '{suite_id}'. Available suites: {available}."
        raise KeyError(msg)
    return suites[suite_id]


def list_benchmark_suites(
    config_path: str | Path = DEFAULT_BENCHMARK_SUITES_PATH,
) -> list[str]:
    """List available benchmark suite IDs."""
    return sorted(load_benchmark_suites(config_path))

