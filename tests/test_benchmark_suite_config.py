from __future__ import annotations

import pytest

from steelpark_data_quality.benchmarks.suite_config import (
    list_benchmark_suites,
    load_benchmark_suite,
)


def test_loads_three_benchmark_suites():
    suites = list_benchmark_suites()

    assert suites == [
        "benchmark_a_steel_quality",
        "benchmark_b_source_weather",
        "benchmark_c_pretraining_transfer",
    ]


def test_unknown_benchmark_suite_raises_clear_error():
    with pytest.raises(KeyError, match="Unknown benchmark suite"):
        load_benchmark_suite("missing_suite")


def test_benchmark_a_required_fields():
    suite = load_benchmark_suite("benchmark_a_steel_quality")

    assert suite.primary_dataset == "uci_steel"
    assert suite.target_frequency == "15min"
    assert suite.schema_mapping == "configs/schema_mappings/uci_steel.yaml"

