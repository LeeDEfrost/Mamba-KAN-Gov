"""Benchmark preparation builders."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from steelpark_data_quality.benchmarks.path_resolver import (
    resolve_dataset_path_status,
    resolve_many_path_statuses,
)
from steelpark_data_quality.benchmarks.schema_mapping import (
    load_schema_mapping,
    standardize_dataframe,
)
from steelpark_data_quality.benchmarks.suite_config import (
    DEFAULT_BENCHMARK_SUITES_PATH,
    load_benchmark_suite,
)
from steelpark_data_quality.config import CONFIG_DIR, PROJECT_ROOT, ensure_directory


def prepare_benchmark_a(
    config_path: str | Path = DEFAULT_BENCHMARK_SUITES_PATH,
    paths_path: str | Path = CONFIG_DIR / "dataset_paths.example.yaml",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Prepare Benchmark A or produce a dry-run manifest."""
    suite = load_benchmark_suite("benchmark_a_steel_quality", config_path)
    status = resolve_dataset_path_status("uci_steel", paths_path)
    report_dir = ensure_directory(PROJECT_ROOT / suite.report_dir)
    output_dir = ensure_directory(PROJECT_ROOT / suite.output_dir)
    mapping_path = PROJECT_ROOT / str(suite.schema_mapping)

    manifest: dict[str, Any] = {
        "suite_id": suite.suite_id,
        "dry_run": dry_run,
        "dataset_status": status.model_dump(),
        "output_dir": str(output_dir),
        "report_dir": str(report_dir),
        "planned_outputs": suite.expected_outputs,
        "generated_outputs": [],
        "missingness_profiles_configured": suite.missingness_profiles,
        "anomaly_profiles_configured": suite.anomaly_profiles,
        "prepared_at_utc": _utc_now(),
    }

    if dry_run:
        manifest["status"] = "dry_run_complete"
        manifest["message"] = "Benchmark A configuration and path status were checked."
        _write_preparation_report(report_dir / "preparation_report.md", manifest)
        return manifest

    input_path = _find_uci_input_file(status)
    if input_path is None:
        manifest["status"] = "missing_required_data"
        manifest["message"] = "UCI Steel CSV or normalized Parquet was not found."
        _write_preparation_report(report_dir / "preparation_report.md", manifest)
        return manifest

    dataframe = _read_table(input_path)
    mapping = load_schema_mapping(mapping_path)
    clean_long = standardize_dataframe(dataframe, mapping, source_file=str(input_path))
    clean_long["value"] = clean_long["value"].astype("string")
    clean_path = output_dir / "clean_long.parquet"
    metadata_path = output_dir / "benchmark_metadata.json"
    clean_long.to_parquet(clean_path, index=False)
    metadata = {
        "suite_id": suite.suite_id,
        "source_file": str(input_path),
        "clean_long_file": str(clean_path),
        "row_count": int(len(clean_long)),
        "schema": list(clean_long.columns),
        "missingness_profiles_configured": suite.missingness_profiles,
        "anomaly_profiles_configured": suite.anomaly_profiles,
        "note": "Missingness and anomaly injection are configured but not executed in this step.",
        "created_at_utc": _utc_now(),
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    manifest["status"] = "prepared"
    manifest["source_file"] = str(input_path)
    manifest["generated_outputs"] = [str(clean_path), str(metadata_path)]
    manifest["clean_long_rows"] = int(len(clean_long))
    _write_preparation_report(report_dir / "preparation_report.md", manifest)
    return manifest


def prepare_benchmark_b(
    config_path: str | Path = DEFAULT_BENCHMARK_SUITES_PATH,
    paths_path: str | Path = CONFIG_DIR / "dataset_paths.example.yaml",
    dry_run: bool = True,
) -> dict[str, Any]:
    """Dry-run Benchmark B configuration and path checks."""
    return _prepare_manifest_only("benchmark_b_source_weather", config_path, paths_path, dry_run)


def prepare_benchmark_c(
    config_path: str | Path = DEFAULT_BENCHMARK_SUITES_PATH,
    paths_path: str | Path = CONFIG_DIR / "dataset_paths.example.yaml",
    dry_run: bool = True,
) -> dict[str, Any]:
    """Dry-run Benchmark C configuration and path checks."""
    return _prepare_manifest_only(
        "benchmark_c_pretraining_transfer",
        config_path,
        paths_path,
        dry_run,
    )


def _prepare_manifest_only(
    suite_id: str,
    config_path: str | Path,
    paths_path: str | Path,
    dry_run: bool,
) -> dict[str, Any]:
    suite = load_benchmark_suite(suite_id, config_path)
    report_dir = ensure_directory(PROJECT_ROOT / suite.report_dir)
    output_dir = ensure_directory(PROJECT_ROOT / suite.output_dir)
    statuses = resolve_many_path_statuses(suite.datasets, paths_path)
    manifest = {
        "suite_id": suite.suite_id,
        "dry_run": dry_run,
        "status": "dry_run_complete" if dry_run else "missing_required_data",
        "message": "Path and configuration checks completed. No fake data was generated.",
        "dataset_statuses": [status.model_dump() for status in statuses],
        "output_dir": str(output_dir),
        "report_dir": str(report_dir),
        "planned_outputs": suite.expected_outputs,
        "prepared_at_utc": _utc_now(),
    }
    _write_preparation_report(report_dir / "preparation_report.md", manifest)
    return manifest


def _find_uci_input_file(status) -> Path | None:
    for path_text in status.required_files_present:
        path = Path(path_text)
        if path.suffix.lower() == ".csv":
            return path
    for path_text in status.optional_files_present:
        path = Path(path_text)
        if path.suffix.lower() in {".parquet", ".csv"}:
            return path
    return None


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    msg = f"Unsupported Benchmark A input format: {path}"
    raise ValueError(msg)


def _write_preparation_report(path: Path, manifest: dict[str, Any]) -> None:
    lines = [
        f"# Preparation Report - {manifest['suite_id']}",
        "",
        f"- Status: {manifest.get('status', 'unknown')}",
        f"- Dry run: {manifest['dry_run']}",
        f"- Output directory: {manifest.get('output_dir', '')}",
        f"- Report directory: {manifest.get('report_dir', '')}",
        "",
        "## Manifest",
        "",
        "```json",
        json.dumps(manifest, indent=2, ensure_ascii=True),
        "```",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
