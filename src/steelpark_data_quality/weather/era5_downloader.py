"""Dry-run and optional CDS API downloader for the Gwangyang ERA5 subset."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import zipfile
from calendar import monthrange
from copy import deepcopy
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from steelpark_data_quality.config import CONFIG_DIR, load_yaml
from steelpark_data_quality.local.data_layout import create_local_data_layout
from steelpark_data_quality.local.storage import (
    assert_min_free_space,
    expand_path_template,
    get_data_root,
)
from steelpark_data_quality.weather.era5_config import (
    DateRangeInferenceError,
    build_era5_request,
    date_range_summary,
    estimate_era5_request_size_mb,
    infer_uci_date_range,
    load_era5_config,
)
from steelpark_data_quality.weather.weather_features import add_era5_derived_features

HARD_TASK_CAP_GB = 20.0


def cdsapi_status() -> dict[str, str | bool]:
    """Return whether cdsapi is importable and how to install it if missing."""
    available = importlib.util.find_spec("cdsapi") is not None
    return {
        "available": available,
        "message": "cdsapi is available."
        if available
        else "cdsapi is not installed. Install it with: python -m pip install cdsapi",
    }


def cds_credentials_status() -> dict[str, str | bool]:
    """Return whether Copernicus CDS credentials appear to be configured."""
    has_env = bool(os.environ.get("CDSAPI_URL") and os.environ.get("CDSAPI_KEY"))
    has_file = (Path.home() / ".cdsapirc").exists()
    available = has_env or has_file
    return {
        "available": available,
        "message": "CDS credentials are configured."
        if available
        else (
            "CDS credentials are missing. Configure CDSAPI_URL and CDSAPI_KEY or "
            "create a valid ~/.cdsapirc file."
        ),
    }


def download_era5_gwangyang(
    config_path: str | Path = CONFIG_DIR / "weather_era5_gwangyang.yaml",
    paths_path: str | Path = CONFIG_DIR / "dataset_paths.local.example.yaml",
    dry_run: bool = True,
    force: bool = False,
) -> dict[str, Any]:
    """Prepare or download the configured small-area ERA5 Gwangyang subset."""
    data_root = get_data_root()
    create_local_data_layout(data_root, dry_run=False)
    assert_min_free_space(data_root, HARD_TASK_CAP_GB)

    config = load_era5_config(config_path)
    paths = load_yaml(paths_path)
    uci_csv = _resolve_dataset_file(paths, "uci_steel", "raw_dir", "Steel_industry_data.csv")
    raw_dir = _resolve_dataset_dir(paths, "era5_gwangyang", "raw_dir")
    processed_dir = _resolve_dataset_dir(paths, "era5_gwangyang", "processed_dir")
    metadata_dir = data_root / "metadata"
    manifest_dir = data_root / "manifests"
    reports_dir = data_root / "reports"
    for directory in [raw_dir, processed_dir, metadata_dir, manifest_dir, reports_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    try:
        date_range = infer_uci_date_range(uci_csv, config.date_range.timestamp_column)
        blocker = None
    except DateRangeInferenceError as exc:
        blocker = str(exc)
        date_range = None

    manifest_path = manifest_dir / "era5_gwangyang_request.json"
    metadata_path = metadata_dir / "era5_gwangyang.json"
    report_path = reports_dir / "era5_gwangyang_download_report.md"
    raw_path = raw_dir / config.download.raw_filename
    parquet_path = processed_dir / config.download.parquet_filename

    if blocker is not None:
        result = {
            "status": "blocked",
            "dry_run": dry_run,
            "reason": blocker,
            "uci_csv": str(uci_csv),
            "created_at_utc": _utc_now(),
        }
        _write_json(metadata_path, _metadata_payload(result, [], None))
        _write_report(report_path, result)
        return result

    assert date_range is not None
    request = build_era5_request(config, date_range)
    chunked_requests = _build_monthly_requests(
        request,
        date_range.start.date(),
        date_range.end.date(),
    )
    estimated_size_mb = estimate_era5_request_size_mb(config, date_range)
    result = {
        "status": "dry_run_complete" if dry_run else "not_started",
        "dry_run": dry_run,
        "dataset_id": config.dataset_id,
        "uci_csv": str(uci_csv),
        "date_range": date_range_summary(date_range),
        "area": config.area.model_dump(),
        "variables": config.variables,
        "estimated_size_mb": estimated_size_mb,
        "chunk_count": len(chunked_requests),
        "request_manifest": str(manifest_path),
        "raw_output": str(raw_path),
        "parquet_output": str(parquet_path),
        "created_at_utc": _utc_now(),
    }
    _write_json(
        manifest_path,
        {"combined_request": request, "chunked_requests": chunked_requests},
    )

    if estimated_size_mb > config.download.fail_if_estimated_size_above_mb:
        result["status"] = "blocked"
        result["reason"] = (
            "Estimated ERA5 request size exceeds configured safety cap: "
            f"{estimated_size_mb:.2f} MB."
        )
        _write_json(metadata_path, _metadata_payload(result, [], None))
        _write_report(report_path, result)
        return result
    if estimated_size_mb > config.download.max_expected_size_mb:
        result["status"] = "blocked"
        result["reason"] = (
            "Estimated ERA5 request size exceeds the expected local subset limit: "
            f"{estimated_size_mb:.2f} MB."
        )
        _write_json(metadata_path, _metadata_payload(result, [], None))
        _write_report(report_path, result)
        return result

    if dry_run:
        _write_json(metadata_path, _metadata_payload(result, [], None))
        _write_report(report_path, result)
        return result

    api_status = cdsapi_status()
    if not api_status["available"]:
        result["status"] = "blocked"
        result["reason"] = str(api_status["message"])
        _write_json(metadata_path, _metadata_payload(result, [], None))
        _write_report(report_path, result)
        return result
    credential_status = cds_credentials_status()
    if not credential_status["available"]:
        result["status"] = "blocked"
        result["reason"] = str(credential_status["message"])
        _write_json(metadata_path, _metadata_payload(result, [], None))
        _write_report(report_path, result)
        return result

    if raw_path.exists() and parquet_path.exists() and not force:
        result["status"] = "skipped_existing"
        result["reason"] = "Raw and Parquet ERA5 files already exist. Use --force to replace them."
        result["sha256"] = sha256_file(raw_path)
        _write_json(
            metadata_path,
            _metadata_payload(result, [raw_path, parquet_path], result["sha256"]),
        )
        _write_report(report_path, result)
        return result
    if raw_path.exists() and not parquet_path.exists() and not force:
        converted = _convert_netcdf_to_parquet(raw_path, parquet_path)
        local_files = [raw_path]
        if converted["status"] == "converted":
            local_files.append(parquet_path)
        result.update(
            {
                "status": "downloaded",
                "reason": "Existing raw NetCDF was reused and converted to Parquet.",
                "sha256": sha256_file(raw_path),
                "conversion": converted,
            },
        )
        _write_json(metadata_path, _metadata_payload(result, local_files, result["sha256"]))
        _write_report(report_path, result)
        return result

    import cdsapi  # type: ignore[import-not-found]  # noqa: PLC0415

    client = cdsapi.Client()
    chunk_paths = _chunk_paths(raw_dir, chunked_requests)
    try:
        for chunk_request, chunk_path in zip(chunked_requests, chunk_paths, strict=True):
            if chunk_path.exists() and not force:
                continue
            client.retrieve(
                chunk_request["dataset"],
                chunk_request["request"],
                str(chunk_path),
            )
        merge_result = _merge_netcdf_chunks(chunk_paths, raw_path)
    except Exception as exc:  # pragma: no cover - depends on remote CDS behavior
        result["status"] = "blocked"
        result["reason"] = f"ERA5 CDS download failed: {exc}"
        result["local_chunk_files"] = [
            str(path) for path in chunk_paths if path.exists()
        ]
        _write_json(
            metadata_path,
            _metadata_payload(result, [path for path in chunk_paths if path.exists()], None),
        )
        _write_report(report_path, result)
        return result

    sha256 = sha256_file(raw_path)
    converted = _convert_netcdf_to_parquet(raw_path, parquet_path)
    local_files = [raw_path]
    if converted["status"] == "converted":
        local_files.append(parquet_path)
    result.update(
        {
            "status": "downloaded",
            "sha256": sha256,
            "conversion": converted,
            "merge": merge_result,
            "local_chunk_files": [str(path) for path in chunk_paths],
        },
    )
    _write_json(metadata_path, _metadata_payload(result, local_files, sha256))
    _write_report(report_path, result)
    return result


def sha256_file(path: Path) -> str:
    """Compute SHA256 for a local file."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _build_monthly_requests(
    combined_request: dict[str, Any],
    start: date,
    end: date,
) -> list[dict[str, Any]]:
    chunks: list[dict[str, Any]] = []
    current_year = start.year
    current_month = start.month
    while (current_year, current_month) <= (end.year, end.month):
        first_day = 1
        last_day = monthrange(current_year, current_month)[1]
        if current_year == start.year and current_month == start.month:
            first_day = start.day
        if current_year == end.year and current_month == end.month:
            last_day = end.day
        request = deepcopy(combined_request)
        request["request"]["year"] = [f"{current_year:04d}"]
        request["request"]["month"] = [f"{current_month:02d}"]
        request["request"]["day"] = [
            f"{day:02d}" for day in range(first_day, last_day + 1)
        ]
        request["chunk_id"] = f"{current_year:04d}_{current_month:02d}"
        chunks.append(request)
        current_month += 1
        if current_month > 12:
            current_month = 1
            current_year += 1
    return chunks


def _chunk_paths(raw_dir: Path, chunked_requests: list[dict[str, Any]]) -> list[Path]:
    chunk_dir = raw_dir / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    return [
        chunk_dir / f"era5_gwangyang_hourly_{request['chunk_id']}.nc"
        for request in chunked_requests
    ]


def _merge_netcdf_chunks(chunk_paths: list[Path], raw_path: Path) -> dict[str, str | int]:
    missing = [str(path) for path in chunk_paths if not path.exists()]
    if missing:
        msg = f"Cannot merge ERA5 chunks; missing files: {missing}"
        raise FileNotFoundError(msg)
    if importlib.util.find_spec("xarray") is None:
        msg = "xarray is required to merge monthly NetCDF chunks."
        raise RuntimeError(msg)
    import xarray as xr  # type: ignore[import-not-found]  # noqa: PLC0415

    prepared_paths = [_ensure_netcdf_chunk(path) for path in chunk_paths]
    datasets = [xr.open_dataset(path) for path in prepared_paths]
    try:
        time_dim = _infer_time_dimension(datasets[0])
        combined = xr.concat(datasets, dim=time_dim).sortby(time_dim)
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_netcdf(raw_path)
    finally:
        for dataset in datasets:
            dataset.close()
    return {
        "status": "merged",
        "chunk_count": len(chunk_paths),
        "path": str(raw_path),
    }


def _ensure_netcdf_chunk(path: Path) -> Path:
    if not _is_zip_file(path):
        return path
    if importlib.util.find_spec("xarray") is None:
        msg = "xarray is required to merge NetCDF files from CDS zip containers."
        raise RuntimeError(msg)
    import xarray as xr  # type: ignore[import-not-found]  # noqa: PLC0415

    extract_dir = path.parent / "extracted" / path.stem
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as archive:
        members = [
            member
            for member in archive.namelist()
            if not member.endswith("/") and member.lower().endswith(".nc")
        ]
        if not members:
            msg = f"CDS zip container has no NetCDF members: {path}"
            raise ValueError(msg)
        archive.extractall(extract_dir, members)

    member_paths = [extract_dir / member for member in members]
    datasets = [xr.open_dataset(member_path) for member_path in member_paths]
    merged_path = path.with_name(f"{path.stem}_merged.nc")
    try:
        merged = xr.merge(datasets, compat="override")
        merged.to_netcdf(merged_path)
    finally:
        for dataset in datasets:
            dataset.close()
    return merged_path


def _is_zip_file(path: Path) -> bool:
    with path.open("rb") as file:
        return file.read(4) == b"PK\x03\x04"


def _infer_time_dimension(dataset: Any) -> str:
    for candidate in ["valid_time", "time"]:
        if candidate in dataset.dims or candidate in dataset.coords:
            return candidate
    return next(iter(dataset.dims))


def _convert_netcdf_to_parquet(raw_path: Path, parquet_path: Path) -> dict[str, str]:
    if importlib.util.find_spec("xarray") is None:
        return {
            "status": "skipped_missing_dependency",
            "message": "xarray is not installed; NetCDF was kept without Parquet conversion.",
        }
    try:
        import xarray as xr  # type: ignore[import-not-found]  # noqa: PLC0415

        dataset = xr.open_dataset(raw_path)
        dataframe = dataset.to_dataframe().reset_index()
        dataframe = add_era5_derived_features(dataframe)
        parquet_path.parent.mkdir(parents=True, exist_ok=True)
        dataframe.to_parquet(parquet_path, index=False)
    except Exception as exc:  # pragma: no cover - optional backend dependent
        return {"status": "failed", "message": str(exc)}
    return {"status": "converted", "path": str(parquet_path)}


def _resolve_dataset_dir(paths: dict[str, Any], dataset_id: str, key: str) -> Path:
    try:
        return expand_path_template(str(paths[dataset_id][key]))
    except KeyError as exc:
        msg = f"Dataset path '{dataset_id}.{key}' is missing in paths config."
        raise KeyError(msg) from exc


def _resolve_dataset_file(
    paths: dict[str, Any],
    dataset_id: str,
    dir_key: str,
    filename: str,
) -> Path:
    directory = _resolve_dataset_dir(paths, dataset_id, dir_key)
    return directory / filename


def _metadata_payload(
    result: dict[str, Any],
    local_files: list[Path],
    sha256: str | None,
) -> dict[str, Any]:
    return {
        "dataset_id": "era5_gwangyang",
        "name": "ERA5 Gwangyang hourly single-level weather subset",
        "source_url": "https://cds.climate.copernicus.eu/",
        "doi": "",
        "license": "CC-BY",
        "access_type": "registration_and_cds_api_required",
        "retrieved_at_utc": _utc_now(),
        "local_status": result.get("status", "unknown"),
        "local_files": [str(path) for path in local_files],
        "file_size_bytes": _local_file_size(local_files),
        "sha256": sha256,
        "time_resolution": "1h",
        "variables": result.get("variables", []),
        "task1_relevance": "Local weather context for UCI Steel load data-quality experiments.",
        "citation_hint": "Cite Copernicus Climate Data Store ERA5 hourly data on single levels.",
        "notes": result.get("reason", "Small-area local subset configured for Gwangyang."),
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def _write_report(path: Path, result: dict[str, Any]) -> None:
    lines = [
        "# ERA5 Gwangyang Download Report",
        "",
        f"- Status: {result.get('status', 'unknown')}",
        f"- Dry run: {result.get('dry_run')}",
        f"- UCI CSV: {result.get('uci_csv', '')}",
        f"- Estimated request size: {float(result.get('estimated_size_mb', 0.0)):.2f} MB",
        f"- Request manifest: {result.get('request_manifest', '')}",
        f"- Raw output: {result.get('raw_output', '')}",
        f"- Parquet output: {result.get('parquet_output', '')}",
    ]
    if result.get("reason"):
        lines.extend(["", "## Blocker", "", str(result["reason"])])
    if result.get("date_range"):
        lines.extend(
            [
                "",
                "## Date Range",
                "",
                "```json",
                json.dumps(result["date_range"], indent=2),
                "```",
            ],
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _local_file_size(local_files: list[Path]) -> int | None:
    size = sum(path.stat().st_size for path in local_files if path.exists())
    return size or None
