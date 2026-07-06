# steelpark-source-load-data-quality

Research-grade Python scaffold for data quality analysis of coupled renewable
generation and steel industrial load time-series.

This repository currently covers Subtask 1 only: outlier detection and
missing-value reconstruction preparation for multi-source heterogeneous
time-series data of renewable generation and industrial or steel loads.

The repository now contains configuration and code for safe local dataset
cataloguing, small default downloads, benchmark preparation, and local
Benchmark A plus Gwangyang weather setup. Raw, interim, and processed data files
remain excluded from git.

## Research Background

Steel industrial parks increasingly combine renewable generation, grid
interaction, storage, and flexible industrial load. Analysis of these systems
requires time-series data that can represent renewable output, electric demand,
 process load, and related metadata on a consistent timeline.

The first research step is not model training or optimization. It is building a
reliable data-quality layer that can identify missing values, timestamp
problems, physically implausible values, duplicate records, and simple
statistical outliers before downstream reconstruction and forecasting work.

## Current Subtask 1 Scope

This initialization focuses on:

- Unified metadata and dataset registry structure.
- Baseline validation utilities for timestamps, missingness, constant runs, and
  simple quantile outliers.
- Time alignment utilities for parsing, timezone normalization, resampling, and
  joining multiple time-series sources.
- Lightweight profiling for CSV and Parquet files.
- Offline tests using synthetic data only.

Out of scope for the current local Benchmark A + weather step:

- Downloading large benchmark datasets.
- Downloading global ERA5, NOAA, NREL, or building-load archives.
- Hard-coding API credentials.
- Training imputation or anomaly-detection models.
- Generating fake scientific weather or load data.

## Project Structure

```text
configs/                     Dataset registry and quality-rule configuration
data/                        Local data area; real data files are ignored by git
docs/                        Research, schema, and development documentation
reports/                     Initialization report and generated inventories
scripts/                     Command-line helper scripts
src/steelpark_data_quality/  Python package
tests/                       Offline synthetic tests
```

## Project Knowledge Documents

- `docs/source_grid_load_storage_data_processing_literature_review.md`: Chinese
  literature review for steel-park source-grid-load-storage data processing.
- `docs/mkd_gov_research_blueprint.md`: MKD-Gov research blueprint for Mamba
  residual detection, KAN residual explanation, guided diffusion repair, and
  physical-consistency evaluation under renewable-proxy net-load stress.

## Installation

Use Python 3.11 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

On macOS or Linux, activate the environment with:

```bash
source .venv/bin/activate
```

## Run Tests and Checks

```bash
python scripts/build_dataset_inventory.py
pytest -q
ruff check .
```

The inventory command works when `configs/datasets.yaml` contains no datasets.

## CLI Usage

After installing the package:

```bash
steelpark-dq inventory
steelpark-dq profile --input path/to/timeseries.csv
steelpark-dq profile --input path/to/timeseries.parquet
```

The scripts can also be run directly from the project root:

```bash
python scripts/build_dataset_inventory.py
python scripts/profile_dataset_quality.py --input path/to/timeseries.csv
```

## Local Benchmark A + Gwangyang Weather Setup

The local setup uses UCI Steel load data and a small ERA5 hourly weather subset
around Gwangyang, South Korea. If `STEELPARK_DATA_ROOT` is not set, scripts use
the repository-local `./data` directory.

Linux or macOS:

```bash
export STEELPARK_DATA_ROOT="/path/to/steelpark_local_data"
python scripts/check_local_storage.py
python scripts/prepare_local_data_layout.py
python scripts/prepare_benchmark_a_steel.py --paths configs/dataset_paths.local.example.yaml
python scripts/download_era5_gwangyang_weather.py --dry-run
python scripts/download_era5_gwangyang_weather.py
python scripts/prepare_benchmark_a_with_weather.py
python scripts/profile_uci_weather_alignment.py
```

Windows PowerShell:

```powershell
$env:STEELPARK_DATA_ROOT="D:\steelpark_local_data"
python scripts\check_local_storage.py
python scripts\prepare_local_data_layout.py
python scripts\prepare_benchmark_a_steel.py --paths configs\dataset_paths.local.example.yaml
python scripts\download_era5_gwangyang_weather.py --dry-run
python scripts\download_era5_gwangyang_weather.py
python scripts\prepare_benchmark_a_with_weather.py
python scripts\profile_uci_weather_alignment.py
```

The real ERA5 command requires a Copernicus CDS account, local CDS API
credentials, and the optional `cdsapi` package. The dry-run command writes a
request manifest and report without downloading data.

## Future Dataset Collection

Future work should add dataset collection in a dedicated module or script that:

- Reads credentials from environment variables or `.env`, never from committed
  source code.
- Adds verified dataset metadata to `configs/datasets.yaml`.
- Writes raw downloaded files under `data/raw/`.
- Writes normalized or analysis-ready files under `data/interim/` and
  `data/processed/`.
- Records source provenance in `data/metadata/`.

The current registry intentionally contains no invented dataset metadata.

## Data Safety

Raw, interim, and processed data files are excluded from git. Only `.gitkeep`
files are committed to preserve the directory structure.
