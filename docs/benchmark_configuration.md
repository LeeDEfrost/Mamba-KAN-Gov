# Benchmark Configuration

This project defines three reproducible benchmark suites for Subtask 1: data
quality analysis, missing-value reconstruction, outlier detection, and
source-load-weather alignment for renewable generation and industrial or steel
loads.

No model training is included in this configuration step. Large or
credential-gated datasets are not downloaded by default.

## Benchmark Suites

### Benchmark A - Steel Load Data Quality

Benchmark A uses UCI Steel Industry Energy Consumption because it is the only
small direct steel-load dataset currently downloaded in the repository. It
supports 15-minute load reconstruction, timestamp validation, missingness
injection design, anomaly injection design, power-factor consistency checks, and
load-type conditional anomaly analysis.

### Benchmark B - Renewable Source and Weather

Benchmark B combines SDWPF, NREL Solar Power Data for Integration Studies, ERA5
hourly single-level reanalysis, and NOAA Integrated Surface Database. This suite
is intended for source-side wind/PV/weather alignment, spatial missing-value
reconstruction, renewable outlier detection, forecast-vs-actual checking, and
extreme-weather context.

### Benchmark C - Pretraining and Transfer Learning

Benchmark C combines Building Data Genome Project 2, BuildingsBench, Smart
Company Building Energy Management Dataset, and UCI Steel as the target-domain
dataset. It is configured for future load-side pretraining, masked time-series
reconstruction, domain adaptation, few-shot steel-load reconstruction, and
anomaly-threshold transfer.

## Configuration Files

- `configs/benchmark_suites.yaml`: suite definitions, task types, datasets,
  output directories, and expected outputs.
- `configs/dataset_paths.example.yaml`: local path conventions only; it does not
  assert that files exist.
- `configs/schema_mappings/`: dataset-specific mappings into the unified
  long-format schema.
- `configs/alignment_profiles.yaml`: target frequencies and aggregation policies.
- `configs/missingness_profiles.yaml`: reproducible artificial missingness
  profile definitions.
- `configs/anomaly_profiles.yaml`: reproducible artificial anomaly profile
  definitions.
- `configs/physical_constraints.yaml`: physical and engineering consistency
  checks.
- `configs/benchmark_splits.yaml`: chronological and domain-aware split rules.

## Local Path Customization

Copy `configs/dataset_paths.example.yaml` to a local file if your data lives in a
different location. Do not commit private or large data paths if they expose
sensitive project structure.

Raw data must stay under `data/raw/`, interim normalized files under
`data/interim/`, and benchmark outputs under `data/processed/`. The repository
ignores raw, interim, and processed data files by default.

## Transfer To Real Steel Industrial Park Data

The benchmark configuration intentionally uses the same unified schema as future
real steel industrial park data. Once real data is available, it should receive a
schema mapping, explicit path configuration, timezone policy, and physical
constraints before any model training or reconstruction experiment.

## Commands

```bash
python scripts/validate_benchmark_configs.py
python scripts/prepare_benchmark_a_steel.py --dry-run
python scripts/prepare_benchmark_b_source_weather.py --dry-run
python scripts/prepare_benchmark_c_transfer.py --dry-run
```

