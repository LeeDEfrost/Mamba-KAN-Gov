# Benchmark B - Renewable Source and Weather

## Datasets

- SDWPF wind power dataset
- NREL Solar Power Data for Integration Studies
- ERA5 hourly single-level reanalysis
- NOAA Integrated Surface Database

## Variables

- Wind power
- Wind speed and direction
- Nacelle direction
- PV actual power
- PV forecast power
- Solar capacity and location metadata
- Temperature, pressure, precipitation, cloud cover, and irradiance
- Weather-station quality flags when available

## Target Frequency

1 hour.

## Expected Tasks

- Wind turbine spatial missing-value reconstruction.
- Wind power outlier detection.
- Wind-speed and power consistency checking.
- PV actual-vs-forecast anomaly detection.
- Irradiance-temperature-PV consistency checking.
- Extreme-weather-driven abnormal source output analysis.
- Multi-resolution source-weather alignment.

## Limitations

Benchmark B does not download large or credential-gated datasets by default. The
builder currently performs dry-run configuration and path checks only.

## Expected Outputs

- `source_clean.parquet`
- `weather_clean.parquet`
- `source_weather_aligned.parquet`
- `corrupted.parquet`
- `missing_mask.parquet`
- `anomaly_labels.parquet`
- `benchmark_metadata.json`

## Commands

```bash
python scripts/prepare_benchmark_b_source_weather.py --dry-run
```

