# Benchmark A - Steel Load Data Quality

## Dataset

- UCI Steel Industry Energy Consumption

## Variables

- Active energy consumption
- Lagging and leading reactive energy
- Lagging and leading power factor
- Seconds from midnight
- Week status
- Day of week
- Load type

## Target Frequency

15 minutes.

## Expected Tasks

- Timestamp validation and reconstruction support.
- Missing-value reconstruction benchmark design.
- Outlier detection benchmark design.
- Power-factor bounds checking.
- Active/reactive energy consistency checking.
- Load-type conditional anomaly detection.

## Limitations

The current builder only creates clean standardized long-format data. It does
not inject artificial missingness or anomalies yet. Those profiles are configured
for the next implementation step.

## Expected Outputs

- `data/processed/benchmark_a_steel_quality/clean_long.parquet`
- `data/processed/benchmark_a_steel_quality/benchmark_metadata.json`
- `reports/benchmark_a_steel_quality/preparation_report.md`

## Commands

```bash
python scripts/prepare_benchmark_a_steel.py --dry-run
python scripts/prepare_benchmark_a_steel.py
```

