# Benchmark C - Pretraining and Transfer Learning

## Datasets

- Building Data Genome Project 2
- BuildingsBench
- Smart Company Building Energy Management Dataset
- UCI Steel Industry Energy Consumption as the target-domain dataset

## Variables

- Building electricity meter readings
- Building type and site metadata
- Weather station identifiers when available
- Smart company meter, zone, and asset IDs
- Electricity consumption or power
- PV generation and CHP generation when available
- Weather variables
- Issue labels when available

## Target Frequency

1 hour.

## Expected Tasks

- Large-scale load-side pretraining.
- Masked time-series reconstruction.
- Domain adaptation.
- Few-shot steel-load reconstruction.
- Anomaly-threshold transfer.
- Comparison across commercial, building, industrial, and steel load patterns.

## Limitations

This suite is configuration-only until local BDG2, BuildingsBench, and Smart
Company data files are provided. The current builder does not create fake
pretraining data.

## Expected Outputs

- `pretrain_clean.parquet`
- `target_clean.parquet`
- `target_corrupted.parquet`
- `missing_mask.parquet`
- `anomaly_labels.parquet`
- `transfer_metadata.json`

## Commands

```bash
python scripts/prepare_benchmark_c_transfer.py --dry-run
```

