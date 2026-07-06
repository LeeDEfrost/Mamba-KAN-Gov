# Preparation Report - benchmark_a_steel_quality

- Status: prepared
- Dry run: False
- Output directory: C:\Users\11350\Desktop\CodexProject\StealDataProject\steelpark-source-load-data-quality\data\processed\benchmark_a_steel_quality
- Report directory: C:\Users\11350\Desktop\CodexProject\StealDataProject\steelpark-source-load-data-quality\reports\benchmark_a_steel_quality

## Manifest

```json
{
  "suite_id": "benchmark_a_steel_quality",
  "dry_run": false,
  "dataset_status": {
    "dataset_id": "uci_steel",
    "raw_dir": "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\raw\\uci_steel",
    "interim_dir": "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\interim\\uci_steel",
    "processed_dir": "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\processed\\uci_steel",
    "required_files_present": [
      "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\raw\\uci_steel\\Steel_industry_data.csv"
    ],
    "required_files_missing": [],
    "optional_files_present": [],
    "optional_files_missing": []
  },
  "output_dir": "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\processed\\benchmark_a_steel_quality",
  "report_dir": "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\reports\\benchmark_a_steel_quality",
  "planned_outputs": [
    "clean.parquet",
    "corrupted.parquet",
    "missing_mask.parquet",
    "anomaly_labels.parquet",
    "quality_profile.json",
    "benchmark_metadata.json"
  ],
  "generated_outputs": [
    "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\processed\\benchmark_a_steel_quality\\clean_long.parquet",
    "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\processed\\benchmark_a_steel_quality\\benchmark_metadata.json"
  ],
  "missingness_profiles_configured": [
    "point_missing_light",
    "block_missing_medium",
    "communication_dropout_periodic",
    "sensor_channel_missing"
  ],
  "anomaly_profiles_configured": [
    "spike",
    "drop",
    "stuck_at_constant",
    "drift",
    "scaling_error"
  ],
  "prepared_at_utc": "2026-07-02T15:19:42Z",
  "status": "prepared",
  "source_file": "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\raw\\uci_steel\\Steel_industry_data.csv",
  "clean_long_rows": 350400
}
```
