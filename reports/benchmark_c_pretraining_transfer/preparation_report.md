# Preparation Report - benchmark_c_pretraining_transfer

- Status: dry_run_complete
- Dry run: True
- Output directory: C:\Users\11350\Desktop\CodexProject\StealDataProject\steelpark-source-load-data-quality\data\processed\benchmark_c_pretraining_transfer
- Report directory: C:\Users\11350\Desktop\CodexProject\StealDataProject\steelpark-source-load-data-quality\reports\benchmark_c_pretraining_transfer

## Manifest

```json
{
  "suite_id": "benchmark_c_pretraining_transfer",
  "dry_run": true,
  "status": "dry_run_complete",
  "message": "Path and configuration checks completed. No fake data was generated.",
  "dataset_statuses": [
    {
      "dataset_id": "bdg2",
      "raw_dir": "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\raw\\bdg2",
      "interim_dir": "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\interim\\bdg2",
      "processed_dir": "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\processed\\bdg2",
      "required_files_present": [],
      "required_files_missing": [],
      "optional_files_present": [],
      "optional_files_missing": [
        "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\raw\\bdg2\\meters_cleaned.csv",
        "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\raw\\bdg2\\metadata.csv",
        "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\raw\\bdg2\\weather.csv"
      ]
    },
    {
      "dataset_id": "buildingsbench",
      "raw_dir": "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\raw\\buildingsbench",
      "interim_dir": "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\interim\\buildingsbench",
      "processed_dir": "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\processed\\buildingsbench",
      "required_files_present": [],
      "required_files_missing": [],
      "optional_files_present": [],
      "optional_files_missing": [
        "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\raw\\buildingsbench\\benchmark_sample.parquet"
      ]
    },
    {
      "dataset_id": "smart_company_energy",
      "raw_dir": "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\raw\\smart_company_energy",
      "interim_dir": "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\interim\\smart_company_energy",
      "processed_dir": "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\processed\\smart_company_energy",
      "required_files_present": [],
      "required_files_missing": [],
      "optional_files_present": [],
      "optional_files_missing": [
        "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\raw\\smart_company_energy\\energy_sample.csv",
        "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\raw\\smart_company_energy\\weather_sample.csv",
        "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\raw\\smart_company_energy\\issue_labels.csv"
      ]
    },
    {
      "dataset_id": "uci_steel",
      "raw_dir": "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\raw\\uci_steel",
      "interim_dir": "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\interim\\uci_steel",
      "processed_dir": "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\processed\\uci_steel",
      "required_files_present": [
        "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\raw\\uci_steel\\Steel_industry_data.csv"
      ],
      "required_files_missing": [],
      "optional_files_present": [
        "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\interim\\uci_steel\\uci_steel_normalized.parquet"
      ],
      "optional_files_missing": []
    }
  ],
  "output_dir": "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\processed\\benchmark_c_pretraining_transfer",
  "report_dir": "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\reports\\benchmark_c_pretraining_transfer",
  "planned_outputs": [
    "pretrain_clean.parquet",
    "target_clean.parquet",
    "target_corrupted.parquet",
    "missing_mask.parquet",
    "anomaly_labels.parquet",
    "transfer_metadata.json"
  ],
  "prepared_at_utc": "2026-06-29T03:21:11Z"
}
```
