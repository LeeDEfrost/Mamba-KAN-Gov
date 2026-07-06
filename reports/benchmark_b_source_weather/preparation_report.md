# Preparation Report - benchmark_b_source_weather

- Status: dry_run_complete
- Dry run: True
- Output directory: C:\Users\11350\Desktop\CodexProject\StealDataProject\steelpark-source-load-data-quality\data\processed\benchmark_b_source_weather
- Report directory: C:\Users\11350\Desktop\CodexProject\StealDataProject\steelpark-source-load-data-quality\reports\benchmark_b_source_weather

## Manifest

```json
{
  "suite_id": "benchmark_b_source_weather",
  "dry_run": true,
  "status": "dry_run_complete",
  "message": "Path and configuration checks completed. No fake data was generated.",
  "dataset_statuses": [
    {
      "dataset_id": "sdwpf",
      "raw_dir": "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\raw\\sdwpf",
      "interim_dir": "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\interim\\sdwpf",
      "processed_dir": "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\processed\\sdwpf",
      "required_files_present": [],
      "required_files_missing": [
        "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\raw\\sdwpf\\wtbdata_245days.csv"
      ],
      "optional_files_present": [],
      "optional_files_missing": [
        "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\raw\\sdwpf\\sdwpf_turbine_location.csv"
      ]
    },
    {
      "dataset_id": "nrel_solar_power",
      "raw_dir": "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\raw\\nrel_solar_power",
      "interim_dir": "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\interim\\nrel_solar_power",
      "processed_dir": "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\processed\\nrel_solar_power",
      "required_files_present": [],
      "required_files_missing": [],
      "optional_files_present": [],
      "optional_files_missing": [
        "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\raw\\nrel_solar_power\\actual_5min_sample.csv",
        "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\raw\\nrel_solar_power\\day_ahead_forecast_sample.csv"
      ]
    },
    {
      "dataset_id": "era5_single_levels",
      "raw_dir": "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\raw\\era5_single_levels",
      "interim_dir": "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\interim\\era5_single_levels",
      "processed_dir": "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\processed\\era5_single_levels",
      "required_files_present": [],
      "required_files_missing": [],
      "optional_files_present": [],
      "optional_files_missing": [
        "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\raw\\era5_single_levels\\era5_sample.nc",
        "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\raw\\era5_single_levels\\era5_sample.parquet"
      ]
    },
    {
      "dataset_id": "noaa_isd",
      "raw_dir": "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\raw\\noaa_isd",
      "interim_dir": "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\interim\\noaa_isd",
      "processed_dir": "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\processed\\noaa_isd",
      "required_files_present": [],
      "required_files_missing": [],
      "optional_files_present": [],
      "optional_files_missing": [
        "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\raw\\noaa_isd\\isd_station_sample.csv"
      ]
    }
  ],
  "output_dir": "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\data\\processed\\benchmark_b_source_weather",
  "report_dir": "C:\\Users\\11350\\Desktop\\CodexProject\\StealDataProject\\steelpark-source-load-data-quality\\reports\\benchmark_b_source_weather",
  "planned_outputs": [
    "source_clean.parquet",
    "weather_clean.parquet",
    "source_weather_aligned.parquet",
    "corrupted.parquet",
    "missing_mask.parquet",
    "anomaly_labels.parquet",
    "benchmark_metadata.json"
  ],
  "prepared_at_utc": "2026-06-29T03:20:58Z"
}
```
