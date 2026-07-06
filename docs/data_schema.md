# Data Schema

## Unified Long-Format Schema

The target long-format schema stores each observed or reconstructed time-series
value as one row.

| Column | Type | Description |
| --- | --- | --- |
| `timestamp` | datetime | Normalized timestamp for the observation. |
| `entity_id` | string | Stable identifier for a generator, load, meter, process, or site. |
| `entity_type` | string | Entity class, such as renewable_generator, industrial_load, or steel_process. |
| `dataset_id` | string | Dataset registry identifier. |
| `variable` | string | Measured variable name, such as power, energy, or temperature. |
| `value` | float | Numeric observation value after parsing. |
| `unit` | string | Measurement unit, such as MW, MWh, kW, or degC. |
| `quality_flag` | string | Standard quality flag for the row. |
| `is_missing_observed` | boolean | True when the source data contains an observed missing value. |
| `is_missing_injected` | boolean | True when missingness was injected for benchmarking. |
| `is_anomaly_observed` | boolean | True when the source or validation process marks an observed anomaly. |
| `is_anomaly_injected` | boolean | True when an anomaly was injected for benchmarking. |
| `event_label` | string | Optional event label, such as maintenance, outage, or shutdown. |
| `timezone` | string | Timezone used for timestamp interpretation. |
| `source_file` | string | Local source filename or relative path. |

Required columns:

```text
timestamp
entity_id
entity_type
dataset_id
variable
value
unit
quality_flag
is_missing_observed
is_missing_injected
is_anomaly_observed
is_anomaly_injected
event_label
timezone
source_file
```

## Wide-Format Training Schema

The wide-format schema is intended for model training after sources are aligned.
Each row represents one timestamp. Columns represent aligned variables for
entities or feature groups.

Recommended columns:

- `timestamp`: normalized timestamp index.
- `target_<entity_id>_<variable>`: target variable for reconstruction or
  forecasting.
- `feature_<entity_id>_<variable>`: explanatory time-series feature.
- `flag_<entity_id>_<variable>`: quality flag or binary mask for the matching
  measurement.
- `calendar_hour`, `calendar_dayofweek`, `calendar_month`: derived calendar
  features.
- `event_<label>`: optional event indicators.

Wide-format datasets should be generated from the long-format schema so that
source provenance and quality labels are not lost.

