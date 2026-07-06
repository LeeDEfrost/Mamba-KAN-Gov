# Subtask 1 Research Plan

## Objective

Build the first data-quality layer for coupled renewable generation and steel
industrial load time-series. The layer should prepare heterogeneous sources for
future missing-value reconstruction, anomaly labeling, and downstream
forecasting or energy-system optimization.

## Multi-Source Time-Series Alignment

Renewable generation, meteorological variables, grid measurements, and steel
process loads often arrive at different sampling intervals and with different
timestamp conventions. The project will standardize timestamps, normalize
timezones, infer native frequency, and resample to explicitly selected analysis
frequencies before sources are joined.

Alignment will preserve source provenance through `dataset_id`, `entity_id`,
`variable`, and `source_file` fields. Initial joins will support inner, left,
and outer alignment so that later research can compare conservative complete-case
analysis with gap-aware reconstruction workflows.

## Data Quality Problems

Renewable generation data can contain curtailment effects, weather-driven ramps,
inverter outages, negative values caused by metering conventions, and capacity
normalization errors. Industrial load data can contain shutdown periods,
maintenance events, process schedule changes, meter resets, and communication
failures.

For steel loads, data-quality checks must avoid treating real operational events
as errors. Future labels should separate observed anomalies from injected
synthetic anomalies used for benchmarking.

## Missing-Value Taxonomy

- Isolated missing points from telemetry interruptions.
- Short missing runs from sensor or gateway instability.
- Long missing runs from outages, maintenance, or data access gaps.
- Structured missingness caused by source-specific reporting windows.
- Injected missingness for controlled reconstruction experiments.

## Outlier Taxonomy

- Physically impossible values, such as negative generation when the variable is
  defined as non-negative output.
- Extreme statistical values relative to historical quantiles.
- Constant-value runs that suggest frozen meters or repeated stale records.
- Timestamp anomalies, including duplicates, non-monotonic records, and
  irregular intervals.
- Process-real anomalies, such as production stops, ramp-ups, and demand peaks.

## Physical-Boundary Constraints

Future validation should use domain constraints such as non-negative generation,
installed-capacity limits, plausible load ranges, process-specific ramp limits,
and energy balance checks. This initialization only provides generic checks so
that unverified physical metadata is not invented.

## Transfer to Real Steel Industrial Park Data

The same schema and quality flags will be used for open datasets and future
steel industrial park data. When real steel park measurements become available,
the registry should add verified metadata, data-access restrictions, variable
units, timezone, sampling interval, and entity definitions before profiling or
modeling begins.

