# MKD-Gov Feature Acceptance Report

## Status

- Accepted: yes
- Rows: 35040 / expected 35040
- Timestamp start: 2018-01-01T00:00:00+09:00
- Timestamp end: 2018-12-31T23:45:00+09:00
- 15-minute continuous timestamp: yes
- Duplicate timestamps: 0

## Train-Split Quantiles

- Quantile policy: train split only.
- Split method: chronological_fraction
- Split policy: fixed_date_windows
- Train window: 2018-01-01 <= timestamp < 2018-09-01
- Validation window: 2018-09-01 <= timestamp < 2018-11-01
- Test window: 2018-11-01 <= timestamp < 2019-01-01
- Train rows: 23328
- Validation rows: 5856
- Test rows: 5856

| Quantity | Value |
| --- | ---: |
| `Q0.99_SR_train` | 911.36 |
| `Q0.95_P_train` | 396.518 |
| `Q0.05_P_train` | 11.08 |
| `S_P` | 385.438 |

## Key Missing Rates

| Variable | Missing rate |
| --- | ---: |
| `P_kW` | 0.000000 |
| `Q_eff_kVar` | 0.000000 |
| `PF` | 0.000000 |
| `CO2` | 0.000000 |
| `PV_proxy` | 0.000000 |
| `Wind_proxy` | 0.000000 |
| `P_net_gamma_0.0` | 0.000000 |
| `P_net_gamma_0.2` | 0.000000 |
| `P_net_gamma_0.4` | 0.000000 |
| `P_net_gamma_0.6` | 0.000000 |
| `P_net_gamma_0.8` | 0.000000 |
| `P_net_gamma_1.0` | 0.000000 |
| `temperature_c` | 0.000000 |
| `relative_humidity_percent` | 0.000000 |
| `wind_speed_10m` | 0.000000 |
| `solar_radiation_wh_m2` | 0.000000 |

## Proxy Statistics

| Proxy | Min | Max | Mean |
| --- | ---: | ---: | ---: |
| `PV_proxy` | 0 | 1 | 0.193704539648 |
| `Wind_proxy` | 0 | 0.694797723115 | 0.00862939396697 |

## Proxy Quantiles

| Proxy | Quantile | Value |
| --- | ---: | ---: |
| `PV_proxy` | q0 | 0 |
| `PV_proxy` | q0.1 | 0 |
| `PV_proxy` | q0.25 | 0 |
| `PV_proxy` | q0.5 | 0.0078222534332 |
| `PV_proxy` | q0.75 | 0.348855922284 |
| `PV_proxy` | q0.8 | 0.451915574282 |
| `PV_proxy` | q0.9 | 0.65986852372 |
| `PV_proxy` | q0.99 | 0.973860799 |
| `PV_proxy` | q1 | 1 |
| `Wind_proxy` | q0 | 0 |
| `Wind_proxy` | q0.1 | 0 |
| `Wind_proxy` | q0.25 | 0 |
| `Wind_proxy` | q0.5 | 0 |
| `Wind_proxy` | q0.75 | 0 |
| `Wind_proxy` | q0.8 | 0.00145790703925 |
| `Wind_proxy` | q0.9 | 0.0209800026771 |
| `Wind_proxy` | q0.99 | 0.150168756602 |
| `Wind_proxy` | q1 | 0.694797723115 |

## P_net Statistics by Gamma

| Gamma | Mean | Std | Min | Negative ratio | Ramp 99% |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0 | 109.547569635 | 133.777518832 | 0 | 0 | 234.8328 |
| 0.2 | 100.322151084 | 139.409835369 | -42.9150223781 | 0.25573630137 | 235.1888 |
| 0.4 | 91.0967325337 | 145.988286531 | -97.0700447561 | 0.315553652968 | 235.72 |
| 0.6 | 81.8713139832 | 153.391190638 | -151.225067134 | 0.343550228311 | 235.776121529 |
| 0.8 | 72.6458954327 | 161.505216264 | -205.380089512 | 0.359902968037 | 235.72 |
| 1.0 | 63.4204768822 | 170.228706009 | -259.53511189 | 0.370804794521 | 235.8192 |

## Acceptance Checks

| Check | Passed |
| --- | --- |
| `row_count_is_35040` | yes |
| `timestamp_is_15min_continuous` | yes |
| `has_no_duplicate_timestamps` | yes |
| `core_missing_rates_are_zero` | yes |
| `pv_proxy_in_unit_interval` | yes |
| `wind_proxy_in_unit_interval` | yes |
