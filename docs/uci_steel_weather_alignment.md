# UCI Steel and Gwangyang Weather Alignment

## Data Sources

Benchmark A uses the UCI Steel Industry Energy Consumption dataset. The dataset
states that records are from Daewoo Steel Co. Ltd in Gwangyang, South Korea.
This repository uses Gwangyang city-level coordinates as a configurable default:

```text
latitude = 34.9407
longitude = 127.6959
timezone = Asia/Seoul
coordinate_quality = city_level_approximation
```

The coordinate is not a verified plant coordinate. It should be replaced only if
a verified plant location becomes available.

## ERA5 Local Weather Design

ERA5 hourly single-level reanalysis is configured as the primary local weather
source. The request is limited to this small bounding box:

```text
north = 35.25
south = 34.65
west = 127.35
east = 128.05
```

The ERA5 date range is inferred from the local UCI Steel CSV date column. If the
timestamp range cannot be parsed safely, the downloader writes a blocker report
and stops.

## Weather Features

The postprocessing layer derives:

- `temperature_c`: 2 m temperature in degrees Celsius.
- `dewpoint_c`: 2 m dew point in degrees Celsius.
- `wind_speed_10m`: 10 m wind speed in m/s.
- `wind_direction_10m_deg`: meteorological wind direction in degrees.
- `relative_humidity_percent`: approximate relative humidity from temperature
  and dew point.
- `precipitation_mm`: total precipitation converted from meters to millimeters.
- `cloud_cover_fraction`: cloud cover clipped to the range `[0, 1]`.
- `solar_radiation_wh_m2`: surface solar radiation converted from J/m2 to Wh/m2.
- Calendar features: hour of day, day of week, month, and weekend flag.

## Alignment Method

The load data are treated as 15-minute local timestamps in `Asia/Seoul`. ERA5
weather is hourly. Alignment uses a left join from each load timestamp to the
most recent weather timestamp with a maximum one-hour forward-fill window. Rows
without valid weather context are flagged rather than filled with artificial
values.

## Commands

```bash
python scripts/check_local_storage.py
python scripts/prepare_local_data_layout.py
python scripts/prepare_benchmark_a_steel.py --paths configs/dataset_paths.local.example.yaml
python scripts/download_era5_gwangyang_weather.py --dry-run
python scripts/download_era5_gwangyang_weather.py
python scripts/prepare_benchmark_a_with_weather.py
python scripts/profile_uci_weather_alignment.py
```
