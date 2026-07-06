"""Feature engineering helpers for ERA5 hourly single-level weather data."""

from __future__ import annotations

import numpy as np
import pandas as pd


def kelvin_to_celsius(values: pd.Series) -> pd.Series:
    """Convert temperatures from kelvin to degrees Celsius."""
    return values.astype(float) - 273.15


def compute_wind_speed(u_component: pd.Series, v_component: pd.Series) -> pd.Series:
    """Compute 10 m wind speed in m/s from eastward and northward components."""
    return np.sqrt(u_component.astype(float) ** 2 + v_component.astype(float) ** 2)


def compute_wind_direction_deg(u_component: pd.Series, v_component: pd.Series) -> pd.Series:
    """Compute meteorological wind direction in degrees from u/v components."""
    radians = np.arctan2(v_component.astype(float), u_component.astype(float))
    return (270.0 - np.degrees(radians)) % 360.0


def compute_relative_humidity_percent(
    temperature_c: pd.Series,
    dewpoint_c: pd.Series,
) -> pd.Series:
    """Approximate relative humidity from air temperature and dew point in Celsius."""
    temp = temperature_c.astype(float)
    dew = dewpoint_c.astype(float)
    saturation_vapor_pressure = 6.112 * np.exp((17.67 * temp) / (temp + 243.5))
    actual_vapor_pressure = 6.112 * np.exp((17.67 * dew) / (dew + 243.5))
    return (100.0 * actual_vapor_pressure / saturation_vapor_pressure).clip(0, 100)


def precipitation_m_to_mm(values: pd.Series) -> pd.Series:
    """Convert ERA5 total precipitation from meters to millimeters."""
    return values.astype(float) * 1000.0


def normalize_cloud_cover(values: pd.Series) -> pd.Series:
    """Normalize cloud cover to a fraction in [0, 1]."""
    numeric = values.astype(float)
    if numeric.max(skipna=True) > 1.0:
        numeric = numeric / 100.0
    return numeric.clip(0, 1)


def surface_solar_radiation_to_wh_m2(values: pd.Series) -> pd.Series:
    """Convert ERA5 accumulated surface solar radiation from J/m2 to Wh/m2."""
    return values.astype(float) / 3600.0


def add_era5_derived_features(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Add documented weather features to an ERA5 dataframe."""
    result = dataframe.copy()
    t2m = _first_existing(result, ["2m_temperature", "t2m"])
    d2m = _first_existing(result, ["2m_dewpoint_temperature", "d2m"])
    u10 = _first_existing(result, ["10m_u_component_of_wind", "u10"])
    v10 = _first_existing(result, ["10m_v_component_of_wind", "v10"])
    total_precipitation = _first_existing(result, ["total_precipitation", "tp"])
    total_cloud_cover = _first_existing(result, ["total_cloud_cover", "tcc"])
    solar_radiation = _first_existing(result, ["surface_solar_radiation_downwards", "ssrd"])

    if t2m is not None:
        result["temperature_c"] = kelvin_to_celsius(result[t2m])
    if d2m is not None:
        result["dewpoint_c"] = kelvin_to_celsius(result[d2m])
    if u10 is not None and v10 is not None:
        result["wind_speed_10m"] = compute_wind_speed(result[u10], result[v10])
        result["wind_direction_10m_deg"] = compute_wind_direction_deg(result[u10], result[v10])
    if "temperature_c" in result and "dewpoint_c" in result:
        result["relative_humidity_percent"] = compute_relative_humidity_percent(
            result["temperature_c"],
            result["dewpoint_c"],
        )
    if total_precipitation is not None:
        result["precipitation_mm"] = precipitation_m_to_mm(result[total_precipitation])
    if total_cloud_cover is not None:
        result["cloud_cover_fraction"] = normalize_cloud_cover(result[total_cloud_cover])
    if solar_radiation is not None:
        result["solar_radiation_wh_m2"] = surface_solar_radiation_to_wh_m2(
            result[solar_radiation],
        )

    timestamp_col = _first_existing(result, ["timestamp", "time", "valid_time"])
    if timestamp_col is not None:
        timestamps = pd.to_datetime(result[timestamp_col], errors="coerce", format="mixed")
        result["hour_of_day"] = timestamps.dt.hour
        result["day_of_week"] = timestamps.dt.dayofweek
        result["month"] = timestamps.dt.month
        result["is_weekend"] = timestamps.dt.dayofweek >= 5
    return result


def _first_existing(dataframe: pd.DataFrame, columns: list[str]) -> str | None:
    for column in columns:
        if column in dataframe.columns:
            return column
    return None
