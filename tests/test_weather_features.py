from __future__ import annotations

import numpy as np
import pandas as pd

from steelpark_data_quality.weather.weather_features import (
    add_era5_derived_features,
    compute_relative_humidity_percent,
    compute_wind_direction_deg,
    compute_wind_speed,
    kelvin_to_celsius,
)


def test_weather_feature_formulas():
    dataframe = pd.DataFrame(
        {
            "timestamp": ["2018-01-01 00:00:00"],
            "2m_temperature": [293.15],
            "2m_dewpoint_temperature": [283.15],
            "10m_u_component_of_wind": [3.0],
            "10m_v_component_of_wind": [4.0],
            "total_precipitation": [0.002],
            "total_cloud_cover": [50.0],
            "surface_solar_radiation_downwards": [3600.0],
        },
    )

    result = add_era5_derived_features(dataframe)

    assert kelvin_to_celsius(pd.Series([273.15])).iloc[0] == 0.0
    assert compute_wind_speed(pd.Series([3.0]), pd.Series([4.0])).iloc[0] == 5.0
    assert np.isclose(result["temperature_c"].iloc[0], 20.0)
    assert np.isclose(result["dewpoint_c"].iloc[0], 10.0)
    assert np.isclose(result["precipitation_mm"].iloc[0], 2.0)
    assert np.isclose(result["cloud_cover_fraction"].iloc[0], 0.5)
    assert np.isclose(result["solar_radiation_wh_m2"].iloc[0], 1.0)
    assert result["hour_of_day"].iloc[0] == 0
    assert bool(result["is_weekend"].iloc[0]) is False


def test_wind_direction_and_relative_humidity():
    direction = compute_wind_direction_deg(pd.Series([0.0]), pd.Series([-1.0])).iloc[0]
    rh = compute_relative_humidity_percent(pd.Series([20.0]), pd.Series([20.0])).iloc[0]

    assert np.isclose(direction, 0.0)
    assert np.isclose(rh, 100.0)
