from __future__ import annotations

import pandas as pd

from steelpark_data_quality.weather.weather_alignment import align_uci_load_with_weather


def test_hourly_weather_aligns_to_15_minute_load_and_flags_gaps():
    load_df = pd.DataFrame(
        {
            "date": [
                "2018-01-01 00:00:00",
                "2018-01-01 00:15:00",
                "2018-01-01 00:45:00",
                "2018-01-01 01:15:00",
                "2018-01-01 02:15:00",
            ],
            "Usage_kWh": [1.0, 2.0, 3.0, 4.0, 5.0],
        },
    )
    weather_df = pd.DataFrame(
        {
            "timestamp": ["2018-01-01 00:00:00", "2018-01-01 02:00:00"],
            "2m_temperature": [273.15, 283.15],
            "2m_dewpoint_temperature": [270.15, 280.15],
            "10m_u_component_of_wind": [0.0, 3.0],
            "10m_v_component_of_wind": [-1.0, 4.0],
            "total_precipitation": [0.0, 0.001],
            "total_cloud_cover": [0.5, 0.2],
            "surface_solar_radiation_downwards": [0.0, 3600.0],
        },
    )
    config = {
        "timezone": "Asia/Seoul",
        "alignment": {
            "weather_resampling_to_15min": "forward_fill_within_1h",
            "max_weather_gap": "3h",
        },
    }

    wide, long_format, report = align_uci_load_with_weather(load_df, weather_df, config)

    assert len(wide) == 5
    assert wide.loc[0, "temperature_c"] == 0.0
    assert wide.loc[2, "weather_gap_minutes"] == 45.0
    assert bool(wide.loc[3, "is_weather_missing"]) is True
    assert bool(wide.loc[4, "is_weather_missing"]) is False
    assert "temperature_c" in set(long_format["variable"])
    assert report["weather_missing_rows"] == 1
