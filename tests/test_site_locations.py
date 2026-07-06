from __future__ import annotations

from steelpark_data_quality.weather.era5_config import load_site_locations


def test_gwangyang_site_location_config_validates():
    sites = load_site_locations()
    site = sites["uci_steel_gwangyang"]

    assert site.city == "Gwangyang"
    assert site.dataset_id == "uci_steel"
    assert site.coordinate_quality == "city_level_approximation"
    assert site.timezone == "Asia/Seoul"
