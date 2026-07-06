from __future__ import annotations

import importlib.util

import pytest

from steelpark_data_quality.weather.era5_config import (
    DateRangeInferenceError,
    build_era5_request,
    infer_uci_date_range,
    load_era5_config,
)
from steelpark_data_quality.weather.era5_downloader import cdsapi_status


def test_era5_config_validation_and_request_building(tmp_path):
    config = load_era5_config()
    csv_path = tmp_path / "uci.csv"
    csv_path.write_text(
        "date,Usage_kWh\n13/01/2018 00:00,1.0\n14/01/2018 00:00,2.0\n",
        encoding="utf-8",
    )

    date_range = infer_uci_date_range(csv_path, "date")
    request = build_era5_request(config, date_range)

    assert config.dataset_id == "era5_gwangyang"
    assert request["dataset"] == "reanalysis-era5-single-levels"
    assert "2m_temperature" in request["request"]["variable"]
    assert request["request"]["area"] == [35.25, 127.35, 34.65, 128.05]


def test_uci_date_range_inference_from_tiny_csv(tmp_path):
    csv_path = tmp_path / "uci.csv"
    csv_path.write_text(
        "date,Usage_kWh\n13/01/2018 00:00,1.0\n14/01/2018 00:00,2.0\n",
        encoding="utf-8",
    )

    date_range = infer_uci_date_range(csv_path, "date")

    assert date_range.start.day == 13
    assert date_range.end.day == 14
    assert date_range.years == ["2018"]


def test_ambiguous_uci_date_range_fails(tmp_path):
    csv_path = tmp_path / "ambiguous.csv"
    csv_path.write_text(
        "date,Usage_kWh\n01/03/2018 00:00,1.0\n02/04/2018 00:00,2.0\n",
        encoding="utf-8",
    )

    with pytest.raises(DateRangeInferenceError):
        infer_uci_date_range(csv_path, "date")


def test_missing_cdsapi_is_reported_gracefully(monkeypatch):
    original_find_spec = importlib.util.find_spec

    def fake_find_spec(name: str, package: str | None = None):
        if name == "cdsapi":
            return None
        return original_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)

    status = cdsapi_status()

    assert status["available"] is False
    assert "pip install cdsapi" in str(status["message"])
