from __future__ import annotations

import pandas as pd

from steelpark_data_quality.benchmarks.schema_mapping import (
    UNIFIED_LONG_COLUMNS,
    load_all_schema_mappings,
    load_schema_mapping,
    standardize_dataframe,
)
from steelpark_data_quality.config import CONFIG_DIR


def test_loads_all_schema_mappings():
    mappings = load_all_schema_mappings()

    assert set(mappings) == {
        "bdg2",
        "buildingsbench",
        "era5_single_levels",
        "noaa_isd",
        "nrel_solar_power",
        "sdwpf",
        "smart_company_energy",
        "uci_steel",
    }


def test_standardizes_tiny_uci_steel_dataframe_to_long_format():
    mapping = load_schema_mapping(CONFIG_DIR / "schema_mappings" / "uci_steel.yaml")
    dataframe = pd.DataFrame(
        {
            "date": ["2018-01-01 00:00:00", "2018-01-01 00:15:00"],
            "Usage_kWh": [10.0, 12.0],
            "Lagging_Current_Power_Factor": [95.0, 96.0],
            "Load_Type": ["Light_Load", "Maximum_Load"],
        }
    )

    long_format = standardize_dataframe(dataframe, mapping, source_file="synthetic.csv")

    assert list(long_format.columns) == UNIFIED_LONG_COLUMNS
    assert set(long_format["dataset_id"]) == {"uci_steel"}
    assert set(long_format["entity_id"]) == {"daewoo_steel_gwangyang"}
    assert set(long_format["variable"]) == {
        "active_energy",
        "lagging_power_factor",
        "load_type",
    }
    assert len(long_format) == 6

