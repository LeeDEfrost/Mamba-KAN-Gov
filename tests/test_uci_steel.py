from __future__ import annotations

import pandas as pd

from steelpark_data_quality.sources.uci_steel import normalize_uci_steel_csv


def test_uci_normalization_on_tiny_synthetic_csv(tmp_path):
    csv_path = tmp_path / "Steel_industry_data.csv"
    dataframe = pd.DataFrame(
        {
            "date": ["01/01/2018 00:00", "13/01/2018 00:15"],
            "Usage_kWh": [10.0, 11.5],
            "Lagging_Current_Reactive.Power_kVarh": [1.0, 1.2],
            "Load_Type": ["Light_Load", "Maximum_Load"],
        }
    )
    dataframe.to_csv(csv_path, index=False)

    parquet_path = normalize_uci_steel_csv(csv_path, tmp_path / "interim")
    normalized = pd.read_parquet(parquet_path)

    assert parquet_path.exists()
    assert normalized["dataset_id"].tolist() == ["uci_steel", "uci_steel"]
    assert "timestamp" in normalized.columns
    assert "usage_kwh" in normalized.columns
    assert normalized["timestamp"].notna().all()
