from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from steelpark_data_quality.mkd_gov.kan_residual import (
    AdditiveSplineKAN,
    build_kan_feature_frame,
    canonical_feature_contributions,
    explain_correct,
    kan_input_columns,
    load_kan_config,
    prepare_kan_training_data,
)


def test_kan_inputs_exclude_current_observed_targets():
    config = load_kan_config()

    columns = kan_input_columns(config)

    assert "mamba_pred_target" in columns
    assert all("_obs" not in column for column in columns)
    assert all("_clean" not in column for column in columns)
    assert all("P_kW" not in column for column in columns if column != "mamba_pred_target")


def test_prepare_kan_training_data_uses_train_residual_only_for_scalers():
    config = load_kan_config()
    bank = _residual_bank()
    baseline = prepare_kan_training_data(bank, config, gamma=0.0, target_variable="P_kW")

    polluted = bank.copy()
    polluted.loc[polluted["split"].isin(["val", "test"]), "residual_clean"] = 1_000_000.0
    shifted = prepare_kan_training_data(polluted, config, gamma=0.0, target_variable="P_kW")

    assert np.allclose(baseline.y_scaler.mean, shifted.y_scaler.mean)
    assert np.allclose(baseline.y_scaler.scale, shifted.y_scaler.scale)


def test_additive_kan_contributions_sum_to_prediction():
    model = AdditiveSplineKAN(
        input_dim=2,
        n_knots=4,
        grid_min=np.array([0.0, 0.0], dtype=np.float32),
        grid_max=np.array([1.0, 1.0], dtype=np.float32),
    )
    with torch.no_grad():
        model.knot_values.copy_(
            torch.tensor(
                [
                    [0.0, 1.0, 2.0, 3.0],
                    [3.0, 2.0, 1.0, 0.0],
                ],
            ),
        )
        model.bias.fill_(0.25)
    x = torch.tensor([[0.5, 0.25]], dtype=torch.float32)

    contributions = model.contributions(x)
    prediction = model(x)

    assert torch.allclose(prediction, contributions.sum(dim=1) + model.bias)


def test_topk_root_cause_matching_collapses_one_hot_features():
    contributions = canonical_feature_contributions(
        ("Load_Type__Light_Load", "PV_proxy", "hour_sin", "hour_cos"),
        np.array([5.0, 2.0, 1.0, 1.0]),
    )
    top_features = [row["feature"] for row in contributions]

    assert top_features[0] == "Load_Type"
    assert explain_correct(top_features, ["Load_Type", "hour_of_day"], k=1)
    assert explain_correct(top_features, ["hour_of_day"], k=3)


def test_kan_feature_frame_adds_required_context_columns():
    config = load_kan_config()
    frame = build_kan_feature_frame(_residual_bank(), config)

    for column in ["hour_sin", "hour_cos", "month_sin", "month_cos", "mamba_pred_target"]:
        assert column in frame.columns


def _residual_bank() -> pd.DataFrame:
    rows = []
    timestamps = pd.date_range("2018-01-01", periods=30, freq="15min", tz="Asia/Seoul")
    splits = ["train"] * 12 + ["val"] * 9 + ["test"] * 9
    for idx, (timestamp, split) in enumerate(zip(timestamps, splits)):
        rows.append(
            {
                "timestamp": timestamp,
                "split": split,
                "gamma": 0.0,
                "target_variable": "P_kW",
                "y_clean": 10.0 + idx,
                "y_obs": 10.0 + idx + (5.0 if split == "test" and idx % 3 == 0 else 0.0),
                "y_pred": 9.5 + idx,
                "residual_clean": 0.5,
                "residual_obs": 5.5 if split == "test" and idx % 3 == 0 else 0.5,
                "Load_Type": ["Light_Load", "Medium_Load", "Maximum_Load"][idx % 3],
                "hour_of_day": timestamp.hour,
                "temperature_c": 20.0,
                "relative_humidity_percent": 60.0,
                "wind_speed_10m": 4.0,
                "solar_radiation_wh_m2": 100.0,
                "PV_proxy": 0.2,
                "Wind_proxy": 0.3,
                "month": timestamp.month,
                "is_weekend": int(timestamp.dayofweek in [5, 6]),
                "WeekStatus": "Weekend" if timestamp.dayofweek in [5, 6] else "Weekday",
            },
        )
    return pd.DataFrame(rows)
