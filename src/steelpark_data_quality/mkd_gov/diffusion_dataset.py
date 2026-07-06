"""Dataset utilities for MKD-Gov diffusion-only imputation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from steelpark_data_quality.config import CONFIG_DIR, load_yaml
from steelpark_data_quality.mkd_gov.features import TIMESTAMP_COLUMN, make_mkd_split_masks

DEFAULT_CONFIG_PATH = CONFIG_DIR / "mkd_gov_diffusion.yaml"
TARGET_VARIABLES = (
    "P_kW",
    "Q_eff_kVar",
    "PF",
    "CO2",
    "temperature_c",
    "solar_radiation_wh_m2",
    "wind_speed_10m",
    "PV_proxy",
    "Wind_proxy",
)
LOAD_TYPE_CATEGORIES = ("Light_Load", "Medium_Load", "Maximum_Load")
WEEKSTATUS_CATEGORIES = ("Weekday", "Weekend")
SOLAR_COLUMN = "solar_radiation_wh_m2"
WIND_COLUMN = "wind_speed_10m"
PV_PROXY_COLUMN = "PV_proxy"
WIND_PROXY_COLUMN = "Wind_proxy"
P_COLUMN = "P_kW"


@dataclass(frozen=True)
class DiffusionScaler:
    """Train-only column standardizer."""

    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, values: np.ndarray) -> DiffusionScaler:
        mean = values.mean(axis=0)
        scale = values.std(axis=0)
        scale = np.where(scale < 1e-8, 1.0, scale)
        return cls(mean=mean.astype(np.float32), scale=scale.astype(np.float32))

    def transform(self, values: np.ndarray) -> np.ndarray:
        return ((values - self.mean) / self.scale).astype(np.float32)

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        return (values * self.scale + self.mean).astype(np.float32)

    def to_payload(self) -> dict[str, list[float]]:
        return {
            "mean": self.mean.astype(float).tolist(),
            "scale": self.scale.astype(float).tolist(),
        }

    @classmethod
    def from_payload(cls, payload: dict[str, list[float]]) -> DiffusionScaler:
        return cls(
            mean=np.asarray(payload["mean"], dtype=np.float32),
            scale=np.asarray(payload["scale"], dtype=np.float32),
        )


@dataclass(frozen=True)
class DiffusionPreparedData:
    """Prepared arrays and metadata for diffusion-only imputation."""

    frame: pd.DataFrame
    train_frame: pd.DataFrame
    validation_frame: pd.DataFrame
    test_frame: pd.DataFrame
    scaler: DiffusionScaler
    target_variables: tuple[str, ...]
    context_columns: tuple[str, ...]
    train_values: np.ndarray
    validation_values: np.ndarray
    test_values: np.ndarray
    train_context: np.ndarray
    validation_context: np.ndarray
    test_context: np.ndarray
    summary: dict[str, Any]


@dataclass(frozen=True)
class MissingMaskBundle:
    """Loaded Step-2 missing masks."""

    masks: dict[str, np.ndarray]
    variables: tuple[str, ...]
    timestamps: pd.Series
    metadata: pd.DataFrame


@dataclass(frozen=True)
class EvalWindow:
    """One padded evaluation window with a valid prefix length."""

    start: int
    end: int
    valid_length: int
    values: np.ndarray
    context: np.ndarray
    raw_mask: np.ndarray
    effective_mask: np.ndarray


class DiffusionWindowDataset(Dataset):
    """Self-supervised clean-window dataset for diffusion training."""

    def __init__(
        self,
        values: np.ndarray,
        context: np.ndarray,
        *,
        window_length: int,
        stride: int,
        seed: int,
    ) -> None:
        self.values = values.astype(np.float32)
        self.context = context.astype(np.float32)
        self.window_length = int(window_length)
        self.stride = int(stride)
        self.seed = int(seed)
        rows = len(values) - self.window_length + 1
        if rows <= 0:
            msg = "Not enough rows for configured diffusion window length."
            raise ValueError(msg)
        self.starts = np.arange(0, rows, self.stride, dtype=int)

    def __len__(self) -> int:
        return int(len(self.starts))

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        start = int(self.starts[index])
        end = start + self.window_length
        x0 = self.values[start:end]
        context = self.context[start:end]
        raw_mask = make_self_supervised_mask(
            self.window_length,
            x0.shape[1],
            seed=self.seed + index,
        )
        effective_mask = enforce_derived_condition_mask(raw_mask)
        x_observed = mask_observed_values(x0, effective_mask)
        return {
            "x0": torch.from_numpy(x0.astype(np.float32)),
            "x_observed": torch.from_numpy(x_observed.astype(np.float32)),
            "raw_mask": torch.from_numpy(raw_mask.astype(np.float32)),
            "effective_mask": torch.from_numpy(effective_mask.astype(np.float32)),
            "context": torch.from_numpy(context.astype(np.float32)),
        }


def load_diffusion_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load the MKD-Gov diffusion-only configuration."""
    return load_yaml(path)


def prepare_diffusion_data(
    features: pd.DataFrame,
    config: dict[str, Any],
) -> DiffusionPreparedData:
    """Prepare clean split arrays for diffusion-only training and evaluation."""
    target_variables = tuple(config["data"]["target_variables"])
    if target_variables != TARGET_VARIABLES:
        msg = "Step 6 target variable order must match the fixed MKD-Gov mask order."
        raise ValueError(msg)
    if any(column.startswith("P_net_gamma_") for column in target_variables):
        msg = "Diffusion-only target variables must not include P_net_gamma_* columns."
        raise ValueError(msg)
    missing = [column for column in target_variables if column not in features.columns]
    if missing:
        msg = "Missing diffusion target columns: " + ", ".join(missing)
        raise ValueError(msg)

    frame = add_diffusion_context(features)
    split_masks = make_mkd_split_masks(frame[TIMESTAMP_COLUMN])
    train_frame = frame.loc[split_masks.train].reset_index(drop=True)
    validation_frame = frame.loc[split_masks.validation].reset_index(drop=True)
    test_frame = frame.loc[split_masks.test].reset_index(drop=True)
    scaler = DiffusionScaler.fit(train_frame.loc[:, target_variables].to_numpy(dtype=np.float32))
    context_columns = diffusion_context_columns()
    prepared = DiffusionPreparedData(
        frame=frame,
        train_frame=train_frame,
        validation_frame=validation_frame,
        test_frame=test_frame,
        scaler=scaler,
        target_variables=target_variables,
        context_columns=context_columns,
        train_values=scaler.transform(train_frame.loc[:, target_variables].to_numpy(dtype=np.float32)),
        validation_values=scaler.transform(
            validation_frame.loc[:, target_variables].to_numpy(dtype=np.float32),
        ),
        test_values=scaler.transform(test_frame.loc[:, target_variables].to_numpy(dtype=np.float32)),
        train_context=train_frame.loc[:, context_columns].to_numpy(dtype=np.float32),
        validation_context=validation_frame.loc[:, context_columns].to_numpy(dtype=np.float32),
        test_context=test_frame.loc[:, context_columns].to_numpy(dtype=np.float32),
        summary={
            "target_variables": list(target_variables),
            "context_columns": list(context_columns),
            "train_rows": int(train_frame.shape[0]),
            "validation_rows": int(validation_frame.shape[0]),
            "test_rows": int(test_frame.shape[0]),
            "scaler_fit_split": "train",
            "p_net_columns_used": [],
        },
    )
    return prepared


def add_diffusion_context(frame: pd.DataFrame) -> pd.DataFrame:
    """Add time and categorical context features for diffusion-only conditioning."""
    result = frame.copy()
    result[TIMESTAMP_COLUMN] = pd.to_datetime(
        result[TIMESTAMP_COLUMN],
        errors="coerce",
        format="mixed",
    )
    timestamp = result[TIMESTAMP_COLUMN]
    if "hour_of_day" not in result:
        result["hour_of_day"] = timestamp.dt.hour
    if "month" not in result:
        result["month"] = timestamp.dt.month
    if "day_of_week" not in result:
        result["day_of_week"] = timestamp.dt.dayofweek
    if "is_weekend" not in result:
        result["is_weekend"] = timestamp.dt.dayofweek.isin([5, 6]).astype(int)
    if "WeekStatus" not in result:
        result["WeekStatus"] = np.where(result["is_weekend"].astype(bool), "Weekend", "Weekday")
    hour = result["hour_of_day"].astype(float)
    month = result["month"].astype(float)
    result["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    result["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    result["month_sin"] = np.sin(2.0 * np.pi * (month - 1.0) / 12.0)
    result["month_cos"] = np.cos(2.0 * np.pi * (month - 1.0) / 12.0)
    result["day_of_week_scaled"] = result["day_of_week"].astype(float) / 6.0
    for category in LOAD_TYPE_CATEGORIES:
        result[f"Load_Type__{category}"] = (result["Load_Type"] == category).astype(float)
    for category in WEEKSTATUS_CATEGORIES:
        result[f"WeekStatus__{category}"] = (result["WeekStatus"] == category).astype(float)
    return result.sort_values(TIMESTAMP_COLUMN).reset_index(drop=True)


def diffusion_context_columns() -> tuple[str, ...]:
    """Return diffusion-only context columns."""
    return (
        "hour_sin",
        "hour_cos",
        "month_sin",
        "month_cos",
        "day_of_week_scaled",
        *[f"Load_Type__{value}" for value in LOAD_TYPE_CATEGORIES],
        *[f"WeekStatus__{value}" for value in WEEKSTATUS_CATEGORIES],
    )


def make_self_supervised_mask(
    length: int,
    n_variables: int,
    *,
    seed: int,
) -> np.ndarray:
    """Generate one train-time self-supervised raw missing mask."""
    rng = np.random.default_rng(seed)
    mask = np.zeros((int(length), int(n_variables)), dtype=np.uint8)
    mode = int(rng.integers(0, 3))
    if mode == 0:
        rate = float(rng.choice([0.05, 0.10, 0.20, 0.40]))
        count = max(1, int(round(rate * length * n_variables)))
        flat = rng.choice(length * n_variables, size=count, replace=False)
        mask.reshape(-1)[flat] = 1
    elif mode == 1:
        block = min(int(rng.choice([4, 24, 96, 288])), int(length))
        variable = int(rng.integers(0, n_variables))
        start = int(rng.integers(0, length - block + 1))
        mask[start : start + block, variable] = 1
    else:
        variable = int(rng.integers(0, n_variables))
        mask[:, variable] = 1
    return mask


def enforce_derived_condition_mask(mask: np.ndarray) -> np.ndarray:
    """Apply derived-feature leakage rules to an observed-condition mask."""
    effective = np.asarray(mask, dtype=np.uint8).copy()
    index = {variable: pos for pos, variable in enumerate(TARGET_VARIABLES)}
    effective[:, index[PV_PROXY_COLUMN]] = np.maximum(
        effective[:, index[PV_PROXY_COLUMN]],
        effective[:, index[SOLAR_COLUMN]],
    )
    effective[:, index[WIND_PROXY_COLUMN]] = np.maximum(
        effective[:, index[WIND_PROXY_COLUMN]],
        effective[:, index[WIND_COLUMN]],
    )
    return effective.astype(np.uint8)


def mask_observed_values(values: np.ndarray, effective_mask: np.ndarray) -> np.ndarray:
    """Zero masked cells in standardized observed inputs."""
    return np.where(np.asarray(effective_mask, dtype=bool), 0.0, values).astype(np.float32)


def load_missing_mask_bundle(
    masks_path: str | Path,
    metadata_path: str | Path,
) -> MissingMaskBundle:
    """Load Step-2 masks, timestamps, and metadata."""
    loaded = np.load(masks_path, allow_pickle=True)
    variables = tuple(str(value) for value in loaded["variables"].tolist())
    if variables != TARGET_VARIABLES:
        msg = "Missing-mask variable order does not match Step 6 target variable order."
        raise ValueError(msg)
    masks = {
        key: loaded[key].astype(np.uint8)
        for key in loaded.files
        if key not in {"variables", "timestamps"}
    }
    timestamps = pd.Series(pd.to_datetime(loaded["timestamps"], errors="coerce", format="mixed"))
    metadata = pd.read_parquet(metadata_path)
    return MissingMaskBundle(
        masks=masks,
        variables=variables,
        timestamps=timestamps,
        metadata=metadata,
    )


def validate_mask_bundle(
    bundle: MissingMaskBundle,
    test_frame: pd.DataFrame,
) -> dict[str, bool]:
    """Validate mask convention, shape, and timestamp alignment."""
    expected_shape = (len(test_frame), len(TARGET_VARIABLES))
    test_timestamps = pd.to_datetime(test_frame[TIMESTAMP_COLUMN], errors="coerce", format="mixed")
    return {
        "mask_convention_is_one_for_reconstruction": all(
            np.isin(mask, [0, 1]).all() and mask.sum() > 0 for mask in bundle.masks.values()
        ),
        "mask_shapes_match_test_target_matrix": all(
            tuple(mask.shape) == expected_shape for mask in bundle.masks.values()
        ),
        "mask_timestamps_align_with_test_split": bundle.timestamps.reset_index(drop=True).equals(
            test_timestamps.reset_index(drop=True),
        ),
    }


def normalize_mask_type(mask_id: str, metadata: pd.Series | dict[str, Any]) -> str:
    """Normalize Step-2 mask IDs into report-facing mask type labels."""
    if mask_id.startswith("oracle_repair_"):
        raw = mask_id.removeprefix("oracle_repair_")
        return f"oracle_repair_{normalize_mask_type(raw, metadata)}"
    if mask_id.startswith("random_p"):
        return f"random_{int(mask_id[-2:])}"
    if mask_id.startswith("block_len_"):
        return f"block_{mask_id.removeprefix('block_len_')}"
    if mask_id == "sensor_failure_temperature_c":
        return "sensor_failure_temperature"
    if mask_id == "sensor_failure_solar_radiation_wh_m2":
        return "sensor_failure_solar"
    if mask_id == "sensor_failure_wind_speed_10m":
        return "sensor_failure_wind"
    if mask_id.startswith("sensor_failure_"):
        return mask_id
    raw_mask_id = str(metadata.get("raw_mask_id", "")) if hasattr(metadata, "get") else ""
    if raw_mask_id:
        return f"oracle_repair_{normalize_mask_type(raw_mask_id, {})}"
    return mask_id


def build_eval_windows(
    values: np.ndarray,
    context: np.ndarray,
    raw_mask: np.ndarray,
    *,
    window_length: int,
) -> list[EvalWindow]:
    """Build non-overlapping padded test windows covering every timestamp once."""
    windows: list[EvalWindow] = []
    n_rows = int(values.shape[0])
    for start in range(0, n_rows, int(window_length)):
        end = min(start + int(window_length), n_rows)
        valid_length = end - start
        pad = int(window_length) - valid_length
        value_window = values[start:end]
        context_window = context[start:end]
        raw_window = raw_mask[start:end]
        if pad > 0:
            value_window = np.vstack([value_window, np.repeat(value_window[-1:], pad, axis=0)])
            context_window = np.vstack(
                [context_window, np.repeat(context_window[-1:], pad, axis=0)],
            )
            raw_window = np.vstack(
                [raw_window, np.repeat(np.zeros_like(raw_window[-1:]), pad, axis=0)],
            )
        effective = enforce_derived_condition_mask(raw_window)
        windows.append(
            EvalWindow(
                start=start,
                end=end,
                valid_length=valid_length,
                values=value_window.astype(np.float32),
                context=context_window.astype(np.float32),
                raw_mask=raw_window.astype(np.uint8),
                effective_mask=effective.astype(np.uint8),
            ),
        )
    return windows
