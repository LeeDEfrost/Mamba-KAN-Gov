"""Missing-mask generation for MKD-Gov reconstruction evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from steelpark_data_quality.mkd_gov.anomaly_injection import RANDOM_SEED
from steelpark_data_quality.mkd_gov.features import TIMESTAMP_COLUMN

MASK_VARIABLES = (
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
RANDOM_MISSING_RATES = (0.05, 0.10, 0.20, 0.40)
BLOCK_LENGTHS = (4, 24, 96, 288)
SENSOR_FAILURE_VARIABLES = (
    "P_kW",
    "PF",
    "CO2",
    "temperature_c",
    "solar_radiation_wh_m2",
    "wind_speed_10m",
)


@dataclass(frozen=True)
class MissingMaskResult:
    """Generated masks and metadata."""

    masks: dict[str, np.ndarray]
    metadata: pd.DataFrame
    variables: tuple[str, ...]
    timestamps: pd.Series
    summary: dict[str, Any]


def build_missing_masks(
    test_frame: pd.DataFrame,
    injection_labels: pd.DataFrame,
    *,
    seed: int = RANDOM_SEED,
) -> MissingMaskResult:
    """Build raw and oracle-repair missing masks for the MKD-Gov test split."""
    timestamps = pd.to_datetime(test_frame[TIMESTAMP_COLUMN], errors="coerce", format="mixed")
    n_test = len(test_frame)
    n_variables = len(MASK_VARIABLES)
    rng = np.random.default_rng(seed)
    masks: dict[str, np.ndarray] = {}
    metadata_rows: list[dict[str, Any]] = []

    for rate in RANDOM_MISSING_RATES:
        mask_id = f"random_p{int(rate * 100):02d}"
        mask = np.zeros((n_test, n_variables), dtype=np.uint8)
        missing_cells = int(round(rate * n_test * n_variables))
        flat_indices = rng.choice(n_test * n_variables, size=missing_cells, replace=False)
        mask.reshape(-1)[flat_indices] = 1
        _add_mask(mask_id, mask, "random", rate, None, None, masks, metadata_rows)

    for length in BLOCK_LENGTHS:
        mask_id = f"block_len_{length}"
        mask = np.zeros((n_test, n_variables), dtype=np.uint8)
        for variable_index in range(n_variables):
            start = int(rng.integers(0, n_test - length + 1))
            mask[start : start + length, variable_index] = 1
        _add_mask(mask_id, mask, "block", None, length, None, masks, metadata_rows)

    for variable in SENSOR_FAILURE_VARIABLES:
        mask_id = f"sensor_failure_{variable}"
        mask = np.zeros((n_test, n_variables), dtype=np.uint8)
        variable_index = MASK_VARIABLES.index(variable)
        mask[:, variable_index] = 1
        _add_mask(mask_id, mask, "sensor_failure", None, n_test, variable, masks, metadata_rows)

    true_anomaly_mask = _build_true_anomaly_mask(timestamps, injection_labels)
    raw_mask_ids = list(masks)
    for raw_mask_id in raw_mask_ids:
        mask_id = f"oracle_repair_{raw_mask_id}"
        mask = np.maximum(masks[raw_mask_id], true_anomaly_mask).astype(np.uint8)
        _add_mask(
            mask_id,
            mask,
            "oracle_repair",
            None,
            None,
            None,
            masks,
            metadata_rows,
            raw_mask_id=raw_mask_id,
        )

    metadata = pd.DataFrame(metadata_rows)
    summary = summarize_missing_masks(masks, metadata, n_test=n_test, n_variables=n_variables)
    return MissingMaskResult(
        masks=masks,
        metadata=metadata,
        variables=MASK_VARIABLES,
        timestamps=timestamps,
        summary=summary,
    )


def write_missing_masks_npz(path: str | Path, result: MissingMaskResult) -> None:
    """Write masks and their axis labels to a compressed NPZ file."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        mask_id: mask.astype(np.uint8)
        for mask_id, mask in result.masks.items()
    }
    payload["variables"] = np.array(result.variables, dtype=object)
    payload["timestamps"] = np.array([timestamp.isoformat() for timestamp in result.timestamps])
    np.savez_compressed(output_path, **payload)


def summarize_missing_masks(
    masks: dict[str, np.ndarray],
    metadata: pd.DataFrame,
    *,
    n_test: int,
    n_variables: int,
) -> dict[str, Any]:
    """Summarize missing-mask acceptance checks."""
    expected_shape = (n_test, n_variables)
    shapes = {mask_id: tuple(mask.shape) for mask_id, mask in masks.items()}
    random_rows = metadata[metadata["mask_type"] == "random"]
    tolerance = 1.0 / float(n_test * n_variables)
    rates_within_tolerance = bool(
        (
            random_rows["actual_missing_rate"] - random_rows["configured_missing_rate"]
        ).abs().le(tolerance + 1e-12).all(),
    )
    return {
        "mask_count": int(len(masks)),
        "expected_shape": expected_shape,
        "shapes": shapes,
        "mask_variables": list(MASK_VARIABLES),
        "mask_convention": "M=1 means missing_or_repair, M=0 means observed",
        "checks": {
            "each_missing_mask_has_correct_shape": all(
                shape == expected_shape for shape in shapes.values()
            ),
            "actual_missing_rate_matches_configured_rate_within_tolerance": (
                rates_within_tolerance
            ),
            "mask_convention_is_one_for_missing_or_repair": _all_masks_binary(masks),
        },
    }


def _build_true_anomaly_mask(
    timestamps: pd.Series,
    injection_labels: pd.DataFrame,
) -> np.ndarray:
    timestamp_to_row = {timestamp: row for row, timestamp in enumerate(timestamps)}
    variable_to_col = {variable: col for col, variable in enumerate(MASK_VARIABLES)}
    mask = np.zeros((len(timestamps), len(MASK_VARIABLES)), dtype=np.uint8)
    labels = injection_labels.loc[injection_labels["is_anomaly"]]
    for label in labels.to_dict("records"):
        variable = label["target_variable"]
        if variable not in variable_to_col:
            continue
        row = timestamp_to_row.get(label["timestamp"])
        if row is None:
            continue
        mask[row, variable_to_col[variable]] = 1
    return mask


def _add_mask(
    mask_id: str,
    mask: np.ndarray,
    mask_type: str,
    configured_missing_rate: float | None,
    block_length: int | None,
    target_variable: str | None,
    masks: dict[str, np.ndarray],
    metadata_rows: list[dict[str, Any]],
    *,
    raw_mask_id: str = "",
) -> None:
    masks[mask_id] = mask
    metadata_rows.append(
        {
            "mask_id": mask_id,
            "mask_type": mask_type,
            "raw_mask_id": raw_mask_id,
            "configured_missing_rate": configured_missing_rate,
            "actual_missing_rate": float(mask.mean()),
            "block_length": block_length,
            "target_variable": target_variable or "",
            "n_missing_cells": int(mask.sum()),
            "mask_convention": "M=1 missing_or_repair; M=0 observed",
        },
    )


def _all_masks_binary(masks: dict[str, np.ndarray]) -> bool:
    return all(np.isin(mask, [0, 1]).all() and mask.sum() > 0 for mask in masks.values())
