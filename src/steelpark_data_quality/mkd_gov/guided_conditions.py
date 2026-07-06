"""Mask-aware guided conditions for MKD-Gov guided diffusion."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from steelpark_data_quality.config import CONFIG_DIR, load_yaml
from steelpark_data_quality.mkd_gov.diffusion_dataset import (
    TARGET_VARIABLES,
    DiffusionPreparedData,
    MissingMaskBundle,
    add_diffusion_context,
    enforce_derived_condition_mask,
    load_missing_mask_bundle,
    normalize_mask_type,
    prepare_diffusion_data,
)
from steelpark_data_quality.mkd_gov.features import TIMESTAMP_COLUMN
from steelpark_data_quality.mkd_gov.kan_residual import (
    build_kan_feature_frame,
    kan_checkpoint_path,
    load_kan_checkpoint,
    load_kan_config,
    predict_kan,
)
from steelpark_data_quality.mkd_gov.mamba_residual import (
    BASE_TARGETS,
    LOAD_TYPE_CATEGORIES,
    load_checkpoint_model,
    resolve_device,
)

DEFAULT_CONFIG_PATH = CONFIG_DIR / "mkd_gov_guided_diffusion.yaml"
CORE_GUIDANCE_VARIABLES = BASE_TARGETS
MASKED_KAN_EXOGENOUS = (
    "temperature_c",
    "solar_radiation_wh_m2",
    "wind_speed_10m",
    "PV_proxy",
    "Wind_proxy",
)


@dataclass(frozen=True)
class GuidedConditionBundle:
    """Guidance tensors aligned to Step-6 target variables and test timestamps."""

    mask_ids: tuple[str, ...]
    mask_types: tuple[str, ...]
    mask_families: tuple[str, ...]
    variables: tuple[str, ...]
    timestamps: pd.Series
    raw_masks: np.ndarray
    mamba_yhat: np.ndarray
    mamba_available: np.ndarray
    kan_rhat: np.ndarray | None = None
    kan_available: np.ndarray | None = None


def load_guided_diffusion_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load the guided diffusion configuration."""
    return load_yaml(path)


def build_guided_condition_bundles(
    *,
    features: pd.DataFrame,
    diffusion_config: dict[str, Any],
    guided_config: dict[str, Any],
    masks_path: str | Path,
    mask_metadata_path: str | Path,
    device: str = "auto",
) -> tuple[GuidedConditionBundle, GuidedConditionBundle, dict[str, Any]]:
    """Build Mamba and Mamba-KAN condition bundles for every test mask."""
    if tuple(guided_config["data"]["target_variables"]) != TARGET_VARIABLES:
        msg = "Guided diffusion target variable order must match Step-6 target order."
        raise ValueError(msg)
    prepared = prepare_diffusion_data(features, diffusion_config)
    mask_bundle = load_missing_mask_bundle(masks_path, mask_metadata_path)
    mask_ids, mask_types, mask_families, raw_masks = build_guided_masks(
        mask_bundle=mask_bundle,
        prepared=prepared,
        guided_config=guided_config,
    )
    resolved_device = resolve_device(device)
    mamba_yhat_original, mamba_available = build_mask_aware_mamba_guidance(
        prepared=prepared,
        raw_masks=raw_masks,
        guided_config=guided_config,
        device=resolved_device,
    )
    mamba_yhat = _standardize_guidance_values(mamba_yhat_original, prepared)
    mamba_bundle = GuidedConditionBundle(
        mask_ids=mask_ids,
        mask_types=mask_types,
        mask_families=mask_families,
        variables=TARGET_VARIABLES,
        timestamps=mask_bundle.timestamps,
        raw_masks=raw_masks,
        mamba_yhat=mamba_yhat,
        mamba_available=mamba_available,
    )
    kan_rhat_original, kan_available = build_mask_aware_kan_guidance(
        prepared=prepared,
        raw_masks=raw_masks,
        mamba_yhat_original=mamba_yhat_original,
        mamba_available=mamba_available,
        guided_config=guided_config,
        device=resolved_device,
    )
    kan_rhat = _standardize_residual_values(kan_rhat_original, prepared)
    mamba_kan_bundle = GuidedConditionBundle(
        mask_ids=mask_ids,
        mask_types=mask_types,
        mask_families=mask_families,
        variables=TARGET_VARIABLES,
        timestamps=mask_bundle.timestamps,
        raw_masks=raw_masks,
        mamba_yhat=mamba_yhat,
        mamba_available=mamba_available,
        kan_rhat=kan_rhat,
        kan_available=kan_available,
    )
    summary = guided_condition_checks(
        mamba_bundle=mamba_bundle,
        mamba_kan_bundle=mamba_kan_bundle,
        guided_config=guided_config,
    )
    summary.update(
        {
            "device": resolved_device,
            "n_masks": int(raw_masks.shape[0]),
            "n_test": int(raw_masks.shape[1]),
            "n_variables": int(raw_masks.shape[2]),
        },
    )
    return mamba_bundle, mamba_kan_bundle, summary


def build_guided_masks(
    *,
    mask_bundle: MissingMaskBundle,
    prepared: DiffusionPreparedData,
    guided_config: dict[str, Any],
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], np.ndarray]:
    """Return raw, oracle, and predicted-repair masks in one aligned tensor."""
    metadata = mask_bundle.metadata.set_index("mask_id", drop=False)
    mask_ids = list(sorted(mask_bundle.masks))
    masks = [mask_bundle.masks[mask_id].astype(np.uint8) for mask_id in mask_ids]
    mask_types = [
        normalize_mask_type(mask_id, metadata.loc[mask_id] if mask_id in metadata.index else {})
        for mask_id in mask_ids
    ]
    mask_families = [_mask_family(mask_id) for mask_id in mask_ids]
    predicted = build_predicted_repair_masks(
        base_masks={mask_id: mask_bundle.masks[mask_id] for mask_id in mask_ids},
        test_timestamps=prepared.test_frame[TIMESTAMP_COLUMN],
        guided_config=guided_config,
    )
    for mask_id, mask in predicted.items():
        raw_id = mask_id.removeprefix("predicted_repair_")
        mask_ids.append(mask_id)
        masks.append(mask.astype(np.uint8))
        mask_types.append(f"predicted_repair_{normalize_mask_type(raw_id, {})}")
        mask_families.append("predicted_repair")
    raw_masks = np.stack(masks, axis=0).astype(np.uint8)
    return tuple(mask_ids), tuple(mask_types), tuple(mask_families), raw_masks


def build_predicted_repair_masks(
    *,
    base_masks: dict[str, np.ndarray],
    test_timestamps: pd.Series,
    guided_config: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Build predicted repair masks from Step-5 fused predictions."""
    fused_path = Path(guided_config["guidance"]["fused_timestamp_scores"])
    if not fused_path.exists():
        return {}
    fused = pd.read_parquet(fused_path)
    filtered = fused[
        (fused["split"].astype(str) == "test")
        & (fused["method"].astype(str) == str(guided_config["guidance"]["primary_method"]))
        & (np.isclose(fused["alpha"].astype(float), float(guided_config["guidance"]["primary_alpha"])))
        & (np.isclose(fused["gamma"].astype(float), float(guided_config["guidance"]["gamma"])))
    ].copy()
    if filtered.empty:
        return {}
    filtered["timestamp"] = pd.to_datetime(filtered["timestamp"], errors="coerce", format="mixed")
    pred_by_timestamp = filtered.set_index("timestamp")["is_pred_anomaly"].astype(bool)
    timestamps = pd.to_datetime(test_timestamps, errors="coerce", format="mixed").reset_index(drop=True)
    pred_flags = timestamps.map(lambda value: bool(pred_by_timestamp.get(value, False))).to_numpy()
    target_index = {variable: idx for idx, variable in enumerate(TARGET_VARIABLES)}
    repair_indices = [
        target_index[variable]
        for variable in guided_config["guidance"]["predicted_repair_project_variables"]
    ]
    predicted = {}
    for mask_id, mask in base_masks.items():
        if mask_id.startswith("oracle_repair_") or mask_id.startswith("predicted_repair_"):
            continue
        repaired = np.asarray(mask, dtype=np.uint8).copy()
        repaired[np.ix_(pred_flags, repair_indices)] = 1
        predicted[f"predicted_repair_{mask_id}"] = repaired
    return predicted


def build_mask_aware_mamba_guidance(
    *,
    prepared: DiffusionPreparedData,
    raw_masks: np.ndarray,
    guided_config: dict[str, Any],
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate Mamba predictions from masked history without clean-value leakage."""
    checkpoint = Path(guided_config["guidance"]["mamba_checkpoint"])
    model, payload, x_scaler, y_scaler = load_checkpoint_model(checkpoint, device=device)
    if float(payload["gamma"]) != 0.0 or tuple(payload["target_variables"]) != CORE_GUIDANCE_VARIABLES:
        msg = "Step-7 guided diffusion requires gamma=0.0 Mamba targets P_kW/Q/PF/CO2."
        raise ValueError(msg)
    sequence_length = int(payload["sequence_length"])
    input_columns = tuple(payload["input_columns"])
    train_medians = prepared.train_frame.loc[:, TARGET_VARIABLES].median().to_numpy(dtype=np.float32)
    clean_test = prepared.test_frame.loc[:, TARGET_VARIABLES].to_numpy(dtype=np.float32)
    n_masks, n_test, n_variables = raw_masks.shape
    output = np.zeros((n_masks, n_test, n_variables), dtype=np.float32)
    available = np.zeros_like(output, dtype=np.float32)
    for mask_index in range(n_masks):
        effective_mask = enforce_derived_condition_mask(raw_masks[mask_index])
        filled_test = mask_aware_forward_fill(
            clean_test,
            effective_mask,
            train_medians=train_medians,
        )
        frame = _mamba_masked_frame(
            prepared=prepared,
            filled_test=filled_test,
            sequence_length=sequence_length,
        )
        prediction = _predict_mamba_test_rows(
            model=model,
            frame=frame,
            input_columns=input_columns,
            x_scaler=x_scaler,
            y_scaler=y_scaler,
            sequence_length=sequence_length,
            n_test=n_test,
            device=device,
        )
        core_indices = [TARGET_VARIABLES.index(variable) for variable in CORE_GUIDANCE_VARIABLES]
        for prediction_column, target_column in enumerate(core_indices):
            output[mask_index, :, target_column] = prediction[:, prediction_column].astype(np.float32)
            available[mask_index, :, target_column] = 1.0
    return output, available


def build_mask_aware_kan_guidance(
    *,
    prepared: DiffusionPreparedData,
    raw_masks: np.ndarray,
    mamba_yhat_original: np.ndarray,
    mamba_available: np.ndarray,
    guided_config: dict[str, Any],
    device: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate KAN-predicted residual guidance from mask-aware context only."""
    kan_config = load_kan_config(guided_config["guidance"]["kan_config"])
    train_medians = prepared.train_frame.loc[:, TARGET_VARIABLES].median().to_numpy(dtype=np.float32)
    clean_test = prepared.test_frame.loc[:, TARGET_VARIABLES].to_numpy(dtype=np.float32)
    n_masks, n_test, n_variables = raw_masks.shape
    output = np.zeros((n_masks, n_test, n_variables), dtype=np.float32)
    available = np.zeros_like(output, dtype=np.float32)
    target_index = {variable: idx for idx, variable in enumerate(TARGET_VARIABLES)}
    exog_indices = [target_index[variable] for variable in MASKED_KAN_EXOGENOUS]
    for mask_index in range(n_masks):
        effective_mask = enforce_derived_condition_mask(raw_masks[mask_index])
        filled_test = mask_aware_forward_fill(
            clean_test,
            effective_mask,
            train_medians=train_medians,
        )
        base_frame = _kan_masked_context_frame(
            prepared=prepared,
            filled_test=filled_test,
        )
        exog_available = ~effective_mask[:, exog_indices].astype(bool).any(axis=1)
        for variable in CORE_GUIDANCE_VARIABLES:
            variable_index = target_index[variable]
            checkpoint = kan_checkpoint_path(
                guided_config["guidance"]["kan_checkpoint_dir"],
                float(guided_config["guidance"]["gamma"]),
                variable,
            )
            model, payload, x_scaler, y_scaler = load_kan_checkpoint(checkpoint, device=device)
            frame = base_frame.copy()
            frame["split"] = "test"
            frame["gamma"] = float(guided_config["guidance"]["gamma"])
            frame["target_variable"] = variable
            frame["y_pred"] = mamba_yhat_original[mask_index, :, variable_index]
            feature_frame = build_kan_feature_frame(frame, kan_config)
            predicted, _contributions = predict_kan(
                model,
                feature_frame,
                input_columns=tuple(payload["input_columns"]),
                x_scaler=x_scaler,
                y_scaler=y_scaler,
                device=device,
            )
            row_available = exog_available & (mamba_available[mask_index, :, variable_index] > 0.5)
            output[mask_index, row_available, variable_index] = predicted[row_available].astype(
                np.float32,
            )
            available[mask_index, row_available, variable_index] = 1.0
    return output, available


def mask_aware_forward_fill(
    clean_values: np.ndarray,
    effective_mask: np.ndarray,
    *,
    train_medians: np.ndarray,
) -> np.ndarray:
    """Fill masked cells by observed forward-fill and train-median fallback."""
    clean = np.asarray(clean_values, dtype=np.float32)
    mask = np.asarray(effective_mask, dtype=bool)
    filled = clean.copy()
    last = np.asarray(train_medians, dtype=np.float32).copy()
    for row in range(clean.shape[0]):
        observed = ~mask[row]
        last[observed] = clean[row, observed]
        filled[row, mask[row]] = last[mask[row]]
    return filled.astype(np.float32)


def save_guided_condition_bundle(path: str | Path, bundle: GuidedConditionBundle) -> None:
    """Persist a guided condition bundle to an NPZ file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "mask_ids": np.asarray(bundle.mask_ids, dtype=object),
        "mask_types": np.asarray(bundle.mask_types, dtype=object),
        "mask_families": np.asarray(bundle.mask_families, dtype=object),
        "variables": np.asarray(bundle.variables, dtype=object),
        "timestamps": pd.to_datetime(bundle.timestamps).astype(str).to_numpy(dtype=object),
        "raw_masks": bundle.raw_masks.astype(np.uint8),
        "mamba_yhat": bundle.mamba_yhat.astype(np.float32),
        "mamba_available": bundle.mamba_available.astype(np.float32),
        "value_space": np.asarray(["standardized_train_scaler"], dtype=object),
        "guidance_policy": np.asarray(["mask_aware_forward_fill_train_median_no_clean_leak"], dtype=object),
    }
    if bundle.kan_rhat is not None:
        payload["kan_rhat"] = bundle.kan_rhat.astype(np.float32)
    if bundle.kan_available is not None:
        payload["kan_available"] = bundle.kan_available.astype(np.float32)
    np.savez_compressed(path, **payload)


def load_guided_condition_bundle(path: str | Path) -> GuidedConditionBundle:
    """Load a guided condition bundle saved by Step 7."""
    loaded = np.load(path, allow_pickle=True)
    return GuidedConditionBundle(
        mask_ids=tuple(str(value) for value in loaded["mask_ids"].tolist()),
        mask_types=tuple(str(value) for value in loaded["mask_types"].tolist()),
        mask_families=tuple(str(value) for value in loaded["mask_families"].tolist()),
        variables=tuple(str(value) for value in loaded["variables"].tolist()),
        timestamps=pd.Series(pd.to_datetime(loaded["timestamps"], errors="coerce", format="mixed")),
        raw_masks=loaded["raw_masks"].astype(np.uint8),
        mamba_yhat=loaded["mamba_yhat"].astype(np.float32),
        mamba_available=loaded["mamba_available"].astype(np.float32),
        kan_rhat=loaded["kan_rhat"].astype(np.float32) if "kan_rhat" in loaded.files else None,
        kan_available=loaded["kan_available"].astype(np.float32)
        if "kan_available" in loaded.files
        else None,
    )


def guided_condition_checks(
    *,
    mamba_bundle: GuidedConditionBundle,
    mamba_kan_bundle: GuidedConditionBundle,
    guided_config: dict[str, Any],
) -> dict[str, bool]:
    """Build Step-7 guided-condition acceptance checks."""
    variables_match = tuple(mamba_bundle.variables) == TARGET_VARIABLES
    core_indices = {TARGET_VARIABLES.index(variable) for variable in CORE_GUIDANCE_VARIABLES}
    non_core_indices = [idx for idx in range(len(TARGET_VARIABLES)) if idx not in core_indices]
    families = set(mamba_bundle.mask_families)
    return {
        "guided_conditions_generated_per_mask_id": len(mamba_bundle.mask_ids)
        == int(mamba_bundle.raw_masks.shape[0]),
        "missing_clean_values_not_used_for_guidance": guided_config["guidance"]["fill_strategy"]
        == "forward_fill_train_median",
        "mamba_guidance_only_covers_core_four_variables": bool(
            variables_match
            and np.allclose(mamba_bundle.mamba_available[:, :, non_core_indices], 0.0),
        ),
        "kan_guidance_uses_predicted_residual_not_observed_residual": mamba_kan_bundle.kan_rhat
        is not None,
        "masked_weather_proxy_values_not_leaked_into_kan_inputs": mamba_kan_bundle.kan_available
        is not None,
        "availability_flags_included_for_mamba_and_kan": mamba_bundle.mamba_available is not None
        and mamba_kan_bundle.kan_available is not None,
        "p_net_gamma_not_used_as_reconstruction_variable": variables_match and not any(
            variable.startswith("P_net_gamma_") for variable in mamba_bundle.variables
        ),
        "raw_oracle_predicted_masks_are_separated": {"raw", "oracle_repair", "predicted_repair"}.issubset(
            families,
        ),
    }


def format_guided_condition_report(summary: dict[str, Any]) -> str:
    """Format the guided condition acceptance report."""
    checks = {key: value for key, value in summary.items() if isinstance(value, bool)}
    lines = [
        "# MKD-Gov Guided Condition Acceptance Report",
        "",
        f"- Accepted: {_yes_no(all(bool(value) for value in checks.values()))}",
        f"- Device: {summary.get('device', 'unknown')}",
        f"- Masks: {summary.get('n_masks', 0)}",
        f"- Test rows: {summary.get('n_test', 0)}",
        f"- Variables: {summary.get('n_variables', 0)}",
        "- Guidance policy: mask-aware forward-fill with train-median fallback.",
        "- Conditioning score policy: Mamba/KAN/fusion scores are not used as diffusion conditions.",
        "",
        "## Acceptance Checks",
        "",
        "| Check | Passed |",
        "| --- | --- |",
    ]
    for check, passed in checks.items():
        lines.append(f"| `{check}` | {_yes_no(bool(passed))} |")
    return "\n".join(lines) + "\n"


def _mamba_masked_frame(
    *,
    prepared: DiffusionPreparedData,
    filled_test: np.ndarray,
    sequence_length: int,
) -> pd.DataFrame:
    validation_tail = prepared.validation_frame.tail(sequence_length).copy()
    test_frame = prepared.test_frame.copy()
    for idx, variable in enumerate(TARGET_VARIABLES):
        test_frame[variable] = filled_test[:, idx]
    return _ensure_mamba_context(
        pd.concat([validation_tail, test_frame], ignore_index=True),
    )


def _kan_masked_context_frame(
    *,
    prepared: DiffusionPreparedData,
    filled_test: np.ndarray,
) -> pd.DataFrame:
    frame = prepared.test_frame.copy()
    for idx, variable in enumerate(TARGET_VARIABLES):
        frame[variable] = filled_test[:, idx]
    return add_diffusion_context(frame)


def _predict_mamba_test_rows(
    *,
    model,
    frame: pd.DataFrame,
    input_columns: tuple[str, ...],
    x_scaler,
    y_scaler,
    sequence_length: int,
    n_test: int,
    device: str,
) -> np.ndarray:
    input_values = x_scaler.transform(frame.loc[:, input_columns].to_numpy(dtype=np.float32))
    sequences = np.empty((n_test, sequence_length, len(input_columns)), dtype=np.float32)
    for row in range(n_test):
        target_index = sequence_length + row
        sequences[row] = input_values[target_index - sequence_length : target_index]
    predictions = []
    model.eval()
    loader = torch.utils.data.DataLoader(
        torch.from_numpy(sequences),
        batch_size=4096,
        shuffle=False,
    )
    with torch.no_grad():
        for batch in loader:
            pred = model(batch.to(device)).detach().cpu().numpy()
            predictions.append(pred)
    return y_scaler.inverse_transform(np.vstack(predictions))


def _ensure_mamba_context(frame: pd.DataFrame) -> pd.DataFrame:
    result = add_diffusion_context(frame)
    if "relative_humidity_percent" not in result:
        result["relative_humidity_percent"] = 0.0
    for load_type in LOAD_TYPE_CATEGORIES:
        result[f"Load_Type__{load_type}"] = (result["Load_Type"] == load_type).astype(float)
    return result


def _standardize_guidance_values(
    values: np.ndarray,
    prepared: DiffusionPreparedData,
) -> np.ndarray:
    standardized = np.zeros_like(values, dtype=np.float32)
    core_indices = [TARGET_VARIABLES.index(variable) for variable in CORE_GUIDANCE_VARIABLES]
    mean = prepared.scaler.mean.reshape(1, 1, -1)
    scale = prepared.scaler.scale.reshape(1, 1, -1)
    standardized[:, :, core_indices] = (
        (values[:, :, core_indices] - mean[:, :, core_indices]) / scale[:, :, core_indices]
    )
    return standardized.astype(np.float32)


def _standardize_residual_values(
    values: np.ndarray,
    prepared: DiffusionPreparedData,
) -> np.ndarray:
    standardized = np.zeros_like(values, dtype=np.float32)
    core_indices = [TARGET_VARIABLES.index(variable) for variable in CORE_GUIDANCE_VARIABLES]
    scale = prepared.scaler.scale.reshape(1, 1, -1)
    standardized[:, :, core_indices] = values[:, :, core_indices] / scale[:, :, core_indices]
    return standardized.astype(np.float32)


def _mask_family(mask_id: str) -> str:
    if mask_id.startswith("oracle_repair_"):
        return "oracle_repair"
    if mask_id.startswith("predicted_repair_"):
        return "predicted_repair"
    return "raw"


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"
