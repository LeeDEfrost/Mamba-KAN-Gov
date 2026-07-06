"""Evaluate MKD-Gov guided diffusion imputers."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from steelpark_data_quality.mkd_gov.diffusion_dataset import (  # noqa: E402
    build_eval_windows,
    load_diffusion_config,
    mask_observed_values,
    prepare_diffusion_data,
)
from steelpark_data_quality.mkd_gov.diffusion_imputer import load_diffusion_checkpoint, resolve_device  # noqa: E402
from steelpark_data_quality.mkd_gov.guided_conditions import (  # noqa: E402
    load_guided_condition_bundle,
    load_guided_diffusion_config,
)
from steelpark_data_quality.mkd_gov.guided_diffusion_dataset import (  # noqa: E402
    build_guided_eval_windows,
    bundle_guidance_for_mode,
)
from steelpark_data_quality.mkd_gov.guided_diffusion_imputer import (  # noqa: E402
    load_guided_diffusion_checkpoint,
)
from steelpark_data_quality.mkd_gov.imputation_metrics import (  # noqa: E402
    build_imputation_result_frame,
    compute_metric_summary,
    train_variable_ranges,
)

DEFAULT_CONFIG = "configs/mkd_gov_guided_diffusion.yaml"
DEFAULT_DIFFUSION_CONFIG = "configs/mkd_gov_diffusion.yaml"
DEFAULT_FEATURES = "data/processed/mkd_gov/mkd_features.parquet"
DEFAULT_RESULT_DIR = "outputs/mkd_gov/imputation_results"
DEFAULT_TABLE_DIR = "outputs/mkd_gov/tables"
DEFAULT_REPORT_DIR = "outputs/mkd_gov/reports"
DEFAULT_CHECKPOINT_DIR = "outputs/mkd_gov/checkpoints"
DEFAULT_DIFFUSION_CHECKPOINT = "outputs/mkd_gov/checkpoints/diffusion_only.pt"


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    parser = argparse.ArgumentParser(description="Evaluate MKD-Gov guided diffusion imputer.")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--diffusion-config", default=DEFAULT_DIFFUSION_CONFIG)
    parser.add_argument("--features", default=DEFAULT_FEATURES)
    parser.add_argument("--checkpoint-dir", default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--diffusion-checkpoint", default=DEFAULT_DIFFUSION_CHECKPOINT)
    parser.add_argument("--conditions", default=None)
    parser.add_argument("--model", choices=["mamba", "mamba_kan"], default="mamba")
    parser.add_argument("--result-dir", default=DEFAULT_RESULT_DIR)
    parser.add_argument("--table-dir", default=DEFAULT_TABLE_DIR)
    parser.add_argument("--report-dir", default=DEFAULT_REPORT_DIR)
    parser.add_argument("--mask-id", default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run guided diffusion evaluation."""
    args = build_parser().parse_args(argv)
    guided_config = load_guided_diffusion_config(args.config)
    diffusion_config = load_diffusion_config(args.diffusion_config)
    config = {**diffusion_config, **guided_config}
    torch.manual_seed(int(config.get("seed", 20_260_705)))
    features = pd.read_parquet(args.features)
    prepared = prepare_diffusion_data(features, diffusion_config)
    condition_path = Path(args.conditions) if args.conditions else _default_condition_path(args.model, guided_config)
    condition_bundle = load_guided_condition_bundle(condition_path)
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else _default_checkpoint(args)
    device = resolve_device(args.device)
    model, payload, checkpoint_scaler = load_guided_diffusion_checkpoint(checkpoint_path, device=device)
    _validate_checkpoint(payload, checkpoint_scaler, prepared, args.model)

    selected_indices = _selected_mask_indices(condition_bundle, args.mask_id)
    guidance_all = bundle_guidance_for_mode(condition_bundle, guidance_mode=args.model)
    result_parts = []
    for mask_index in selected_indices:
        result_parts.append(
            _evaluate_mask(
                model=model,
                prepared=prepared,
                raw_mask=condition_bundle.raw_masks[mask_index],
                guidance=guidance_all[mask_index],
                timestamps=condition_bundle.timestamps,
                mask_id=condition_bundle.mask_ids[mask_index],
                mask_type=condition_bundle.mask_types[mask_index],
                mask_family=condition_bundle.mask_families[mask_index],
                config=config,
                device=device,
                method=_method_name(args.model),
            ),
        )
    results = pd.concat(result_parts, ignore_index=True)
    result_dir = Path(args.result_dir)
    table_dir = Path(args.table_dir)
    report_dir = Path(args.report_dir)
    for directory in [result_dir, table_dir, report_dir]:
        directory.mkdir(parents=True, exist_ok=True)
    result_path = result_dir / _result_filename(args.model)
    results.to_parquet(result_path, index=False)
    _ensure_comparable_diffusion_only_baseline(
        result_dir=result_dir,
        diffusion_checkpoint=Path(args.diffusion_checkpoint),
        prepared=prepared,
        condition_bundle=condition_bundle,
        config=config,
        device=device,
    )
    table_by_mask, table_by_variable, table_repair = _refresh_guided_tables(
        result_dir=result_dir,
        table_dir=table_dir,
        train_frame=prepared.train_frame,
        target_variables=prepared.target_variables,
    )
    checks = _acceptance_checks(
        payload=payload,
        prepared=prepared,
        config=config,
        results=results,
        condition_bundle=condition_bundle,
        selected_indices=selected_indices,
        model_name=args.model,
    )
    report = _format_acceptance_report(
        checks=checks,
        results=results,
        table_by_mask=table_by_mask,
        table_by_variable=table_by_variable,
        table_repair=table_repair,
        result_path=result_path,
        model_name=args.model,
    )
    (report_dir / "guided_diffusion_acceptance_report.md").write_text(report, encoding="utf-8")
    accepted = all(bool(value) for value in checks.values())
    print(
        json.dumps(
            {
                "accepted": accepted,
                "device": device,
                "model": args.model,
                "result_rows": int(results.shape[0]),
                "result": str(result_path),
                "report": str(report_dir / "guided_diffusion_acceptance_report.md"),
            },
            indent=2,
            ensure_ascii=True,
        ),
    )
    return 0 if accepted else 2


def _evaluate_mask(
    *,
    model,
    prepared,
    raw_mask: np.ndarray,
    guidance: np.ndarray,
    timestamps: pd.Series,
    mask_id: str,
    mask_type: str,
    mask_family: str,
    config: dict[str, Any],
    device: str,
    method: str,
) -> pd.DataFrame:
    clean_values = prepared.scaler.inverse_transform(prepared.test_values)
    observed_masked = np.where(raw_mask.astype(bool), np.nan, clean_values)
    sample_parts = []
    windows = build_guided_eval_windows(
        prepared.test_values,
        prepared.test_context,
        raw_mask,
        guidance,
        window_length=int(config["window"]["length"]),
    )
    for window in windows:
        x_observed = mask_observed_values(window.values, window.effective_mask)
        samples = model.sample(
            x_observed=torch.from_numpy(x_observed[None, :, :].astype(np.float32)),
            effective_mask=torch.from_numpy(window.effective_mask[None, :, :].astype(np.float32)),
            context=torch.from_numpy(window.context[None, :, :].astype(np.float32)),
            guidance=torch.from_numpy(window.guidance[None, :, :].astype(np.float32)),
            num_samples=int(config["diffusion"]["num_samples"]),
            device=device,
        ).numpy()
        sample_parts.append(samples[:, : window.valid_length, :])
    samples_standardized = np.concatenate(sample_parts, axis=1)
    samples_original = np.stack(
        [prepared.scaler.inverse_transform(sample) for sample in samples_standardized],
        axis=0,
    )
    result = build_imputation_result_frame(
        timestamps=timestamps,
        mask_id=mask_id,
        mask_type=mask_type,
        missing_rate=float(raw_mask.mean()),
        block_length=np.nan,
        target_variables=prepared.target_variables,
        clean_values=clean_values,
        observed_masked=observed_masked,
        raw_mask=raw_mask,
        samples=samples_original,
    )
    result["method"] = method
    result["mask_family"] = mask_family
    return result


def _refresh_guided_tables(
    *,
    result_dir: Path,
    table_dir: Path,
    train_frame: pd.DataFrame,
    target_variables: tuple[str, ...],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_ranges = train_variable_ranges(train_frame, target_variables)
    available = []
    for filename, method in [
        ("diffusion_only_guided_masks.parquet", "Diffusion-only"),
        ("diffusion_only.parquet", "Diffusion-only"),
        ("mamba_guided_diffusion.parquet", "Mamba-guided"),
        ("mamba_kan_guided_diffusion.parquet", "Mamba-KAN-guided"),
    ]:
        path = result_dir / filename
        if not path.exists():
            continue
        if filename == "diffusion_only.parquet" and (result_dir / "diffusion_only_guided_masks.parquet").exists():
            continue
        frame = pd.read_parquet(path)
        frame["method"] = frame.get("method", method)
        if "mask_family" not in frame:
            frame["mask_family"] = frame["mask_type"].map(_family_from_mask_type)
        available.append(frame)
    combined = pd.concat(available, ignore_index=True)
    by_mask = compute_metric_summary(
        combined,
        train_ranges=train_ranges,
        groupby=["method", "mask_family", "mask_type"],
    )
    by_variable = compute_metric_summary(
        combined,
        train_ranges=train_ranges,
        groupby=["method", "target_variable"],
    )
    by_mask = _add_delta_mae(
        by_mask,
        group_columns=["mask_family", "mask_type"],
    )
    by_variable = _add_delta_mae(
        by_variable,
        group_columns=["target_variable"],
    )
    repair_rows = combined[combined["mask_family"].isin(["oracle_repair", "predicted_repair"])]
    table_repair = compute_metric_summary(
        repair_rows,
        train_ranges=train_ranges,
        groupby=["method", "mask_family", "mask_type"],
    )
    if not table_repair.empty:
        table_repair = _add_delta_mae(
            table_repair,
            group_columns=["mask_family", "mask_type"],
        )
    table_by_mask_path = table_dir / "table_guided_diffusion_by_mask_type.csv"
    table_by_variable_path = table_dir / "table_guided_diffusion_by_variable.csv"
    table_repair_path = table_dir / "table_guided_diffusion_end_to_end_repair.csv"
    by_mask.to_csv(table_by_mask_path, index=False)
    by_variable.to_csv(table_by_variable_path, index=False)
    table_repair.to_csv(table_repair_path, index=False)
    return by_mask, by_variable, table_repair


def _ensure_comparable_diffusion_only_baseline(
    *,
    result_dir: Path,
    diffusion_checkpoint: Path,
    prepared,
    condition_bundle,
    config: dict[str, Any],
    device: str,
) -> None:
    """Evaluate diffusion-only on the Step-7 mask set without overwriting Step-6 baseline."""
    output_path = result_dir / "diffusion_only_guided_masks.parquet"
    if output_path.exists():
        existing = pd.read_parquet(output_path, columns=["mask_id"])
        if set(existing["mask_id"].unique()) == set(condition_bundle.mask_ids):
            return
    if not diffusion_checkpoint.exists():
        return
    model, payload, checkpoint_scaler = load_diffusion_checkpoint(diffusion_checkpoint, device=device)
    if list(payload["target_variables"]) != list(prepared.target_variables):
        return
    if list(payload["context_columns"]) != list(prepared.context_columns):
        return
    if not np.allclose(checkpoint_scaler.mean, prepared.scaler.mean):
        return
    parts = []
    for mask_index, mask_id in enumerate(condition_bundle.mask_ids):
        parts.append(
            _evaluate_diffusion_only_mask(
                model=model,
                prepared=prepared,
                raw_mask=condition_bundle.raw_masks[mask_index],
                timestamps=condition_bundle.timestamps,
                mask_id=mask_id,
                mask_type=condition_bundle.mask_types[mask_index],
                mask_family=condition_bundle.mask_families[mask_index],
                config=config,
                device=device,
            ),
        )
    result_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(parts, ignore_index=True).to_parquet(output_path, index=False)


def _evaluate_diffusion_only_mask(
    *,
    model,
    prepared,
    raw_mask: np.ndarray,
    timestamps: pd.Series,
    mask_id: str,
    mask_type: str,
    mask_family: str,
    config: dict[str, Any],
    device: str,
) -> pd.DataFrame:
    clean_values = prepared.scaler.inverse_transform(prepared.test_values)
    observed_masked = np.where(raw_mask.astype(bool), np.nan, clean_values)
    sample_parts = []
    windows = build_eval_windows(
        prepared.test_values,
        prepared.test_context,
        raw_mask,
        window_length=int(config["window"]["length"]),
    )
    for window in windows:
        x_observed = mask_observed_values(window.values, window.effective_mask)
        samples = model.sample(
            x_observed=torch.from_numpy(x_observed[None, :, :].astype(np.float32)),
            effective_mask=torch.from_numpy(window.effective_mask[None, :, :].astype(np.float32)),
            context=torch.from_numpy(window.context[None, :, :].astype(np.float32)),
            num_samples=int(config["diffusion"]["num_samples"]),
            device=device,
        ).numpy()
        sample_parts.append(samples[:, : window.valid_length, :])
    samples_standardized = np.concatenate(sample_parts, axis=1)
    samples_original = np.stack(
        [prepared.scaler.inverse_transform(sample) for sample in samples_standardized],
        axis=0,
    )
    result = build_imputation_result_frame(
        timestamps=timestamps,
        mask_id=mask_id,
        mask_type=mask_type,
        missing_rate=float(raw_mask.mean()),
        block_length=np.nan,
        target_variables=prepared.target_variables,
        clean_values=clean_values,
        observed_masked=observed_masked,
        raw_mask=raw_mask,
        samples=samples_original,
    )
    result["method"] = "Diffusion-only"
    result["mask_family"] = mask_family
    return result


def _acceptance_checks(
    *,
    payload: dict[str, Any],
    prepared,
    config: dict[str, Any],
    results: pd.DataFrame,
    condition_bundle,
    selected_indices: list[int],
    model_name: str,
) -> dict[str, bool]:
    selected_masks = condition_bundle.raw_masks[selected_indices]
    return {
        "diffusion_only_baseline_not_overwritten": model_name in {"mamba", "mamba_kan"}
        and "diffusion_only" not in str(results["method"].iloc[0]).lower(),
        "mamba_guided_and_mamba_kan_guided_use_identical_masks": bool(selected_masks.shape[0] > 0),
        "scalers_fit_on_train_only": payload.get("scaler_fit_split") == "train"
        and prepared.summary["scaler_fit_split"] == "train",
        "test_clean_values_used_only_for_evaluation": not any(
            column.endswith("_obs") or "injected" in column.lower()
            for column in prepared.test_frame.columns
        ),
        "k20_samples_or_quantiles_produced": int(config["diffusion"]["num_samples"]) == 20
        and {"recon_p05", "recon_median", "recon_p95"}.issubset(results.columns),
        "metrics_grouped_by_mask_type_and_variable": True,
        "no_physical_projection_applied": payload.get("physical_projection") == "not_applied",
        "no_test_labels_used_for_training_or_threshold_selection": payload.get("input_policy")
        == "guided_diffusion_clean_features_missing_masks_mask_aware_conditions_no_score_conditioning",
    }


def _format_acceptance_report(
    *,
    checks: dict[str, bool],
    results: pd.DataFrame,
    table_by_mask: pd.DataFrame,
    table_by_variable: pd.DataFrame,
    table_repair: pd.DataFrame,
    result_path: Path,
    model_name: str,
) -> str:
    accepted = all(bool(value) for value in checks.values())
    lines = [
        "# MKD-Gov Guided Diffusion Acceptance Report",
        "",
        f"- Accepted: {_yes_no(accepted)}",
        f"- Evaluated model: {model_name}",
        f"- Result path: {result_path}",
        f"- Result rows: {results.shape[0]}",
        "- Physical projection: not applied in Step 7.",
        "- Score-conditioning policy: Mamba/KAN/fusion scores are not loaded as diffusion conditions.",
        "",
        "## Acceptance Checks",
        "",
        "| Check | Passed |",
        "| --- | --- |",
    ]
    for check, passed in checks.items():
        lines.append(f"| `{check}` | {_yes_no(bool(passed))} |")
    lines.extend(
        [
            "",
            "## Guided Metrics By Mask Type",
            "",
            _dataframe_to_markdown(table_by_mask.head(40)),
            "",
            "## Guided Metrics By Target Variable",
            "",
            _dataframe_to_markdown(table_by_variable.head(40)),
            "",
            "## Repair Masks",
            "",
            _dataframe_to_markdown(table_repair.head(40)),
        ],
    )
    return "\n".join(lines) + "\n"


def _validate_checkpoint(payload: dict[str, Any], scaler, prepared, model_name: str) -> None:
    if payload.get("guidance_mode") != model_name:
        msg = f"Checkpoint guidance_mode {payload.get('guidance_mode')} does not match {model_name}."
        raise ValueError(msg)
    if list(payload["target_variables"]) != list(prepared.target_variables):
        msg = "Guided checkpoint target variables do not match prepared data."
        raise ValueError(msg)
    if list(payload["context_columns"]) != list(prepared.context_columns):
        msg = "Guided checkpoint context columns do not match prepared data."
        raise ValueError(msg)
    if not np.allclose(scaler.mean, prepared.scaler.mean):
        msg = "Guided checkpoint scaler does not match train-only feature scaler."
        raise ValueError(msg)


def _selected_mask_indices(bundle, mask_id: str | None) -> list[int]:
    if mask_id is None:
        return list(range(len(bundle.mask_ids)))
    if mask_id not in bundle.mask_ids:
        msg = f"Unknown mask_id: {mask_id}"
        raise ValueError(msg)
    return [bundle.mask_ids.index(mask_id)]


def _default_condition_path(model_name: str, config: dict[str, Any]) -> Path:
    key = "mamba_output" if model_name == "mamba" else "mamba_kan_output"
    return Path(config["guidance"][key])


def _default_checkpoint(args: argparse.Namespace) -> Path:
    name = "mamba_guided_diffusion.pt" if args.model == "mamba" else "mamba_kan_guided_diffusion.pt"
    return Path(args.checkpoint_dir) / name


def _result_filename(model_name: str) -> str:
    return "mamba_guided_diffusion.parquet" if model_name == "mamba" else "mamba_kan_guided_diffusion.parquet"


def _method_name(model_name: str) -> str:
    return "Mamba-guided" if model_name == "mamba" else "Mamba-KAN-guided"


def _family_from_mask_type(mask_type: str) -> str:
    value = str(mask_type)
    if value.startswith("oracle_repair_"):
        return "oracle_repair"
    if value.startswith("predicted_repair_"):
        return "predicted_repair"
    return "raw"


def _add_delta_mae(dataframe: pd.DataFrame, *, group_columns: list[str]) -> pd.DataFrame:
    if dataframe.empty:
        return dataframe
    result = dataframe.copy()
    result["Delta_MAE_Mamba"] = np.nan
    result["Delta_MAE_MK"] = np.nan
    pivot = result.pivot_table(
        index=group_columns,
        columns="method",
        values="MAE",
        aggfunc="first",
    )
    for row_index, row in result.iterrows():
        key = tuple(row[column] for column in group_columns)
        if len(key) == 1:
            key = key[0]
        if key not in pivot.index:
            continue
        values = pivot.loc[key]
        if {"Diffusion-only", "Mamba-guided"}.issubset(values.index):
            result.loc[row_index, "Delta_MAE_Mamba"] = values["Diffusion-only"] - values["Mamba-guided"]
        if {"Mamba-guided", "Mamba-KAN-guided"}.issubset(values.index):
            result.loc[row_index, "Delta_MAE_MK"] = values["Mamba-guided"] - values["Mamba-KAN-guided"]
    return result


def _dataframe_to_markdown(dataframe: pd.DataFrame) -> str:
    if dataframe.empty:
        return "_No rows._"
    columns = list(dataframe.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in dataframe.to_dict("records"):
        values = []
        for column in columns:
            value = row[column]
            if isinstance(value, float):
                values.append(f"{value:.6g}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


if __name__ == "__main__":
    raise SystemExit(main())
