"""Evaluate MKD-Gov diffusion-only imputation baseline."""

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
    TARGET_VARIABLES,
    build_eval_windows,
    enforce_derived_condition_mask,
    load_diffusion_config,
    load_missing_mask_bundle,
    mask_observed_values,
    normalize_mask_type,
    prepare_diffusion_data,
    validate_mask_bundle,
)
from steelpark_data_quality.mkd_gov.diffusion_imputer import (  # noqa: E402
    load_diffusion_checkpoint,
    resolve_device,
)
from steelpark_data_quality.mkd_gov.imputation_metrics import (  # noqa: E402
    build_imputation_result_frame,
    compute_metric_summary,
    train_variable_ranges,
)

DEFAULT_CONFIG = "configs/mkd_gov_diffusion.yaml"
DEFAULT_FEATURES = "data/processed/mkd_gov/mkd_features.parquet"
DEFAULT_MASKS = "outputs/mkd_gov/features/missing_masks.npz"
DEFAULT_MASK_METADATA = "outputs/mkd_gov/features/missing_mask_metadata.parquet"
DEFAULT_CHECKPOINT = "outputs/mkd_gov/checkpoints/diffusion_only.pt"
DEFAULT_RESULT_DIR = "outputs/mkd_gov/imputation_results"
DEFAULT_TABLE_DIR = "outputs/mkd_gov/tables"
DEFAULT_REPORT_DIR = "outputs/mkd_gov/reports"


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    parser = argparse.ArgumentParser(description="Evaluate MKD-Gov diffusion-only imputer.")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--features", default=DEFAULT_FEATURES)
    parser.add_argument("--masks", default=DEFAULT_MASKS)
    parser.add_argument("--mask-metadata", default=DEFAULT_MASK_METADATA)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--result-dir", default=DEFAULT_RESULT_DIR)
    parser.add_argument("--table-dir", default=DEFAULT_TABLE_DIR)
    parser.add_argument("--report-dir", default=DEFAULT_REPORT_DIR)
    parser.add_argument("--mask-id", default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run diffusion-only evaluation."""
    args = build_parser().parse_args(argv)
    config = load_diffusion_config(args.config)
    torch.manual_seed(int(config.get("seed", 20_260_705)))
    features = pd.read_parquet(args.features)
    prepared = prepare_diffusion_data(features, config)
    bundle = load_missing_mask_bundle(args.masks, args.mask_metadata)
    mask_checks = validate_mask_bundle(bundle, prepared.test_frame)
    device = resolve_device(args.device)
    model, payload, checkpoint_scaler = load_diffusion_checkpoint(args.checkpoint, device=device)
    if list(payload["target_variables"]) != list(prepared.target_variables):
        msg = "Checkpoint target variables do not match prepared diffusion data."
        raise ValueError(msg)
    if list(payload["context_columns"]) != list(prepared.context_columns):
        msg = "Checkpoint context columns do not match prepared diffusion data."
        raise ValueError(msg)
    if not np.allclose(checkpoint_scaler.mean, prepared.scaler.mean):
        msg = "Checkpoint scaler does not match train-only feature scaler."
        raise ValueError(msg)

    metadata = bundle.metadata.set_index("mask_id", drop=False)
    selected_mask_ids = [args.mask_id] if args.mask_id else sorted(bundle.masks)
    result_parts = []
    for mask_id in selected_mask_ids:
        if mask_id not in bundle.masks:
            msg = f"Unknown mask_id: {mask_id}"
            raise ValueError(msg)
        row = metadata.loc[mask_id] if mask_id in metadata.index else {}
        result_parts.append(
            _evaluate_mask(
                model=model,
                prepared=prepared,
                raw_mask=bundle.masks[mask_id],
                timestamps=bundle.timestamps,
                mask_id=mask_id,
                metadata=row,
                config=config,
                device=device,
            ),
        )
    results = pd.concat(result_parts, ignore_index=True)
    train_ranges = train_variable_ranges(prepared.train_frame, prepared.target_variables)
    by_mask = compute_metric_summary(results, train_ranges=train_ranges, groupby=["mask_type"])
    by_variable = compute_metric_summary(
        results,
        train_ranges=train_ranges,
        groupby=["target_variable"],
    )
    result_dir = Path(args.result_dir)
    table_dir = Path(args.table_dir)
    report_dir = Path(args.report_dir)
    for directory in [result_dir, table_dir, report_dir]:
        directory.mkdir(parents=True, exist_ok=True)
    results.to_parquet(result_dir / "diffusion_only.parquet", index=False)
    by_mask.to_csv(table_dir / "table_diffusion_only_by_mask_type.csv", index=False)
    by_variable.to_csv(table_dir / "table_diffusion_only_by_variable.csv", index=False)

    checks = _acceptance_checks(
        config=config,
        prepared=prepared,
        mask_checks=mask_checks,
        results=results,
        by_mask=by_mask,
        by_variable=by_variable,
        selected_mask_ids=selected_mask_ids,
        payload=payload,
    )
    report = _format_acceptance_report(
        checks=checks,
        results=results,
        by_mask=by_mask,
        by_variable=by_variable,
        selected_mask_ids=selected_mask_ids,
        payload=payload,
    )
    (report_dir / "diffusion_only_acceptance_report.md").write_text(report, encoding="utf-8")
    accepted = all(bool(value) for value in checks.values())
    print(
        json.dumps(
            {
                "accepted": accepted,
                "device": device,
                "result_rows": int(results.shape[0]),
                "mask_type_rows": int(by_mask.shape[0]),
                "variable_rows": int(by_variable.shape[0]),
                "report": str(report_dir / "diffusion_only_acceptance_report.md"),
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
    timestamps: pd.Series,
    mask_id: str,
    metadata,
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
    mask_type = normalize_mask_type(mask_id, metadata)
    missing_rate = float(metadata.get("actual_missing_rate", float(raw_mask.mean())))
    block_length = metadata.get("block_length", np.nan)
    return build_imputation_result_frame(
        timestamps=timestamps,
        mask_id=mask_id,
        mask_type=mask_type,
        missing_rate=missing_rate,
        block_length=block_length,
        target_variables=prepared.target_variables,
        clean_values=clean_values,
        observed_masked=observed_masked,
        raw_mask=raw_mask,
        samples=samples_original,
    )


def _acceptance_checks(
    *,
    config: dict[str, Any],
    prepared,
    mask_checks: dict[str, bool],
    results: pd.DataFrame,
    by_mask: pd.DataFrame,
    by_variable: pd.DataFrame,
    selected_mask_ids: list[str],
    payload: dict[str, Any],
) -> dict[str, bool]:
    metric_columns = {"MAE", "RMSE", "SMAPE", "PICP", "PINAW", "CRPS"}
    derived_check = _derived_leakage_check()
    expected_variables = set(config["data"]["target_variables"])
    return {
        "train_val_test_split_is_chronological": (
            prepared.train_frame["timestamp"].max() < prepared.validation_frame["timestamp"].min()
            and prepared.validation_frame["timestamp"].max() < prepared.test_frame["timestamp"].min()
        ),
        "scalers_are_fitted_on_train_split_only": payload.get("scaler_fit_split") == "train"
        and prepared.summary["scaler_fit_split"] == "train",
        "missing_mask_convention_is_m1_for_reconstruction": bool(
            mask_checks["mask_convention_is_one_for_reconstruction"],
        ),
        "test_clean_values_used_only_for_evaluation": not any(
            column.endswith("_obs") or "injected" in column.lower()
            for column in prepared.test_frame.columns
        ),
        "derived_feature_leakage_checks_pass": derived_check,
        "diffusion_only_does_not_load_mamba_kan_fusion_scores": payload.get("input_policy")
        == "diffusion_only_clean_features_missing_masks_no_mamba_kan_fusion_scores",
        "output_includes_k20_samples_or_quantiles": int(config["diffusion"]["num_samples"]) == 20
        and {"recon_p05", "recon_median", "recon_p95"}.issubset(results.columns),
        "mae_rmse_smape_picp_pinaw_are_computed": metric_columns.issubset(by_mask.columns)
        and metric_columns.issubset(by_variable.columns),
        "metrics_are_grouped_by_mask_type": "mask_type" in by_mask.columns
        and by_mask["mask_type"].nunique() >= min(len(selected_mask_ids), 1),
        "metrics_are_grouped_by_target_variable": set(by_variable["target_variable"])
        == expected_variables,
    }


def _derived_leakage_check() -> bool:
    mask = np.zeros((3, len(TARGET_VARIABLES)), dtype=np.uint8)
    idx = {variable: pos for pos, variable in enumerate(TARGET_VARIABLES)}
    mask[0, idx["solar_radiation_wh_m2"]] = 1
    mask[1, idx["wind_speed_10m"]] = 1
    effective = enforce_derived_condition_mask(mask)
    return bool(
        effective[0, idx["PV_proxy"]] == 1
        and effective[1, idx["Wind_proxy"]] == 1
        and not any(variable.startswith("P_net_gamma_") for variable in TARGET_VARIABLES)
    )


def _format_acceptance_report(
    *,
    checks: dict[str, bool],
    results: pd.DataFrame,
    by_mask: pd.DataFrame,
    by_variable: pd.DataFrame,
    selected_mask_ids: list[str],
    payload: dict[str, Any],
) -> str:
    accepted = all(bool(value) for value in checks.values())
    missing_rows = results.loc[results["is_missing"]]
    lines = [
        "# MKD-Gov Diffusion-only Imputation Acceptance Report",
        "",
        f"- Accepted: {_yes_no(accepted)}",
        f"- Evaluated masks: {len(selected_mask_ids)}",
        f"- Result rows: {results.shape[0]}",
        f"- Missing-cell metric rows: {missing_rows.shape[0]}",
        "- Input policy: clean MKD features + Step-2 missing masks only.",
        f"- Training mode: {payload.get('training_mode', 'legacy_missing')}",
        "- Excluded inputs: Mamba scores, KAN scores, fused scores, injected test observations.",
        "- Physical projection: not applied in Step 6.",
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
            "## Metrics By Mask Type",
            "",
            _dataframe_to_markdown(by_mask.head(40)),
            "",
            "## Metrics By Target Variable",
            "",
            _dataframe_to_markdown(by_variable),
        ],
    )
    return "\n".join(lines) + "\n"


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
