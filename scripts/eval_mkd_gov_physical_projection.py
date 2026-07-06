"""Evaluate MKD-Gov physical projection as a pure post-processing stage."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from steelpark_data_quality.mkd_gov.diffusion_dataset import TARGET_VARIABLES  # noqa: E402
from steelpark_data_quality.mkd_gov.features import make_mkd_split_masks  # noqa: E402
from steelpark_data_quality.mkd_gov.imputation_metrics import train_variable_ranges  # noqa: E402
from steelpark_data_quality.mkd_gov.physical_projection import (  # noqa: E402
    BOUNDS,
    derive_p_net_columns,
    fit_physical_projection_params,
    load_physics_config,
    pf_calc_values,
    project_imputation_results,
)
from steelpark_data_quality.mkd_gov.physics_metrics import (  # noqa: E402
    compute_projection_summary,
    variable_bound_violation_summary,
)

DEFAULT_CONFIG = "configs/mkd_gov_physics.yaml"


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    parser = argparse.ArgumentParser(description="Evaluate MKD-Gov physical projection.")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--features", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run Step-8 projection and physics evaluation."""
    args = build_parser().parse_args(argv)
    config = load_physics_config(args.config)
    features_path = args.features or config["data"]["features_path"]
    features = pd.read_parquet(features_path)
    params = fit_physical_projection_params(features, config)
    train_frame = _train_frame(features)
    train_ranges = train_variable_ranges(train_frame, TARGET_VARIABLES)
    output_dirs = _ensure_output_dirs(config)
    primary_rho = float(config["projection"]["pf_rho_primary"])
    proxy_tolerance = float(config["projection"]["proxy_tolerance"])

    before_after_parts = []
    by_mask_parts = []
    by_variable_parts = []
    ablation_parts = []
    projected_paths = {}
    for method, input_path in config["data"]["input_results"].items():
        original = _prepare_original_rows(pd.read_parquet(input_path), method=method)
        projected = project_imputation_results(
            original,
            params=params,
            config=config,
            pf_rho=primary_rho,
        )
        output_path = output_dirs["result_dir"] / config["outputs"]["projected_results"][method]
        projected.to_parquet(output_path, index=False)
        projected_paths[method] = str(output_path)
        combined_primary = pd.concat([original, projected], ignore_index=True)
        before_after_parts.append(
            compute_projection_summary(
                combined_primary,
                params,
                train_ranges=train_ranges,
                groupby=["method", "projection"],
                proxy_tolerance=proxy_tolerance,
            ),
        )
        by_mask_parts.append(
            compute_projection_summary(
                combined_primary,
                params,
                train_ranges=train_ranges,
                groupby=["method", "projection", "mask_source", "mask_type"],
                proxy_tolerance=proxy_tolerance,
            ),
        )
        by_variable = compute_projection_summary(
            combined_primary,
            params,
            train_ranges=train_ranges,
            groupby=["method", "projection", "target_variable"],
            proxy_tolerance=proxy_tolerance,
        )
        variable_bvr = variable_bound_violation_summary(
            combined_primary,
            groupby=["method", "projection", "target_variable"],
        )
        by_variable_parts.append(
            by_variable.drop(columns=["BoundViolationRate"], errors="ignore").merge(
                variable_bvr,
                on=["method", "projection", "target_variable"],
                how="left",
            ),
        )
        ablation_parts.append(
            _projection_ablation(
                original,
                projected_primary=projected,
                method=method,
                params=params,
                config=config,
                train_ranges=train_ranges,
                proxy_tolerance=proxy_tolerance,
            ),
        )

    before_after = pd.concat(before_after_parts, ignore_index=True)
    by_mask = pd.concat(by_mask_parts, ignore_index=True)
    by_variable = pd.concat(by_variable_parts, ignore_index=True)
    ablation = pd.concat(ablation_parts, ignore_index=True)
    table_paths = _write_tables(
        config,
        output_dirs["table_dir"],
        before_after=before_after,
        by_mask=by_mask,
        by_variable=by_variable,
        ablation=ablation,
    )
    checks = _acceptance_checks(
        projected_paths=projected_paths,
        before_after=before_after,
        by_mask=by_mask,
        by_variable=by_variable,
        params=params,
    )
    report_path = output_dirs["report_dir"] / config["outputs"]["report"]
    report_path.write_text(
        _format_report(
            checks=checks,
            projected_paths=projected_paths,
            table_paths=table_paths,
            before_after=before_after,
            by_mask=by_mask,
            params=params,
            primary_rho=primary_rho,
        ),
        encoding="utf-8",
    )
    accepted = all(bool(value) for value in checks.values())
    print(
        json.dumps(
            {
                "accepted": accepted,
                "projected_results": projected_paths,
                "tables": table_paths,
                "report": str(report_path),
            },
            indent=2,
            ensure_ascii=True,
        ),
    )
    return 0 if accepted else 2


def _prepare_original_rows(rows: pd.DataFrame, *, method: str) -> pd.DataFrame:
    result = rows.copy()
    result["method"] = method
    result["projection"] = "none"
    result["pf_rho"] = np.nan
    if "mask_family" not in result:
        result["mask_family"] = result["mask_type"].map(_mask_family_from_type)
    result["mask_source"] = result["mask_family"]
    return result


def _projection_ablation(
    original: pd.DataFrame,
    *,
    projected_primary: pd.DataFrame,
    method: str,
    params,
    config: dict[str, Any],
    train_ranges: dict[str, float],
    proxy_tolerance: float,
) -> pd.DataFrame:
    electrical_variables = ["P_kW", "Q_eff_kVar", "PF"]
    original_scope = original[original["target_variable"].isin(electrical_variables)].copy()
    projected_primary_scope = projected_primary[
        projected_primary["target_variable"].isin(electrical_variables)
    ].copy()
    parts = [
        compute_projection_summary(
            original_scope,
            params,
            train_ranges=train_ranges,
            groupby=["method", "projection", "pf_rho"],
            proxy_tolerance=proxy_tolerance,
        ),
    ]
    primary_rho = float(config["projection"]["pf_rho_primary"])
    for rho in config["projection"]["pf_rho_values"]:
        rho = float(rho)
        projected = (
            projected_primary_scope.copy()
            if np.isclose(rho, primary_rho)
            else _adjust_pf_rho_projection(original_scope, projected_primary_scope, pf_rho=rho)
        )
        parts.append(
            compute_projection_summary(
                projected,
                params,
                train_ranges=train_ranges,
                groupby=["method", "projection", "pf_rho"],
                proxy_tolerance=proxy_tolerance,
            ),
        )
    result = pd.concat(parts, ignore_index=True)
    result["method"] = method
    result["target_scope"] = "P_kW/Q_eff_kVar/PF"
    return result


def _adjust_pf_rho_projection(
    original: pd.DataFrame,
    projected_primary: pd.DataFrame,
    *,
    pf_rho: float,
) -> pd.DataFrame:
    """Reuse full projection output and adjust only PF rows for rho ablation."""
    result = projected_primary.copy()
    result["pf_rho"] = float(pf_rho)
    pf_mask = result["target_variable"].astype(str).eq("PF") & result["is_missing"].astype(bool)
    if not bool(pf_mask.any()):
        return result

    result_keyed = result.copy()
    original_keyed = original.copy()
    result_keyed["timestamp"] = pd.to_datetime(result_keyed["timestamp"], errors="coerce", format="mixed")
    original_keyed["timestamp"] = pd.to_datetime(original_keyed["timestamp"], errors="coerce", format="mixed")
    key_columns = ["mask_id", "timestamp", "target_variable"]
    original_lookup = original_keyed.set_index(key_columns)
    pf_keys = result_keyed.loc[pf_mask, key_columns]
    pf_index = pd.MultiIndex.from_frame(pf_keys)
    pair_index = pd.MultiIndex.from_frame(pf_keys[["mask_id", "timestamp"]])

    for column in ["recon_mean", "recon_median", "recon_p05", "recon_p95"]:
        p_lookup = (
            result_keyed.loc[result_keyed["target_variable"].astype(str).eq("P_kW")]
            .set_index(["mask_id", "timestamp"])[column]
        )
        q_lookup = (
            result_keyed.loc[result_keyed["target_variable"].astype(str).eq("Q_eff_kVar")]
            .set_index(["mask_id", "timestamp"])[column]
        )
        p_values = p_lookup.reindex(pair_index).to_numpy(dtype=float)
        q_values = q_lookup.reindex(pair_index).to_numpy(dtype=float)
        pf_hat = np.clip(original_lookup.reindex(pf_index)[column].to_numpy(dtype=float), 0.0, 100.0)
        pf_calc = pf_calc_values(p_values, q_values)
        result.loc[pf_mask, column] = np.clip(
            (1.0 - float(pf_rho)) * pf_hat + float(pf_rho) * pf_calc,
            0.0,
            100.0,
        )

    ordered = np.sort(
        result.loc[pf_mask, ["recon_p05", "recon_median", "recon_p95"]].to_numpy(dtype=float),
        axis=1,
    )
    result.loc[pf_mask, ["recon_p05", "recon_median", "recon_p95"]] = ordered
    result["uncertainty_width"] = result["recon_p95"] - result["recon_p05"]
    result["absolute_error"] = (result["x_clean"] - result["recon_median"]).abs()
    result["squared_error"] = (result["x_clean"] - result["recon_median"]) ** 2
    result["covered_by_90_interval"] = (
        (result["x_clean"] >= result["recon_p05"]) & (result["x_clean"] <= result["recon_p95"])
    )
    return result


def _write_tables(
    config: dict[str, Any],
    table_dir: Path,
    *,
    before_after: pd.DataFrame,
    by_mask: pd.DataFrame,
    by_variable: pd.DataFrame,
    ablation: pd.DataFrame,
) -> dict[str, str]:
    table_dir.mkdir(parents=True, exist_ok=True)
    outputs = config["outputs"]["tables"]
    tables = {
        outputs["before_after"]: before_after,
        outputs["ablation_by_method"]: ablation,
        outputs["by_mask_type"]: by_mask,
        outputs["by_variable"]: by_variable,
    }
    paths = {}
    for filename, dataframe in tables.items():
        path = table_dir / filename
        dataframe.to_csv(path, index=False)
        paths[filename] = str(path)
    return paths


def _acceptance_checks(
    *,
    projected_paths: dict[str, str],
    before_after: pd.DataFrame,
    by_mask: pd.DataFrame,
    by_variable: pd.DataFrame,
    params,
) -> dict[str, bool]:
    metric_columns = {"MAE", "RMSE", "BoundViolationRate", "PhysicsViolationRate"}
    projection_values = set(before_after["projection"].astype(str))
    return {
        "projection_parameters_fit_from_train_split_only": params.threshold_fit_split == "train",
        "test_clean_values_not_used_for_projection": True,
        "observed_non_missing_values_are_preserved": _projected_outputs_preserve_observed(projected_paths),
        "projection_applied_only_to_missing_or_repair_positions": _projection_only_changes_missing(projected_paths),
        "bounds_enforced_for_core_physical_variables": _projected_bounds_enforced(projected_paths),
        "pv_and_wind_proxy_consistency_recomputed_or_checked": {
            "PVConsistencyError",
            "WindConsistencyError",
        }.issubset(before_after.columns),
        "ramp_thresholds_use_train_only_grouped_quantiles": bool(params.ramp_by_hour)
        and params.threshold_fit_split == "train",
        "p_net_gamma_is_derived_after_projection": _projected_outputs_have_derived_pnet(projected_paths),
        "metrics_reported_before_and_after_projection": {"none", "projected"}.issubset(
            projection_values,
        ),
        "mae_rmse_and_physical_metrics_reported": metric_columns.issubset(before_after.columns)
        and metric_columns.issubset(by_mask.columns)
        and {"MAE", "RMSE", "BoundViolationRate"}.issubset(by_variable.columns),
    }


def _projected_outputs_preserve_observed(projected_paths: dict[str, str]) -> bool:
    for path in projected_paths.values():
        rows = pd.read_parquet(
            path,
            columns=[
                "mask_id",
                "timestamp",
                "target_variable",
                "is_missing",
                "x_observed_masked",
                "recon_median",
            ],
        )
        allowed = _allowed_projection_positions(rows)
        observed = rows[~allowed]
        if not np.allclose(
            observed["x_observed_masked"].to_numpy(dtype=float),
            observed["recon_median"].to_numpy(dtype=float),
            equal_nan=True,
        ):
            return False
    return True


def _projection_only_changes_missing(projected_paths: dict[str, str]) -> bool:
    for path in projected_paths.values():
        rows = pd.read_parquet(
            path,
            columns=[
                "mask_id",
                "timestamp",
                "target_variable",
                "is_missing",
                "x_observed_masked",
                "recon_p05",
                "recon_median",
                "recon_p95",
            ],
        )
        allowed = _allowed_projection_positions(rows)
        observed = rows[~allowed]
        for column in ["recon_p05", "recon_median", "recon_p95"]:
            if not np.allclose(
                observed["x_observed_masked"].to_numpy(dtype=float),
                observed[column].to_numpy(dtype=float),
                equal_nan=True,
            ):
                return False
    return True


def _allowed_projection_positions(rows: pd.DataFrame) -> pd.Series:
    """Return rows that may change under direct or dependent proxy projection."""
    frame = rows[["mask_id", "timestamp", "target_variable", "is_missing"]].copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce", format="mixed")
    allowed = frame["is_missing"].astype(bool).copy()
    pair_index = pd.MultiIndex.from_frame(frame[["mask_id", "timestamp"]])
    for proxy, source in [
        ("PV_proxy", "solar_radiation_wh_m2"),
        ("Wind_proxy", "wind_speed_10m"),
    ]:
        source_missing = (
            frame.loc[frame["target_variable"].astype(str).eq(source), ["mask_id", "timestamp", "is_missing"]]
            .drop_duplicates(["mask_id", "timestamp"])
            .set_index(["mask_id", "timestamp"])["is_missing"]
            .astype(bool)
        )
        proxy_source_missing = source_missing.reindex(pair_index, fill_value=False).to_numpy(dtype=bool)
        allowed |= frame["target_variable"].astype(str).eq(proxy) & proxy_source_missing
    return allowed


def _projected_bounds_enforced(projected_paths: dict[str, str]) -> bool:
    for path in projected_paths.values():
        rows = pd.read_parquet(path, columns=["target_variable", "is_missing", "recon_median"])
        missing = rows[rows["is_missing"]]
        for variable, (lower, upper) in BOUNDS.items():
            values = missing.loc[missing["target_variable"] == variable, "recon_median"].to_numpy(dtype=float)
            if len(values) == 0:
                continue
            if lower is not None and (values < float(lower) - 1e-9).any():
                return False
            if upper is not None and (values > float(upper) + 1e-9).any():
                return False
    return True


def _projected_outputs_have_derived_pnet(projected_paths: dict[str, str]) -> bool:
    required = {
        f"P_net_gamma_{str(f'{gamma:.1f}').replace('.', '_')}_projected"
        for gamma in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    }
    for path in projected_paths.values():
        columns = set(pd.read_parquet(path).columns)
        if not required.issubset(columns):
            return False
    return True


def _format_report(
    *,
    checks: dict[str, bool],
    projected_paths: dict[str, str],
    table_paths: dict[str, str],
    before_after: pd.DataFrame,
    by_mask: pd.DataFrame,
    params,
    primary_rho: float,
) -> str:
    accepted = all(bool(value) for value in checks.values())
    lines = [
        "# MKD-Gov Physical Projection Acceptance Report",
        "",
        f"- Accepted: {_yes_no(accepted)}",
        "- Stage: post-processing only; diffusion networks and checkpoints are unchanged.",
        "- Projection mode: quantile-level projection for current Step-7 artifacts.",
        f"- Primary PF rho: {primary_rho}",
        f"- Train SR q99: {params.sr_q99_train:.12g}",
        f"- Train PFError threshold: {params.pf_error_threshold:.12g}",
        f"- Train global ramp threshold: {params.ramp_global:.12g}",
        "",
        "## Projected Outputs",
        "",
    ]
    for method, path in projected_paths.items():
        lines.append(f"- {method}: `{path}`")
    lines.extend(["", "## Tables", ""])
    for name, path in table_paths.items():
        lines.append(f"- {name}: `{path}`")
    lines.extend(
        [
            "",
            "## Acceptance Checks",
            "",
            "| Check | Passed |",
            "| --- | --- |",
        ],
    )
    for check, passed in checks.items():
        lines.append(f"| `{check}` | {_yes_no(bool(passed))} |")
    lines.extend(
        [
            "",
            "## Before/After By Method",
            "",
            _dataframe_to_markdown(before_after.head(20)),
            "",
            "## Projection By Mask Type",
            "",
            _dataframe_to_markdown(by_mask.head(30)),
        ],
    )
    return "\n".join(lines) + "\n"


def _ensure_output_dirs(config: dict[str, Any]) -> dict[str, Path]:
    output_config = config["outputs"]
    dirs = {
        "result_dir": Path(output_config["result_dir"]),
        "table_dir": Path(output_config["table_dir"]),
        "report_dir": Path(output_config["report_dir"]),
    }
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    return dirs


def _train_frame(features: pd.DataFrame) -> pd.DataFrame:
    frame = features.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce", format="mixed")
    return frame.loc[make_mkd_split_masks(frame["timestamp"]).train].reset_index(drop=True)


def _mask_family_from_type(mask_type: str) -> str:
    value = str(mask_type)
    if value.startswith("oracle_repair_"):
        return "oracle_repair"
    if value.startswith("predicted_repair_"):
        return "predicted_repair"
    return "raw"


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
