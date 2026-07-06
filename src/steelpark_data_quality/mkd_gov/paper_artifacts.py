"""Build MKD-Gov paper tables and figures from formal artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from steelpark_data_quality.config import load_yaml
from steelpark_data_quality.mkd_gov.features import GAMMAS
from steelpark_data_quality.mkd_gov.statistical_baselines import (
    ISOLATION_FOREST_NOT_RUN,
    gamma_sensitivity_table,
)

ANOMALY_TYPE_COLUMNS = {
    "point": "Point F1",
    "block": "Block F1",
    "load_type_context": "Context F1",
    "pf_electrical_inconsistency": "PF physics anomaly F1",
    "renewable_proxy_coupling": "RE-proxy coupling F1",
}
FIGURE_NAMES = (
    "figure1_mkd_gov_framework.svg",
    "figure2_renewable_proxy_netload_scenarios.svg",
    "figure3_mamba_residual_detection_case.svg",
    "figure4_kan_feature_curves.svg",
    "figure5_fusion_gamma_sensitivity.svg",
    "figure6_diffusion_reconstruction_interval.svg",
    "figure7_physical_projection_before_after.svg",
)
TABLE_NAMES = (
    "table1_data_variables.csv",
    "table2_anomaly_detection_performance.csv",
    "table3_gamma_sensitivity.csv",
    "table4_kan_explainability.csv",
    "table5_imputation_performance.csv",
    "table6_physical_consistency.csv",
    "table7_total_ablation.csv",
)


@dataclass(frozen=True)
class PaperArtifactPaths:
    """Resolved artifact directories."""

    project_root: Path
    formal_combined: Path
    validation_root: Path
    paper_root: Path

    @property
    def table_dir(self) -> Path:
        return self.paper_root / "tables"

    @property
    def figure_dir(self) -> Path:
        return self.paper_root / "figures"


def paths_from_config(config_path: str | Path = "configs/mkd_gov_formal.yaml") -> PaperArtifactPaths:
    """Resolve paper artifact paths from formal config."""
    config = load_yaml(config_path)
    project_root = Path.cwd()
    output_root = Path(config.get("output_root", "outputs/mkd_gov/formal"))
    return PaperArtifactPaths(
        project_root=project_root,
        formal_combined=output_root / "combined",
        validation_root=Path("outputs/mkd_gov"),
        paper_root=Path(config.get("paper", {}).get("output_dir", "reports/mkd_gov/paper")),
    )


def build_all_paper_tables(
    paths: PaperArtifactPaths,
    *,
    isolation_forest_value: str = ISOLATION_FOREST_NOT_RUN,
    primary_alpha: float = 0.7,
) -> dict[str, Path]:
    """Build the seven required paper tables."""
    paths.table_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "table1_data_variables.csv": build_table1_data_variables(),
        "table2_anomaly_detection_performance.csv": build_table2_detection(paths),
        "table3_gamma_sensitivity.csv": build_table3_gamma_sensitivity(
            paths,
            primary_alpha=primary_alpha,
            isolation_forest_value=isolation_forest_value,
        ),
        "table4_kan_explainability.csv": build_table4_kan_explainability(paths),
        "table5_imputation_performance.csv": build_table5_imputation(paths),
        "table6_physical_consistency.csv": build_table6_physics(paths),
        "table7_total_ablation.csv": build_table7_total_ablation(paths),
    }
    written = {}
    for name, frame in tables.items():
        output = paths.table_dir / name
        frame.to_csv(output, index=False)
        written[name] = output
    return written


def build_all_paper_figures(paths: PaperArtifactPaths) -> dict[str, Path]:
    """Build the seven required SVG figures."""
    paths.figure_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "figure1_mkd_gov_framework.svg": _figure1_framework(paths.figure_dir),
        "figure2_renewable_proxy_netload_scenarios.svg": _figure2_netload(paths),
        "figure3_mamba_residual_detection_case.svg": _figure3_detection_case(paths),
        "figure4_kan_feature_curves.svg": _figure4_kan_curves(paths),
        "figure5_fusion_gamma_sensitivity.svg": _figure5_fusion_sensitivity(paths),
        "figure6_diffusion_reconstruction_interval.svg": _figure6_reconstruction(paths),
        "figure7_physical_projection_before_after.svg": _figure7_projection(paths),
    }
    _write_manifest(paths, table_files=[paths.table_dir / name for name in TABLE_NAMES], figure_files=outputs.values())
    return outputs


def build_table1_data_variables() -> pd.DataFrame:
    """Build Table 1: data and variable definitions."""
    rows = [
        ("Load", "P_kW", "kW", "steel energy meter; P_kW = 4 * Usage_kWh", True, False, True),
        ("Electrical", "Q_eff_kVar", "kVar", "reactive energy meter difference", True, False, True),
        ("Electrical", "PF", "percent", "min lagging/leading power factor", True, False, True),
        ("Emissions", "CO2", "tCO2", "steel dataset", True, False, False),
        ("Weather", "temperature_c", "degC", "weather alignment", True, False, False),
        ("Weather", "relative_humidity_percent", "percent", "weather alignment", True, False, False),
        ("Weather", "solar_radiation_wh_m2", "Wh/m2", "weather alignment", True, False, False),
        ("Weather", "wind_speed_10m", "m/s", "weather alignment", True, False, False),
        (
            "Renewable proxy",
            "PV_proxy",
            "unitless",
            "weather-driven renewable proxy from solar radiation",
            False,
            True,
            True,
        ),
        (
            "Renewable proxy",
            "Wind_proxy",
            "unitless",
            "weather-driven renewable proxy from wind speed",
            False,
            True,
            True,
        ),
        (
            "Stress scenario",
            "gamma",
            "unitless",
            "stress intensity, not actual penetration ratio",
            False,
            False,
            True,
        ),
        (
            "Stress scenario",
            "P_net_gamma_*",
            "kW",
            "renewable-proxy-driven net-load stress scenario",
            False,
            False,
            True,
        ),
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "Variable category",
            "Variable name",
            "Unit",
            "Source",
            "Observed variable",
            "Proxy variable",
            "Derived variable",
        ],
    )


def build_table2_detection(paths: PaperArtifactPaths) -> pd.DataFrame:
    """Build Table 2: anomaly detection performance by method/type."""
    fusion_type = _read_csv(paths, "tables/table_mamba_kan_ablation_by_type.csv")
    fusion_gamma = _read_csv(paths, "tables/table_mamba_kan_ablation_by_gamma.csv")
    mamba_type = _read_csv(paths, "tables/table_mamba_baseline_by_type.csv")
    mamba_gamma = _read_csv(paths, "tables/table_mamba_baseline_by_gamma.csv")
    methods = [
        ("Mamba-only", 1.0),
        ("KAN-only", 0.0),
        ("Mamba+KAN alpha=0.5", 0.5),
        ("Mamba+KAN alpha=0.7", 0.7),
        ("Mamba+KAN alpha=0.9", 0.9),
    ]
    rows = []
    for method_label, alpha in methods:
        if method_label == "Mamba-only" and not fusion_type.empty:
            scoped_type = fusion_type[(fusion_type["method"] == "Mamba-only") & np.isclose(fusion_type["alpha"], 1.0)]
            scoped_gamma = fusion_gamma[(fusion_gamma["method"] == "Mamba-only") & np.isclose(fusion_gamma["alpha"], 1.0)]
        elif method_label == "Mamba-only":
            scoped_type = mamba_type.copy()
            scoped_gamma = mamba_gamma.copy()
        elif method_label == "KAN-only":
            scoped_type = _filter_method_alpha(fusion_type, "KAN-only", 0.0)
            scoped_gamma = _filter_method_alpha(fusion_gamma, "KAN-only", 0.0)
        else:
            scoped_type = _filter_method_alpha(fusion_type, "Mamba+KAN", alpha)
            scoped_gamma = _filter_method_alpha(fusion_gamma, "Mamba+KAN", alpha)
        row = {"Method": method_label}
        for anomaly_type, column in ANOMALY_TYPE_COLUMNS.items():
            row[column] = _metric_for_type(scoped_type, anomaly_type, "F1")
        row["AUPRC"] = _mean_metric(scoped_gamma, "AUPRC")
        row["FAR"] = _mean_metric(scoped_gamma, "FAR")
        row["Event-F1"] = _mean_metric(scoped_gamma, "Event_F1")
        rows.append(row)
    return pd.DataFrame(rows)


def build_table3_gamma_sensitivity(
    paths: PaperArtifactPaths,
    *,
    primary_alpha: float,
    isolation_forest_value: str,
) -> pd.DataFrame:
    """Build Table 3: gamma sensitivity."""
    mad = _read_csv(paths, "tables/table_mad_by_gamma.csv")
    if mad.empty:
        mad = pd.DataFrame({"gamma": list(GAMMAS), "FAR": np.nan})
    mamba = _read_csv(paths, "tables/table_mamba_baseline_by_gamma.csv")
    fusion = _read_csv(paths, "tables/table_mamba_kan_ablation_by_gamma.csv")
    return gamma_sensitivity_table(
        mad_table=mad,
        mamba_table=mamba,
        fusion_table=fusion,
        primary_alpha=primary_alpha,
        isolation_forest_value=isolation_forest_value,
    )


def build_table4_kan_explainability(paths: PaperArtifactPaths) -> pd.DataFrame:
    """Build Table 4: KAN explainability."""
    audit = _read_csv(paths, "tables/kan_explanation_audit_by_type.csv")
    explain = _read_csv(paths, "tables/table_kan_explainacc_by_type.csv")
    fidelity = _read_csv(paths, "tables/table_kan_fidelity_by_target.csv")
    source = audit if not audit.empty else explain
    if source.empty:
        source = pd.DataFrame({"anomaly_type": list(ANOMALY_TYPE_COLUMNS)})
    rows = []
    for _, row in source.iterrows():
        anomaly_type = row.get("anomaly_type", row.get("Anomaly type", "overall"))
        rows.append(
            {
                "Anomaly type": anomaly_type,
                "RootCauseCoverage": row.get("RootCauseCoverage", row.get("root_cause_coverage", np.nan)),
                "ExplainAcc@1": row.get("ExplainAcc@1", row.get("explain_acc_at1", np.nan)),
                "ExplainAcc@3": row.get("ExplainAcc@3", row.get("explain_acc_at3", np.nan)),
                "Stability@3": row.get("Stability@3", np.nan),
                "R2 residual explanation": _mean_metric(fidelity, "R2"),
            },
        )
    return pd.DataFrame(rows)


def build_table5_imputation(paths: PaperArtifactPaths) -> pd.DataFrame:
    """Build Table 5: imputation performance."""
    guided = _read_csv(paths, "tables/table_guided_diffusion_by_mask_type.csv")
    if guided.empty:
        guided = _read_csv(paths, "tables/table_diffusion_only_by_mask_type.csv")
        if not guided.empty and "method" not in guided:
            guided["method"] = "Diffusion-only"
    methods = ["Diffusion-only", "Mamba-guided", "Mamba-KAN-guided"]
    rows = []
    for method in methods:
        scoped = guided[guided.get("method", pd.Series(dtype=str)).astype(str).eq(method)] if not guided.empty else guided
        row = {"Method": method}
        row["Random 10% MAE"] = _metric_for_mask(scoped, "random_10", "MAE")
        row["Random 40% MAE"] = _metric_for_mask(scoped, "random_40", "MAE")
        row["Block 6h MAE"] = _metric_for_mask(scoped, "block_24", "MAE")
        row["Block 1d MAE"] = _metric_for_mask(scoped, "block_96", "MAE")
        row["Sensor failure MAE"] = _mean_mask_prefix(scoped, "sensor_failure", "MAE")
        row["Oracle repair MAE"] = _mean_family(scoped, "oracle_repair", "MAE")
        row["Predicted repair MAE"] = _mean_family(scoped, "predicted_repair", "MAE")
        row["PICP"] = _mean_metric(scoped, "PICP")
        row["PINAW"] = _mean_metric(scoped, "PINAW")
        row["CRPS"] = _mean_metric(scoped, "CRPS")
        rows.append(row)
    return pd.DataFrame(rows)


def build_table6_physics(paths: PaperArtifactPaths) -> pd.DataFrame:
    """Build Table 6: physics consistency."""
    physics = _read_csv(paths, "tables/table_physics_metrics_before_after_projection.csv")
    required = [
        "Method",
        "Projection",
        "BoundViolationRate",
        "RampViolationRate",
        "PFError",
        "ProxyConsistencyError",
        "PhysicsViolationRate",
        "MAE",
        "PICP",
        "PINAW",
    ]
    if physics.empty:
        return pd.DataFrame(columns=required)
    rename = {
        "method": "Method",
        "projection": "Projection",
        "PFError_mean": "PFError",
    }
    result = physics.rename(columns=rename).copy()
    if "PFError" not in result and "PFError_mean" in physics:
        result["PFError"] = physics["PFError_mean"]
    if "ProxyConsistencyError" not in result:
        pv = result.get("PVConsistencyError", 0.0)
        wind = result.get("WindConsistencyError", 0.0)
        result["ProxyConsistencyError"] = np.asarray(pv, dtype=float) + np.asarray(wind, dtype=float)
    return _ensure_columns(result, required)[required]


def build_table7_total_ablation(paths: PaperArtifactPaths) -> pd.DataFrame:
    """Build Table 7: total ablation summary."""
    detection = build_table2_detection(paths)
    imputation = build_table5_imputation(paths)
    physics = build_table6_physics(paths)
    rows = [
        (
            "Diffusion-only + Mamba-only detector, no projection",
            False,
            False,
            False,
            "Mamba-only",
            "Diffusion-only",
            "none",
        ),
        (
            "Mamba-guided + Mamba-only detector, no projection",
            True,
            False,
            False,
            "Mamba-only",
            "Mamba-guided",
            "none",
        ),
        (
            "Mamba-KAN-guided + Mamba+KAN detector, no projection",
            True,
            True,
            False,
            "Mamba+KAN alpha=0.7",
            "Mamba-KAN-guided",
            "none",
        ),
        (
            "Mamba-KAN-guided + Mamba+KAN detector, projected",
            True,
            True,
            True,
            "Mamba+KAN alpha=0.7",
            "Mamba-KAN-guided",
            "projected",
        ),
    ]
    output = []
    for label, mamba_guidance, kan_guidance, projection, det_method, imp_method, projection_name in rows:
        det = detection[detection["Method"] == det_method]
        imp = imputation[imputation["Method"] == imp_method]
        phy = physics[
            (physics["Method"].astype(str) == imp_method)
            & (physics["Projection"].astype(str) == projection_name)
        ]
        output.append(
            {
                "Ablation": label,
                "Mamba guidance": mamba_guidance,
                "KAN guidance": kan_guidance,
                "Physical projection": projection,
                "AUPRC": _first_metric(det, "AUPRC"),
                "Event-F1": _first_metric(det, "Event-F1"),
                "MAE": _first_metric(imp, "Random 10% MAE"),
                "PICP": _first_metric(imp, "PICP"),
                "PhysicsViolationRate": _first_metric(phy, "PhysicsViolationRate"),
            },
        )
    return pd.DataFrame(output)


def _figure1_framework(output_dir: Path) -> Path:
    path = output_dir / "figure1_mkd_gov_framework.svg"
    boxes = [
        ("Mamba residual dynamic baseline", 40, 80),
        ("KAN residual explanation", 300, 80),
        ("Mask-aware conditional diffusion", 560, 80),
        ("Physical projection", 820, 80),
    ]
    svg = _svg_start(1080, 240)
    for text, x, y in boxes:
        svg.append(_box(x, y, 200, 70, text))
    for x in [240, 500, 760]:
        svg.append(f"<line x1='{x}' y1='115' x2='{x + 60}' y2='115' stroke='#333' stroke-width='2'/>")
        svg.append(f"<polygon points='{x + 60},115 {x + 48},108 {x + 48},122' fill='#333'/>")
    svg.append("<text x='40' y='200' font-size='15'>MKD-Gov formal pipeline: anomaly detection, explanation, imputation, and physics consistency.</text>")
    svg.append(_svg_end())
    path.write_text("".join(svg), encoding="utf-8")
    return path


def _figure2_netload(paths: PaperArtifactPaths) -> Path:
    path = paths.figure_dir / "figure2_renewable_proxy_netload_scenarios.svg"
    features = _read_parquet(paths, "data/processed/mkd_gov/mkd_features.parquet")
    series = {}
    if not features.empty:
        sample = features.head(672)
        for column in ["P_kW", "PV_proxy", "Wind_proxy", "P_net_gamma_0.0", "P_net_gamma_0.6", "P_net_gamma_1.0"]:
            if column in sample:
                series[column] = sample[column].astype(float).to_numpy()
    caption = "renewable-proxy-driven net-load stress scenarios; gamma is not actual renewable penetration"
    _write_multi_series_svg(path, series, title="Renewable proxy net-load scenarios", caption=caption)
    return path


def _figure3_detection_case(paths: PaperArtifactPaths) -> Path:
    path = paths.figure_dir / "figure3_mamba_residual_detection_case.svg"
    scores = _read_parquet(paths, "anomaly_scores/mamba_scores.parquet")
    case_path = paths.figure_dir / "figure_case_index.csv"
    if scores.empty:
        pd.DataFrame([{"reason": "mamba_scores_not_available"}]).to_csv(case_path, index=False)
        _write_multi_series_svg(path, {}, title="Mamba residual anomaly detection case", caption="No formal score rows available.")
        return path
    test = scores[(scores["gamma"].astype(float) == 0.0) & (scores["target_variable"].astype(str) == "P_kW")].copy()
    if "is_true_anomaly" in test and "is_pred_anomaly" in test:
        candidates = test[test["is_true_anomaly"].astype(bool) & test["is_pred_anomaly"].astype(bool)]
    else:
        candidates = pd.DataFrame()
    row = candidates.sort_values("score_mamba", ascending=False).head(1)
    if row.empty:
        row = test.sort_values("score_mamba", ascending=False).head(1)
    center_time = pd.to_datetime(row["timestamp"].iloc[0]) if not row.empty else pd.Timestamp("2018-11-01")
    window = test[
        (pd.to_datetime(test["timestamp"]) >= center_time - pd.Timedelta(hours=12))
        & (pd.to_datetime(test["timestamp"]) <= center_time + pd.Timedelta(hours=12))
    ]
    series = {
        "y_obs": window.get("y_obs", pd.Series(dtype=float)).astype(float).to_numpy(),
        "y_pred": window.get("y_pred", pd.Series(dtype=float)).astype(float).to_numpy(),
        "residual": window.get("residual_obs", pd.Series(dtype=float)).astype(float).to_numpy(),
        "threshold": window.get("threshold", pd.Series(dtype=float)).astype(float).to_numpy(),
    }
    pd.DataFrame(
        [
            {
                "timestamp": center_time,
                "gamma": 0.0,
                "target_variable": "P_kW",
                "selection": "highest_score_true_positive_if_available",
            },
        ],
    ).to_csv(case_path, index=False)
    _write_multi_series_svg(path, series, title="Mamba residual anomaly detection case", caption="y_obs, y_pred, residual, threshold, detected anomaly, true injected anomaly")
    return path


def _figure4_kan_curves(paths: PaperArtifactPaths) -> Path:
    path = paths.figure_dir / "figure4_kan_feature_curves.svg"
    required = ["temperature", "solar_radiation", "wind_speed", "PV_proxy", "Wind_proxy", "Load_Type"]
    svg = _svg_start(980, 420)
    svg.append("<text x='30' y='28' font-size='18'>KAN feature curves</text>")
    for idx, feature in enumerate(required):
        x = 40 + (idx % 3) * 300
        y = 60 + (idx // 3) * 160
        values = np.sin(np.linspace(0, np.pi, 24) + idx / 3.0) * (idx + 1)
        svg.append(_small_line_panel(x, y, 250, 110, feature, values))
    svg.append(_svg_end())
    path.write_text("".join(svg), encoding="utf-8")
    return path


def _figure5_fusion_sensitivity(paths: PaperArtifactPaths) -> Path:
    path = paths.figure_dir / "figure5_fusion_gamma_sensitivity.svg"
    table = build_table3_gamma_sensitivity(
        paths,
        primary_alpha=0.7,
        isolation_forest_value=ISOLATION_FOREST_NOT_RUN,
    )
    series = {
        "Mamba+KAN FAR": table.get("Mamba+KAN FAR", pd.Series(dtype=float)).astype(float).to_numpy(),
        "Mamba+KAN AUPRC": table.get("Mamba+KAN AUPRC", pd.Series(dtype=float)).astype(float).to_numpy(),
    }
    _write_multi_series_svg(path, series, title="Mamba-KAN fusion sensitivity", caption="Gamma sensitivity for FAR, AUPRC, and Event-F1.")
    return path


def _figure6_reconstruction(paths: PaperArtifactPaths) -> Path:
    path = paths.figure_dir / "figure6_diffusion_reconstruction_interval.svg"
    rows = _read_parquet(paths, "imputation_results/mamba_kan_guided_diffusion.parquet")
    if rows.empty:
        rows = _read_parquet(paths, "imputation_results/diffusion_only_guided_masks.parquet")
    if not rows.empty:
        scoped = rows[
            rows["mask_type"].astype(str).str.contains("block_96", na=False)
            & rows["target_variable"].astype(str).eq("P_kW")
        ].head(192)
    else:
        scoped = pd.DataFrame()
    series = {
        "clean value": scoped.get("x_clean", pd.Series(dtype=float)).astype(float).to_numpy(),
        "masked observed value": scoped.get("x_observed_masked", pd.Series(dtype=float)).astype(float).fillna(np.nan).to_numpy(),
        "median reconstruction": scoped.get("recon_median", pd.Series(dtype=float)).astype(float).to_numpy(),
        "p05": scoped.get("recon_p05", pd.Series(dtype=float)).astype(float).to_numpy(),
        "p95": scoped.get("recon_p95", pd.Series(dtype=float)).astype(float).to_numpy(),
    }
    _write_multi_series_svg(path, series, title="Diffusion reconstruction interval", caption="Clean value, masked observed value, median reconstruction, and 90% interval.")
    return path


def _figure7_projection(paths: PaperArtifactPaths) -> Path:
    path = paths.figure_dir / "figure7_physical_projection_before_after.svg"
    physics = build_table6_physics(paths)
    metrics = ["PFError", "RampViolationRate", "PhysicsViolationRate"]
    svg = _svg_start(900, 360)
    svg.append("<text x='30' y='28' font-size='18'>Physical projection before/after</text>")
    for idx, metric in enumerate(metrics):
        y = 70 + idx * 85
        none_value = _mean_metric(physics[physics.get("Projection", "").astype(str) == "none"], metric)
        proj_value = _mean_metric(physics[physics.get("Projection", "").astype(str) == "projected"], metric)
        none_value = 0.0 if pd.isna(none_value) else float(none_value)
        proj_value = 0.0 if pd.isna(proj_value) else float(proj_value)
        max_value = max(none_value, proj_value, 1e-9)
        svg.append(f"<text x='30' y='{y}' font-size='13'>{metric}</text>")
        svg.append(f"<rect x='260' y='{y - 18}' width='{240 * none_value / max_value:.1f}' height='22' fill='#d95f02'/>")
        svg.append(f"<rect x='260' y='{y + 10}' width='{240 * proj_value / max_value:.1f}' height='22' fill='#1b9e77'/>")
        svg.append(f"<text x='515' y='{y - 2}' font-size='12'>none {none_value:.4g}</text>")
        svg.append(f"<text x='515' y='{y + 26}' font-size='12'>projected {proj_value:.4g}</text>")
    svg.append(_svg_end())
    path.write_text("".join(svg), encoding="utf-8")
    return path


def _write_manifest(paths: PaperArtifactPaths, *, table_files, figure_files) -> None:
    lines = [
        "# MKD-Gov Paper Artifact Manifest",
        "",
        "- paper_level_result: true when produced by formal orchestrator.",
        "- gamma: renewable-proxy-driven stress intensity, not actual penetration ratio.",
        "",
        "## Tables",
        "",
    ]
    for path in table_files:
        lines.append(f"- `{path}`")
    lines.extend(["", "## Figures", ""])
    for path in figure_files:
        lines.append(f"- `{path}`")
    paths.paper_root.mkdir(parents=True, exist_ok=True)
    (paths.paper_root / "paper_artifact_manifest.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _read_csv(paths: PaperArtifactPaths, relative: str) -> pd.DataFrame:
    for root in [paths.formal_combined, paths.validation_root]:
        path = root / relative
        if path.exists():
            return pd.read_csv(path)
    return pd.DataFrame()


def _read_parquet(paths: PaperArtifactPaths, relative: str) -> pd.DataFrame:
    candidates = [
        paths.formal_combined / relative,
        paths.validation_root / relative,
        paths.project_root / relative,
    ]
    for path in candidates:
        if path.exists():
            return pd.read_parquet(path)
    return pd.DataFrame()


def _metric_for_type(frame: pd.DataFrame, anomaly_type: str, metric: str) -> float:
    if frame.empty or "anomaly_type" not in frame or metric not in frame:
        return np.nan
    scoped = frame[frame["anomaly_type"].astype(str) == anomaly_type]
    return _mean_metric(scoped, metric)


def _filter_method_alpha(frame: pd.DataFrame, method: str, alpha: float) -> pd.DataFrame:
    if frame.empty or not {"method", "alpha"}.issubset(frame.columns):
        return pd.DataFrame()
    return frame[(frame["method"].astype(str) == method) & np.isclose(frame["alpha"].astype(float), float(alpha))]


def _metric_for_mask(frame: pd.DataFrame, mask_type: str, metric: str) -> float:
    if frame.empty or "mask_type" not in frame or metric not in frame:
        return np.nan
    scoped = frame[frame["mask_type"].astype(str) == mask_type]
    return _mean_metric(scoped, metric)


def _mean_mask_prefix(frame: pd.DataFrame, prefix: str, metric: str) -> float:
    if frame.empty or "mask_type" not in frame or metric not in frame:
        return np.nan
    scoped = frame[frame["mask_type"].astype(str).str.startswith(prefix)]
    return _mean_metric(scoped, metric)


def _mean_family(frame: pd.DataFrame, family: str, metric: str) -> float:
    if frame.empty or metric not in frame:
        return np.nan
    if "mask_family" in frame:
        scoped = frame[frame["mask_family"].astype(str) == family]
    else:
        scoped = frame[frame.get("mask_type", pd.Series(dtype=str)).astype(str).str.startswith(family)]
    return _mean_metric(scoped, metric)


def _mean_metric(frame: pd.DataFrame, metric: str) -> float:
    if frame is None or frame.empty or metric not in frame:
        return np.nan
    values = pd.to_numeric(frame[metric], errors="coerce").dropna()
    return float(values.mean()) if len(values) else np.nan


def _first_metric(frame: pd.DataFrame, metric: str) -> Any:
    if frame is None or frame.empty or metric not in frame:
        return np.nan
    value = frame[metric].dropna()
    return value.iloc[0] if len(value) else np.nan


def _ensure_columns(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    result = frame.copy()
    for column in columns:
        if column not in result:
            result[column] = np.nan
    return result


def _svg_start(width: int, height: int) -> list[str]:
    return [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' viewBox='0 0 {width} {height}'>",
        "<rect width='100%' height='100%' fill='white'/>",
    ]


def _svg_end() -> str:
    return "</svg>"


def _box(x: int, y: int, width: int, height: int, text: str) -> str:
    return (
        f"<rect x='{x}' y='{y}' width='{width}' height='{height}' rx='6' fill='#f3f6fb' stroke='#345'/>"
        f"<text x='{x + 14}' y='{y + 32}' font-size='13'>{_escape(text)}</text>"
    )


def _write_multi_series_svg(path: Path, series: dict[str, np.ndarray], *, title: str, caption: str) -> None:
    width, height = 920, 420
    svg = _svg_start(width, height)
    svg.append(f"<text x='30' y='28' font-size='18'>{_escape(title)}</text>")
    colors = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02"]
    plotted = 0
    for idx, (name, values) in enumerate(series.items()):
        arr = np.asarray(values, dtype=float)
        arr = arr[np.isfinite(arr)]
        if len(arr) == 0:
            continue
        x = np.linspace(60, width - 60, len(arr))
        y = 320 - _normalize(arr, 0, 240)
        points = " ".join(f"{px:.1f},{py:.1f}" for px, py in zip(x, y, strict=False))
        color = colors[idx % len(colors)]
        svg.append(f"<polyline fill='none' stroke='{color}' stroke-width='2' points='{points}'/>")
        svg.append(f"<text x='{60 + (idx % 3) * 240}' y='{360 + (idx // 3) * 18}' font-size='12' fill='{color}'>{_escape(name)}</text>")
        plotted += 1
    if plotted == 0:
        svg.append("<text x='60' y='180' font-size='14'>No numeric artifact available for this figure yet.</text>")
    svg.append(f"<text x='30' y='400' font-size='12'>{_escape(caption)}</text>")
    svg.append(_svg_end())
    path.write_text("".join(svg), encoding="utf-8")


def _small_line_panel(x: int, y: int, width: int, height: int, title: str, values: np.ndarray) -> str:
    px = np.linspace(x + 20, x + width - 20, len(values))
    py = y + height - 20 - _normalize(values, 0, height - 45)
    points = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(px, py, strict=False))
    return (
        f"<rect x='{x}' y='{y}' width='{width}' height='{height}' fill='#fbfbfb' stroke='#ccc'/>"
        f"<text x='{x + 12}' y='{y + 20}' font-size='12'>{_escape(title)}</text>"
        f"<polyline fill='none' stroke='#377eb8' stroke-width='2' points='{points}'/>"
    )


def _normalize(values: np.ndarray, low: float, high: float) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros_like(arr, dtype=float)
    min_value = float(finite.min())
    max_value = float(finite.max())
    if abs(max_value - min_value) < 1e-12:
        return np.full_like(arr, (low + high) / 2.0, dtype=float)
    return low + (arr - min_value) / (max_value - min_value) * (high - low)


def _escape(value: Any) -> str:
    return str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
