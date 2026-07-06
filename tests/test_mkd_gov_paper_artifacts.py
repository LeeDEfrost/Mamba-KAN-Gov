from __future__ import annotations

import pandas as pd

from steelpark_data_quality.mkd_gov.paper_artifacts import (
    FIGURE_NAMES,
    TABLE_NAMES,
    PaperArtifactPaths,
    build_all_paper_figures,
    build_all_paper_tables,
)


def test_seven_tables_generated_with_expected_columns(tmp_path):
    paths = _paths(tmp_path)
    _write_minimal_inputs(paths)

    written = build_all_paper_tables(paths)

    assert set(written) == set(TABLE_NAMES)
    table2 = pd.read_csv(written["table2_anomaly_detection_performance.csv"])
    assert {"Method", "Point F1", "AUPRC", "FAR", "Event-F1"}.issubset(table2.columns)
    table6 = pd.read_csv(written["table6_physical_consistency.csv"])
    assert {"Method", "Projection", "PhysicsViolationRate", "MAE", "PICP"}.issubset(table6.columns)


def test_table1_contains_proxy_and_gamma_boundary_text(tmp_path):
    paths = _paths(tmp_path)

    written = build_all_paper_tables(paths)
    table1 = pd.read_csv(written["table1_data_variables.csv"])
    text = " ".join(table1.astype(str).to_numpy().ravel())

    assert "weather-driven renewable proxy" in text
    assert "stress intensity, not actual penetration ratio" in text


def test_table3_isolation_forest_is_not_run_scope_text(tmp_path):
    paths = _paths(tmp_path)
    _write_minimal_inputs(paths)

    written = build_all_paper_tables(paths)
    table3 = pd.read_csv(written["table3_gamma_sensitivity.csv"])

    assert set(table3["IsolationForest FAR"]) == {"not_run_no_new_model_scope"}


def test_seven_figures_generated_and_figure2_caption_mentions_gamma(tmp_path):
    paths = _paths(tmp_path)
    _write_minimal_inputs(paths)
    build_all_paper_tables(paths)

    written = build_all_paper_figures(paths)

    assert set(written) == set(FIGURE_NAMES)
    figure2_text = written["figure2_renewable_proxy_netload_scenarios.svg"].read_text(
        encoding="utf-8",
    )
    assert "gamma is not actual renewable penetration" in figure2_text


def _paths(tmp_path):
    return PaperArtifactPaths(
        project_root=tmp_path,
        formal_combined=tmp_path / "outputs" / "mkd_gov" / "formal" / "combined",
        validation_root=tmp_path / "outputs" / "mkd_gov",
        paper_root=tmp_path / "reports" / "mkd_gov" / "paper",
    )


def _write_minimal_inputs(paths: PaperArtifactPaths) -> None:
    table_dir = paths.validation_root / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "anomaly_type": ["point"],
            "F1": [0.5],
            "AUPRC": [0.6],
            "FAR": [0.1],
        },
    ).to_csv(table_dir / "table_mamba_baseline_by_type.csv", index=False)
    pd.DataFrame(
        {
            "gamma": [0.0],
            "FAR": [0.1],
            "AUPRC": [0.6],
            "Event_F1": [0.4],
        },
    ).to_csv(table_dir / "table_mamba_baseline_by_gamma.csv", index=False)
    pd.DataFrame(
        {
            "gamma": [0.0],
            "FAR": [0.2],
            "AUPRC": [0.5],
            "Event_F1": [0.3],
        },
    ).to_csv(table_dir / "table_mad_by_gamma.csv", index=False)
    pd.DataFrame(
        {
            "method": ["Mamba+KAN"],
            "alpha": [0.7],
            "anomaly_type": ["point"],
            "F1": [0.7],
            "AUPRC": [0.8],
            "FAR": [0.05],
        },
    ).to_csv(table_dir / "table_mamba_kan_ablation_by_type.csv", index=False)
    pd.DataFrame(
        {
            "method": ["Mamba+KAN"],
            "alpha": [0.7],
            "gamma": [0.0],
            "FAR": [0.05],
            "AUPRC": [0.8],
            "Event_F1": [0.6],
        },
    ).to_csv(table_dir / "table_mamba_kan_ablation_by_gamma.csv", index=False)
    pd.DataFrame(
        {
            "method": ["Diffusion-only", "Mamba-guided", "Mamba-KAN-guided"],
            "mask_family": ["raw", "raw", "raw"],
            "mask_type": ["random_10", "random_10", "random_10"],
            "MAE": [1.0, 0.9, 0.8],
            "PICP": [0.8, 0.82, 0.85],
            "PINAW": [0.3, 0.31, 0.32],
            "CRPS": [0.4, 0.35, 0.3],
        },
    ).to_csv(table_dir / "table_guided_diffusion_by_mask_type.csv", index=False)
    pd.DataFrame(
        {
            "method": ["Mamba-KAN-guided", "Mamba-KAN-guided"],
            "projection": ["none", "projected"],
            "BoundViolationRate": [0.2, 0.0],
            "RampViolationRate": [0.3, 0.1],
            "PFError_mean": [4.0, 2.0],
            "PVConsistencyError": [0.1, 0.0],
            "WindConsistencyError": [0.1, 0.0],
            "PhysicsViolationRate": [0.5, 0.1],
            "MAE": [1.0, 1.1],
            "PICP": [0.8, 0.82],
            "PINAW": [0.3, 0.31],
        },
    ).to_csv(table_dir / "table_physics_metrics_before_after_projection.csv", index=False)
