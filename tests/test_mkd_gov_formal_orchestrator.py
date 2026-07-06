from __future__ import annotations

import json

from scripts.run_mkd_gov_formal_experiments import (
    STAGE_ORDER,
    formal_dirs,
    run_stage,
    stage_sequence,
)


def test_seed_output_directory_is_formal_seed_path(tmp_path):
    config = _config(tmp_path)
    dirs = formal_dirs(config, seed=2)

    assert dirs.root == tmp_path / "formal" / "seed_2"
    assert dirs.scores == dirs.root / "anomaly_scores"


def test_resume_skips_accepted_stage(tmp_path):
    config = _config(tmp_path)
    dirs = formal_dirs(config, seed=0)
    dirs.reports.mkdir(parents=True)
    (dirs.reports / "mamba_formal_metadata.json").write_text(
        json.dumps({"accepted": True}),
        encoding="utf-8",
    )

    records = run_stage(
        "mamba",
        config=config,
        config_path=tmp_path / "formal.yaml",
        seeds=[0],
        device="cpu",
        resume=True,
        dry_run=True,
    )

    assert records[0].skipped


def test_all_stage_order_matches_formal_sequence():
    assert stage_sequence("all") == list(STAGE_ORDER)
    assert stage_sequence("mamba") == ["mamba"]


def test_dry_run_does_not_overwrite_validation_outputs(tmp_path):
    config = _config(tmp_path)

    records = run_stage(
        "mamba",
        config=config,
        config_path=tmp_path / "formal.yaml",
        seeds=[0],
        device="cpu",
        resume=False,
        dry_run=True,
    )

    joined = " ".join(" ".join(record.command) for record in records)
    assert "outputs/mkd_gov/checkpoints" not in joined
    assert str(tmp_path / "formal" / "seed_0") in joined


def _config(tmp_path):
    return {
        "output_root": str(tmp_path / "formal"),
        "seeds": [0, 1, 2],
        "data": {
            "features_path": "data/processed/mkd_gov/mkd_features.parquet",
            "injected_test_path": "outputs/mkd_gov/features/anomaly_injected_test.parquet",
            "labels_path": "outputs/mkd_gov/features/injection_labels.parquet",
            "events_path": "outputs/mkd_gov/features/injection_events.parquet",
            "masks_path": "outputs/mkd_gov/features/missing_masks.npz",
            "mask_metadata_path": "outputs/mkd_gov/features/missing_mask_metadata.parquet",
        },
        "mamba": {"config_path": "configs/mkd_gov_mamba.yaml", "max_epochs": 100},
        "kan": {"config_path": "configs/mkd_gov_kan.yaml", "max_epochs": 100},
        "fusion": {"config_path": "configs/mkd_gov_fusion.yaml", "primary_alpha": 0.7},
        "diffusion": {
            "config_path": "configs/mkd_gov_diffusion.yaml",
            "guided_config_path": "configs/mkd_gov_guided_diffusion.yaml",
            "physics_config_path": "configs/mkd_gov_physics.yaml",
            "max_epochs": 100,
            "early_stopping_patience": 10,
            "num_samples": 20,
        },
        "physics": {"pf_rho_primary": 0.5},
    }
