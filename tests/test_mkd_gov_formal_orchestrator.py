from __future__ import annotations

import json

import pytest

from scripts.run_mkd_gov_formal_experiments import (
    STAGE_ORDER,
    _append_metadata_to_stage_reports,
    _ensure_guided_condition_files,
    _stage_training_mode,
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
    assert stage_sequence("all").index("conditions") < stage_sequence("all").index("diffusion")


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


def test_kan_audit_command_uses_report_file_argument(tmp_path):
    config = _config(tmp_path)

    records = run_stage(
        "kan",
        config=config,
        config_path=tmp_path / "formal.yaml",
        seeds=[0],
        device="cpu",
        resume=False,
        dry_run=True,
    )
    audit_command = records[-1].command

    assert "--report" in audit_command
    assert "--report-dir" not in audit_command
    assert audit_command[audit_command.index("--report") + 1].endswith(
        "kan_explanation_audit.md",
    )


def test_training_stages_use_formal_training_mode():
    assert _stage_training_mode("mamba") == "formal_training"
    assert _stage_training_mode("kan") == "formal_training"
    assert _stage_training_mode("diffusion") == "formal_training"
    assert _stage_training_mode("fusion") == "formal_evaluation"


def test_mamba_report_gets_paper_level_metadata(tmp_path):
    config = _config(tmp_path)
    dirs = formal_dirs(config, seed=0)
    dirs.reports.mkdir(parents=True)
    report = dirs.reports / "mamba_baseline_acceptance_report.md"
    report.write_text("# Report\n\n- Accepted: yes\n", encoding="utf-8")
    metadata = {
        "training_mode": "formal_training",
        "paper_level_result": True,
        "random_seed": 0,
        "max_epochs": 100,
        "device": "cpu",
        "accepted": True,
        "output_files": ["out.parquet"],
    }

    _append_metadata_to_stage_reports("mamba", dirs, metadata)

    text = report.read_text(encoding="utf-8")
    assert "training_mode = formal_training" in text
    assert "paper_level_result = true" in text


def test_diffusion_requires_guided_condition_files(tmp_path):
    config = _config(tmp_path)
    dirs = formal_dirs(config, seed=0)
    dirs.features.mkdir(parents=True)

    with pytest.raises(FileNotFoundError, match="stage conditions"):
        _ensure_guided_condition_files(dirs)

    (dirs.features / "guided_conditions_mamba.npz").write_bytes(b"x")
    (dirs.features / "guided_conditions_mamba_kan.npz").write_bytes(b"x")

    _ensure_guided_condition_files(dirs)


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
