"""Orchestrate MKD-Gov formal experiments and paper artifacts."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from steelpark_data_quality.config import load_yaml  # noqa: E402
from steelpark_data_quality.mkd_gov.formal_metadata import (  # noqa: E402
    build_formal_metadata,
    write_metadata,
)
from steelpark_data_quality.mkd_gov.paper_artifacts import (  # noqa: E402
    build_all_paper_figures,
    build_all_paper_tables,
    paths_from_config,
)

STAGE_ORDER = ("mamba", "mad", "kan", "fusion", "conditions", "diffusion", "physics", "paper")
USER_STAGE_ORDER = ("mamba", "kan", "fusion", "conditions", "diffusion", "physics", "paper")
STAGE_CHOICES = ("all", *STAGE_ORDER)
TRAINING_STAGES = {"mamba", "kan", "diffusion"}


@dataclass(frozen=True)
class FormalDirs:
    """Seed-local formal output directories."""

    root: Path
    checkpoints: Path
    scores: Path
    tables: Path
    reports: Path
    features: Path
    imputation_results: Path
    figures: Path
    configs: Path


@dataclass(frozen=True)
class CommandRecord:
    """One command planned or executed by the orchestrator."""

    stage: str
    seed: int | None
    command: list[str]
    skipped: bool = False


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    parser = argparse.ArgumentParser(description="Run MKD-Gov formal experiments.")
    parser.add_argument("--config", default="configs/mkd_gov_formal.yaml")
    parser.add_argument("--stage", choices=STAGE_CHOICES, default="all")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None, choices=["auto", "cpu", "cuda"])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run formal experiment stages."""
    args = build_parser().parse_args(argv)
    config = load_yaml(args.config)
    device = args.device or str(config.get("device", "auto"))
    seeds = [int(args.seed)] if args.seed is not None else [int(seed) for seed in config["seeds"]]
    stages = list(STAGE_ORDER) if args.stage == "all" else [args.stage]
    records: list[CommandRecord] = []
    for stage in stages:
        records.extend(
            run_stage(
                stage,
                config=config,
                config_path=Path(args.config),
                seeds=seeds,
                device=device,
                resume=bool(args.resume),
                dry_run=bool(args.dry_run),
            ),
        )
    print(
        json.dumps(
            {
                "stage": args.stage,
                "seeds": seeds,
                "device": device,
                "dry_run": bool(args.dry_run),
                "commands": [
                    {
                        "stage": record.stage,
                        "seed": record.seed,
                        "command": record.command,
                        "skipped": record.skipped,
                    }
                    for record in records
                ],
            },
            indent=2,
            ensure_ascii=True,
        ),
    )
    return 0


def run_stage(
    stage: str,
    *,
    config: dict[str, Any],
    config_path: Path,
    seeds: list[int],
    device: str,
    resume: bool,
    dry_run: bool,
) -> list[CommandRecord]:
    """Run one formal stage for the requested seeds."""
    if stage == "paper":
        return [_run_paper_stage(config, config_path=config_path, seeds=seeds, dry_run=dry_run)]
    if stage == "mad":
        return [_run_mad_stage(config, config_path=config_path, device=device, dry_run=dry_run)]

    records = []
    for seed in seeds:
        dirs = formal_dirs(config, seed)
        _ensure_dirs(dirs)
        if resume and _stage_metadata_accepted(dirs.reports / f"{stage}_formal_metadata.json"):
            records.append(CommandRecord(stage=stage, seed=seed, command=[], skipped=True))
            continue
        if stage == "mamba":
            records.extend(_run_mamba(config, seed=seed, dirs=dirs, device=device, dry_run=dry_run))
        elif stage == "kan":
            records.extend(_run_kan(config, seed=seed, dirs=dirs, device=device, dry_run=dry_run))
        elif stage == "fusion":
            records.extend(_run_fusion(config, seed=seed, dirs=dirs, dry_run=dry_run))
        elif stage == "conditions":
            records.extend(_run_conditions(config, seed=seed, dirs=dirs, device=device, dry_run=dry_run))
        elif stage == "diffusion":
            records.extend(_run_diffusion(config, seed=seed, dirs=dirs, device=device, dry_run=dry_run))
        elif stage == "physics":
            records.extend(_run_physics(config, seed=seed, dirs=dirs, dry_run=dry_run))
        else:
            msg = f"Unsupported stage: {stage}"
            raise ValueError(msg)
        if not dry_run:
            _write_stage_metadata(stage, config, seed=seed, dirs=dirs, device=device)
    return records


def formal_dirs(config: dict[str, Any], seed: int) -> FormalDirs:
    """Return seed-specific formal directories."""
    root = Path(config.get("output_root", "outputs/mkd_gov/formal")) / f"seed_{int(seed)}"
    return FormalDirs(
        root=root,
        checkpoints=root / "checkpoints",
        scores=root / "anomaly_scores",
        tables=root / "tables",
        reports=root / "reports",
        features=root / "features",
        imputation_results=root / "imputation_results",
        figures=root / "figures",
        configs=root / "configs",
    )


def stage_sequence(stage: str) -> list[str]:
    """Return concrete stages for a user-facing stage name."""
    return list(STAGE_ORDER) if stage == "all" else [stage]


def _run_mamba(
    config: dict[str, Any],
    *,
    seed: int,
    dirs: FormalDirs,
    device: str,
    dry_run: bool,
) -> list[CommandRecord]:
    data = config["data"]
    mamba = config["mamba"]
    commands = [
        [
            sys.executable,
            "scripts/train_mkd_gov_mamba.py",
            "--features",
            data["features_path"],
            "--injected-test",
            data["injected_test_path"],
            "--config",
            mamba["config_path"],
            "--output-dir",
            str(dirs.checkpoints),
            "--max-epochs",
            str(mamba["max_epochs"]),
            "--seed",
            str(seed),
            "--paper-level-result",
            "--device",
            device,
        ],
        [
            sys.executable,
            "scripts/eval_mkd_gov_mamba.py",
            "--features",
            data["features_path"],
            "--injected-test",
            data["injected_test_path"],
            "--labels",
            data["labels_path"],
            "--events",
            data["events_path"],
            "--config",
            mamba["config_path"],
            "--checkpoint-dir",
            str(dirs.checkpoints),
            "--scores-dir",
            str(dirs.scores),
            "--table-dir",
            str(dirs.tables),
            "--report-dir",
            str(dirs.reports),
            "--device",
            device,
        ],
    ]
    return _execute_commands("mamba", seed, commands, dry_run=dry_run)


def _run_kan(
    config: dict[str, Any],
    *,
    seed: int,
    dirs: FormalDirs,
    device: str,
    dry_run: bool,
) -> list[CommandRecord]:
    kan = config["kan"]
    commands = [
        [
            sys.executable,
            "scripts/train_mkd_gov_kan.py",
            "--residual-bank",
            str(dirs.scores / "mamba_residual_bank.parquet"),
            "--config",
            kan["config_path"],
            "--checkpoint-dir",
            str(dirs.checkpoints),
            "--max-epochs",
            str(kan["max_epochs"]),
            "--seed",
            str(seed),
            "--paper-level-result",
            "--device",
            device,
        ],
        [
            sys.executable,
            "scripts/eval_mkd_gov_kan.py",
            "--residual-bank",
            str(dirs.scores / "mamba_residual_bank.parquet"),
            "--mamba-scores",
            str(dirs.scores / "mamba_scores.parquet"),
            "--config",
            kan["config_path"],
            "--checkpoint-dir",
            str(dirs.checkpoints),
            "--scores-dir",
            str(dirs.scores),
            "--table-dir",
            str(dirs.tables),
            "--report-dir",
            str(dirs.reports),
            "--figure-dir",
            str(dirs.figures / "kan_feature_curves"),
            "--device",
            device,
        ],
        [
            sys.executable,
            "scripts/audit_mkd_gov_kan_explanations.py",
            "--explanations",
            str(dirs.reports / "kan_explanations.parquet"),
            "--kan-scores",
            str(dirs.scores / "kan_scores.parquet"),
            "--labels",
            config["data"]["labels_path"],
            "--events",
            config["data"]["events_path"],
            "--table-dir",
            str(dirs.tables),
            "--report",
            str(dirs.reports / "kan_explanation_audit.md"),
        ],
    ]
    return _execute_commands("kan", seed, commands, dry_run=dry_run)


def _run_fusion(config: dict[str, Any], *, seed: int, dirs: FormalDirs, dry_run: bool) -> list[CommandRecord]:
    commands = [
        [
            sys.executable,
            "scripts/eval_mkd_gov_fusion.py",
            "--mamba-timestamp-scores",
            str(dirs.scores / "mamba_timestamp_scores.parquet"),
            "--kan-timestamp-scores",
            str(dirs.scores / "kan_timestamp_scores.parquet"),
            "--mamba-scores",
            str(dirs.scores / "mamba_scores.parquet"),
            "--kan-scores",
            str(dirs.scores / "kan_scores.parquet"),
            "--labels",
            config["data"]["labels_path"],
            "--events",
            config["data"]["events_path"],
            "--config",
            config["fusion"]["config_path"],
            "--scores-dir",
            str(dirs.scores),
            "--table-dir",
            str(dirs.tables),
            "--report-dir",
            str(dirs.reports),
        ],
    ]
    return _execute_commands("fusion", seed, commands, dry_run=dry_run)


def _run_conditions(
    config: dict[str, Any],
    *,
    seed: int,
    dirs: FormalDirs,
    device: str,
    dry_run: bool,
) -> list[CommandRecord]:
    guided_config, diffusion_config = _write_guided_configs(config, seed=seed, dirs=dirs)
    commands = [
        [
            sys.executable,
            "scripts/build_mkd_gov_guided_conditions.py",
            "--config",
            str(guided_config),
            "--diffusion-config",
            str(diffusion_config),
            "--features",
            config["data"]["features_path"],
            "--masks",
            config["data"]["masks_path"],
            "--mask-metadata",
            config["data"]["mask_metadata_path"],
            "--device",
            device,
        ],
    ]
    return _execute_commands("conditions", seed, commands, dry_run=dry_run)


def _run_diffusion(
    config: dict[str, Any],
    *,
    seed: int,
    dirs: FormalDirs,
    device: str,
    dry_run: bool,
) -> list[CommandRecord]:
    guided_config, diffusion_config = _write_guided_configs(config, seed=seed, dirs=dirs)
    if not dry_run:
        _ensure_guided_condition_files(dirs)
    commands = [
        [
            sys.executable,
            "scripts/train_mkd_gov_diffusion.py",
            "--config",
            str(diffusion_config),
            "--features",
            config["data"]["features_path"],
            "--checkpoint",
            str(dirs.checkpoints / "diffusion_only.pt"),
            "--max-epochs",
            str(config["diffusion"]["max_epochs"]),
            "--seed",
            str(seed),
            "--paper-level-result",
            "--device",
            device,
        ],
        [
            sys.executable,
            "scripts/eval_mkd_gov_diffusion.py",
            "--config",
            str(diffusion_config),
            "--features",
            config["data"]["features_path"],
            "--masks",
            config["data"]["masks_path"],
            "--mask-metadata",
            config["data"]["mask_metadata_path"],
            "--checkpoint",
            str(dirs.checkpoints / "diffusion_only.pt"),
            "--result-dir",
            str(dirs.imputation_results),
            "--table-dir",
            str(dirs.tables),
            "--report-dir",
            str(dirs.reports),
            "--device",
            device,
        ],
    ]
    for model in ["mamba", "mamba_kan"]:
        commands.extend(
            [
                [
                    sys.executable,
                    "scripts/train_mkd_gov_guided_diffusion.py",
                    "--config",
                    str(guided_config),
                    "--diffusion-config",
                    str(diffusion_config),
                    "--features",
                    config["data"]["features_path"],
                    "--checkpoint-dir",
                    str(dirs.checkpoints),
                    "--model",
                    model,
                    "--max-epochs",
                    str(config["diffusion"]["max_epochs"]),
                    "--seed",
                    str(seed),
                    "--paper-level-result",
                    "--device",
                    device,
                ],
                [
                    sys.executable,
                    "scripts/eval_mkd_gov_guided_diffusion.py",
                    "--config",
                    str(guided_config),
                    "--diffusion-config",
                    str(diffusion_config),
                    "--features",
                    config["data"]["features_path"],
                    "--checkpoint-dir",
                    str(dirs.checkpoints),
                    "--diffusion-checkpoint",
                    str(dirs.checkpoints / "diffusion_only.pt"),
                    "--model",
                    model,
                    "--result-dir",
                    str(dirs.imputation_results),
                    "--table-dir",
                    str(dirs.tables),
                    "--report-dir",
                    str(dirs.reports),
                    "--device",
                    device,
                ],
            ],
        )
    return _execute_commands("diffusion", seed, commands, dry_run=dry_run)


def _run_physics(config: dict[str, Any], *, seed: int, dirs: FormalDirs, dry_run: bool) -> list[CommandRecord]:
    physics_config = _write_physics_config(config, seed=seed, dirs=dirs)
    commands = [
        [
            sys.executable,
            "scripts/eval_mkd_gov_physical_projection.py",
            "--config",
            str(physics_config),
            "--features",
            config["data"]["features_path"],
        ],
    ]
    return _execute_commands("physics", seed, commands, dry_run=dry_run)


def _run_mad_stage(
    config: dict[str, Any],
    *,
    config_path: Path,
    device: str,
    dry_run: bool,
) -> CommandRecord:
    combined = Path(config.get("output_root", "outputs/mkd_gov/formal")) / "combined"
    command = [
        sys.executable,
        "scripts/eval_mkd_gov_mad_baseline.py",
        "--features",
        config["data"]["features_path"],
        "--injected-test",
        config["data"]["injected_test_path"],
        "--labels",
        config["data"]["labels_path"],
        "--events",
        config["data"]["events_path"],
        "--config",
        str(config_path),
        "--scores-dir",
        str(combined / "anomaly_scores"),
        "--table-dir",
        str(combined / "tables"),
        "--report-dir",
        str(combined / "reports"),
        "--device",
        device,
        "--paper-level-result",
    ]
    if not dry_run:
        _run(command)
    return CommandRecord(stage="mad", seed=None, command=command)


def _run_paper_stage(
    config: dict[str, Any],
    *,
    config_path: Path,
    seeds: list[int],
    dry_run: bool,
) -> CommandRecord:
    if not dry_run:
        combine_seed_artifacts(config, seeds)
        paths = paths_from_config(config_path)
        build_all_paper_tables(
            paths,
            isolation_forest_value=config.get("isolation_forest", {}).get(
                "table_value",
                "not_run_no_new_model_scope",
            ),
            primary_alpha=float(config.get("fusion", {}).get("primary_alpha", 0.7)),
        )
        build_all_paper_figures(paths)
    return CommandRecord(stage="paper", seed=None, command=[sys.executable, "paper_artifacts_internal"])


def combine_seed_artifacts(config: dict[str, Any], seeds: list[int]) -> None:
    """Combine seed-local CSV/parquet artifacts into the formal combined directory."""
    combined = Path(config.get("output_root", "outputs/mkd_gov/formal")) / "combined"
    for subdir in ["anomaly_scores", "tables", "imputation_results", "reports"]:
        (combined / subdir).mkdir(parents=True, exist_ok=True)

    for subdir, suffix in [
        ("anomaly_scores", ".parquet"),
        ("imputation_results", ".parquet"),
        ("tables", ".csv"),
    ]:
        filenames = sorted(
            {
                path.name
                for seed in seeds
                for path in (formal_dirs(config, seed).root / subdir).glob(f"*{suffix}")
            },
        )
        for filename in filenames:
            parts = []
            for seed in seeds:
                path = formal_dirs(config, seed).root / subdir / filename
                if not path.exists():
                    continue
                frame = pd.read_parquet(path) if suffix == ".parquet" else pd.read_csv(path)
                frame["seed"] = int(seed)
                parts.append(frame)
            if not parts:
                continue
            output = combined / subdir / filename
            merged = pd.concat(parts, ignore_index=True)
            if suffix == ".parquet":
                merged.to_parquet(output, index=False)
            else:
                merged.to_csv(output, index=False)


def _write_guided_configs(config: dict[str, Any], *, seed: int, dirs: FormalDirs) -> tuple[Path, Path]:
    diffusion = load_yaml(config["diffusion"]["config_path"])
    guided = load_yaml(config["diffusion"]["guided_config_path"])
    diffusion["seed"] = int(seed)
    diffusion["training"]["max_epochs"] = int(config["diffusion"]["max_epochs"])
    diffusion["training"]["early_stopping_patience"] = int(config["diffusion"]["early_stopping_patience"])
    diffusion["diffusion"]["num_samples"] = int(config["diffusion"]["num_samples"])
    guided["seed"] = int(seed)
    guided["training"]["max_epochs"] = int(config["diffusion"]["max_epochs"])
    guided["training"]["early_stopping_patience"] = int(config["diffusion"]["early_stopping_patience"])
    guided["diffusion"]["num_samples"] = int(config["diffusion"]["num_samples"])
    guided["guidance"]["mamba_checkpoint"] = str(dirs.checkpoints / "mamba_gamma_0_0.pt")
    guided["guidance"]["kan_checkpoint_dir"] = str(dirs.checkpoints)
    guided["guidance"]["fused_timestamp_scores"] = str(
        dirs.scores / "mamba_kan_fused_timestamp_scores.parquet",
    )
    guided["guidance"]["mamba_output"] = str(dirs.features / "guided_conditions_mamba.npz")
    guided["guidance"]["mamba_kan_output"] = str(dirs.features / "guided_conditions_mamba_kan.npz")
    guided["guidance"]["report"] = str(dirs.reports / "guided_condition_acceptance_report.md")
    diffusion_path = dirs.configs / "mkd_gov_diffusion.formal.yaml"
    guided_path = dirs.configs / "mkd_gov_guided_diffusion.formal.yaml"
    _write_yaml(diffusion_path, diffusion)
    _write_yaml(guided_path, guided)
    return guided_path, diffusion_path


def _write_physics_config(config: dict[str, Any], *, seed: int, dirs: FormalDirs) -> Path:
    physics = load_yaml(config["diffusion"]["physics_config_path"])
    physics["seed"] = int(seed)
    physics["data"]["features_path"] = config["data"]["features_path"]
    physics["data"]["input_results"] = {
        "Diffusion-only": str(dirs.imputation_results / "diffusion_only_guided_masks.parquet"),
        "Mamba-guided": str(dirs.imputation_results / "mamba_guided_diffusion.parquet"),
        "Mamba-KAN-guided": str(dirs.imputation_results / "mamba_kan_guided_diffusion.parquet"),
    }
    physics["projection"]["pf_rho_primary"] = float(config["physics"]["pf_rho_primary"])
    physics["outputs"]["result_dir"] = str(dirs.imputation_results)
    physics["outputs"]["table_dir"] = str(dirs.tables)
    physics["outputs"]["report_dir"] = str(dirs.reports)
    path = dirs.configs / "mkd_gov_physics.formal.yaml"
    _write_yaml(path, physics)
    return path


def _execute_commands(
    stage: str,
    seed: int,
    commands: list[list[str]],
    *,
    dry_run: bool,
) -> list[CommandRecord]:
    records = []
    for command in commands:
        if not dry_run:
            _run(command)
        records.append(CommandRecord(stage=stage, seed=seed, command=command))
    return records


def _run(command: list[str]) -> None:
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def _write_stage_metadata(
    stage: str,
    config: dict[str, Any],
    *,
    seed: int,
    dirs: FormalDirs,
    device: str,
) -> None:
    max_epochs = _stage_max_epochs(stage, config)
    _assert_stage_reports_accepted(stage, dirs)
    accepted = True
    metadata = build_formal_metadata(
        stage=stage,
        training_mode=_stage_training_mode(stage),
        paper_level_result=True,
        random_seed=seed,
        max_epochs=max_epochs,
        best_epoch=None,
        early_stopping_metric="validation_loss_or_stage_metric",
        device=device,
        input_files=[
            config["data"]["features_path"],
            config["data"]["injected_test_path"],
            config["data"]["labels_path"],
            config["data"]["events_path"],
        ],
        output_files=_stage_outputs(stage, dirs),
        accepted=accepted,
    )
    write_metadata(dirs.reports / f"{stage}_formal_metadata.json", metadata)
    _append_metadata_to_stage_reports(stage, dirs, metadata)


def _stage_training_mode(stage: str) -> str:
    """Return paper-facing training mode for formal metadata."""
    return "formal_training" if stage in TRAINING_STAGES else "formal_evaluation"


def _stage_max_epochs(stage: str, config: dict[str, Any]) -> int:
    if stage == "mamba":
        return int(config["mamba"]["max_epochs"])
    if stage == "kan":
        return int(config["kan"]["max_epochs"])
    if stage == "diffusion":
        return int(config["diffusion"]["max_epochs"])
    return 0


def _stage_outputs(stage: str, dirs: FormalDirs) -> list[Path]:
    patterns = {
        "mamba": [dirs.scores / "mamba_scores.parquet", dirs.scores / "mamba_residual_bank.parquet"],
        "kan": [dirs.scores / "kan_scores.parquet", dirs.reports / "kan_explanations.parquet"],
        "fusion": [dirs.scores / "mamba_kan_fused_timestamp_scores.parquet"],
        "conditions": [
            dirs.features / "guided_conditions_mamba.npz",
            dirs.features / "guided_conditions_mamba_kan.npz",
        ],
        "diffusion": [
            dirs.imputation_results / "diffusion_only_guided_masks.parquet",
            dirs.imputation_results / "mamba_guided_diffusion.parquet",
            dirs.imputation_results / "mamba_kan_guided_diffusion.parquet",
        ],
        "physics": [dirs.tables / "table_physics_metrics_before_after_projection.csv"],
    }
    return patterns.get(stage, [])


def _stage_report_paths(stage: str, dirs: FormalDirs) -> list[Path]:
    reports = {
        "mamba": [dirs.reports / "mamba_baseline_acceptance_report.md"],
        "kan": [dirs.reports / "kan_acceptance_report.md"],
        "fusion": [dirs.reports / "mamba_kan_fusion_acceptance_report.md"],
        "conditions": [dirs.reports / "guided_condition_acceptance_report.md"],
        "diffusion": [
            dirs.reports / "diffusion_only_acceptance_report.md",
            dirs.reports / "guided_diffusion_acceptance_report.md",
        ],
        "physics": [dirs.reports / "physical_projection_acceptance_report.md"],
    }
    return reports.get(stage, [])


def _assert_stage_reports_accepted(stage: str, dirs: FormalDirs) -> None:
    """Fail the formal run if required acceptance reports are missing or rejected."""
    missing_or_rejected = [
        path
        for path in _stage_report_paths(stage, dirs)
        if not _report_is_accepted(path)
    ]
    if missing_or_rejected:
        formatted = ", ".join(str(path) for path in missing_or_rejected)
        msg = f"Formal stage {stage} did not pass acceptance report checks: {formatted}"
        raise RuntimeError(msg)


def _report_is_accepted(path: Path) -> bool:
    if not path.exists():
        return False
    text = path.read_text(encoding="utf-8").lower()
    return "accepted: yes" in text or "accepted = yes" in text


def _append_metadata_to_stage_reports(stage: str, dirs: FormalDirs, metadata: dict[str, Any]) -> None:
    """Append common formal metadata to stage acceptance report markdown files."""
    section = _formal_metadata_markdown(metadata)
    for path in _stage_report_paths(stage, dirs):
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        marker = "\n## Formal Run Metadata\n"
        if marker in text:
            text = text.split(marker, maxsplit=1)[0].rstrip() + "\n"
        else:
            text = text.rstrip() + "\n"
        path.write_text(text + section, encoding="utf-8")


def _formal_metadata_markdown(metadata: dict[str, Any]) -> str:
    output_lines = "\n".join(f"  - `{path}`" for path in metadata["output_files"])
    if not output_lines:
        output_lines = "  - none"
    return (
        "\n## Formal Run Metadata\n\n"
        f"- training_mode = {metadata['training_mode']}\n"
        f"- paper_level_result = {str(metadata['paper_level_result']).lower()}\n"
        f"- random_seed = {metadata['random_seed']}\n"
        f"- max_epochs = {metadata['max_epochs']}\n"
        f"- device = {metadata['device']}\n"
        f"- accepted = {_yes_no(bool(metadata['accepted']))}\n"
        "- output_files:\n"
        f"{output_lines}\n"
    )


def _ensure_guided_condition_files(dirs: FormalDirs) -> None:
    """Require seed-specific guided conditions before guided diffusion evaluation."""
    required = [
        dirs.features / "guided_conditions_mamba.npz",
        dirs.features / "guided_conditions_mamba_kan.npz",
    ]
    missing = [path for path in required if not path.exists()]
    if missing:
        formatted = ", ".join(str(path) for path in missing)
        msg = (
            "Guided diffusion requires seed-specific condition files. "
            "Run `--stage conditions` for this seed before `--stage diffusion`. "
            f"Missing: {formatted}"
        )
        raise FileNotFoundError(msg)


def _stage_metadata_accepted(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    return bool(payload.get("accepted"))


def _ensure_dirs(dirs: FormalDirs) -> None:
    for path in dirs.__dict__.values():
        Path(path).mkdir(parents=True, exist_ok=True)


def _write_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


if __name__ == "__main__":
    raise SystemExit(main())
