"""Train MKD-Gov KAN residual explainers."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from steelpark_data_quality.mkd_gov.kan_residual import (  # noqa: E402
    checkpoint_payload,
    kan_checkpoint_path,
    load_kan_config,
    prepare_kan_training_data,
    train_kan_model,
)
from steelpark_data_quality.mkd_gov.mamba_residual import resolve_device  # noqa: E402

DEFAULT_RESIDUAL_BANK = "outputs/mkd_gov/anomaly_scores/mamba_residual_bank.parquet"
DEFAULT_CONFIG = "configs/mkd_gov_kan.yaml"
DEFAULT_CHECKPOINT_DIR = "outputs/mkd_gov/checkpoints"


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    parser = argparse.ArgumentParser(description="Train MKD-Gov KAN residual explainers.")
    parser.add_argument("--residual-bank", default=DEFAULT_RESIDUAL_BANK)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--checkpoint-dir", default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--target-variable", default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--paper-level-result", action="store_true")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return parser


def main(argv: list[str] | None = None) -> int:
    """Train KAN explainers."""
    args = build_parser().parse_args(argv)
    config = load_kan_config(args.config)
    residual_bank = pd.read_parquet(args.residual_bank)
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    seed = int(args.seed if args.seed is not None else config.get("seed", 20_260_705))
    config["seed"] = seed

    groups = residual_bank[["gamma", "target_variable"]].drop_duplicates()
    if args.gamma is not None:
        groups = groups[groups["gamma"].astype(float) == float(args.gamma)]
    if args.target_variable is not None:
        groups = groups[groups["target_variable"].astype(str) == str(args.target_variable)]
    groups = groups.sort_values(["gamma", "target_variable"]).reset_index(drop=True)
    summaries = []
    for row in groups.to_dict("records"):
        gamma = float(row["gamma"])
        target_variable = str(row["target_variable"])
        torch.manual_seed(seed)
        training_data = prepare_kan_training_data(
            residual_bank,
            config,
            gamma=gamma,
            target_variable=target_variable,
        )
        model, train_summary = train_kan_model(
            training_data,
            config,
            device=device,
            max_epochs=args.max_epochs,
            seed=seed,
        )
        path = kan_checkpoint_path(checkpoint_dir, gamma, target_variable)
        torch.save(
            checkpoint_payload(
                model=model,
                training_data=training_data,
                config=config,
                gamma=gamma,
                target_variable=target_variable,
                train_summary=train_summary,
            ),
            path,
        )
        summaries.append(
            {
                "gamma": gamma,
                "target_variable": target_variable,
                "checkpoint": str(path),
                "epochs_trained": train_summary["epochs_trained"],
                "best_validation_loss": train_summary["best_validation_loss"],
                "train_rows": train_summary["train_rows"],
                "validation_rows": train_summary["validation_rows"],
            },
        )

    print(
        json.dumps(
            {
                "device": device,
                "seed": seed,
                "paper_level_result": bool(args.paper_level_result),
                "models": summaries,
            },
            indent=2,
            ensure_ascii=True,
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
