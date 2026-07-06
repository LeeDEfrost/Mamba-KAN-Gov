"""Train MKD-Gov diffusion-only imputation baseline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from steelpark_data_quality.mkd_gov.diffusion_dataset import (  # noqa: E402
    DiffusionWindowDataset,
    load_diffusion_config,
    prepare_diffusion_data,
)
from steelpark_data_quality.mkd_gov.diffusion_imputer import (  # noqa: E402
    checkpoint_payload,
    make_diffusion_model,
    resolve_device,
    train_diffusion_model,
)

DEFAULT_CONFIG = "configs/mkd_gov_diffusion.yaml"
DEFAULT_FEATURES = "data/processed/mkd_gov/mkd_features.parquet"
DEFAULT_CHECKPOINT = "outputs/mkd_gov/checkpoints/diffusion_only.pt"


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    parser = argparse.ArgumentParser(description="Train MKD-Gov diffusion-only imputer.")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--features", default=DEFAULT_FEATURES)
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--paper-level-result", action="store_true")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run diffusion-only training."""
    args = build_parser().parse_args(argv)
    config = load_diffusion_config(args.config)
    seed = int(args.seed if args.seed is not None else config.get("seed", 20_260_705))
    config["seed"] = seed
    torch.manual_seed(seed)
    features = pd.read_parquet(args.features)
    prepared = prepare_diffusion_data(features, config)
    window = config["window"]
    train_dataset = DiffusionWindowDataset(
        prepared.train_values,
        prepared.train_context,
        window_length=int(window["length"]),
        stride=int(window["stride_train"]),
        seed=int(config["seed"]),
    )
    validation_dataset = DiffusionWindowDataset(
        prepared.validation_values,
        prepared.validation_context,
        window_length=int(window["length"]),
        stride=int(window["stride_train"]),
        seed=int(config["seed"]) + 100_000,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=True,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=False,
    )
    device = resolve_device(args.device)
    model = make_diffusion_model(
        config,
        target_dim=len(prepared.target_variables),
        context_dim=len(prepared.context_columns),
    )
    model, train_summary = train_diffusion_model(
        model,
        train_loader,
        validation_loader,
        config,
        device=device,
        max_epochs=args.max_epochs,
    )
    checkpoint_path = Path(args.checkpoint)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        checkpoint_payload(
            model=model,
            config=config,
            scaler=prepared.scaler,
            target_variables=prepared.target_variables,
            context_columns=prepared.context_columns,
            train_summary=train_summary,
        ),
        checkpoint_path,
    )
    print(
        json.dumps(
            {
                "device": device,
                "seed": seed,
                "paper_level_result": bool(args.paper_level_result),
                "checkpoint": str(checkpoint_path),
                "epochs_trained": int(train_summary.epochs_trained),
                "best_validation_loss": float(train_summary.best_validation_loss),
                "train_windows": int(len(train_dataset)),
                "validation_windows": int(len(validation_dataset)),
                "input_policy": "diffusion_only_no_mamba_kan_fusion_scores",
            },
            indent=2,
            ensure_ascii=True,
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
