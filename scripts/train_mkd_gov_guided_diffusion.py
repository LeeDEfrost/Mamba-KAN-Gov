"""Train MKD-Gov Mamba-guided or Mamba-KAN-guided diffusion imputer."""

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

from steelpark_data_quality.mkd_gov.diffusion_dataset import load_diffusion_config, prepare_diffusion_data  # noqa: E402
from steelpark_data_quality.mkd_gov.diffusion_imputer import resolve_device  # noqa: E402
from steelpark_data_quality.mkd_gov.guided_conditions import load_guided_diffusion_config  # noqa: E402
from steelpark_data_quality.mkd_gov.guided_diffusion_dataset import (  # noqa: E402
    GuidedDiffusionWindowDataset,
    guidance_dim_for_mode,
)
from steelpark_data_quality.mkd_gov.guided_diffusion_imputer import (  # noqa: E402
    guided_checkpoint_payload,
    make_guided_diffusion_model,
    train_guided_diffusion_model,
)

DEFAULT_CONFIG = "configs/mkd_gov_guided_diffusion.yaml"
DEFAULT_DIFFUSION_CONFIG = "configs/mkd_gov_diffusion.yaml"
DEFAULT_FEATURES = "data/processed/mkd_gov/mkd_features.parquet"
DEFAULT_CHECKPOINT_DIR = "outputs/mkd_gov/checkpoints"


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    parser = argparse.ArgumentParser(description="Train MKD-Gov guided diffusion imputer.")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--diffusion-config", default=DEFAULT_DIFFUSION_CONFIG)
    parser.add_argument("--features", default=DEFAULT_FEATURES)
    parser.add_argument("--checkpoint-dir", default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--model", choices=["mamba", "mamba_kan"], default="mamba")
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--paper-level-result", action="store_true")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run guided diffusion training."""
    args = build_parser().parse_args(argv)
    guided_config = load_guided_diffusion_config(args.config)
    diffusion_config = load_diffusion_config(args.diffusion_config)
    config = {**diffusion_config, **guided_config}
    seed = int(args.seed if args.seed is not None else config.get("seed", 20_260_705))
    config["seed"] = seed
    torch.manual_seed(seed)
    features = pd.read_parquet(args.features)
    prepared = prepare_diffusion_data(features, diffusion_config)
    window = config["window"]
    train_dataset = GuidedDiffusionWindowDataset(
        prepared.train_values,
        prepared.train_context,
        window_length=int(window["length"]),
        stride=int(window["stride_train"]),
        seed=int(config["seed"]),
        guidance_mode=args.model,
    )
    validation_dataset = GuidedDiffusionWindowDataset(
        prepared.validation_values,
        prepared.validation_context,
        window_length=int(window["length"]),
        stride=int(window["stride_train"]),
        seed=int(config["seed"]) + 100_000,
        guidance_mode=args.model,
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
    model = make_guided_diffusion_model(
        config,
        target_dim=len(prepared.target_variables),
        context_dim=len(prepared.context_columns),
        guidance_dim=guidance_dim_for_mode(args.model),
    )
    model, train_summary = train_guided_diffusion_model(
        model,
        train_loader,
        validation_loader,
        config,
        device=device,
        max_epochs=args.max_epochs,
    )
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else _default_checkpoint(args)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        guided_checkpoint_payload(
            model=model,
            config=config,
            scaler=prepared.scaler,
            target_variables=prepared.target_variables,
            context_columns=prepared.context_columns,
            train_summary=train_summary,
            guidance_mode=args.model,
        ),
        checkpoint_path,
    )
    print(
        json.dumps(
            {
                "device": device,
                "seed": seed,
                "paper_level_result": bool(args.paper_level_result),
                "model": args.model,
                "checkpoint": str(checkpoint_path),
                "epochs_trained": int(train_summary.epochs_trained),
                "best_validation_loss": float(train_summary.best_validation_loss),
                "train_windows": int(len(train_dataset)),
                "validation_windows": int(len(validation_dataset)),
                "input_policy": "guided_diffusion_no_score_conditioning",
            },
            indent=2,
            ensure_ascii=True,
        ),
    )
    return 0


def _default_checkpoint(args: argparse.Namespace) -> Path:
    name = "mamba_guided_diffusion.pt" if args.model == "mamba" else "mamba_kan_guided_diffusion.pt"
    return Path(args.checkpoint_dir) / name


if __name__ == "__main__":
    raise SystemExit(main())
