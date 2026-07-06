"""Train MKD-Gov Mamba residual baseline models."""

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

from steelpark_data_quality.mkd_gov.mamba_residual import (  # noqa: E402
    checkpoint_path_for_gamma,
    checkpoint_payload,
    configured_gammas,
    load_mamba_config,
    prepare_gamma_data,
    resolve_device,
    train_gamma_model,
)

DEFAULT_FEATURES = "data/processed/mkd_gov/mkd_features.parquet"
DEFAULT_INJECTED = "outputs/mkd_gov/features/anomaly_injected_test.parquet"
DEFAULT_OUTPUT_DIR = "outputs/mkd_gov/checkpoints"
DEFAULT_CONFIG = "configs/mkd_gov_mamba.yaml"


def build_parser() -> argparse.ArgumentParser:
    """Build command-line parser."""
    parser = argparse.ArgumentParser(description="Train MKD-Gov Mamba residual baseline.")
    parser.add_argument("--features", default=DEFAULT_FEATURES, help="MKD-Gov feature parquet.")
    parser.add_argument("--injected-test", default=DEFAULT_INJECTED, help="Injected test parquet.")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="Mamba config YAML.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Checkpoint output dir.")
    parser.add_argument("--gamma", type=float, default=None, help="Train only one gamma.")
    parser.add_argument("--max-epochs", type=int, default=None, help="Override max epochs.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument(
        "--paper-level-result",
        action="store_true",
        help="Mark this run as a formal paper-level result in CLI output.",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Device.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run training."""
    args = build_parser().parse_args(argv)
    config = load_mamba_config(args.config)
    features = pd.read_parquet(args.features)
    injected = pd.read_parquet(args.injected_test)
    gammas = [float(args.gamma)] if args.gamma is not None else configured_gammas(config)
    seed = int(args.seed if args.seed is not None else config.get("seed", 20_260_705))
    config["seed"] = seed
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    results = []
    for gamma in gammas:
        torch.manual_seed(seed)
        prepared = prepare_gamma_data(
            features,
            injected,
            gamma=gamma,
            sequence_length=int(config["sequence_length"]),
            horizon=int(config["horizon"]),
        )
        model, train_summary = train_gamma_model(
            prepared,
            config,
            device=device,
            max_epochs=args.max_epochs,
        )
        checkpoint_path = checkpoint_path_for_gamma(output_dir, gamma)
        torch.save(
            checkpoint_payload(
                model=model,
                prepared=prepared,
                config=config,
                train_summary=train_summary,
            ),
            checkpoint_path,
        )
        results.append(
            {
                "gamma": gamma,
                "checkpoint": str(checkpoint_path),
                "epochs_trained": train_summary["epochs_trained"],
                "best_validation_loss": train_summary["best_validation_loss"],
            },
        )
    print(
        json.dumps(
            {
                "device": device,
                "seed": seed,
                "paper_level_result": bool(args.paper_level_result),
                "trained": results,
            },
            indent=2,
            ensure_ascii=True,
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
