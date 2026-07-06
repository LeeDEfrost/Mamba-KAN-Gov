"""Build mask-aware Mamba and Mamba-KAN guided diffusion conditions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from steelpark_data_quality.mkd_gov.diffusion_dataset import load_diffusion_config  # noqa: E402
from steelpark_data_quality.mkd_gov.guided_conditions import (  # noqa: E402
    build_guided_condition_bundles,
    format_guided_condition_report,
    load_guided_diffusion_config,
    save_guided_condition_bundle,
)

DEFAULT_CONFIG = "configs/mkd_gov_guided_diffusion.yaml"
DEFAULT_DIFFUSION_CONFIG = "configs/mkd_gov_diffusion.yaml"


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""
    parser = argparse.ArgumentParser(description="Build MKD-Gov guided diffusion conditions.")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--diffusion-config", default=DEFAULT_DIFFUSION_CONFIG)
    parser.add_argument("--features", default=None)
    parser.add_argument("--masks", default=None)
    parser.add_argument("--mask-metadata", default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return parser


def main(argv: list[str] | None = None) -> int:
    """Build guided-condition NPZ artifacts."""
    args = build_parser().parse_args(argv)
    guided_config = load_guided_diffusion_config(args.config)
    diffusion_config = load_diffusion_config(args.diffusion_config)
    feature_path = args.features or guided_config["data"]["features_path"]
    masks_path = args.masks or guided_config["data"]["masks_path"]
    mask_metadata_path = args.mask_metadata or guided_config["data"]["mask_metadata_path"]
    features = pd.read_parquet(feature_path)
    mamba_bundle, mamba_kan_bundle, summary = build_guided_condition_bundles(
        features=features,
        diffusion_config=diffusion_config,
        guided_config=guided_config,
        masks_path=masks_path,
        mask_metadata_path=mask_metadata_path,
        device=args.device,
    )
    save_guided_condition_bundle(guided_config["guidance"]["mamba_output"], mamba_bundle)
    save_guided_condition_bundle(guided_config["guidance"]["mamba_kan_output"], mamba_kan_bundle)
    report_path = Path(guided_config["guidance"]["report"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(format_guided_condition_report(summary), encoding="utf-8")
    accepted = all(bool(value) for value in summary.values() if isinstance(value, bool))
    print(
        json.dumps(
            {
                "accepted": accepted,
                "mamba_output": guided_config["guidance"]["mamba_output"],
                "mamba_kan_output": guided_config["guidance"]["mamba_kan_output"],
                "report": str(report_path),
                "n_masks": int(summary["n_masks"]),
                "n_test": int(summary["n_test"]),
            },
            indent=2,
            ensure_ascii=True,
        ),
    )
    return 0 if accepted else 2


if __name__ == "__main__":
    raise SystemExit(main())
