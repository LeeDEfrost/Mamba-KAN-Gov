"""Build MKD-Gov paper figures."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from steelpark_data_quality.mkd_gov.paper_artifacts import (  # noqa: E402
    build_all_paper_figures,
    paths_from_config,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build MKD-Gov paper figures.")
    parser.add_argument("--config", default="configs/mkd_gov_formal.yaml")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    paths = paths_from_config(args.config)
    written = build_all_paper_figures(paths)
    print(json.dumps({name: str(path) for name, path in written.items()}, indent=2, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
