"""Collect registry metadata and generate dataset collection reports."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from steelpark_data_quality.config import DEFAULT_REGISTRY_PATH  # noqa: E402
from steelpark_data_quality.registry import write_inventory_reports  # noqa: E402
from steelpark_data_quality.reports import (  # noqa: E402
    write_collection_reports,
    write_metadata_files,
)


def main() -> int:
    """Generate metadata JSON and reports from the dataset registry."""
    records = write_metadata_files(DEFAULT_REGISTRY_PATH)
    write_inventory_reports(DEFAULT_REGISTRY_PATH)
    write_collection_reports(DEFAULT_REGISTRY_PATH)
    print(f"Wrote metadata for {len(records)} registered dataset(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
