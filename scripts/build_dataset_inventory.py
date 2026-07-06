"""Build dataset inventory reports from the registry YAML file."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from steelpark_data_quality.config import DEFAULT_REGISTRY_PATH, REPORTS_DIR  # noqa: E402
from steelpark_data_quality.registry import write_inventory_reports  # noqa: E402


def main() -> int:
    """Generate CSV and Markdown dataset inventory reports."""
    dataframe = write_inventory_reports(
        registry_path=DEFAULT_REGISTRY_PATH,
        output_csv=REPORTS_DIR / "dataset_inventory.csv",
        output_md=REPORTS_DIR / "dataset_inventory.md",
    )
    print(f"Wrote dataset inventory with {len(dataframe)} registered dataset(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
