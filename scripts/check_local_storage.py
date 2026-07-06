"""Check local storage for the Benchmark A + Gwangyang weather workflow."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from steelpark_data_quality.local.data_layout import (  # noqa: E402
    validate_local_data_layout,
)
from steelpark_data_quality.local.storage import (  # noqa: E402
    DATA_ROOT_ENV,
    get_data_root,
    get_disk_usage,
)

WARN_FREE_GB = 50.0
MIN_FREE_GB = 20.0


def main() -> int:
    """Print local storage status and return non-zero below the hard free-space floor."""
    data_root = get_data_root()
    usage = get_disk_usage(data_root)
    layout = validate_local_data_layout(data_root)
    print(f"Current working directory: {Path.cwd()}")
    print(f"{DATA_ROOT_ENV}: {os.environ.get(DATA_ROOT_ENV, '<not set>')}")
    print(f"Resolved data root: {data_root}")
    print(f"Free disk space: {usage['free_gb']:.2f} GB")
    print(f"Required local layout ready: {layout['is_ready']}")
    if layout["missing_dirs"]:
        print("Missing local layout directories:")
        print(json.dumps(layout["missing_dirs"], indent=2, ensure_ascii=True))
    if float(usage["free_gb"]) < MIN_FREE_GB:
        print(f"ERROR: free disk space is below {MIN_FREE_GB:.0f} GB.")
        return 1
    if float(usage["free_gb"]) < WARN_FREE_GB:
        print(f"WARNING: free disk space is below {WARN_FREE_GB:.0f} GB.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
