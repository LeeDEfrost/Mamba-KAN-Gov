"""Local data directory layout creation and validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

LOCAL_LAYOUT_DIRS = [
    "raw/uci_steel",
    "raw/era5_gwangyang",
    "interim/uci_steel",
    "interim/era5_gwangyang",
    "processed/uci_steel",
    "processed/era5_gwangyang",
    "processed/benchmark_a_steel_quality",
    "processed/benchmark_a_steel_weather",
    "metadata",
    "manifests",
    "reports",
    "logs",
    "cache",
]


def create_local_data_layout(data_root: Path, dry_run: bool = True) -> dict[str, Any]:
    """Create or dry-run the local data layout without deleting existing files."""
    root = Path(data_root).expanduser().resolve()
    planned = [root / relative for relative in LOCAL_LAYOUT_DIRS]
    existing = [path for path in planned if path.exists()]
    missing = [path for path in planned if not path.exists()]
    created: list[Path] = []

    if not dry_run:
        for path in missing:
            path.mkdir(parents=True, exist_ok=True)
            created.append(path)

    return {
        "data_root": str(root),
        "dry_run": dry_run,
        "planned_dirs": [str(path) for path in planned],
        "existing_dirs": [str(path) for path in existing],
        "missing_dirs": [str(path) for path in missing],
        "created_dirs": [str(path) for path in created],
        "status": "dry_run_complete" if dry_run else "layout_ready",
    }


def validate_local_data_layout(data_root: Path) -> dict[str, Any]:
    """Validate whether the expected local data layout exists."""
    root = Path(data_root).expanduser().resolve()
    expected = [root / relative for relative in LOCAL_LAYOUT_DIRS]
    existing = [path for path in expected if path.exists()]
    missing = [path for path in expected if not path.exists()]
    return {
        "data_root": str(root),
        "is_ready": not missing,
        "expected_dirs": [str(path) for path in expected],
        "existing_dirs": [str(path) for path in existing],
        "missing_dirs": [str(path) for path in missing],
    }
