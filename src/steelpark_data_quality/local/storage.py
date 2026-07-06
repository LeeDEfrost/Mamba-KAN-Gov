"""Local storage utilities for bounded scientific data workflows."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from steelpark_data_quality.config import PROJECT_ROOT

DATA_ROOT_ENV = "STEELPARK_DATA_ROOT"
BYTES_PER_GB = 1024**3


def get_data_root() -> Path:
    """Return the local data root, defaulting to the repository data directory."""
    configured = os.environ.get(DATA_ROOT_ENV)
    if configured:
        return Path(os.path.expandvars(configured)).expanduser().resolve()
    return (PROJECT_ROOT / "data").resolve()


def expand_path_template(path: str) -> Path:
    """Expand STEELPARK_DATA_ROOT templates and resolve repository-relative paths."""
    expanded = path.replace("${STEELPARK_DATA_ROOT}", str(get_data_root()))
    expanded = os.path.expandvars(expanded)
    resolved = Path(expanded).expanduser()
    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved
    return resolved.resolve()


def get_disk_usage(path: Path) -> dict[str, float | int | str]:
    """Return disk usage for the closest existing parent of a path."""
    target = Path(path).expanduser()
    probe = target if target.exists() else _nearest_existing_parent(target)
    usage = shutil.disk_usage(probe)
    return {
        "path": str(target.resolve() if target.exists() else target),
        "probe_path": str(probe.resolve()),
        "total_bytes": int(usage.total),
        "used_bytes": int(usage.used),
        "free_bytes": int(usage.free),
        "total_gb": usage.total / BYTES_PER_GB,
        "used_gb": usage.used / BYTES_PER_GB,
        "free_gb": usage.free / BYTES_PER_GB,
    }


def assert_min_free_space(path: Path, min_free_gb: float) -> None:
    """Raise RuntimeError when the target disk has less than the required free space."""
    usage = get_disk_usage(path)
    free_gb = float(usage["free_gb"])
    if free_gb < min_free_gb:
        msg = (
            f"Insufficient free disk space for {path}: "
            f"{free_gb:.2f} GB available, {min_free_gb:.2f} GB required."
        )
        raise RuntimeError(msg)


def estimate_file_or_dir_size(path: Path) -> int:
    """Estimate a file or directory size in bytes without modifying the filesystem."""
    target = Path(path)
    if not target.exists():
        return 0
    if target.is_file():
        return target.stat().st_size
    total = 0
    for child in target.rglob("*"):
        if child.is_file():
            total += child.stat().st_size
    return total


def _nearest_existing_parent(path: Path) -> Path:
    current = path.resolve(strict=False)
    for candidate in [current, *current.parents]:
        if candidate.exists():
            return candidate
    return Path.cwd()
