"""Project paths and configuration helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
DEFAULT_REGISTRY_PATH = CONFIG_DIR / "datasets.yaml"
DEFAULT_QUALITY_RULES_PATH = CONFIG_DIR / "quality_rules.yaml"


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file and return an empty dictionary for empty files."""
    resolved_path = Path(path)
    with resolved_path.open("r", encoding="utf-8") as file:
        loaded = yaml.safe_load(file)
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        msg = f"Expected a YAML mapping in {resolved_path}, got {type(loaded).__name__}."
        raise ValueError(msg)
    return loaded


def ensure_directory(path: str | Path) -> Path:
    """Create a directory if it does not exist and return it as a Path."""
    resolved_path = Path(path)
    resolved_path.mkdir(parents=True, exist_ok=True)
    return resolved_path

