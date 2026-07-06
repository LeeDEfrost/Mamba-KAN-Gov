"""Benchmark split configuration loading and validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, model_validator

from steelpark_data_quality.config import CONFIG_DIR, load_yaml

DEFAULT_SPLITS_PATH = CONFIG_DIR / "benchmark_splits.yaml"


class ChronologicalSplit(BaseModel):
    """Chronological train/validation/test fractions."""

    model_config = ConfigDict(extra="forbid")

    method: str
    train: float
    validation: float
    test: float
    leakage_policy: str

    @model_validator(mode="after")
    def validate_fraction_sum(self) -> ChronologicalSplit:
        """Validate split fractions."""
        if self.method == "chronological_fraction":
            total = self.train + self.validation + self.test
            if abs(total - 1.0) > 1e-9:
                msg = f"Split fractions must sum to 1.0, got {total}."
                raise ValueError(msg)
        return self


class DomainAwareSplit(BaseModel):
    """Domain-aware split for pretraining and target adaptation."""

    model_config = ConfigDict(extra="allow")

    method: str
    pretrain: dict[str, Any]
    target: dict[str, Any]
    leakage_policy: str

    @model_validator(mode="after")
    def validate_sections(self) -> DomainAwareSplit:
        """Validate pretrain and target sections."""
        if self.method != "domain_aware":
            return self
        pretrain_total = (
            float(self.pretrain.get("train", 0.0))
            + float(self.pretrain.get("validation", 0.0))
            + float(self.pretrain.get("test", 0.0))
        )
        if abs(pretrain_total - 1.0) > 1e-9:
            msg = f"Pretrain split fractions must sum to 1.0, got {pretrain_total}."
            raise ValueError(msg)
        if "dataset" not in self.target:
            msg = "Domain-aware target split must define a target dataset."
            raise ValueError(msg)
        return self


def load_benchmark_splits(path: str | Path = DEFAULT_SPLITS_PATH) -> dict[str, BaseModel]:
    """Load and validate all benchmark split profiles."""
    payload = load_yaml(path)
    validated: dict[str, BaseModel] = {}
    for split_id, config in payload.items():
        method = config.get("method")
        if method == "chronological_fraction":
            validated[split_id] = ChronologicalSplit.model_validate(config)
        elif method == "domain_aware":
            validated[split_id] = DomainAwareSplit.model_validate(config)
        else:
            msg = f"Unsupported split method for '{split_id}': {method}."
            raise ValueError(msg)
    return validated
