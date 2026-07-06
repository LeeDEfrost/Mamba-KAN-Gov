"""Formal experiment metadata helpers for MKD-Gov."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


SMALL_TEXT_SUFFIXES = {
    ".csv",
    ".json",
    ".md",
    ".py",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
DEFAULT_SMALL_FILE_LIMIT_BYTES = 5_000_000

REQUIRED_METADATA_FIELDS = (
    "training_mode",
    "paper_level_result",
    "random_seed",
    "max_epochs",
    "best_epoch",
    "early_stopping_metric",
    "device",
    "input_files_hash_or_timestamp",
    "output_files",
    "accepted",
)


def file_fingerprint(
    path: str | Path,
    *,
    small_file_limit_bytes: int = DEFAULT_SMALL_FILE_LIMIT_BYTES,
) -> dict[str, Any]:
    """Return SHA256 for small source/config files and size/mtime for large artifacts."""
    resolved = Path(path)
    if not resolved.exists():
        return {"path": str(resolved), "exists": False}

    stat = resolved.stat()
    payload: dict[str, Any] = {
        "path": str(resolved),
        "exists": True,
        "size": int(stat.st_size),
        "last_modified": datetime.fromtimestamp(stat.st_mtime, tz=UTC).isoformat(),
    }
    if (
        resolved.suffix.lower() in SMALL_TEXT_SUFFIXES
        and stat.st_size <= int(small_file_limit_bytes)
    ):
        payload["sha256"] = _sha256(resolved)
    else:
        payload["fingerprint_policy"] = "size_last_modified_for_large_artifact"
    return payload


def input_file_fingerprints(paths: list[str | Path] | tuple[str | Path, ...]) -> dict[str, Any]:
    """Build a stable mapping of input path to file fingerprint."""
    return {str(path): file_fingerprint(path) for path in paths}


def build_formal_metadata(
    *,
    training_mode: str,
    paper_level_result: bool,
    random_seed: int | None,
    max_epochs: int | None,
    best_epoch: int | None,
    early_stopping_metric: str | None,
    device: str,
    input_files: list[str | Path] | tuple[str | Path, ...],
    output_files: list[str | Path] | tuple[str | Path, ...],
    accepted: bool,
    stage: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the common metadata payload for formal and validation reports."""
    metadata: dict[str, Any] = {
        "stage": stage or "unspecified",
        "created_at": datetime.now(tz=UTC).isoformat(),
        "training_mode": training_mode,
        "paper_level_result": bool(paper_level_result),
        "random_seed": None if random_seed is None else int(random_seed),
        "max_epochs": None if max_epochs is None else int(max_epochs),
        "best_epoch": None if best_epoch is None else int(best_epoch),
        "early_stopping_metric": early_stopping_metric or "",
        "device": str(device),
        "input_files_hash_or_timestamp": input_file_fingerprints(input_files),
        "output_files": [str(path) for path in output_files],
        "accepted": bool(accepted),
    }
    if extra:
        metadata["extra"] = extra
    validate_metadata(metadata)
    return metadata


def validation_metadata(
    *,
    training_mode: str,
    output_files: list[str | Path] | tuple[str | Path, ...] = (),
    input_files: list[str | Path] | tuple[str | Path, ...] = (),
    accepted: bool = True,
    stage: str | None = None,
) -> dict[str, Any]:
    """Build metadata for pipeline-validation artifacts."""
    return build_formal_metadata(
        training_mode=training_mode,
        paper_level_result=False,
        random_seed=None,
        max_epochs=None,
        best_epoch=None,
        early_stopping_metric="",
        device="not_applicable",
        input_files=input_files,
        output_files=output_files,
        accepted=accepted,
        stage=stage,
    )


def write_metadata(path: str | Path, metadata: dict[str, Any]) -> Path:
    """Write a JSON metadata sidecar."""
    validate_metadata(metadata)
    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(
        json.dumps(metadata, indent=2, sort_keys=True, ensure_ascii=True),
        encoding="utf-8",
    )
    return resolved


def metadata_markdown(metadata: dict[str, Any]) -> str:
    """Render metadata as a compact Markdown section."""
    validate_metadata(metadata)
    lines = ["## Formal Metadata", "", "| Field | Value |", "| --- | --- |"]
    for field in REQUIRED_METADATA_FIELDS:
        value = metadata[field]
        if isinstance(value, (dict, list)):
            value = f"`{json.dumps(value, ensure_ascii=True)}`"
        lines.append(f"| `{field}` | {value} |")
    return "\n".join(lines) + "\n"


def validate_metadata(metadata: dict[str, Any]) -> None:
    """Validate required metadata fields."""
    missing = [field for field in REQUIRED_METADATA_FIELDS if field not in metadata]
    if missing:
        msg = "Missing formal metadata fields: " + ", ".join(missing)
        raise ValueError(msg)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
