"""Dataset path resolution for benchmark preparation."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from steelpark_data_quality.config import CONFIG_DIR, PROJECT_ROOT, load_yaml
from steelpark_data_quality.local.storage import expand_path_template

DEFAULT_DATASET_PATHS_PATH = CONFIG_DIR / "dataset_paths.example.yaml"


class DatasetPathConfig(BaseModel):
    """Local path conventions for one dataset."""

    model_config = ConfigDict(extra="allow")

    raw_dir: str = ""
    interim_dir: str = ""
    processed_dir: str = ""
    report_dir: str | None = None
    required_files: list[str] = Field(default_factory=list)
    optional_files: list[str] = Field(default_factory=list)


class DatasetPathStatus(BaseModel):
    """Resolved path status for one dataset."""

    dataset_id: str
    raw_dir: str
    interim_dir: str
    processed_dir: str
    required_files_present: list[str]
    required_files_missing: list[str]
    optional_files_present: list[str]
    optional_files_missing: list[str]

    @property
    def is_ready(self) -> bool:
        """Return True when all required files are present."""
        return not self.required_files_missing


def load_dataset_paths(
    paths_path: str | Path = DEFAULT_DATASET_PATHS_PATH,
) -> dict[str, DatasetPathConfig]:
    """Load dataset path configuration."""
    payload = load_yaml(paths_path)
    return {
        dataset_id: DatasetPathConfig.model_validate(config)
        for dataset_id, config in payload.items()
    }


def resolve_dataset_path_status(
    dataset_id: str,
    paths_path: str | Path = DEFAULT_DATASET_PATHS_PATH,
) -> DatasetPathStatus:
    """Resolve local path status for one dataset."""
    paths = load_dataset_paths(paths_path)
    if dataset_id not in paths:
        available = ", ".join(sorted(paths))
        msg = f"Unknown dataset path entry '{dataset_id}'. Available entries: {available}."
        raise KeyError(msg)
    return _status_for_dataset(dataset_id, paths[dataset_id])


def resolve_many_path_statuses(
    dataset_ids: list[str],
    paths_path: str | Path = DEFAULT_DATASET_PATHS_PATH,
) -> list[DatasetPathStatus]:
    """Resolve local path statuses for multiple datasets."""
    paths = load_dataset_paths(paths_path)
    statuses: list[DatasetPathStatus] = []
    for dataset_id in dataset_ids:
        if dataset_id not in paths:
            statuses.append(
                DatasetPathStatus(
                    dataset_id=dataset_id,
                    raw_dir="",
                    interim_dir="",
                    processed_dir="",
                    required_files_present=[],
                    required_files_missing=["dataset path entry is missing"],
                    optional_files_present=[],
                    optional_files_missing=[],
                )
            )
            continue
        statuses.append(_status_for_dataset(dataset_id, paths[dataset_id]))
    return statuses


def _status_for_dataset(dataset_id: str, config: DatasetPathConfig) -> DatasetPathStatus:
    raw_dir = _resolve_project_path(config.raw_dir)
    interim_dir = _resolve_project_path(config.interim_dir)
    processed_dir = _resolve_project_path(config.processed_dir)
    required_present, required_missing = _classify_files(raw_dir, config.required_files)
    optional_present, optional_missing = _classify_optional_files(
        raw_dir,
        interim_dir,
        config.optional_files,
    )
    return DatasetPathStatus(
        dataset_id=dataset_id,
        raw_dir=str(raw_dir),
        interim_dir=str(interim_dir),
        processed_dir=str(processed_dir),
        required_files_present=required_present,
        required_files_missing=required_missing,
        optional_files_present=optional_present,
        optional_files_missing=optional_missing,
    )


def _resolve_project_path(path: str | Path) -> Path:
    if isinstance(path, str) and "${STEELPARK_DATA_ROOT}" in path:
        return expand_path_template(path)
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return PROJECT_ROOT / candidate


def _classify_files(base_dir: Path, file_names: list[str]) -> tuple[list[str], list[str]]:
    present: list[str] = []
    missing: list[str] = []
    for file_name in file_names:
        path = base_dir / file_name
        if path.exists():
            present.append(str(path))
        else:
            missing.append(str(path))
    return present, missing


def _classify_optional_files(
    raw_dir: Path,
    interim_dir: Path,
    file_names: list[str],
) -> tuple[list[str], list[str]]:
    present: list[str] = []
    missing: list[str] = []
    for file_name in file_names:
        raw_path = raw_dir / file_name
        interim_path = interim_dir / file_name
        if raw_path.exists():
            present.append(str(raw_path))
        elif interim_path.exists():
            present.append(str(interim_path))
        else:
            missing.append(str(raw_path))
    return present, missing
