from __future__ import annotations

from pathlib import Path

import pytest

from steelpark_data_quality.config import PROJECT_ROOT
from steelpark_data_quality.local.data_layout import create_local_data_layout
from steelpark_data_quality.local.storage import (
    assert_min_free_space,
    expand_path_template,
    get_data_root,
    get_disk_usage,
)


def test_env_var_path_expansion(monkeypatch, tmp_path):
    monkeypatch.setenv("STEELPARK_DATA_ROOT", str(tmp_path))

    resolved = expand_path_template("${STEELPARK_DATA_ROOT}/raw/uci_steel")

    assert resolved == (tmp_path / "raw" / "uci_steel").resolve()


def test_default_data_root_behavior(monkeypatch):
    monkeypatch.delenv("STEELPARK_DATA_ROOT", raising=False)

    assert get_data_root() == (PROJECT_ROOT / "data").resolve()


def test_local_data_layout_dry_run(tmp_path):
    result = create_local_data_layout(tmp_path, dry_run=True)

    assert result["dry_run"] is True
    assert result["created_dirs"] == []
    assert len(result["missing_dirs"]) > 0


def test_disk_usage_shape_and_min_free_failure(tmp_path):
    usage = get_disk_usage(tmp_path)

    assert {"total_bytes", "used_bytes", "free_bytes", "free_gb"} <= set(usage)
    with pytest.raises(RuntimeError):
        assert_min_free_space(Path(tmp_path), min_free_gb=10**9)
