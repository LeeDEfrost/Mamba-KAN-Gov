from __future__ import annotations

import json

from steelpark_data_quality.downloader import safe_download
from steelpark_data_quality.metadata import metadata_from_entry, write_metadata_json
from steelpark_data_quality.registry import iter_dataset_entries, load_dataset_registry


def test_metadata_json_writer_works(tmp_path):
    registry = load_dataset_registry()
    entry = next(
        entry for entry in iter_dataset_entries(registry) if entry.dataset_id == "uci_steel"
    )
    record = metadata_from_entry(entry, local_status="metadata_only")
    output_path = write_metadata_json(record, tmp_path / "uci_steel.json")

    payload = json.loads(output_path.read_text(encoding="utf-8"))

    assert payload["dataset_id"] == "uci_steel"
    assert payload["local_files"] == []
    assert payload["sha256"] is None


def test_safe_downloader_respects_max_size_limit(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "steelpark_data_quality.downloader.get_remote_file_size",
        lambda url, timeout=30: 1024 * 1024 * 10,
    )

    result = safe_download(
        "https://example.com/large.zip",
        tmp_path / "large.zip",
        max_size_mb=1,
        dry_run=False,
    )

    assert result.status == "skipped_large"
    assert not (tmp_path / "large.zip").exists()
