from __future__ import annotations

import json

from steelpark_data_quality.mkd_gov.formal_metadata import (
    build_formal_metadata,
    file_fingerprint,
    validation_metadata,
    write_metadata,
)


def test_metadata_contains_required_fields(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("seed: 0\n", encoding="utf-8")

    metadata = build_formal_metadata(
        stage="mamba",
        training_mode="formal_mamba",
        paper_level_result=True,
        random_seed=0,
        max_epochs=100,
        best_epoch=7,
        early_stopping_metric="validation_loss",
        device="cpu",
        input_files=[config_path],
        output_files=[tmp_path / "out.parquet"],
        accepted=True,
    )

    assert metadata["paper_level_result"] is True
    assert metadata["random_seed"] == 0
    assert "input_files_hash_or_timestamp" in metadata
    assert metadata["accepted"] is True


def test_validation_metadata_marks_paper_level_false():
    metadata = validation_metadata(training_mode="pipeline_validation")

    assert metadata["paper_level_result"] is False
    assert metadata["accepted"] is True


def test_large_files_use_size_mtime_and_small_files_use_sha256(tmp_path):
    small = tmp_path / "small.yaml"
    small.write_text("x: 1\n", encoding="utf-8")
    large = tmp_path / "large.parquet"
    large.write_bytes(b"not really parquet")

    small_fp = file_fingerprint(small)
    large_fp = file_fingerprint(large)

    assert "sha256" in small_fp
    assert "sha256" not in large_fp
    assert large_fp["fingerprint_policy"] == "size_last_modified_for_large_artifact"


def test_write_metadata_json_sidecar(tmp_path):
    metadata = validation_metadata(training_mode="pipeline_validation")
    path = write_metadata(tmp_path / "metadata.json", metadata)

    loaded = json.loads(path.read_text(encoding="utf-8"))

    assert loaded["training_mode"] == "pipeline_validation"
    assert loaded["paper_level_result"] is False
