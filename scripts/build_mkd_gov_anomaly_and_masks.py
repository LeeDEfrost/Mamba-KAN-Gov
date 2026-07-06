"""Build MKD-Gov test anomalies and missing-mask artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from steelpark_data_quality.mkd_gov.anomaly_injection import (  # noqa: E402
    RANDOM_SEED,
    build_anomaly_injection,
)
from steelpark_data_quality.mkd_gov.missing_masks import (  # noqa: E402
    build_missing_masks,
    write_missing_masks_npz,
)

DEFAULT_INPUT = "data/processed/mkd_gov/mkd_features.parquet"
DEFAULT_OUTPUT_DIR = "outputs/mkd_gov/features"
DEFAULT_REPORT = "outputs/mkd_gov/features/anomaly_mask_acceptance_report.md"


def build_parser() -> argparse.ArgumentParser:
    """Build command-line parser."""
    parser = argparse.ArgumentParser(description="Build MKD-Gov anomalies and masks.")
    parser.add_argument("--input", default=DEFAULT_INPUT, help="MKD-Gov feature Parquet input.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Output directory.")
    parser.add_argument("--report", default=DEFAULT_REPORT, help="Acceptance Markdown report.")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run anomaly injection and missing-mask generation."""
    args = build_parser().parse_args(argv)
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    report_path = Path(args.report)
    output_dir.mkdir(parents=True, exist_ok=True)

    features = pd.read_parquet(input_path)
    anomaly_result = build_anomaly_injection(features, seed=args.seed)
    mask_result = build_missing_masks(
        anomaly_result.injected_test,
        anomaly_result.labels,
        seed=args.seed,
    )

    anomaly_path = output_dir / "anomaly_injected_test.parquet"
    labels_path = output_dir / "injection_labels.parquet"
    events_path = output_dir / "injection_events.parquet"
    masks_path = output_dir / "missing_masks.npz"
    mask_metadata_path = output_dir / "missing_mask_metadata.parquet"

    anomaly_result.injected_test.to_parquet(anomaly_path, index=False)
    anomaly_result.labels.to_parquet(labels_path, index=False)
    anomaly_result.events.drop(columns=["timestamps"]).to_parquet(events_path, index=False)
    write_missing_masks_npz(masks_path, mask_result)
    mask_result.metadata.to_parquet(mask_metadata_path, index=False)

    report = _build_acceptance_report(
        input_path=input_path,
        output_dir=output_dir,
        anomaly_summary=anomaly_result.summary,
        mask_summary=mask_result.summary,
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")

    checks = {
        **anomaly_result.summary["checks"],
        **mask_result.summary["checks"],
    }
    checks = {key: bool(value) for key, value in checks.items()}
    payload = {
        "accepted": all(bool(value) for value in checks.values()),
        "input": str(input_path),
        "output_dir": str(output_dir),
        "report": str(report_path),
        "anomaly_rows": anomaly_result.summary["anomaly_label_rows"],
        "event_rows": anomaly_result.summary["event_rows"],
        "mask_count": mask_result.summary["mask_count"],
        "checks": checks,
    }
    print(json.dumps(payload, indent=2, ensure_ascii=True))
    return 0 if payload["accepted"] else 2


def _build_acceptance_report(
    *,
    input_path: Path,
    output_dir: Path,
    anomaly_summary: dict[str, Any],
    mask_summary: dict[str, Any],
) -> str:
    checks = {
        **anomaly_summary["checks"],
        **mask_summary["checks"],
    }
    lines = [
        "# MKD-Gov Anomaly and Missing-Mask Acceptance Report",
        "",
        "## Status",
        "",
        f"- Accepted: {_yes_no(all(bool(value) for value in checks.values()))}",
        f"- Input: {input_path}",
        f"- Output directory: {output_dir}",
        f"- Train rows: {anomaly_summary['train_rows']}",
        f"- Validation rows: {anomaly_summary['validation_rows']}",
        f"- Test rows: {anomaly_summary['test_rows']}",
        f"- Injected test rows: {anomaly_summary['injected_test_rows']}",
        f"- Point-label anomaly rows: {anomaly_summary['anomaly_label_rows']}",
        f"- Event rows: {anomaly_summary['event_rows']}",
        f"- Missing mask count: {mask_summary['mask_count']}",
        "",
        "## Anomaly Counts",
        "",
        "| Type | Events | Point labels |",
        "| --- | ---: | ---: |",
    ]
    event_counts = anomaly_summary["events_by_type"]
    label_counts = anomaly_summary["anomaly_labels_by_type"]
    for anomaly_type in sorted(set(event_counts) | set(label_counts)):
        lines.append(
            f"| `{anomaly_type}` | {event_counts.get(anomaly_type, 0)} | "
            f"{label_counts.get(anomaly_type, 0)} |",
        )

    lines.extend(
        [
            "",
            "## Missing Mask Summary",
            "",
            f"- Variables: {', '.join(mask_summary['mask_variables'])}",
            f"- Expected shape: {mask_summary['expected_shape']}",
            f"- Convention: {mask_summary['mask_convention']}",
            "",
            "## Acceptance Checks",
            "",
            "| # | Check | Passed |",
            "| ---: | --- | --- |",
        ],
    )
    ordered_checks = [
        "train_val_data_are_not_contaminated",
        "all_injected_anomalies_are_test_only",
        "every_anomaly_point_has_event_id_and_type",
        "every_block_event_has_correct_start_and_end",
        "point_level_label_count_matches_injected_points",
        "event_table_matches_injected_intervals",
        "no_unintended_overlap",
        "each_missing_mask_has_correct_shape",
        "actual_missing_rate_matches_configured_rate_within_tolerance",
        "mask_convention_is_one_for_missing_or_repair",
    ]
    for index, check in enumerate(ordered_checks, start=1):
        lines.append(f"| {index} | `{check}` | {_yes_no(bool(checks[check]))} |")
    return "\n".join(lines) + "\n"


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


if __name__ == "__main__":
    raise SystemExit(main())
