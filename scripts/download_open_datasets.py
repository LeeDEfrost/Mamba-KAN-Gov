"""Safely download selected open datasets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from steelpark_data_quality.config import DATA_DIR, DEFAULT_REGISTRY_PATH  # noqa: E402
from steelpark_data_quality.downloader import safe_download  # noqa: E402
from steelpark_data_quality.metadata import metadata_from_entry, write_metadata_json  # noqa: E402
from steelpark_data_quality.registry import (  # noqa: E402
    iter_dataset_entries,
    load_dataset_registry,
    write_inventory_reports,
)
from steelpark_data_quality.reports import write_collection_reports  # noqa: E402
from steelpark_data_quality.sources.catalog import UCI_STEEL_DOWNLOAD_URL  # noqa: E402
from steelpark_data_quality.sources.uci_steel import (  # noqa: E402
    extract_uci_steel_zip,
    normalize_uci_steel_csv,
    write_uci_quality_profile,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the downloader argument parser."""
    parser = argparse.ArgumentParser(description="Safely download registered open datasets.")
    parser.add_argument("--all", action="store_true", help="Process all registered datasets.")
    parser.add_argument("--dataset", default=None, help="Process one dataset ID.")
    parser.add_argument("--dry-run", action="store_true", help="Do not download any files.")
    parser.add_argument("--metadata-only", action="store_true", help="Only write metadata.")
    parser.add_argument("--max-size-mb", type=int, default=200, help="Maximum download size in MB.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the safe downloader."""
    args = build_parser().parse_args(argv)
    registry = load_dataset_registry(DEFAULT_REGISTRY_PATH)
    entries = iter_dataset_entries(registry)

    if args.dataset:
        entries = [entry for entry in entries if entry.dataset_id == args.dataset]
        if not entries:
            print(f"Dataset not found: {args.dataset}")
            return 2
    elif not args.all:
        args.all = True
        args.dry_run = True

    for entry in entries:
        process_dataset(
            entry,
            dry_run=args.dry_run,
            metadata_only=args.metadata_only,
            max_size_mb=args.max_size_mb,
        )

    write_inventory_reports(DEFAULT_REGISTRY_PATH)
    write_collection_reports(DEFAULT_REGISTRY_PATH)
    print(f"Processed {len(entries)} dataset(s).")
    return 0


def process_dataset(entry, *, dry_run: bool, metadata_only: bool, max_size_mb: int) -> None:
    """Process one dataset entry."""
    metadata_path = DATA_DIR / "metadata" / f"{entry.dataset_id}.json"
    if metadata_only:
        record = metadata_from_entry(entry, local_status="metadata_only")
        write_metadata_json(record, metadata_path)
        print(f"{entry.dataset_id}: metadata only")
        return

    if entry.dataset_id != "uci_steel":
        status = entry.local_status
        reason = entry.notes
        record = metadata_from_entry(entry, local_status=status, notes=reason)
        write_metadata_json(record, metadata_path)
        print(f"{entry.dataset_id}: skipped ({status})")
        return

    raw_dir = DATA_DIR / "raw" / "uci_steel"
    zip_path = raw_dir / "uci_steel.zip"
    download_url = entry.secondary_urls[0] if entry.secondary_urls else UCI_STEEL_DOWNLOAD_URL
    result = safe_download(
        download_url,
        zip_path,
        max_size_mb=max_size_mb,
        dry_run=dry_run,
    )
    if result.status != "downloaded":
        record = metadata_from_entry(
            entry,
            local_status=result.status,
            local_files=[path for path in [result.output_path] if path],
            file_size_bytes=result.file_size_bytes,
            sha256=result.sha256,
            notes=result.reason,
        )
        write_metadata_json(record, metadata_path)
        print(f"uci_steel: {result.status} ({result.reason})")
        return

    try:
        csv_path = extract_uci_steel_zip(zip_path, raw_dir)
        parquet_path = normalize_uci_steel_csv(csv_path, DATA_DIR / "interim" / "uci_steel")
        profile = write_uci_quality_profile(parquet_path)
    except Exception as error:  # noqa: BLE001
        record = metadata_from_entry(
            entry,
            local_status="blocked",
            local_files=[str(zip_path)],
            file_size_bytes=result.file_size_bytes,
            sha256=result.sha256,
            notes=f"Download completed, but normalization/profile failed: {error}",
        )
        write_metadata_json(record, metadata_path)
        print(f"uci_steel: blocked after download ({error})")
        return

    record = metadata_from_entry(
        entry,
        local_status="downloaded",
        local_files=[str(zip_path), str(csv_path), str(parquet_path)],
        file_size_bytes=result.file_size_bytes,
        sha256=result.sha256,
        notes=f"Downloaded and normalized. Profile rows: {profile['row_count']}.",
    )
    write_metadata_json(record, metadata_path)
    print("uci_steel: downloaded and normalized")


if __name__ == "__main__":
    raise SystemExit(main())
