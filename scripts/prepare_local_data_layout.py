"""Prepare the local data directory layout for Benchmark A + Gwangyang weather."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from steelpark_data_quality.local.data_layout import create_local_data_layout  # noqa: E402
from steelpark_data_quality.local.storage import get_data_root  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Build command-line parser."""
    parser = argparse.ArgumentParser(description="Prepare the local data layout.")
    parser.add_argument("--data-root", default=None, help="Override STEELPARK_DATA_ROOT.")
    parser.add_argument("--dry-run", action="store_true", help="Plan layout creation only.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Create or dry-run the local data layout."""
    args = build_parser().parse_args(argv)
    data_root = Path(args.data_root).expanduser().resolve() if args.data_root else get_data_root()
    result = create_local_data_layout(data_root, dry_run=args.dry_run)
    result["created_at_utc"] = _utc_now()
    report_dir = data_root / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / "local_data_layout_report.md"
    _write_report(report_path, result)
    result["report"] = str(report_path)
    print(json.dumps(result, indent=2, ensure_ascii=True))
    return 0


def _write_report(path: Path, result: dict) -> None:
    lines = [
        "# Local Data Layout Report",
        "",
        f"- Status: {result['status']}",
        f"- Dry run: {result['dry_run']}",
        f"- Data root: {result['data_root']}",
        f"- Existing directories: {len(result['existing_dirs'])}",
        f"- Missing directories: {len(result['missing_dirs'])}",
        f"- Created directories: {len(result['created_dirs'])}",
        "",
        "## Planned Directories",
        "",
    ]
    lines.extend(f"- {path_text}" for path_text in result["planned_dirs"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _utc_now() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


if __name__ == "__main__":
    raise SystemExit(main())
