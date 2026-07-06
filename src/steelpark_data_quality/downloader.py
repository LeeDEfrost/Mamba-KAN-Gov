"""Safe download utilities for open dataset collection."""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from steelpark_data_quality.metadata import DatasetMetadataRecord, write_metadata_json


@dataclass(frozen=True)
class DownloadResult:
    """Result from a safe download attempt."""

    status: str
    reason: str
    url: str
    output_path: str | None = None
    file_size_bytes: int | None = None
    sha256: str | None = None
    dry_run: bool = False


def get_remote_file_size(url: str, timeout: int = 30) -> int | None:
    """Return remote file size from a HEAD request when the server provides it."""
    request = Request(url, method="HEAD", headers={"User-Agent": "steelpark-data-quality/0.1"})
    with urlopen(request, timeout=timeout) as response:
        content_length = response.headers.get("Content-Length")
    if content_length is None:
        return None
    try:
        return int(content_length)
    except ValueError:
        return None


def calculate_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Calculate a SHA256 checksum for a local file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_download(
    url: str,
    output_path: str | Path,
    *,
    max_size_mb: int = 200,
    dry_run: bool = False,
    retries: int = 2,
    timeout: int = 30,
    chunk_size: int = 1024 * 1024,
) -> DownloadResult:
    """Download a file with size checks, retries, and checksum calculation."""
    output_path = Path(output_path)
    max_bytes = max_size_mb * 1024 * 1024

    try:
        remote_size = get_remote_file_size(url, timeout=timeout)
    except (HTTPError, URLError, TimeoutError, OSError) as error:
        remote_size = None
        head_reason = f"HEAD request failed: {error}"
    else:
        head_reason = "HEAD request succeeded."

    if remote_size is not None and remote_size > max_bytes:
        return DownloadResult(
            status="skipped_large",
            reason=f"Remote file size {remote_size} bytes exceeds limit {max_bytes} bytes.",
            url=url,
            file_size_bytes=remote_size,
            dry_run=dry_run,
        )

    if dry_run:
        size_text = "unknown" if remote_size is None else f"{remote_size} bytes"
        return DownloadResult(
            status="not_attempted",
            reason=f"Dry run only. Remote size: {size_text}. {head_reason}",
            url=url,
            output_path=str(output_path),
            file_size_bytes=remote_size,
            dry_run=True,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + ".part")

    last_error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            total_bytes = 0
            request = Request(
                url,
                method="GET",
                headers={"User-Agent": "steelpark-data-quality/0.1"},
            )
            with urlopen(request, timeout=timeout) as response:
                with temp_path.open("wb") as file:
                    while True:
                        chunk = response.read(chunk_size)
                        if not chunk:
                            break
                        total_bytes += len(chunk)
                        if total_bytes > max_bytes:
                            file.close()
                            temp_path.unlink(missing_ok=True)
                            return DownloadResult(
                                status="skipped_large",
                                reason=(
                                    f"Downloaded bytes exceeded limit {max_bytes} bytes "
                                    "during streaming."
                                ),
                                url=url,
                                file_size_bytes=total_bytes,
                            )
                        file.write(chunk)
            temp_path.replace(output_path)
            checksum = calculate_sha256(output_path)
            return DownloadResult(
                status="downloaded",
                reason="Download completed.",
                url=url,
                output_path=str(output_path),
                file_size_bytes=output_path.stat().st_size,
                sha256=checksum,
            )
        except (HTTPError, URLError, TimeoutError, OSError) as error:
            last_error = error
            temp_path.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(min(2**attempt, 5))

    return DownloadResult(
        status="blocked",
        reason=f"Download failed after {retries + 1} attempt(s): {last_error}",
        url=url,
        output_path=str(output_path),
    )


def write_download_metadata(
    record: DatasetMetadataRecord,
    output_path: str | Path,
) -> Path:
    """Write metadata for a download result."""
    return write_metadata_json(record, output_path)
