# Local Data Setup

This project can run local data preparation without cloud storage. The local
workflow is intended for UCI Steel plus a small Gwangyang ERA5 weather subset,
not for large global archives.

## Data Root

Set `STEELPARK_DATA_ROOT` to a local disk location with enough free space. If the
variable is missing, scripts default to the repository-local `./data` directory.

Linux or macOS:

```bash
export STEELPARK_DATA_ROOT="/path/to/steelpark_local_data"
```

Windows PowerShell:

```powershell
$env:STEELPARK_DATA_ROOT="D:\steelpark_local_data"
```

The scripts warn below 50 GB free disk space and fail below 20 GB free disk
space. No script deletes local files.

## Initialize Layout

```bash
python scripts/check_local_storage.py
python scripts/prepare_local_data_layout.py --dry-run
python scripts/prepare_local_data_layout.py
```

The created layout contains local raw, interim, processed, metadata, manifest,
report, log, and cache directories.

## UCI Steel File Placement

Place or copy the official UCI Steel CSV here:

```text
${STEELPARK_DATA_ROOT}/raw/uci_steel/Steel_industry_data.csv
```

When `STEELPARK_DATA_ROOT` is not set, the repository-local default is:

```text
data/raw/uci_steel/Steel_industry_data.csv
```

## Exclusions

This local step intentionally does not download SDWPF, BDG2, BuildingsBench,
Smart Company, NREL Solar, NOAA global archives, or any other large dataset. It
does not train models and does not generate fake scientific weather or load
data.
