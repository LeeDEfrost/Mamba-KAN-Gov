# Development Guide

## Local Setup

Use Python 3.11 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

## Checks

Run the baseline verification commands from the project root:

```bash
python scripts/build_dataset_inventory.py
pytest -q
ruff check .
```

## Data Handling

Do not commit raw, interim, or processed datasets. The `data/` subdirectories are
reserved for local files and are ignored by git except for `.gitkeep` markers.

Credentials must be loaded from environment variables or local `.env` files.
Never write API keys, passwords, or private endpoint secrets into committed
source files.

## Coding Conventions

- Keep modules small and directly testable.
- Prefer explicit data schemas over implicit column assumptions.
- Use pandas and numpy for baseline tabular operations.
- Add tests with synthetic data before adding source-specific behavior.
- Keep dataset download logic separate from validation and profiling logic.

## Adding Future Datasets

When a dataset source is verified, add a registry entry to
`configs/datasets.yaml` before writing collection code. Include source URL,
license, access method, expected variables, timezone, and known limitations when
those facts are confirmed.

