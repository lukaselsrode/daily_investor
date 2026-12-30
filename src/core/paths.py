"""core/paths.py — Canonical filesystem paths. No project imports."""

import os
from pathlib import Path

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CFG_DIRECTORY = os.path.join(ROOT_DIR, "cfg")
DATA_DIRECTORY = os.path.join(ROOT_DIR, "data")
CONFIG_FILE = os.environ.get(
    "DAILY_INVESTOR_CONFIG",
    os.path.join(CFG_DIRECTORY, "config.yaml"),
)
RATIOS_FILE = os.path.join(CFG_DIRECTORY, "ratios.yaml")

# Path-object alias for code that uses the / operator
DATA_DIR = Path(DATA_DIRECTORY)

os.makedirs(DATA_DIRECTORY, exist_ok=True)


# Only these rotating exports go under history. Never recursively search data/:
# backups, quarantines and test copies must not compete with current data.
HISTORY_FOLDERS = {
    "agg_data": "scores",
    "holdings": "holdings",
    "news": "news",
    "robinhood_data": "fundamentals",
    "stock_tickers": "universe",
}


def csv_directory(root: str | Path, dataset: str) -> Path:
    folder = HISTORY_FOLDERS.get(dataset)
    return Path(root) / "history" / folder if folder else Path(root)


def csv_files(root: str | Path, dataset: str | None = None) -> list[Path]:
    """List CSVs by filename across flat and grouped layouts, grouped winning ties."""
    root = Path(root)
    files = {
        p.name: p
        for p in root.glob("*.csv")
        if (dataset is None or p.name.startswith(f"{dataset}_") or p.stem == dataset)
        and p.is_file()
    }
    for name in HISTORY_FOLDERS:
        if dataset is None or name == dataset:
            folder = csv_directory(root, name)
            files.update((p.name, p) for p in folder.glob(f"{name}_*.csv") if p.is_file())
    return [files[key] for key in sorted(files)]


def atomic_write_text(path, text: str) -> None:
    """Write ``text`` to ``path`` atomically (write to a sibling tmp file, fsync, then os.replace).

    A crash mid-write leaves the old file intact instead of a truncated file.
    os.replace is atomic on the same filesystem.
    """
    path = Path(path)
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "w") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
