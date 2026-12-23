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

# Path-object aliases for convenience in code that uses / operator
DATA_DIR = Path(DATA_DIRECTORY)
CFG_DIR = Path(CFG_DIRECTORY)

os.makedirs(DATA_DIRECTORY, exist_ok=True)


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
