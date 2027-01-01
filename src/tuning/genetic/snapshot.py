"""Immutable full-panel snapshots. Spawn workers map the same arrays, never reload data."""

import json
from pathlib import Path

import numpy as np

from backtesting.types import PrecomputedData
from core.paths import atomic_write_text
from tuning.checkpoint import _digest


def _panel_hash(panel):
    return _digest(panel._asdict())


def save(panel: PrecomputedData, directory: Path) -> str:
    directory.mkdir(parents=True, exist_ok=False)
    fields = {}
    for name, value in panel._asdict().items():
        if isinstance(value, np.ndarray):
            if not value.dtype.hasobject:
                np.save(directory / f"{name}.npy", value, allow_pickle=False)
                fields[name] = {"kind": "array"}
            else:
                fields[name] = {"kind": "object", "data": value.tolist()}
        else:
            kind = "tuple" if isinstance(value, tuple) else "plain"
            fields[name] = {"kind": kind, "data": value}
    digest = _panel_hash(panel)
    manifest = {"digest": digest, "fields": fields}
    atomic_write_text(directory / "panel.json", json.dumps(manifest, allow_nan=False))
    return digest


def check_fields(directory: Path, fields: dict) -> None:
    """Refuse a panel an older version saved. Cheap: reads the manifest only."""
    missing = sorted(set(PrecomputedData._fields) - fields.keys())
    if not missing and fields["level_multiplier_daily"]["kind"] != "array":
        missing = ["level_multiplier_daily"]
    if missing:
        registered = directory.parent.name == "datasets"
        raise ValueError(
            f"Panel {directory.name} is from an older version (no {', '.join(missing)}) and cannot "
            "be converted. Build a new one over the same dates: PYTHONPATH=src .venv/bin/python "
            "scripts/evolution_dataset.py --rebuild "
            f"{directory.name if registered else directory} --name rebuilt "
            "(docs/evolution/README.md)"
        )


def load(directory: Path, digest: str | None = None) -> PrecomputedData:
    metadata = json.loads((directory / "panel.json").read_text())
    values = {}
    check_fields(directory, metadata["fields"])
    for name in PrecomputedData._fields:
        record = metadata["fields"][name]
        kind = record["kind"]
        if kind == "array":
            value = np.load(directory / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        elif kind == "object":
            value = np.array(record["data"], dtype=object)
            value.flags.writeable = False
        elif kind == "tuple":
            value = tuple(record["data"])
        elif kind == "plain":
            value = record["data"]
        else:
            raise ValueError(f"Unknown panel representation: {name}")
        values[name] = value
    panel = PrecomputedData(**values)
    if _panel_hash(panel) != metadata["digest"] or (
        digest is not None and metadata["digest"] != digest
    ):
        raise ValueError("Evaluation snapshot changed; use a new run ID")
    return panel
