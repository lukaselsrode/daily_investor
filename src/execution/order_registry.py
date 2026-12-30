"""
execution/order_registry.py — Persistent bot-order registry.

Append-only CSV (`data/bot_orders.csv`) of every order id the bot itself
submitted. `portfolio.manual_actions` reads it to attribute broker fills to
the bot vs manual actions taken in the Robinhood app.

The registry lives in `execution/` because the writers are the broker
adapters (the order id is only known at submit time) and execution is a
bottom layer that must not import `portfolio/` — see `[tool.importlinter]`
in pyproject.toml. Portfolio code imports the readers/writers from here.

Write-path requirements:
  - cheap (one open/append/close, no pandas on the write path — the hook runs
    inline with live order placement)
  - append-only, tolerant of concurrent runs: a lost race on header creation
    can leave a duplicate header line mid-file; `load_bot_registry` drops
    such lines and dedups on order_id, so the registry is read-repaired.
  - NEVER raises into the order path; a registry failure is logged and the
    order proceeds (the fill is then conservatively classed `manual` /
    `probable_bot` by the scanner, which is reported, never destructive).
"""

from __future__ import annotations

import csv
import datetime
import io
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

REGISTRY_COLUMNS = ["order_id", "symbol", "side", "placed_at"]


def _data_dir() -> Path:
    # Same resolution as portfolio.outcome_tracker._data_dir (core.paths.DATA_DIR),
    # kept local so execution never imports portfolio. Tests monkeypatch this.
    from core.paths import DATA_DIR

    return DATA_DIR


def _registry_path() -> Path:
    return _data_dir() / "bot_orders.csv"


def record_bot_order(
    order_id: str, symbol: str, side: str, placed_at: str | None = None
) -> None:
    """Append one bot-submitted order to the persistent registry.

    Never raises — this is called inline with live order placement and a
    bookkeeping failure must not break (or retry) an order.
    """
    if not order_id:
        return
    try:
        ts = placed_at or datetime.datetime.now(datetime.timezone.utc).isoformat()
        path = _registry_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.exists() or path.stat().st_size == 0
        buf = io.StringIO()
        writer = csv.writer(buf)
        if new:
            writer.writerow(REGISTRY_COLUMNS)
        writer.writerow([str(order_id), str(symbol), str(side), ts])
        # Single write in append mode: effectively atomic for one short line.
        with open(path, "a", newline="") as fh:
            fh.write(buf.getvalue())
    except Exception as exc:
        logger.warning(f"Could not record bot order {order_id} for {symbol}: {exc}")


def load_bot_registry():
    """Load the bot-order registry as a DataFrame (REGISTRY_COLUMNS).

    Returns an empty frame when the registry does not exist. Stray duplicate
    header lines (concurrent first-writes) and duplicate order_ids are dropped.
    """
    import pandas as pd

    path = _registry_path()
    if not path.exists():
        return pd.DataFrame(columns=REGISTRY_COLUMNS)
    try:
        df = pd.read_csv(path, on_bad_lines="skip", dtype=str)
        for col in REGISTRY_COLUMNS:
            if col not in df.columns:
                df[col] = None
        df = df[REGISTRY_COLUMNS]
        df = df[df["order_id"].notna() & (df["order_id"] != "order_id")]
        return df.drop_duplicates(subset=["order_id"], keep="first").reset_index(drop=True)
    except Exception as exc:
        logger.warning(f"Could not load bot order registry: {exc}")
        return pd.DataFrame(columns=REGISTRY_COLUMNS)
