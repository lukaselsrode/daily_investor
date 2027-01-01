"""
portfolio/manual_actions.py — Attribute broker fills to bot vs manual, and
idempotently backfill MANUAL fills into the local history stores.

PROBLEM
───────
Manual buys/sells placed in the Robinhood app never pass through the bot, so
the stores that only hear about bot-placed orders silently go stale:
  1. sell-event cooldowns + wash-sale checks (data/sell_history.csv — the file
     PortfolioManager._record_sell_event writes and _check_wash_sale_risk reads)
  2. buy cooldowns + created_at re-entry repair (data/buy_history.csv — written
     by PortfolioManager._record_buy, read by the buy cooldown,
     _apply_local_open_dates and buy_context)
  3. active-sleeve capital events (portfolio.sleeve_tracker → sleeve_events.parquet)
  4. the position journal (portfolio.position_journal → position_journal.csv)

PIPELINE
────────
    fills = broker.get_order_history(since=...)        # list[BrokerFill]
    scan  = scan_manual_actions(fills)                 # classify each fill
    rpt   = backfill_manual_actions(scan)              # dry-run report
    rpt   = backfill_manual_actions(scan, apply=True)  # idempotent writes

CLASSIFICATION
──────────────
  bot          — order_id found in the persistent bot-order registry
                 (data/bot_orders.csv, written at submit time by the broker
                 adapter via execution.order_registry.record_bot_order and
                 bootstrapped from archived run reports, which carry observed
                 order_ids in `orders[].order_id`)
  backfilled   — order_id already in the manual_actions ledger with a `done` row
  conflict     — order_id already in the ledger but for a DIFFERENT trade
                 (symbol or side disagrees). Never processed — the match_reason
                 names the ledgered trade so the collision can be repaired
                 (e.g. two statements reusing bare numeric ids).
  probable_bot — heuristic for fills missing from the registry (the registry
                 writer never raises into the order path, so a bot order CAN
                 be missing): (symbol, side, date) matches a sleeve_tracker
                 event, sell-history or buy-history row within ±1 calendar
                 day. Rows written by PRIOR BACKFILLS are excluded from the
                 evidence — attribution is TOKEN-ONLY for sleeve events (an
                 [order:...] token in notes; the human-readable marker alone
                 is never attribution, this tool always writes both), and
                 COUNT-BASED for buy/sell-history rows: at each (symbol,
                 date) key, one row is subtracted per DONE ledgered fill that
                 actually appended a row (`history_row_appended`; legacy done
                 rows without the flag count as appended). Pending fills
                 subtract nothing — under-exclusion is safe: it withholds as
                 probable_bot, visibly. So sequential historical imports never
                 withhold legitimate fills that merely resemble our own rows,
                 and a backfill that merely SKIPPED a write never erases the
                 bot's own evidence at the same (symbol, date).
                 Reported only — never auto-backfilled, never marked processed
                 (the CLI's --include-probable reclassifies for one run).
  manual       — everything else: an action taken outside the bot

IDEMPOTENCY MODEL (apply=True) — store-level, NOT transactional
───────────────────────────────────────────────────────────────
Multi-store writes here are NOT a transaction; any single write can fail (two
of the writers, sleeve_tracker._save_events and position_journal.log_portfolio_
review, log-and-swallow their own failures). Safety comes from three layers:

  1. The manual_actions ledger is APPEND-ONLY with a `status` column: a
     `pending` row is appended BEFORE any store is touched, and a `done` row
     only after every store write is verified. load_manual_actions collapses
     to the LAST row per order_id, so a fill whose apply failed mid-way stays
     `pending` and is retried by the next run.
  2. Every store write is idempotent on its own natural key, so a retry can
     safely re-run all of them:
       sell/buy history — skip if a (symbol, date) row already exists
       sleeve events    — an [order:<order_id>] token in notes; skip if the
                          token exists, and also skip (loud report note) when
                          a same-type/symbol/date event exists that no
                          backfill wrote — probably the bot's own
       position journal — the same token embedded in `rationale`
  3. Writes that go through an exception-swallowing writer are VERIFIED by
     reloading the store and checking the row landed. On verification failure
     the error is reported and the fill stays `pending` (no done row).

WHAT A MANUAL FILL WRITES (apply=True)
──────────────────────────────────────
  SELL          → sell_history.csv row (symbol, sell_date, was_loss) with the
                  exact columns/semantics of PortfolioManager._record_sell_event.
                  was_loss is BEST-EFFORT: price < the average cost the
                  decision ledger stored at the last run before the sale
                  (read only), else < today's average cost. Unknown is
                  written as True and listed in the report: the longer
                  cooldown and the wash-sale block apply.
  SELL non-ETF  → sleeve_tracker.log_exit_proceeds(..., etf_pct=0.0) — manual
                  proceeds stay in cash.
  BUY  non-ETF  → buy_history.csv row (symbol, bought_date) with the exact
                  columns/semantics of PortfolioManager._record_buy, so buy
                  cooldowns and the created_at re-entry repair see the trade
                  (the manager only ever records candidate stock buys there,
                  never ETF sweeps — manual ETF buys mirror that).
  BUY  non-ETF  → sleeve_tracker `stock_buy` event ("capital deployed into
                  active sleeve"): manual buys ARE representable in the sleeve
                  event schema, so get_allocation_state's diagnostics ledger
                  stays an honest capital-source diary.
  ETF fills     → no sleeve event (membership via the configured `etfs` list);
                  ETF SELLs still get the sell-history row (wash-sale checks
                  apply to ETFs too).
  every fill    → pending + done rows in the manual_actions ledger
                  (data/manual_actions.csv) — the auditable record AND the
                  idempotency key source — and a note-row in
                  position_journal.csv (event_type MANUAL_BUY/MANUAL_SELL,
                  status BACKFILLED).

CONCURRENCY
───────────
There is NO cross-process locking. Every store is a check-then-append file, so
two concurrent applies can both pass the exists-check and double-write rows.
Run ONE apply at a time; concurrent applies are not supported.

CALIBRATION SAFETY
──────────────────
This module NEVER writes the outcome tracker's calibration stores
(decision_outcomes.parquet / outcome_journal.csv). Manual actions carry no
model decision, so injecting them would contaminate premature-exit /
bad-hold / trim-success calibration with trades the engine never chose.
"""

from __future__ import annotations

import datetime
import functools
import json
import logging
import os
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from core.paths import atomic_write_text
from core.utils import safe_float

# Canonical home of BrokerFill is execution/ (bottom layer — it cannot import
# portfolio, but broker adapters must return the type). Re-exported here so
# callers can import everything from portfolio.manual_actions.
from execution.fills import BrokerFill  # re-export
from execution.order_registry import (  # re-export
    load_bot_registry,
    record_bot_order,
)
from portfolio.outcome_tracker import _data_dir

logger = logging.getLogger(__name__)

# Scan output = the BrokerFill fields + classification + match_reason.
_FILL_COLS = [
    "order_id",
    "symbol",
    "side",
    "quantity",
    "price",
    "amount",
    "executed_at",
    "source",
]
_SCAN_COLS = [*_FILL_COLS, "classification", "match_reason"]

# Auditable append-only ledger of manual fills; also the idempotency key
# source. `status` is pending (stores may be partially written) or done
# (every store write verified); the LAST row per order_id wins.
# `history_row_appended` records whether THIS fill's buy/sell-history write
# actually appended a row (vs skipped because a row already existed) — the
# probable_bot heuristic subtracts exactly those rows from its evidence.
_LEDGER_COLS = [
    *_FILL_COLS,
    "classification",
    "status",
    "backfilled_at",
    "history_row_appended",
    "was_loss_estimate",
]

_HEURISTIC_WINDOW_DAYS = 1  # ±1 calendar day for probable_bot matching

# A sale price this far above today's price can mean a stock split since the sale, which also lowers
# the average cost and would hide a loss. The smallest usual split (6:5) lowers the price by 1.2.
_SPLIT_DOUBT = 1.10

# Stored costs (`_stored_verdict`). Runs are weekly, so 35 days survive four missed ones; an older
# cost says little about the position that was sold.
_COST_MAX_AGE = pd.Timedelta(days=35)
# The sale price against the price stored with the cost: a factor beyond this can be a split in
# between. Below 3:2 on purpose, and above what stocks usually move within a few weeks.
_SPLIT_JUMP = 1.4

_SELL_SLEEVE_EVENTS = ("exit_proceeds", "trim_proceeds", "harvest_proceeds")
_BUY_SLEEVE_EVENTS = ("stock_buy", "etf_buy")

_BACKFILL_NOTE = "manual action backfill"
_ORDER_TOKEN_PREFIX = "[order:"


def _order_token(order_id: str) -> str:
    """Marker embedded in sleeve-event notes / journal rationale so reruns and
    later scans can attribute the row to this specific backfilled order."""
    return f"{_ORDER_TOKEN_PREFIX}{order_id}]"


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------


def _ledger_path() -> Path:
    return _data_dir() / "manual_actions.csv"


def _sell_history_path() -> Path:
    """The file PortfolioManager reads for cooldowns and wash-sale checks.

    Read off the class attribute at call time so test monkeypatching of
    PortfolioManager._SELL_HISTORY_CSV (conftest isolates it per-test) and any
    future repointing stay honored. Falls back to the canonical data-dir path.
    """
    try:
        from portfolio.manager import PortfolioManager

        return Path(PortfolioManager._SELL_HISTORY_CSV)
    except Exception:
        return _data_dir() / "sell_history.csv"


def _buy_history_path() -> Path:
    try:
        from portfolio.manager import PortfolioManager

        return Path(PortfolioManager._BUY_HISTORY_CSV)
    except Exception:
        return _data_dir() / "buy_history.csv"


def _run_reports_dir() -> Path:
    # Mirrors reporting.run_review.directory() without importing reporting/.
    return Path(os.getenv("DAILY_INVESTOR_REPORT_DIR", str(_data_dir() / "run_reports")))


def _is_etf(symbol: str) -> bool:
    from util import ETFS

    return symbol in ETFS


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------


def load_manual_actions() -> pd.DataFrame:
    """Load the manual-actions ledger, one row per order_id (LAST row wins).

    The on-disk file is append-only: each apply appends a `pending` row before
    touching any store and a `done` row only after every store write verified,
    so one order_id can carry several rows — the last one is its current
    state. `was_loss_estimate` comes back as pandas nullable boolean (NA for
    buys / unknown). Returns an empty frame if the ledger does not exist.
    """
    path = _ledger_path()
    if not path.exists():
        return pd.DataFrame(columns=_LEDGER_COLS)
    try:
        df = pd.read_csv(path, dtype={"order_id": str, "symbol": str}, keep_default_na=False)
        if "order_id" not in df or df["order_id"].str.strip().eq("").any():
            raise ValueError("Missing manual order IDs")
        # A structurally short line (write cut off mid-row) leaves trailing
        # fields as empty strings. status is written on every row, so an empty
        # status can only be a truncated line — which would otherwise read
        # back as done and leave a pending fill unretried forever. Ledgers from
        # before the status column lack the COLUMN entirely and stay legal.
        if "status" in df.columns and df["status"].astype(str).str.strip().eq("").any():
            raise ValueError("Truncated row in manual_actions.csv")
        for col in _LEDGER_COLS:
            if col not in df.columns:
                df[col] = None
        df = df[_LEDGER_COLS].drop_duplicates(subset=["order_id"], keep="last")
        # Rows written before the status column existed were the old trailing
        # done-markers; anything not explicitly pending reads as done.
        status = df["status"].astype(str).str.strip().str.lower()
        df["status"] = status.where(status.eq("pending"), "done")
        for flag in ("history_row_appended", "was_loss_estimate"):
            raw = df[flag].astype(str).str.strip().str.lower()
            df[flag] = raw.map({"true": True, "false": False}).astype("boolean")
        return df.reset_index(drop=True)
    except Exception as exc:
        raise ValueError("Cannot verify manual_actions.csv; repair it before importing.") from exc


# ---------------------------------------------------------------------------
# Bot-registry bootstrap from archived run reports
# ---------------------------------------------------------------------------


def _archived_orders():
    """Read historical submissions without writing a registry during preview."""
    reports_dir = _run_reports_dir()
    for path in sorted(reports_dir.glob("*.json")):
        try:
            report = json.loads(path.read_text())
        except Exception as exc:
            logger.debug(f"Skipping unreadable run report {path.name}: {exc}")
            continue
        if not isinstance(report, dict) or not isinstance(report.get("orders"), list):
            continue
        placed_at = str(report.get("started") or "") or None
        for order in report.get("orders") or []:
            if not isinstance(order, dict):
                continue
            oid = str(order.get("order_id") or "")
            if oid:
                yield oid, str(order.get("symbol") or ""), str(order.get("side") or ""), placed_at


def bootstrap_bot_registry_from_run_reports() -> int:
    """Explicit maintenance only: persist archived bot IDs not already registered."""
    known = set(load_bot_registry()["order_id"].astype(str))
    added = 0
    for oid, symbol, side, placed_at in _archived_orders():
        if oid not in known:
            record_bot_order(oid, symbol, side, placed_at=placed_at)
            known.add(oid)
            added += 1
    if added:
        logger.info(f"Bot-order registry: bootstrapped {added} order id(s) from run reports")
    return added


# ---------------------------------------------------------------------------
# Scan — classify fills
# ---------------------------------------------------------------------------


def _parse_ts(value) -> pd.Timestamp:
    return pd.to_datetime(value, errors="coerce", utc=True)


def _load_heuristic_sources(ledger: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """History frames used by the probable_bot heuristic (all tolerant of absence).

    Rows attributable to PRIOR BACKFILLS are excluded from the evidence — the
    heuristic must only match rows the bot wrote, or sequential historical
    imports would withhold legitimate fills that merely resemble rows this
    module itself appended. Buy/sell-history subtraction is COUNT-BASED and
    restricted to DONE ledger rows: at each (symbol, execution date) key, at
    most min(rows present, done fills that actually appended a row) rows are
    removed — the remainder stays as bot evidence. Pending fills subtract
    nothing (under-exclusion is safe: it withholds as probable_bot, visibly).
    Legacy done rows without `history_row_appended` count as appended.
    Sleeve-event attribution is TOKEN-ONLY ([order:...] in notes).
    """
    removals: dict[str, Counter] = {"buy": Counter(), "sell": Counter()}
    for rec in ledger.to_dict("records"):
        if str(rec.get("status")) != "done":
            continue  # pending fills subtract nothing
        appended = rec.get("history_row_appended")
        if not (pd.isna(appended) or bool(appended)):
            continue  # this fill provably appended no history row
        executed = _parse_ts(rec.get("executed_at"))
        side = str(rec.get("side") or "").lower()
        if pd.notna(executed) and side in removals:
            removals[side][(str(rec.get("symbol")), executed.strftime("%Y-%m-%d"))] += 1

    def _csv(path: Path, date_col: str, backfilled: Counter) -> pd.DataFrame:
        # Raw string read: tickers like NA/NAN/TRUE must survive as text, never
        # become NaN (default parsing made their keys unmatchable).
        try:
            df = pd.read_csv(path, dtype=str, keep_default_na=False)
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        except Exception:
            return pd.DataFrame(columns=["symbol", date_col])
        if len(backfilled) and "symbol" in df.columns:
            remaining = Counter(backfilled)
            days = df[date_col].dt.strftime("%Y-%m-%d")
            drop: list = []
            # Remove the LAST k rows at each key — backfill rows are appended
            # after any bot rows that already existed there.
            for idx in reversed(df.index.tolist()):
                key = (str(df.at[idx, "symbol"]), days.at[idx])
                if remaining.get(key, 0) > 0:
                    remaining[key] -= 1
                    drop.append(idx)
            if drop:
                df = df.drop(index=drop)
        return df

    from portfolio.sleeve_tracker import load_sleeve_events

    sleeve = load_sleeve_events()
    sleeve["event_date"] = pd.to_datetime(sleeve.get("event_date"), errors="coerce")
    if "notes" in sleeve.columns and len(sleeve):
        # Token-only: a marker without a token is a row this tool cannot have
        # produced (it always writes both) — keep it as bot evidence.
        ours_mask = sleeve["notes"].astype(str).str.contains(_ORDER_TOKEN_PREFIX, regex=False)
        sleeve = sleeve.loc[~ours_mask]
    return {
        "sell_history": _csv(_sell_history_path(), "sell_date", removals["sell"]),
        "buy_history": _csv(_buy_history_path(), "bought_date", removals["buy"]),
        "sleeve_events": sleeve,
    }


def _probable_bot_reason(
    symbol: str, side: str, executed: pd.Timestamp, sources: dict[str, pd.DataFrame]
) -> str | None:
    """±1-day (symbol, side, date) match against local bot history, or None."""
    if pd.isna(executed):
        return None
    exec_day = pd.Timestamp(executed.date())

    def _within(dates: pd.Series) -> pd.Timestamp | None:
        dates = dates.dropna()
        if dates.empty:
            return None
        deltas = (dates.dt.normalize() - exec_day).abs()
        hit = deltas[deltas <= pd.Timedelta(days=_HEURISTIC_WINDOW_DAYS)]
        return dates.loc[hit.index[0]] if len(hit) else None

    event_types: tuple[str, ...]
    if side == "sell":
        sells = sources["sell_history"]
        if "symbol" in sells.columns:
            hit = _within(sells.loc[sells["symbol"] == symbol, "sell_date"])
            if hit is not None:
                return f"sell_history row for {symbol} on {hit.date()} (±1d)"
        event_types = _SELL_SLEEVE_EVENTS
    else:
        buys = sources["buy_history"]
        if "symbol" in buys.columns:
            hit = _within(buys.loc[buys["symbol"] == symbol, "bought_date"])
            if hit is not None:
                return f"buy_history row for {symbol} on {hit.date()} (±1d)"
        event_types = _BUY_SLEEVE_EVENTS

    sleeve = sources["sleeve_events"]
    if {"event_type", "source_symbol", "event_date"} <= set(sleeve.columns):
        mask = sleeve["event_type"].isin(event_types) & (sleeve["source_symbol"] == symbol)
        hit = _within(sleeve.loc[mask, "event_date"])
        if hit is not None:
            return f"sleeve event for {symbol} on {hit.date()} (±1d)"
    return None


def _classify(
    fill: BrokerFill,
    executed: pd.Timestamp,
    bot_ids: set[str],
    ledger_rows: dict[str, dict],
    sources: dict[str, pd.DataFrame],
) -> tuple[str, str]:
    if fill.order_id in bot_ids:
        return "bot", "order_id in bot registry or archived run"
    ledgered = ledger_rows.get(str(fill.order_id))
    if ledgered is not None:
        same_symbol = str(ledgered.get("symbol")) == str(fill.symbol)
        same_side = str(ledgered.get("side") or "").lower() == str(fill.side or "").lower()
        if not (same_symbol and same_side):
            return "conflict", (
                f"order_id already ledgered as {ledgered.get('side')} {ledgered.get('symbol')} "
                f"but this fill is {fill.side} {fill.symbol} — same id, different trade; "
                "never processed"
            )
        if str(ledgered.get("status")) == "pending":
            return "manual", "pending in manual_actions ledger (previous apply unverified) — retry"
        return "backfilled", "order_id in manual_actions ledger"
    heuristic = _probable_bot_reason(fill.symbol, fill.side, executed, sources)
    if heuristic:
        return "probable_bot", heuristic
    return "manual", "no bot registry / ledger match"


def scan_manual_actions(fills: list[BrokerFill], since: str | None = None) -> pd.DataFrame:
    """Classify broker fills as bot / backfilled / conflict / manual / probable_bot.

    Returns a DataFrame with the BrokerFill fields plus `classification` and
    `match_reason`. `since` (ISO date/datetime) drops older fills; the number
    dropped is reported in the frame's `attrs["n_dropped_since"]` so callers
    can surface it instead of silently swallowing rows. The scan checks
    archived IDs in memory only.
    """
    registry = load_bot_registry()
    bot_ids: set[str] = set(registry["order_id"].astype(str)) if len(registry) else set()
    bot_ids.update(order[0] for order in _archived_orders())
    ledger = load_manual_actions()
    ledger_rows: dict[str, dict] = {str(r["order_id"]): r for r in ledger.to_dict("records")}
    since_ts = _parse_ts(since) if since else pd.NaT
    sources = _load_heuristic_sources(ledger)

    n_dropped = 0
    rows: list[dict] = []
    for fill in fills:
        executed = _parse_ts(fill.executed_at)
        if pd.notna(since_ts) and pd.notna(executed) and executed < since_ts:
            n_dropped += 1
            continue
        classification, reason = _classify(fill, executed, bot_ids, ledger_rows, sources)
        row = asdict(fill)
        row["classification"] = classification
        row["match_reason"] = reason
        rows.append(row)

    out = pd.DataFrame(rows, columns=_SCAN_COLS)
    out.attrs["n_dropped_since"] = n_dropped
    return out


# ---------------------------------------------------------------------------
# Backfill — write manual fills into the local stores
# ---------------------------------------------------------------------------


def _append_sell_history_row(symbol: str, sell_date: str, was_loss: bool) -> None:
    """Exact column/write convention of PortfolioManager._record_sell_event,
    with sell_date taken from the fill's execution date, not today."""
    path = _sell_history_path()
    row = pd.DataFrame([{"symbol": symbol, "sell_date": sell_date, "was_loss": bool(was_loss)}])
    new = not path.exists()
    row.to_csv(path, mode="a", header=new, index=False)


def _append_buy_history_row(symbol: str, bought_date: str) -> None:
    """Exact column/write convention of PortfolioManager._record_buy, with
    bought_date taken from the fill's execution date, not today."""
    path = _buy_history_path()
    row = pd.DataFrame([{"symbol": symbol, "bought_date": bought_date}])
    row.to_csv(path, mode="a", header=not path.exists(), index=False)


def _read_history_csv(path: Path, date_col: str) -> pd.DataFrame | None:
    """Raw string read of a buy/sell history CSV, or None when unreadable.

    dtype=str + keep_default_na=False so tickers pandas would otherwise mangle
    into NaN ("NA", "N/A", "NULL", "NAN", "TRUE", ...) stay text — default
    parsing made the exists-check always false and the read-back verification
    always fail, appending one duplicate row per retry.
    """
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    except Exception:
        return None
    if "symbol" not in df.columns or date_col not in df.columns:
        return None
    return df


def _history_key_mask(df: pd.DataFrame, date_col: str, symbol: str, day: str) -> pd.Series:
    days = pd.to_datetime(df[date_col], errors="coerce").dt.strftime("%Y-%m-%d")
    return (df["symbol"].astype(str) == str(symbol)) & (days == day)


def _history_row_exists(path: Path, date_col: str, symbol: str, day: str) -> bool:
    """True when a (symbol, day) row already exists in a buy/sell history CSV."""
    df = _read_history_csv(path, date_col)
    if df is None:
        return False
    return bool(_history_key_mask(df, date_col, symbol, day).any())


def _sell_loss_row_exists(path: Path, symbol: str, day: str) -> bool:
    """True when a (symbol, day) sell-history row with was_loss=True exists."""
    df = _read_history_csv(path, "sell_date")
    if df is None or "was_loss" not in df.columns:
        return False
    mask = _history_key_mask(df, "sell_date", symbol, day)
    losses = df["was_loss"].astype(str).str.strip().str.lower() == "true"
    return bool((mask & losses).any())


def _sleeve_event_state(event_type: str, symbol: str, day: str, token: str) -> str:
    """'token' (this order's event already landed), 'same_day' (an event of the
    same type/symbol/date exists that no backfill wrote — probably the bot's
    own), or 'absent'."""
    from portfolio.sleeve_tracker import load_sleeve_events

    events = load_sleeve_events()
    if not len(events):
        return "absent"
    notes = events["notes"].astype(str) if "notes" in events.columns else pd.Series(dtype=str)
    if notes.str.contains(token, regex=False).any():
        return "token"
    days = pd.to_datetime(events.get("event_date"), errors="coerce").dt.strftime("%Y-%m-%d")
    # Token-only attribution: a marker without a token is a row this tool
    # cannot have produced (it always writes both) — treat it as the bot's.
    backfill_written = notes.str.contains(_ORDER_TOKEN_PREFIX, regex=False)
    same_day = (
        (events["event_type"] == event_type)
        & (events["source_symbol"] == symbol)
        & (days == day)
        & ~backfill_written.reindex(events.index, fill_value=False)
    )
    return "same_day" if bool(same_day.any()) else "absent"


def _journal_has_token(symbol: str, token: str) -> bool:
    """Raw local read (not position_journal.load_journal): the loader's default
    parsing turns tickers like "NA" into NaN, so its symbol filter would drop
    the row and the read-back verification would never converge. The token
    embeds the order_id, so a whole-file scan is exact; `symbol` is kept for
    the call-site signature only."""
    del symbol  # token is globally unique — no symbol filter needed
    from portfolio import position_journal

    path = Path(position_journal._journal_path())
    if not path.exists():
        return False
    try:
        journal = pd.read_csv(path, dtype=str, keep_default_na=False, on_bad_lines="skip")
    except Exception:
        return False
    if "rationale" not in journal.columns:
        return False
    return bool(journal["rationale"].astype(str).str.contains(token, regex=False).any())


def _upgrade_ledger_header(path: Path) -> None:
    """One-time schema migration: a ledger written before a column existed gets
    rewritten with the current _LEDGER_COLS (new columns empty) so appended
    rows never carry more fields than the header declares."""
    with path.open() as fh:
        header = fh.readline().strip()
    if header == ",".join(_LEDGER_COLS):
        return
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for col in _LEDGER_COLS:
        if col not in df.columns:
            df[col] = ""
    # A crash mid-rewrite must leave the old ledger intact, never a truncated
    # one (a truncated pending line could read back as done and stall a retry).
    atomic_write_text(path, df[_LEDGER_COLS].to_csv(index=False))


def _append_ledger_row(row: dict) -> None:
    """Append one ledger row; serializes status ('pending'/'done', defaulting
    to done) and the boolean flags ('true'/'false'/'')."""
    path = _ledger_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    out = {c: row.get(c) for c in _LEDGER_COLS}
    out["status"] = str(out.get("status") or "done").strip().lower()
    for flag in ("history_row_appended", "was_loss_estimate"):
        value = out.get(flag)
        if isinstance(value, str):
            value = {"true": True, "false": False}.get(value.strip().lower())
        out[flag] = "" if value is None or pd.isna(value) else ("true" if bool(value) else "false")
    if path.exists():
        _upgrade_ledger_header(path)
    line = pd.DataFrame([out], columns=_LEDGER_COLS)
    line.to_csv(path, mode="a", header=not path.exists(), index=False)


def _stored_costs() -> pd.DataFrame:
    """symbol, when, cost, price: the broker's average cost of each stock at each run, oldest first.

    Read from the decision ledger (`decision_logger.log_holding_decision`), never written. Empty if
    there is none or it cannot be read: an import must not fail over it."""
    from portfolio.outcome_tracker import load_outcomes

    try:
        rows = load_outcomes()
        rows = rows[rows["record_type"] == "holding"]
        out = pd.DataFrame(
            {
                "symbol": rows["symbol"].astype(str),
                "when": pd.to_datetime(
                    rows["timestamp"], errors="coerce", utc=True, format="ISO8601"
                ),
                "cost": pd.to_numeric(rows["entry_price"], errors="coerce"),
                "price": pd.to_numeric(rows["price"], errors="coerce"),
            }
        )
        return out[out["when"].notna() & (out["cost"] > 0) & (out["price"] > 0)].sort_values("when")
    except Exception as exc:
        logger.warning("Could not read the stored costs: %s", exc)
        return pd.DataFrame(columns=["symbol", "when", "cost", "price"])


def _purchase_missing(
    on_record: list[pd.Timestamp],
    filled: list[pd.Timestamp],
    start: pd.Timestamp,
    sold: pd.Timestamp,
) -> bool:
    """Is a purchase on record (buy_history: order day, no price) not among the import's fills?

    Each day on record needs a fill day of its own, with at least as many fills: the same day, or
    up to the next weekday (an order can fill after midnight UTC, or wait over a weekend). Days just
    after the sale are matched too, so that their fills cannot stand in for an earlier purchase."""
    fills = Counter(when.normalize() for when in filled if when >= start)
    until = sold.normalize() + pd.offsets.BDay(1)
    for day, orders in sorted(Counter(d for d in on_record if start <= d <= until).items()):
        match = min((f for f in fills if day <= f <= day + pd.offsets.BDay(1)), default=None)
        if match is None or fills.pop(match) < orders:
            return True
    return False


def _stored_verdict(
    price: float,
    executed: pd.Timestamp,
    costs: pd.DataFrame,
    buys: list[tuple[pd.Timestamp, float]],
    buy_days: list[pd.Timestamp],
) -> tuple[bool | None, str]:
    """Loss or not against the cost stored at the last run before the sale (one symbol's data).

    Both prices are in the units of their day, so a split after the sale changes nothing. A sale
    does not change the average cost. A purchase in between does: the new average lies between the
    stored cost and the prices paid, and only a sale price inside that range stays unknown."""
    rows = costs[(costs["when"] <= executed) & (costs["when"] >= executed - _COST_MAX_AGE)]
    if rows.empty or price <= 0:
        return None, f"no cost stored in the {_COST_MAX_AGE.days} days before the sale"
    last = rows.iloc[-1]
    if not 1 / _SPLIT_JUMP < price / last["price"] < _SPLIT_JUMP:
        return None, "the price jumped between the last run and the sale, which can be a split"
    # From the start of the run's day: an order can fill while the run is still at work.
    start = last["when"].normalize()
    paid = [p for when, p in buys if start <= when <= executed]
    missing = _purchase_missing(buy_days, [when for when, _ in buys], start, executed)
    if missing or not all(p > 0 for p in paid):
        return None, "bought before the sale at a price that is not in this import"
    if price < min([last["cost"], *paid]):
        return True, ""
    if price >= max([last["cost"], *paid]):
        return False, ""
    return None, "bought between the last run and the sale"


def _today_verdict(price: float, held: dict | None, bought_since: bool) -> tuple[bool | None, str]:
    """Loss or not against TODAY'S average cost, for sales without a usable stored cost.

    It is the cost at the sale unless shares were bought or split since. "No loss" is said only
    when neither shows; a doubtful loss stays a loss."""
    avg, now = (safe_float((held or {}).get(k), 0.0) or 0.0 for k in ("average_buy_price", "price"))
    if not (avg > 0 and price > 0):
        return None, "no average cost today"
    if price < avg:
        return True, ""
    if bought_since:
        return None, "bought again since the sale"
    if price > now * _SPLIT_DOUBT:
        return None, "the price is much lower now, which can be a split"
    return False, ""


def _loss_estimator(
    scan_df: pd.DataFrame, holdings: dict | None, report: dict
) -> Callable[[str, float, pd.Timestamp, str], tuple[bool | None, str]]:
    """(symbol, price, executed, source) → (was_loss, or None if it cannot be known; why not)."""
    sides = scan_df["side"].astype(str).str.lower()
    buys: dict[str, list[tuple[pd.Timestamp, float]]] = {}  # from every fill, the bot's too
    own_buys: dict[str, list[tuple[pd.Timestamp, float]]] = {}  # in the Robinhood account only
    for fill in scan_df[sides == "buy"].to_dict("records"):
        when = _parse_ts(fill.get("executed_at"))
        if pd.notna(when):
            paid = safe_float(fill.get("price"), 0.0) or 0.0
            buys.setdefault(str(fill["symbol"]), []).append((when, paid))
            if fill.get("source") == "robinhood":
                own_buys.setdefault(str(fill["symbol"]), []).append((when, paid))
    buy_days: dict[str, list[pd.Timestamp]] = {}  # purchases on record, which a CSV can lack
    history = _read_history_csv(_buy_history_path(), "bought_date")
    for rec in history.to_dict("records") if history is not None else []:
        day = _parse_ts(rec["bought_date"])
        if pd.notna(day):
            buy_days.setdefault(rec["symbol"], []).append(day)

    costs = _stored_costs()
    sells = scan_df[(sides == "sell") & (scan_df["classification"] == "manual")]
    if costs.empty and len(sells):
        report["notes"].append(
            "the decision ledger holds no readable purchase cost — sales are compared with "
            "today's average cost, and a sale without one counts as a loss"
        )

    def estimate(
        symbol: str, price: float, executed: pd.Timestamp, source: str
    ) -> tuple[bool | None, str]:
        mine = buys.get(symbol, [])
        if source == "robinhood":
            verdict, why = _stored_verdict(
                price,
                executed,
                costs[costs["symbol"] == symbol],
                own_buys.get(symbol, []),
                buy_days.get(symbol, []),
            )
        else:  # the stored costs are those of the bot's own account
            verdict, why = None, "not marked as a Robinhood trade"
        if verdict is not None:
            return verdict, ""
        verdict, why_today = _today_verdict(
            price, (holdings or {}).get(symbol), any(when > executed for when, _ in mine)
        )
        return verdict, "" if verdict is not None else f"{why}; {why_today}"

    return estimate


def _write_history_once(
    path: Path,
    date_col: str,
    symbol: str,
    day: str,
    append: Callable[[], None],
    counter: dict,
    report: dict,
    problems: list[str],
    store: str,
) -> bool:
    """Idempotent (symbol, day) append to a buy/sell history CSV + read-back.
    Returns True only when this call appended (and verified) a new row."""
    if _history_row_exists(path, date_col, symbol, day):
        report["skips"].append(
            f"{store}: {symbol} {day} row already present — skipped (idempotent)"
        )
        return False
    append()
    if _history_row_exists(path, date_col, symbol, day):
        counter["written"] += 1
        return True
    problems.append(f"{store} row for {symbol} {day} did not land")
    return False


def _write_sell_history_once(
    symbol: str,
    day: str,
    was_loss: bool,
    counter: dict,
    report: dict,
    problems: list[str],
) -> bool:
    """Sell-history write with the loss-flag exception to (symbol, day) dedup:
    a second legitimate same-day sell carrying was_loss=True is appended when
    no True row exists at that key — the wash-sale check needs the flag and
    appended rows win the manager's groupby .last. A False is never appended
    over an existing True (a loss is never downgraded). Returns True only when
    this call appended (and verified) a new row."""
    path = _sell_history_path()
    if (
        was_loss
        and _history_row_exists(path, "sell_date", symbol, day)
        and not _sell_loss_row_exists(path, symbol, day)
    ):
        _append_sell_history_row(symbol, day, True)
        if _sell_loss_row_exists(path, symbol, day):
            counter["written"] += 1
            report["notes"].append(f"loss flag added for {symbol} on {day}")
            return True
        problems.append(f"sell_history loss row for {symbol} {day} did not land")
        return False
    return _write_history_once(
        path,
        "sell_date",
        symbol,
        day,
        functools.partial(_append_sell_history_row, symbol, day, bool(was_loss)),
        counter,
        report,
        problems,
        "sell_history",
    )


def _write_sleeve_once(
    write: Callable[[], None],
    event_type: str,
    symbol: str,
    day: str,
    token: str,
    counter: dict,
    report: dict,
    problems: list[str],
) -> None:
    """Token-keyed idempotent sleeve-event write, verified by read-back
    (sleeve_tracker._save_events logs-and-swallows its own failures)."""
    state = _sleeve_event_state(event_type, symbol, day, token)
    if state == "token":
        report["skips"].append(
            f"sleeve_events: {symbol} {day} already carries {token} — skipped (idempotent)"
        )
        return
    if state == "same_day":
        report["skips"].append(
            f"sleeve_events: same-day {event_type} sleeve event for {symbol} on {day} already "
            "present — probable bot order; skipped"
        )
        return
    write()
    if _sleeve_event_state(event_type, symbol, day, token) == "token":
        counter["written"] += 1
    else:
        problems.append(f"sleeve_events write for {symbol} did not land (writer logs-and-swallows)")


def _write_journal_once(
    entry: dict,
    symbol: str,
    token: str,
    counter: dict,
    report: dict,
    problems: list[str],
) -> None:
    """Token-keyed idempotent journal write, verified by read-back
    (position_journal.log_portfolio_review logs-and-swallows its failures)."""
    from portfolio import position_journal

    if _journal_has_token(symbol, token):
        report["skips"].append(
            f"position_journal: {symbol} already carries {token} — skipped (idempotent)"
        )
        return
    position_journal.log_portfolio_review([entry])
    if _journal_has_token(symbol, token):
        counter["written"] += 1
    else:
        problems.append(
            f"position_journal write for {symbol} did not land (writer logs-and-swallows)"
        )


def backfill_manual_actions(
    scan_df: pd.DataFrame, *, apply: bool = False, holdings: dict | None = None
) -> dict:
    """Backfill rows classified `manual` into the local history stores.

    Dry-run by default: reports per-store planned counts without writing.
    With apply=True, each fill is processed with STORE-LEVEL idempotency (the
    writes are not a transaction — see the module docstring): a `pending`
    ledger row is appended first, every store is written idempotently on its
    natural key and verified by read-back, and a `done` ledger row is appended
    only after every store verified. A fill whose apply failed mid-way stays
    `pending` and is safely retried on the next run; already-done ids are
    skipped.

    was_loss of a sell comes from the average cost stored at the last run
    before it. Without a usable one, `holdings` (optional, {symbol:
    {"average_buy_price": ..., "price": ...}}) decides. Where it cannot be
    known, sell_history gets True (so the bot does not buy back), the ledger's
    was_loss_estimate stays empty and the report lists it. Returns the report
    dict:

        apply, n_manual, processed, skipped_already_processed, errors,
        skips (idempotent/same-day store skips), notes (e.g. same-day loss
        flag appended), approximations, etf_sleeve_skips, rows (manual rows
        as records),
        stores: {sell_history | buy_history | sleeve_events | manual_actions |
                 position_journal: {planned, written}}
    """
    from portfolio import sleeve_tracker

    stores = {
        name: {"planned": 0, "written": 0}
        for name in (
            "sell_history",
            "buy_history",
            "sleeve_events",
            "manual_actions",
            "position_journal",
        )
    }
    report: dict = {
        "apply": apply,
        "n_manual": 0,
        "processed": [],
        "skipped_already_processed": [],
        "errors": [],
        "skips": [],
        "notes": [],
        "approximations": [],
        "etf_sleeve_skips": [],
        "stores": stores,
        "rows": [],
    }

    if scan_df is None or scan_df.empty or "classification" not in scan_df.columns:
        return report
    manual = scan_df[scan_df["classification"] == "manual"]
    report["n_manual"] = len(manual)
    report["rows"] = manual.to_dict(orient="records")
    if manual.empty:
        return report

    ledger = load_manual_actions()
    # Ledger state AT ENTRY: ids done by PRIOR runs are skipped quietly; a
    # repeat of an id first seen in THIS batch is a visible duplicate error.
    done_ids: set[str] = (
        set(ledger.loc[ledger["status"] == "done", "order_id"].astype(str))
        if len(ledger)
        else set()
    )
    batch_seen: set[str] = set()
    estimate_was_loss = _loss_estimator(scan_df, holdings, report)

    for row in manual.to_dict(orient="records"):
        order_id = str(row.get("order_id") or "")
        symbol = str(row.get("symbol") or "")
        side = str(row.get("side") or "").lower()
        # Unusable-id guards come FIRST: an id-less ledger row bricks every
        # later load_manual_actions, and brackets break the [order:...] token
        # grammar (order "12]"'s token would contain order "12"'s token).
        if not order_id.strip():
            report["errors"].append(
                f"<no id> ({symbol or '?'}): unusable fill (missing order_id) — not processed"
            )
            continue
        if "[" in order_id or "]" in order_id:
            report["errors"].append(
                f"{order_id} ({symbol or '?'}): unusable fill (order_id contains "
                "'[' or ']', which breaks the attribution token) — not processed"
            )
            continue
        if order_id in done_ids:
            report["skipped_already_processed"].append(order_id)
            continue
        if order_id in batch_seen:
            report["errors"].append(
                f"{order_id} ({symbol or '?'}): duplicate order_id within this batch "
                "— not processed"
            )
            continue
        batch_seen.add(order_id)
        executed = _parse_ts(row.get("executed_at"))
        if pd.isna(executed) or not symbol or side not in ("buy", "sell"):
            report["errors"].append(
                f"{order_id} ({symbol or '?'}): unusable fill "
                f"(side={side!r}, executed_at={row.get('executed_at')!r}) — not processed"
            )
            continue
        exec_date = executed.strftime("%Y-%m-%d")
        amount = safe_float(row.get("amount"), 0.0) or 0.0
        price = safe_float(row.get("price"), 0.0) or 0.0
        etf = _is_etf(symbol)
        token = _order_token(order_id)
        was_loss_estimate: bool | None = None
        history_appended = False  # did THIS fill append a buy/sell-history row?
        problems: list[str] = []

        try:
            if side == "sell":
                was_loss_estimate, unknown = estimate_was_loss(
                    symbol, price, executed, str(row.get("source") or "")
                )
                if was_loss_estimate is None:
                    report["approximations"].append(
                        f"{symbol} {exec_date}: sold at a loss or not is unknown ({unknown}) — "
                        "treated as a loss, no buy-back for 30 days"
                    )
            if apply:
                # Pending row FIRST: the retry marker must exist before any
                # store write can fail.
                _append_ledger_row(
                    {
                        **row,
                        "status": "pending",
                        "backfilled_at": _utcnow_iso(),
                        "was_loss_estimate": was_loss_estimate,
                    }
                )

            if side == "sell":
                stores["sell_history"]["planned"] += 1
                if apply:
                    history_appended = _write_sell_history_once(
                        symbol,
                        exec_date,
                        was_loss_estimate is not False,  # unknown counts as a loss
                        stores["sell_history"],
                        report,
                        problems,
                    )
                if etf:
                    report["etf_sleeve_skips"].append(symbol)
                else:
                    stores["sleeve_events"]["planned"] += 1
                    if apply:
                        _write_sleeve_once(
                            functools.partial(
                                sleeve_tracker.log_exit_proceeds,
                                symbol,
                                amount,
                                etf_pct=0.0,
                                notes=f"{_BACKFILL_NOTE} {token}",
                                occurred_at=executed,
                            ),
                            "exit_proceeds",
                            symbol,
                            exec_date,
                            token,
                            stores["sleeve_events"],
                            report,
                            problems,
                        )
            else:  # buy
                if etf:
                    # Mirrors the manager: _record_buy only ever records
                    # active-sleeve candidate buys, never ETF sweep buys — so
                    # manual ETF buys get no buy_history row either (and the
                    # buy cooldown / created_at repair never read ETF rows).
                    report["etf_sleeve_skips"].append(symbol)
                else:
                    stores["buy_history"]["planned"] += 1
                    if apply:
                        history_appended = _write_history_once(
                            _buy_history_path(),
                            "bought_date",
                            symbol,
                            exec_date,
                            functools.partial(_append_buy_history_row, symbol, exec_date),
                            stores["buy_history"],
                            report,
                            problems,
                            "buy_history",
                        )
                    stores["sleeve_events"]["planned"] += 1
                    if apply:
                        _write_sleeve_once(
                            functools.partial(
                                sleeve_tracker.record_event,
                                "stock_buy",
                                amount,
                                source_symbol=symbol,
                                destination="active_sleeve",
                                etf_pct_routed=0.0,
                                active_pct_routed=1.0,
                                notes=f"{_BACKFILL_NOTE} {token}",
                                occurred_at=executed,
                            ),
                            "stock_buy",
                            symbol,
                            exec_date,
                            token,
                            stores["sleeve_events"],
                            report,
                            problems,
                        )

            stores["position_journal"]["planned"] += 1
            if apply:
                _write_journal_once(
                    {
                        "timestamp": str(row.get("executed_at")),
                        "symbol": symbol,
                        "event_type": f"MANUAL_{side.upper()}",
                        "sleeve": "ETF/core" if etf else "active",
                        "status": "BACKFILLED",
                        "price": price,
                        "composite_score": None,
                        "rank_pct": None,
                        "rationale": (
                            f"{_BACKFILL_NOTE} {token}: {side} {row.get('quantity')} "
                            f"{symbol} for ${amount:.2f} via {row.get('source')}"
                        ),
                    },
                    symbol,
                    token,
                    stores["position_journal"],
                    report,
                    problems,
                )

            stores["manual_actions"]["planned"] += 1
            if apply:
                if problems:
                    report["errors"].append(
                        f"{order_id} ({symbol}): left pending for retry — " + "; ".join(problems)
                    )
                    continue
                # Done row ONLY after every store write verified.
                _append_ledger_row(
                    {
                        **row,
                        "status": "done",
                        "backfilled_at": _utcnow_iso(),
                        "history_row_appended": history_appended,
                        "was_loss_estimate": was_loss_estimate,
                    }
                )
                stores["manual_actions"]["written"] += 1
                report["processed"].append(order_id)
        except Exception as exc:
            report["errors"].append(f"{order_id} ({symbol}): backfill failed — {exc}")
            logger.warning(f"Manual-action backfill failed for {symbol} ({order_id}): {exc}")

    return report


def _utcnow_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()
