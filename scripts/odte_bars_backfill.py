#!/usr/bin/env python
"""Backfill historical 5-minute bars for the entry-signal re-derivation (2026-08-20 plan).

Pulls SPY/QQQ/IWM/VIXY RTH bars from Robinhood MCP `get_equity_historicals` in ~5-trading-day
chunks (78 bars/day x 4 symbols x 5 days = 1,560 bars/call — safely under the server's ~2,500
cap) and writes ONE file per ET day in the exact `parse_historicals_v1` shape the nightly
daemon archive uses (`data/odte/days/<date>/bars_5m.json`), so every replay tool consumes both
stores unchanged.

RULES (from the approved plan):
  * OFF-HOURS ONLY — refuses to run during the RTH session (the 2026-08-12 fetch-lane gateway
    starvation is a recorded incident). Override for testing: --force.
  * `interpolated` bars are preserved with their flag (parse_historicals carries it as of
    2026-08-20) — backtests must exclude or downweight them.
  * Idempotent: existing day files are skipped unless --overwrite.
  * Verification: any day that ALSO exists in data/odte/days/<date>/bars_5m.json is compared
    (bar count + closes) and mismatches are reported loudly.

Usage:
  .venv/bin/python scripts/odte_bars_backfill.py --weeks 8            # the real pull
  .venv/bin/python scripts/odte_bars_backfill.py --weeks 1 --dry-run  # chunk plan only
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime, time as dtime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from core.paths import atomic_write_text                              # noqa: E402
from execution.odte_tape import parse_historicals                     # noqa: E402

ET = ZoneInfo("America/New_York")
SYMBOLS = ["SPY", "QQQ", "IWM", "VIXY"]
OUT_DIR = ROOT / "data" / "odte" / "bars_history"
NIGHTLY_DIR = ROOT / "data" / "odte" / "days"
CHUNK_TRADING_DAYS = 5


def _in_session(now_et: datetime) -> bool:
    return now_et.weekday() < 5 and dtime(9, 25) <= now_et.time() < dtime(16, 10)


def _trading_days(weeks_back: int, today: datetime) -> list[datetime]:
    days, d = [], today.date() - timedelta(days=1)
    horizon = today.date() - timedelta(weeks=weeks_back)
    while d >= horizon:
        if d.weekday() < 5:
            days.append(datetime.combine(d, dtime(0, 0), tzinfo=ET))
        d -= timedelta(days=1)
    return sorted(days)


def _chunks(days: list[datetime]) -> list[tuple[datetime, datetime]]:
    out = []
    for i in range(0, len(days), CHUNK_TRADING_DAYS):
        block = days[i:i + CHUNK_TRADING_DAYS]
        start = block[0].replace(hour=9, minute=30).astimezone(timezone.utc)
        end = block[-1].replace(hour=16, minute=0).astimezone(timezone.utc)
        out.append((start, end))
    return out


def _split_by_day(bars_by_symbol: dict) -> dict[str, dict]:
    per_day: dict[str, dict] = {}
    for sym, bars in bars_by_symbol.items():
        for bar in bars:
            ts = bar.get("ts")
            dt = ts if isinstance(ts, datetime) else datetime.fromisoformat(str(ts))
            day = dt.astimezone(ET).date().isoformat()
            per_day.setdefault(day, {}).setdefault(sym, []).append(
                {**bar, "ts": dt.isoformat()})
    return per_day


async def run(weeks: int, dry_run: bool, overwrite: bool, force: bool) -> int:
    now_et = datetime.now(tz=ET)
    if _in_session(now_et) and not force and not dry_run:    # dry-run makes zero network calls
        print("REFUSED: RTH session in progress — backfill is off-hours only "
              "(2026-08-12 gateway-starvation incident). Use --force only for testing.")
        return 2
    chunks = _chunks(_trading_days(weeks, now_et))
    print(f"plan: {len(chunks)} calls covering ~{weeks} weeks, symbols {SYMBOLS}")
    if dry_run:
        for s, e in chunks:
            print("  chunk:", s.isoformat(), "->", e.isoformat())
        return 0

    from execution.odte_mcp_client import OdteMcpClient
    client = OdteMcpClient()
    written = skipped = mismatches = interpolated_total = 0
    try:
        await client.connect()
        for start, end in chunks:
            payload = await client.equity_historicals(
                SYMBOLS, start.isoformat().replace("+00:00", "Z"),
                interval="5minute", end_time=end.isoformat().replace("+00:00", "Z"),
                bounds="regular")
            parsed = parse_historicals(payload)
            for day, bars in sorted(_split_by_day(parsed).items()):
                out_path = OUT_DIR / f"{day}.json"
                n_interp = sum(1 for sym_bars in bars.values() for b in sym_bars
                               if b.get("interpolated"))
                interpolated_total += n_interp
                if out_path.exists() and not overwrite:
                    skipped += 1
                    continue
                OUT_DIR.mkdir(parents=True, exist_ok=True)
                atomic_write_text(out_path, json.dumps(
                    {"date": day, "source": "odte_bars_backfill",
                     "schema": "parse_historicals_v1",
                     "interpolated_bars": n_interp, "bars": bars}, default=str))
                written += 1
                # Cross-check vs the nightly daemon archive when both exist.
                nightly = NIGHTLY_DIR / day / "bars_5m.json"
                if nightly.exists():
                    ours = {s: [b["close"] for b in bs] for s, bs in bars.items()}
                    theirs_raw = json.loads(nightly.read_text()).get("bars") or {}
                    theirs = {s: [b.get("close") for b in bs] for s, bs in theirs_raw.items()}
                    for sym in ours:
                        if sym in theirs and ours[sym] != theirs[sym]:
                            mismatches += 1
                            print(f"  MISMATCH {day} {sym}: backfill {len(ours[sym])} bars "
                                  f"vs nightly {len(theirs[sym])}")
    finally:
        try:
            await client.aclose()
        except Exception:
            pass
    print(f"done: wrote {written} day files, skipped {skipped} existing, "
          f"interpolated bars {interpolated_total}, nightly mismatches {mismatches}")
    return 0 if mismatches == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weeks", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    return asyncio.run(run(a.weeks, a.dry_run, a.overwrite, a.force))


if __name__ == "__main__":
    sys.exit(main())
