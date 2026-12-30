"""Read-only inventory and narrowly scoped, non-trading refreshes."""

from __future__ import annotations

import datetime as dt
import json
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import median
from threading import Event

from core import progress
from core.display import format_age, source_name
from data import cache, fmp_refresh, freshness
from data import fmp_client as fmp


def inventory():
    """No provider calls or freshness stamps. Ages are check ages, not filing ages."""
    from data import market_structure, news

    now = freshness.now()
    session = freshness.RefreshSession()
    rows = defaultdict(list)

    def add(kind, stamp, hours):
        try:
            age = (now - float(stamp)) / 3600
        except (TypeError, ValueError):
            age = -1
        rows[kind].append((age, 0 <= age < hours))

    for (kind, sym), (stamp, value) in session.records.items():
        hours = (session.valid_until(kind, sym, stamp, value) - stamp) / 3600
        add("Broker " + kind if kind != "indexes" else "Indexes", stamp, hours)
    for p in (freshness.ROOT / "closes").glob("*.parquet"):
        try:
            add("Yahoo stored histories", p.stat().st_mtime, 168)
        except OSError:
            continue
    for stamp in news._load_fetch_state({}).values():
        add("News (tail)", stamp, news._tail_ttl_hours())
    for date in market_structure._load_cache().get("fetched_date", []):
        try:
            add(
                "Market structure",
                dt.datetime.fromisoformat(str(date)).timestamp(),
                24 * (market_structure.STALE_DAYS + 1),
            )
        except ValueError:
            continue
    for p in Path(fmp._META_DIR).glob("*.json"):
        kind = next(
            (
                k
                for k in (*fmp_refresh.STATEMENT_KINDS, "dividends", "grades-consensus", "earnings")
                if p.stem.startswith(k + "_")
            ),
            None,
        )
        if kind is None and not Path(fmp._price_path(p.stem)).exists():
            continue
        try:
            meta = json.loads(p.read_text())
            if (
                kind
                and not (Path(fmp._STMT_DIR) / kind / (p.stem[len(kind) + 1 :] + ".json")).is_file()
            ):
                continue
            if meta.get("status") != "ok":
                continue
            if kind in ("grades-consensus", "earnings"):
                if "fetched_at" not in meta:
                    # Legacy date-only records are due; still show approximate ages.
                    age = fmp_refresh._age(meta.get("fetched"), dt.date.today())
                    rows["FMP " + kind].append((age * 24 if age < 100000 else -1, False))
                else:
                    add(
                        "FMP " + kind,
                        meta["fetched_at"],
                        meta.get("check_hours", freshness.HOURS[kind]),
                    )
                continue
            kind = kind or "prices"
            date = fmp._cover_end(meta) if kind == "prices" else meta["fetched"]
            age = fmp_refresh._age(date, dt.date.today())
            rows["FMP " + kind].append(
                (
                    age * 24 if age < 100000 else -1,
                    age < (7 if meta.get("old_filing") else fmp_refresh.TTL[kind]),
                )
            )
        except (ValueError, OSError, TypeError, KeyError, AttributeError):
            continue
    yield from _inventory_lines(rows)

    from data.wsb import activity

    summary = activity()
    if summary:
        yield ""
        yield f"Last WallStreetBets snapshot  ·  {summary}"


def _inventory_lines(rows):
    yield "Data freshness  ·  Offline, no provider calls"
    if not rows:
        yield "No stored inputs found. Run make fetch-data to get started."
        return

    counts = {kind: sum(ok for _, ok in records) for kind, records in rows.items()}
    total = sum(map(len, rows.values()))
    fresh = sum(counts.values())
    noun = "entry" if total == 1 else "entries"
    yield f"{fresh:,} of {total:,} {noun} fresh ({fresh / total:.1%})  ·  {total - fresh:,} due"
    yield ""
    layout = "{:<21}  {:>7} {:>7} {:>7}  {:>14}  {:>14}"
    yield layout.format("Source", "Stored", "Fresh", "Due", "Median age", "Oldest age")
    for kind, records in sorted(rows.items()):
        ages = [a for a, _ in records if a >= 0 and isfinite(a)]
        stored, fresh = len(records), counts[kind]
        yield layout.format(
            source_name(kind),
            f"{stored:,}",
            f"{fresh:,}",
            f"{stored - fresh:,}",
            format_age(median(ages)) if ages else "unknown",
            format_age(max(ages)) if ages else "unknown",
        )
    yield ""
    yield "Age is time since the cache check or coverage date, not the filing date."
    yield "Fresh means within the source's refresh window. Due includes unknown ages."
    yield "Session prices, earnings events and priority news are checked again on use."


def refresh_only(target):
    """Warm only the requested inputs. Never publish a partial scored snapshot."""
    from data import fundamentals as f
    from data.market import _cached_held_symbols

    if target not in ("prices", "fundamentals"):
        raise ValueError("Expected prices or fundamentals")
    frame = cache.read_data_as_pd("robinhood_data")
    if frame is None or frame.empty or "symbol" not in frame:
        raise RuntimeError("No prior universe. Run a full fetch-data first.")
    with freshness.refresh_scope() as session:
        session.only = target
        session.prioritize(_cached_held_symbols())
        syms = list(dict.fromkeys(frame.symbol.dropna().astype(str)))
        if target == "prices":
            records = {sym: {} for sym in syms}
            f._enrich_with_momentum(syms, records)
        else:
            records = f._load_fundamentals(syms)
            if not records:
                raise RuntimeError("No usable fundamentals")
            for sym in sorted(
                (session.candidates | session.held) & records.keys(), key=session.priority
            ):
                f._get_buy_to_sell_ratio(sym, session)
                f._get_earnings_bonus(sym, session)
        payers = {s for s, r in records.items() if f.safe_float(r.get("dividend_yield"), 0) > 0}
        progress.stage(progress.DATA_FRESHNESS, target)
        fmp_refresh.maintain(list(records), dt.date.today(), payers, session.held, Event())
    print(
        f"Data Freshness · {target}: {len(records):,} symbols checked. No scored snapshots published."
    )
