"""
data/market_structure.py — Market structure signal cache.

Fetches and persists per-symbol market structure fields that are NOT in agg_data:
  maintenance_ratio   — margin maintenance requirement (1.0 = can't hold on margin)
  day_trade_ratio     — day-trade margin requirement
  instrument_type     — "stock" | "adr" | "etp" | ...
  country             — ISO country code (CA, FI, US, ...)
  market_cap          — float (USD)
  description         — company description text
  num_employees       — integer headcount

Source: get_instruments_by_symbols() + get_fundamentals() from robin_stocks.
Cache: data/market_structure.csv  (refreshed when entry is > STALE_DAYS old)

Usage:
  from data.market_structure import load_market_structure
  enriched = load_market_structure(["BB", "GOOG"])
  # enriched["GOOG"]["maintenance_ratio"] → 0.25

SAFE: this module is data-fetch only.
Never modifies factor scores, composite formula, or config.
"""

from __future__ import annotations

import datetime
import logging
from pathlib import Path

import pandas as pd

from core.progress import observe
from data import freshness as pc
from data.cache import _NA_TOKENS

logger = logging.getLogger(__name__)

STALE_DAYS = 7

# Upper bound on already-cached symbols re-fetched per run (oldest first). The
# ratings endpoint is one HTTP call PER SYMBOL, so refreshing a ~6k universe in
# one go would add thousands of serial requests to the ETL. 1000/run still
# cycles the whole universe inside STALE_DAYS on a daily schedule. Symbols with
# no cache row at all are always fetched and do not count against the cap.
MAX_STALE_REFRESH_PER_RUN = 1000

# Concurrent requests per fetch. One at a time, the capped refresh above was the
# whole stage: 901 symbols took 212s (2026-11-11 log) — three sequential requests
# per symbol (instrument, instrument again inside get_ratings, ratings). The pace
# is set by the shared Robinhood request budget (core.ratelimit), not by this.
_ROBINHOOD_WORKERS = 6
_RATINGS_URL = "https://api.robinhood.com/midlands/ratings/{instrument_id}/"
# symbol → instrument id, filled by _fetch_instruments and read by _fetch_ratings.
_INSTRUMENT_IDS: dict[str, str] = {}

_SCHEMA_COLS = [
    "symbol",
    "fetched_date",
    "maintenance_ratio",
    "day_trade_ratio",
    "instrument_type",
    "country",
    "margin_initial_ratio",
    "market_cap",
    "description",
    "num_employees",
    "analyst_buy_pct",
    "analyst_num_ratings",
    "year_founded",
    "pe_ratio",
    "pb_ratio",
]


def _data_dir() -> Path:
    from core.paths import DATA_DIR

    return DATA_DIR


def _cache_path() -> Path:
    return _data_dir() / "market_structure.csv"


def _load_cache() -> pd.DataFrame:
    path = _cache_path()
    if not path.exists():
        return pd.DataFrame(columns=_SCHEMA_COLS)
    try:
        # NA is a real symbol; pandas defaults otherwise requeue it every run.
        df = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=_NA_TOKENS)
        for col in _SCHEMA_COLS:
            if col not in df.columns:
                df[col] = None
        return df[_SCHEMA_COLS]
    except Exception as exc:
        logger.warning("Could not load market_structure.csv: %s", exc)
        return pd.DataFrame(columns=_SCHEMA_COLS)


def _save_cache(df: pd.DataFrame) -> None:
    path = _cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    # Temp file + rename: the refresh can run on a background thread, and an
    # aborted run must never leave half a cache behind.
    tmp = path.with_name(path.name + ".tmp")
    try:
        df.to_csv(tmp, index=False)
        tmp.replace(path)
    except Exception as exc:
        logger.warning("Could not save market_structure.csv: %s", exc)


def _is_fresh(row: pd.Series) -> bool:
    try:
        fetched = datetime.date.fromisoformat(str(row["fetched_date"]))
        return 0 <= (datetime.date.today() - fetched).days <= STALE_DAYS
    except Exception:
        return False


def _is_null(v: object) -> bool:
    return v is None or (isinstance(v, float) and pd.isna(v)) or str(v) in ("", "None", "nan")


def _select_refresh(symbols: list[str], cache: pd.DataFrame) -> tuple[list[str], int]:
    """Symbols to fetch this run: every MISSING one plus the oldest not-fresh ones.

    Returns (to_fetch, n_deferred). Staleness used to be checked only when no
    symbol was missing; with new listings arriving daily that branch never ran
    and cached rows aged without bound (median 202 days against STALE_DAYS=7).
    """
    if cache.empty:
        if pc.current():
            pc.current().note("Market structure", miss=len(symbols))
            return sorted(symbols, key=pc.current().priority), 0
        return list(symbols), 0
    wanted = set(symbols)
    sub = cache[cache["symbol"].isin(wanted)]
    cached_syms = set(sub["symbol"].dropna())
    missing = [s for s in symbols if s not in cached_syms]
    not_fresh = sub[~sub.apply(_is_fresh, axis=1)] if not sub.empty and not pc.forced() else sub
    # Oldest first; an unparseable/blank stamp sorts as oldest.
    age_key = pd.to_datetime(not_fresh["fetched_date"], errors="coerce").fillna(pd.Timestamp.min)
    ordered = [str(s) for s in not_fresh.assign(_k=age_key).sort_values("_k")["symbol"]]
    ordered = list(dict.fromkeys(ordered))
    session = pc.current()
    if session:
        ordered.sort(key=session.priority)
        for date in pd.to_datetime(sub["fetched_date"], errors="coerce").dropna():
            session.note("Market structure", (datetime.date.today() - date.date()).days * 86400)
        session.note(
            "Market structure",
            hit=len(wanted) - len(missing) - len(ordered),
            miss=len(missing) + len(ordered),
            expired=len(ordered),
            deferred=max(0, len(ordered) - MAX_STALE_REFRESH_PER_RUN),
        )
    take = ordered[:MAX_STALE_REFRESH_PER_RUN]
    selected = missing + take
    if session:
        selected.sort(key=session.priority)
    return selected, len(ordered) - len(take)


def _fetch_instruments(symbols: list[str]) -> dict[str, dict]:
    """Fetch instrument-level fields for a list of symbols.

    robin_stocks' get_instruments_by_symbols is one HTTP request PER symbol,
    issued one after another, so the symbols are requested ``_ROBINHOOD_WORKERS``
    at a time under the shared Robinhood request budget. Any request raising fails
    the whole fetch (empty result), exactly as one raising call did: the caller
    treats an empty answer as "broker unreachable" and stamps nothing fresh.
    """
    result: dict[str, dict] = {}
    try:
        from concurrent.futures import ThreadPoolExecutor

        import robin_stocks.robinhood as rb

        from core.ratelimit import robinhood_limiter

        limiter = robinhood_limiter()

        def _one(sym: str) -> list:
            limiter.acquire()
            return rb.get_instruments_by_symbols([sym]) or []

        with ThreadPoolExecutor(max_workers=_ROBINHOOD_WORKERS) as pool:
            fetched = list(pool.map(_one, symbols))
        for raw in fetched:
            for item in raw:
                if not item or "symbol" not in item:
                    continue
                sym = item["symbol"]
                if item.get("id"):
                    _INSTRUMENT_IDS[sym] = str(item["id"])
                result[sym] = {
                    "maintenance_ratio": item.get("maintenance_ratio"),
                    "day_trade_ratio": item.get("day_trade_ratio"),
                    "instrument_type": item.get("type"),
                    "country": item.get("country"),
                    "margin_initial_ratio": item.get("margin_initial_ratio"),
                }
    except Exception as exc:
        logger.warning("get_instruments_by_symbols failed: %s", exc)
        return {}
    return result


def _fetch_fundamentals(symbols: list[str]) -> dict[str, dict]:
    """Fetch fundamental-level fields for a list of symbols."""
    result: dict[str, dict] = {}
    batch_size = 50
    cache = pc.current()
    if cache:
        payload = getattr(cache, "fundamentals", {})
        fields = (
            "market_cap",
            "description",
            "num_employees",
            "year_founded",
            "pe_ratio",
            "pb_ratio",
        )
        result = {
            sym: {k: payload[sym].get(k) for k in fields} for sym in symbols if sym in payload
        }
        missing = [s for s in symbols if s not in result]
        cache.note(
            "Shared fundamentals",
            hit=len(result),
            miss=len(missing),
            avoided=(len(symbols) + 49) // 50 - (len(missing) + 49) // 50,
        )
        symbols = missing
    try:
        import robin_stocks.robinhood as rb

        from core.ratelimit import robinhood_limiter

        for i in range(0, len(symbols), batch_size):
            batch = symbols[i : i + batch_size]
            try:
                robinhood_limiter().acquire()
                raw = rb.get_fundamentals(batch) or []
                for item in raw:
                    if not item or "symbol" not in item:
                        continue
                    sym = item["symbol"]
                    result[sym] = {
                        "market_cap": item.get("market_cap"),
                        "description": item.get("description"),
                        "num_employees": item.get("num_employees"),
                        "year_founded": item.get("year_founded"),
                        "pe_ratio": item.get("pe_ratio"),
                        "pb_ratio": item.get("pb_ratio"),
                    }
            except Exception as exc:
                logger.warning("get_fundamentals batch %d failed: %s", i, exc)
    except Exception as exc:
        logger.warning("get_fundamentals import failed: %s", exc)
    return result


def _fetch_ratings(symbols: list[str]) -> dict[str, dict]:
    """Fetch real analyst buy/hold/sell counts per symbol via Robinhood get_ratings.

    Returns {symbol: {"analyst_buy_pct": float|None, "analyst_num_ratings": int}}.
    analyst_buy_pct = num_buy / (num_buy + num_hold + num_sell) — the exact
    consensus fraction, replacing the buy_to_sell_ratio bucket heuristic in the
    archetype classifier (which was off by up to ~28pp on real names).

    get_ratings is a standard-tier endpoint (no Gold required). Per-symbol call;
    failures degrade gracefully to no rating (classifier falls back to heuristic).
    """
    result: dict[str, dict] = {}
    try:
        import robin_stocks.robinhood as rb
    except Exception as exc:
        logger.warning("get_ratings import failed: %s", exc)
        return result
    from concurrent.futures import ThreadPoolExecutor

    from core.progress import track
    from core.ratelimit import robinhood_limiter

    limiter = robinhood_limiter()

    cache = pc.current()

    def _ratings_payload(sym: str) -> object:
        instrument_id = _INSTRUMENT_IDS.get(sym)
        limiter.acquire()
        if instrument_id:
            # rb.get_ratings(sym) first looks the instrument id up again (one more
            # request per symbol); the instruments fetch of this same refresh
            # already has it, so ask the ratings endpoint directly.
            return rb.helper.request_get(_RATINGS_URL.format(instrument_id=instrument_id))
        limiter.acquire()  # id lookup + ratings: two requests
        return rb.get_ratings(sym)

    def _one(sym: str) -> dict | None:
        try:
            raw = (
                cache.one("ratings", sym, lambda: _ratings_payload(sym))
                if cache
                else _ratings_payload(sym)
            ) or {}
            summary = raw.get("summary") if isinstance(raw, dict) else None
            if not summary:
                return None
            b = int(summary.get("num_buy_ratings", 0) or 0)
            h = int(summary.get("num_hold_ratings", 0) or 0)
            s = int(summary.get("num_sell_ratings", 0) or 0)
            tot = b + h + s
            if tot <= 0:
                return None
            return {"analyst_buy_pct": round(b / tot, 4), "analyst_num_ratings": tot}
        except Exception as exc:
            logger.debug("get_ratings failed for %s: %s", sym, exc)
            return None

    _bar_cm = track(len(symbols), "Analyst ratings", "symbols") if len(symbols) > 25 else None
    _bar = _bar_cm.__enter__() if _bar_cm is not None else None
    try:
        # pool.map keeps request order, so the result does not depend on which
        # call lands first.
        with ThreadPoolExecutor(max_workers=_ROBINHOOD_WORKERS) as pool:
            for sym, rating in zip(symbols, pool.map(_one, symbols), strict=True):
                if _bar is not None:
                    _bar.advance(note=sym)
                if rating is not None:
                    result[sym] = rating
    finally:
        if _bar_cm is not None:
            _bar_cm.__exit__(None, None, None)
    return result


def refresh_market_structure(symbols: list[str]) -> dict[str, dict]:
    """
    Force-fetch market structure data for the given symbols and update the cache.
    Returns a dict {symbol: {field: value}}.
    Only callable when logged in to Robinhood.
    """
    if not symbols:
        return {}

    from core.progress import status

    with status(f"Instrument metadata for {len(symbols):,} symbols"):
        instruments = _fetch_instruments(symbols)
    with status(f"Cap / valuation fields for {len(symbols):,} symbols"):
        fundamentals = _fetch_fundamentals(symbols)
    ratings = _fetch_ratings(symbols)

    # get_instruments_by_symbols swallows its own errors and yields nothing when
    # the broker is unreachable / logged out. An empty answer for a non-empty
    # request is a FAILED fetch, not "these symbols have no data" — it must not
    # be stamped fresh (2026-12-03: 900 rows were written with null
    # instrument_type/country and then trusted as current).
    instruments_ok = bool(instruments)
    if not instruments_ok:
        logger.warning(
            "market_structure: instruments fetch returned nothing for %d symbols — "
            "keeping existing rows and NOT stamping them fresh",
            len(symbols),
        )

    existing = _load_cache()
    prior: dict[str, dict] = {}
    if not existing.empty:
        hit = existing[existing["symbol"].isin(symbols)]
        prior = {str(r["symbol"]): r.to_dict() for _, r in hit.iterrows()}
        existing = existing[~existing["symbol"].isin(symbols)]

    today = datetime.date.today().isoformat()
    value_cols = [c for c in _SCHEMA_COLS if c not in ("symbol", "fetched_date")]
    rows = []
    merged: dict[str, dict] = {}
    for sym in symbols:
        inst = instruments.get(sym, {})
        fund = fundamentals.get(sym, {})
        rate = ratings.get(sym, {})
        combined = {**inst, **fund, **rate}
        merged[sym] = combined
        old = prior.get(sym)
        fetched = {c: combined.get(c) for c in value_cols}
        got_any = any(not _is_null(v) for v in fetched.values())
        if old is None and not got_any:
            # Nothing cached and nothing fetched. If the broker answered, it
            # simply does not know this symbol — cache that negative so it is
            # not re-requested every run. If the fetch failed, write no row:
            # the symbol stays MISSING and is retried next run.
            if instruments_ok:
                rows.append({"symbol": sym, "fetched_date": today, **fetched})
            continue
        row = {"symbol": sym}
        # Field-level merge: a null from this fetch never erases a cached value.
        for c in value_cols:
            new_v = fetched[c]
            row[c] = new_v if not _is_null(new_v) else (old.get(c) if old else None)
        # Fresh only when the fetch actually worked; otherwise keep the old
        # stamp (or none) so the row stays stale and is retried.
        row["fetched_date"] = (
            today if instruments_ok else (old.get("fetched_date") if old else None)
        )
        rows.append(row)

    updated = pd.concat([existing, pd.DataFrame(rows, columns=_SCHEMA_COLS)], ignore_index=True)
    _save_cache(updated)
    logger.info("market_structure: refreshed %d symbols", len(rows))
    return merged


def load_market_structure(
    symbols: list[str],
    auto_refresh: bool = True,
) -> dict[str, dict]:
    """
    Return market structure fields for the given symbols from cache.
    If auto_refresh=True (default), stale or missing entries are re-fetched.

    Returns {symbol: {"maintenance_ratio": ..., "day_trade_ratio": ..., ...}}
    Missing symbols return an empty dict — callers must handle gracefully.
    """
    cache = _load_cache()

    stale, deferred = _select_refresh(symbols, cache)
    refresh_failed = False
    if deferred and auto_refresh:
        logger.info(
            "market_structure: %d stale symbols deferred to later runs "
            "(cap %d per run, oldest first)",
            deferred,
            MAX_STALE_REFRESH_PER_RUN,
        )

    if stale and auto_refresh:
        import time

        start = time.monotonic()
        try:
            refresh_market_structure(stale)
            cache = _load_cache()
        except Exception as exc:
            logger.debug("auto-refresh of market_structure failed: %s", exc)
            refresh_failed = True
        if pc.current():
            refreshed = (
                0
                if refresh_failed or cache.empty
                else int(
                    (
                        cache["symbol"].isin(stale)
                        & cache["fetched_date"].eq(datetime.date.today().isoformat())
                    ).sum()
                )
            )
            pc.current().note(
                "Market structure",
                refreshed=refreshed,
                failed=len(stale) - refreshed,
                seconds=time.monotonic() - start,
            )

    observe(
        "health",
        source="Market structure",
        status="degraded"
        if refresh_failed or cache.empty or deferred or (stale and not auto_refresh)
        else "healthy",
        detail=f"{len(stale)} due · {deferred} deferred · "
        + (
            "refresh failed" if refresh_failed else "auto refresh" if auto_refresh else "cache only"
        ),
    )

    result: dict[str, dict] = {}
    if cache.empty:
        return result

    sub = cache[cache["symbol"].isin(symbols)]
    for _, row in sub.iterrows():
        sym = str(row["symbol"])

        def _f(col, row=row):
            v = row.get(col)
            if v is None or (isinstance(v, float) and pd.isna(v)) or str(v) in ("", "None", "nan"):
                return None
            try:
                return float(v)
            except (ValueError, TypeError):
                return None

        def _s(col, row=row):
            v = row.get(col)
            if v is None or (isinstance(v, float) and pd.isna(v)) or str(v) in ("", "None", "nan"):
                return None
            return str(v)

        def _i(col):
            v = _f(col)
            return int(v) if v is not None else None

        result[sym] = {
            "maintenance_ratio": _f("maintenance_ratio"),
            "day_trade_ratio": _f("day_trade_ratio"),
            "instrument_type": _s("instrument_type"),
            "country": _s("country"),
            "margin_initial_ratio": _f("margin_initial_ratio"),
            "market_cap": _f("market_cap"),
            "description": _s("description"),
            "num_employees": _i("num_employees"),
            "analyst_buy_pct": _f("analyst_buy_pct"),
            "analyst_num_ratings": _i("analyst_num_ratings"),
            "year_founded": _i("year_founded"),
            "pe_ratio": _f("pe_ratio"),
            "pb_ratio": _f("pb_ratio"),
        }

    return result


# Per-symbol fields exposed to the final enriched data block (agg_data). These are
# merged in during ETL (data.market.get_data) so the strategy/portfolio layer reads
# them as columns rather than calling load_market_structure() live at decision time.
MARKET_STRUCTURE_DF_COLS: list[str] = [
    "maintenance_ratio",
    "day_trade_ratio",
    "instrument_type",
    "country",
    "margin_initial_ratio",
    "market_cap",
    "num_employees",
    "description",
    "analyst_buy_pct",
    "analyst_num_ratings",
    "year_founded",
    "pe_ratio",
    "pb_ratio",
]


def load_market_structure_df(
    symbols: list[str],
    auto_refresh: bool = True,
) -> pd.DataFrame:
    """Return market-structure fields for *symbols* as a DataFrame keyed by ``symbol``.

    Thin wrapper over load_market_structure() so the ETL layer (data.market.get_data)
    can merge the FULL enrichment into agg_data in one place. All fields in
    MARKET_STRUCTURE_DF_COLS are included (incl. ``description``, which the archetype
    classifier term-matches). Missing symbols simply don't appear; callers merge
    how='left'.
    """
    data = load_market_structure(symbols, auto_refresh=auto_refresh)
    rows = []
    for sym, fields in data.items():
        row = {"symbol": sym}
        for col in MARKET_STRUCTURE_DF_COLS:
            row[col] = fields.get(col)
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=["symbol", *MARKET_STRUCTURE_DF_COLS])
    return pd.DataFrame(rows, columns=["symbol", *MARKET_STRUCTURE_DF_COLS])
