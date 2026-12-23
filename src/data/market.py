"""
data/market.py — MarketDataProvider and get_data() public entry point.

get_data() orchestrates: universe → fundamentals → news → merge → persist.
MarketDataProvider handles raw price downloads.
"""

from __future__ import annotations

import logging
import time

import pandas as pd
import robin_stocks.robinhood as rb

from util import store_data_as_csv

from .fundamentals import get_fundamentals_df
from .news import get_news_df
from .universe import gen_symbols_list

logger = logging.getLogger(__name__)


def get_data(refresh: bool = False) -> pd.DataFrame:
    """
    Full data pipeline: build universe, fetch fundamentals, fetch news, merge.

    refresh=True forces re-fetch from Robinhood + yfinance.
    refresh=False returns cached CSV data.
    """
    held: set[str] = set()
    if refresh:
        try:
            held = set(rb.build_holdings() or {})
        except Exception as e:
            # A failed broker login must not silently shrink the universe: held
            # ETFs/benchmarks (SPY, ...) are only ever in it BECAUSE they are
            # held, so without this they drop out of the day's snapshot.
            held = _cached_held_symbols()
            logger.warning(
                "Could not fetch portfolio holdings (%s) — using %d symbols from "
                "the newest cached holdings CSV instead",
                e,
                len(held),
            )

    tickers = gen_symbols_list(refresh, extra_symbols=held or None)
    metrics = get_fundamentals_df(tickers, refresh, portfolio_symbols=held or None)
    news_df = get_news_df(tickers, refresh)

    if metrics is None or metrics.empty:
        logger.warning("No fundamental data available")
        return pd.DataFrame()

    if news_df is not None and not news_df.empty:
        result = metrics.merge(news_df, on="symbol", how="left")
    else:
        result = metrics.copy()

    # Merge the FULL market-structure enrichment (broker risk ratios, analyst
    # ratings, raw valuation multiples, company age, instrument type) into the
    # final data block so the strategy/portfolio layer reads them as columns —
    # rather than calling load_market_structure() live at decision time. This keeps
    # all derivation in the ETL phase (single enriched block; pure-consumer engine).
    # Best-effort: failures leave the columns null.
    if refresh and not result.empty:
        from core.progress import stage as _stage

        _stage("Market structure", "broker ratios · analyst ratings · instrument types")
        try:
            from .market_structure import (
                MARKET_STRUCTURE_DF_COLS,
                load_market_structure_df,
            )

            syms = [str(s) for s in result["symbol"].tolist()]
            ms_df = load_market_structure_df(syms, auto_refresh=True)
            # Don't clobber columns fundamentals already provides (e.g. market_cap,
            # pe_ratio) — only add market-structure cols absent from the metrics block.
            add_cols = [c for c in MARKET_STRUCTURE_DF_COLS if c not in result.columns]
            if add_cols and not ms_df.empty:
                result = result.merge(ms_df[["symbol", *add_cols]], on="symbol", how="left")
        except Exception as e:
            logger.warning("market-structure enrichment skipped: %s", e)

    # Build the news co-mention graph artifact from the freshly-fetched news, then
    # derive per-node structural features and merge them into the enriched block as
    # columns (pure-consumer engine reads them; never builds a graph at decision time).
    if refresh and not result.empty:
        from core.progress import stage as _stage2

        _stage2("Snapshot", "news graph · parquet snapshot · agg_data CSV")
    if refresh and news_df is not None and not news_df.empty:
        result = _enrich_with_graph_features(result, news_df, held)

    # Persist ONLY on refresh: the market-structure + graph enrichments above are
    # refresh-gated, so a refresh=False pass holds a STRIPPED frame (54 of 75
    # cols). Re-saving it overwrote the latest enriched snapshot with the
    # degraded one on every --skip-data run — downstream consumers (live
    # archetype classification, backtest scoring, risk checks) silently lost
    # market_cap / analyst / instrument_type until the next full refresh.
    if refresh and not result.empty:
        # Snapshot AFTER enrichment (peer-2): the parquet history now carries the
        # market-structure (market_cap, analyst_*) and graph columns. Never saved
        # on refresh=False — a stripped frame must not overwrite enriched history.
        try:
            from strategy.snapshots import save_snapshot as _save_snapshot

            _save_snapshot(result)
        except Exception as _snap_err:
            logger.warning("Snapshot save failed (non-fatal): %s", _snap_err)
        store_data_as_csv("agg_data", "", result)
        time.sleep(1)

    return result


# Fewer rows than this, or every cost basis exactly 100, marks a holdings CSV
# written by a paper/test run rather than the real account.
_MIN_CACHED_HOLDINGS_ROWS = 3
_TEST_HOLDINGS_PRICE = 100.0


def _cached_held_symbols() -> set[str]:
    """Symbols from the newest plausible data/holdings_*.csv (empty set if none)."""
    from core.paths import DATA_DIR

    # Stems are holdings_YYYY_MM_DD[_HH_MM] — lexicographic order is time order.
    for path in sorted(DATA_DIR.glob("holdings_*.csv"), reverse=True):
        try:
            # keep_default_na=False: "NA" is a real ticker (see data.cache).
            df = pd.read_csv(path, keep_default_na=False, na_values=[""])
        except Exception:
            continue
        if "symbol" not in df.columns or len(df) < _MIN_CACHED_HOLDINGS_ROWS:
            continue
        prices = pd.to_numeric(df.get("average_buy_price"), errors="coerce").dropna()
        if not prices.empty and (prices == _TEST_HOLDINGS_PRICE).all():
            continue
        return {s for s in df["symbol"].tolist() if isinstance(s, str) and s}
    return set()


def _enrich_with_graph_features(result, news_df, held):
    """Build the co-mention graph artifact + per-node features and left-merge the
    GRAPH_FEATURE_COLS into ``result``. Best-effort: any failure leaves the graph
    columns absent and returns ``result`` unchanged."""
    try:
        from .comention_graph import (
            GRAPH_FEATURE_COLS,
            build_and_persist_features,
            build_comention_graph,
        )

        build_comention_graph(news_df=news_df, held_symbols=held or None)
        feats = build_and_persist_features()
        if not result.empty and feats is not None and not feats.empty:
            add_cols = [c for c in GRAPH_FEATURE_COLS if c not in result.columns]
            if add_cols:
                result = result.merge(feats[["symbol", *add_cols]], on="symbol", how="left")
    except Exception as e:
        logger.warning("co-mention graph build skipped: %s", e)
    return result
