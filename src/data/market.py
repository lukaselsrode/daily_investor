"""
data/market.py — get_data() public entry point.

get_data() orchestrates: universe → fundamentals → news → merge → persist.

What waits on what during a refresh (host in brackets):

    holdings [Robinhood] → universe [Wikipedia ‖ Robinhood catalog]
      → fundamentals [Robinhood] → quotes [Robinhood] → price history [Yahoo]
          → scoring [local + FMP cache on disk] → shortlist ratings [Robinhood]
      → news [Robinhood; Yahoo is tried first] — needs only the ticker list; its
          priority tier wants this refresh's scores, so it is topped up after scoring
      → market structure [Robinhood]       (needs only the fetched symbol list)
    scoring + news + market structure → graph → snapshot

So news starts as soon as the universe is known, and market structure as soon as
the fundamentals payload names the symbols; both run beside the fundamentals →
price history → scoring chain. Three of these talk to api.robinhood.com, which
is why fundamentals and market structure draw on one request budget
(core.ratelimit) instead of each fanning out at its own rate.
DAILY_INVESTOR_SERIAL=1 restores the one-after-another order.
"""

from __future__ import annotations

import logging
from threading import Event

import pandas as pd
import robin_stocks.robinhood as rb

from util import store_data_as_csv

from .background import BackgroundTask, serial_mode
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
    from data.freshness import refresh_scope

    if refresh:
        with refresh_scope():
            return _get_data(True)
    return _get_data(False)


def _get_data(refresh):
    from core.progress import observe
    from data.freshness import current

    held: set[str] = set()
    if refresh:
        try:
            held = set(rb.build_holdings() or {})
            observe(
                "health",
                source="Holdings universe",
                status="healthy",
                detail=f"{len(held)} broker symbols",
            )
        except Exception as e:
            # A failed broker login must not silently shrink the universe: held
            # ETFs/benchmarks (SPY, ...) are only ever in it BECAUSE they are
            # held, so without this they drop out of the day's snapshot.
            held = _cached_held_symbols()
            observe(
                "health",
                source="Holdings universe",
                status="degraded",
                detail=f"Fallback: {len(held)} cached holdings",
            )
            logger.warning(
                "Could not fetch portfolio holdings (%s) — using %d symbols from "
                "the newest cached holdings CSV instead",
                e,
                len(held),
            )

    if refresh:
        current().prioritize(held)
    tickers = gen_symbols_list(refresh, extra_symbols=held or None)

    if refresh and not serial_mode():
        metrics, news_df, ms_task = _refresh_in_parallel(tickers, held)
    else:
        ms_task = None
        metrics = get_fundamentals_df(tickers, refresh, portfolio_symbols=held or None)
        news_df = get_news_df(tickers, refresh)

    if metrics is None or metrics.empty:
        observe("health", source="Fundamentals", status="failed", detail="No usable rows")
        logger.warning("No fundamental data available")
        if ms_task is not None:
            ms_task.wait()
        return pd.DataFrame()

    if not refresh:
        observe(
            "health",
            source="Fundamentals",
            mode="cached",
            status="cached",
            detail=f"{len(metrics):,} rows · not refreshed",
        )
        observe("funnel", label="Cached universe", count=len(tickers))
    if news_df is not None and not news_df.empty:
        if not refresh:
            observe(
                "health",
                source="News",
                mode="cached",
                status="cached",
                detail=f"{len(news_df):,} rows · not refreshed",
            )
        result = metrics.merge(news_df, on="symbol", how="left")
    else:
        observe(
            "health",
            source="News",
            status="degraded",
            detail="No news rows; using fundamentals only",
        )
        result = metrics.copy()

    # Merge the FULL market-structure enrichment (broker risk ratios, analyst
    # ratings, raw valuation multiples, company age, instrument type) into the
    # final data block so the strategy/portfolio layer reads them as columns —
    # rather than calling load_market_structure() live at decision time. This keeps
    # all derivation in the ETL phase (single enriched block; pure-consumer engine).
    # Best-effort: failures leave the columns null.
    if refresh and not result.empty:
        try:
            from .market_structure import MARKET_STRUCTURE_DF_COLS

            syms = [str(s) for s in result["symbol"].tolist()]
            if ms_task is not None and ms_task.symbols == set(syms):
                ms_df = ms_task.result()
            else:
                # Serial order — or the early start was handed a different symbol
                # set than the frame ended up with, in which case its answer is
                # not the one the serial run would have produced.
                if ms_task is not None:
                    ms_task.wait()
                ms_df = _market_structure_frame(syms, background=False)
            # Don't clobber columns fundamentals already provides (e.g. market_cap,
            # pe_ratio) — only add market-structure cols absent from the metrics block.
            add_cols = [c for c in MARKET_STRUCTURE_DF_COLS if c not in result.columns]
            if add_cols and not ms_df.empty:
                result = result.merge(ms_df[["symbol", *add_cols]], on="symbol", how="left")
        except Exception as e:
            logger.warning("market-structure enrichment skipped: %s", e)
            observe(
                "health", source="Market structure", status="degraded", detail="Enrichment skipped"
            )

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

    return result


class _MarketStructureTask(BackgroundTask[pd.DataFrame]):
    """The background market-structure fetch, with the symbols it was started for."""

    def __init__(self, symbols: list[str]) -> None:
        self.symbols = set(symbols)
        super().__init__(
            lambda: _market_structure_frame(symbols, background=True), "market-structure"
        )


def _refresh_in_parallel(
    tickers: list[str], held: set[str]
) -> tuple[pd.DataFrame | None, pd.DataFrame | None, _MarketStructureTask | None]:
    """Fundamentals → prices → scoring on this thread, with news and market
    structure beside it. Returns (metrics, news_df, market-structure task).

    * News starts at once: it needs only the ticker list. Its priority tier is
      therefore ranked on the previous refresh's scores, so once this refresh is
      scored the names that became priority are topped up.
    * Market structure starts when the fundamentals payload names the symbols.

    Failures land where the serial order put them: a fundamentals error
    propagates (an in-flight news scrape is told to stop), a
    news error propagates after scoring has stored robinhood_data, and an abort
    (KeyboardInterrupt) cancels news and unwinds without waiting on any thread.
    """
    from core.progress import background_stage, finish_stage

    from .news import top_up_priority_news

    cancel_news = Event()

    def _news() -> pd.DataFrame | None:
        with background_stage("News", f"{len(tickers):,} tickers in the universe"):
            return get_news_df(tickers, True, cancel=cancel_news)

    ms_task: _MarketStructureTask | None = None

    def _start_market_structure(symbols: list[str]) -> None:
        nonlocal ms_task
        ms_task = _MarketStructureTask(symbols)

    news_task: BackgroundTask[pd.DataFrame | None] = BackgroundTask(_news, "news")
    try:
        metrics = get_fundamentals_df(
            tickers,
            True,
            portfolio_symbols=held or None,
            on_symbols_fetched=_start_market_structure,
        )
        finish_stage("Scoring")  # Waiting for news is not time spent scoring.
        news_df = news_task.result()
    except Exception:
        # Whichever failed, leave no thread behind: news stops at its next ticker
        # without writing, market structure finishes its (atomic) cache write.
        cancel_news.set()
        news_task.wait()
        if ms_task is not None:
            ms_task.wait()
        raise
    except BaseException:
        # Abort: tell news to stop and unwind NOW. The workers are daemon threads.
        cancel_news.set()
        raise

    if metrics is not None and not metrics.empty:
        try:
            topped_up = top_up_priority_news(metrics, held or None)
            if topped_up is not None:
                news_df = topped_up
        except Exception as exc:
            logger.warning("News priority top-up failed (keeping the scrape as is): %s", exc)
    return metrics, news_df, ms_task


_MARKET_STRUCTURE_DETAIL = "broker ratios · analyst ratings · instrument types"


def _market_structure_frame(symbols: list[str], *, background: bool) -> pd.DataFrame:
    """The market-structure enrichment for ``symbols`` (stale cache rows refreshed).

    ``background`` only changes how the stage is announced: beside the running
    stage instead of after it."""
    from core.progress import background_stage, stage

    from .market_structure import load_market_structure_df

    if background:
        with background_stage("Market structure", _MARKET_STRUCTURE_DETAIL):
            return load_market_structure_df(symbols, auto_refresh=True)
    stage("Market structure", _MARKET_STRUCTURE_DETAIL)
    return load_market_structure_df(symbols, auto_refresh=True)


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
