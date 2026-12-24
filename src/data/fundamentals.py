"""
data/fundamentals.py — Fundamental data fetching, enrichment, and scoring.

Functions:
    _enrich_with_quotes()        — fetch current prices from Robinhood quotes
    _enrich_with_momentum()      — fetch multi-timeframe returns via yfinance
    _position_52w()              — price location within 52-week range
    _get_buy_to_sell_ratio()     — analyst buy/sell ratio from Robinhood
    _get_earnings_bonus()        — EPS surprise quality adjustment
    _diagnose_stock_filter()     — human-readable filter failure reason
    _evaluate_stock()            — per-stock scoring → row vector
    _compute_reliability_scores() — data/signal quality scores (not alpha)
    get_fundamentals_df()        — main pipeline: fetch → score → persist
"""

from __future__ import annotations

import datetime
import logging
import os
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Event

import numpy as np
import pandas as pd
import robin_stocks.robinhood as rb
import yfinance as yf

from core.progress import observe
from core.ratelimit import robinhood_limiter
from core.utils import safe_float
from data import freshness as pc
from data.background import BackgroundTask, serial_mode
from data.cache import read_data_as_pd, store_data_as_csv
from data.fundamental_features import FUND_FEATURE_COLS
from data.valuation import get_investment_ratios
from data.volume_features import FEATURE_COLS as _DOLLAR_VOLUME_COLS
from strategy.scoring.composite import compute_metric
from util import (
    AGG_DATA_COLUMNS,
    EARNINGS_PARAMS,
    EXCLUDED_STOCK_INDUSTRIES,
    EXCLUDED_STOCK_SECTORS,
    IGNORE_NEGATIVE_PB,
    IGNORE_NEGATIVE_PE,
    MAX_PB_COMPONENT,
    MAX_PE_COMPONENT,
    METRIC_THRESHOLD,
    MIN_PB_RATIO,
    MIN_PE_RATIO,
    SCORE_WEIGHTS,
)

logger = logging.getLogger(__name__)

_RELIABILITY_COLS = {
    "data_quality_score",
    "feature_coverage_score",
    "liquidity_reliability_score",
    "signal_stability_score",
    "reliability_score",
}
# Peer-relative diagnostic columns are populated by strategy.scoring.compute_metric()
# at the batch step — not by the per-stock _evaluate_stock loop. Exclude them from
# the per-stock column list so the DataFrame width matches the row width.
_PEER_DIAGNOSTIC_COLS = {
    "value_industry_rank",
    "value_sector_rank",
    "value_market_rank",
    "value_fallback_reason",
    "value_distress_flag",
    "quality_industry_rank",
    "quality_sector_rank",
    "quality_market_rank",
    "quality_fallback_reason",
    "momentum_industry_rank",
    "momentum_sector_rank",
    "momentum_market_rank",
    "momentum_fallback_reason",
    "momentum_penalties_applied",
    "income_industry_rank",
    "income_sector_rank",
    "income_fallback_reason",
    "scoring_model_version",
}
# instrument_type is fetched from Robinhood and merged onto the universe in
# data.market.get_data — not produced by the per-stock _evaluate_stock loop.
_MARKET_STRUCTURE_COLS = {"instrument_type"}
# Dollar-volume features are batch-merged by data.volume_features (FMP cache),
# not produced by the per-stock _evaluate_stock loop.
_VOLUME_FEATURE_COLS = set(_DOLLAR_VOLUME_COLS)
# PIT statement features are batch-merged by data.fundamental_features after the
# per-stock rows are assembled, so they must not be part of that row schema.
_FUNDAMENTAL_FEATURE_COLS = set(FUND_FEATURE_COLS)
_BASE_AGG_COLUMNS = [
    c
    for c in AGG_DATA_COLUMNS
    if c not in _RELIABILITY_COLS
    and c not in _PEER_DIAGNOSTIC_COLS
    and c not in _MARKET_STRUCTURE_COLS
    and c not in _VOLUME_FEATURE_COLS
    and c not in _FUNDAMENTAL_FEATURE_COLS
]


# ---------------------------------------------------------------------------
# 52-week position helper
# ---------------------------------------------------------------------------


def _position_52w(
    current_price: float | None,
    low_52w: float | None,
    high_52w: float | None,
) -> float | None:
    if current_price is None or low_52w is None or high_52w is None:
        return None
    if high_52w <= low_52w:
        return None
    raw = (current_price - low_52w) / (high_52w - low_52w)
    return max(0.0, min(1.0, raw))


# ---------------------------------------------------------------------------
# Enrichment helpers
# ---------------------------------------------------------------------------


def _normalize_volume(item: dict) -> None:
    """Replace Robinhood's `volume` (TODAY'S cumulative volume — a fraction of
    normal turnover on morning runs) with average daily volume in place.

    Regression (2026-06-11): a 10:19 refresh stored partial-day volumes (HST
    "288k" vs ~3M ADV) and the min_liquidity_volume gate rejected every BUY
    candidate for the whole run. The liquidity gate means AVERAGE daily volume;
    `average_volume` / `average_volume_2_weeks` are in the same payload."""
    avg_vol = safe_float(item.get("average_volume"), 0) or safe_float(
        item.get("average_volume_2_weeks"), 0
    )
    if avg_vol > 0:
        item["volume"] = avg_vol


# Robinhood batch endpoints (fundamentals, quotes) take 50 symbols a call. A handful
# are in flight at once, paced by the request budget every Robinhood stage shares
# (core.ratelimit); results are folded in request order, so the output does not
# depend on which call lands first.
_ROBINHOOD_BATCH = 50
_ROBINHOOD_BATCH_WORKERS = 4


def _map_batches(fn, symbols: list[str]):
    """Yield (batch_no, batch, result | Exception) for each 50-symbol batch, in order."""
    batches = [symbols[i : i + _ROBINHOOD_BATCH] for i in range(0, len(symbols), _ROBINHOOD_BATCH)]

    limiter = robinhood_limiter()

    def _call(batch: list[str]):
        try:
            limiter.acquire()
            return fn(batch)
        except Exception as e:
            return e

    with ThreadPoolExecutor(max_workers=_ROBINHOOD_BATCH_WORKERS) as pool:
        for batch_no, (batch, result) in enumerate(
            zip(batches, pool.map(_call, batches), strict=True), start=1
        ):
            yield batch_no, batch, result


def _enrich_with_quotes(symbols: list[str], fundamentals: dict[str, dict]) -> None:
    enriched = 0
    for batch_no, _batch, quotes in _map_batches(rb.stocks.get_quotes, symbols):
        if isinstance(quotes, Exception):
            logger.warning("Quote batch %d failed: %s", batch_no - 1, str(quotes)[:60])
            continue
        if not quotes or not isinstance(quotes, list):
            continue
        for q in quotes:
            if not q or not isinstance(q, dict):
                continue
            sym = q.get("symbol")
            price = q.get("last_trade_price") or q.get("last_extended_hours_trade_price")
            if sym and sym in fundamentals and price:
                fundamentals[sym]["current_price"] = price
                enriched += 1
    logger.info("Quote enrichment: %d/%d symbols have current_price", enriched, len(symbols))
    observe(
        "health",
        source="Robinhood quotes",
        status="degraded" if enriched < len(symbols) else "healthy",
        detail=f"{enriched:,}/{len(symbols):,} current prices",
    )


def _yf_symbol(symbol: str) -> str:
    """Robinhood share-class spelling (BRK.B) → Yahoo's (BRK-B)."""
    return symbol.replace(".", "-")


_PRICE_HISTORY_PERIOD = "230d"
# One Yahoo chart request per symbol either way (measured offline: the range asked
# for changes the per-symbol cost by ~1 ms, the round trip is ~120 ms), so the only
# lever on this stage is how many requests are in flight at once.
_SEQUENTIAL_BATCH = 50
_THREADED_BATCH = 100
_DEFAULT_PRICE_THREADS = 8
_PRICE_POOL_NAME = "daily_investor_price_history"
# A healthy batch loses well under 1% of its symbols (delisted names). Losing this
# share of one is Yahoo pushing back, not dead tickers: stop fanning out.
_THROTTLE_MISSING_FRACTION = 0.20
_THROTTLE_MIN_MISSING = 10
_THROTTLE_COOLDOWN_SECONDS = 60.0
# Unanswered symbols are re-requested sequentially in up to this many rounds.
# 0.1-0.6% of the universe never answers (delisted names: 8-40 of ~6,240 in every
# December 2026 run), so only a larger gap earns a pause or a second round.
_RETRY_ROUNDS = 2
_RETRY_BACKOFF_SECONDS = 15.0
_EXPECTED_DEAD_FRACTION = 0.01
# Above this share of names with no price history at all, the run says so at ERROR:
# those names are scored in the worst trend bucket for a data fault, not a signal.
_PRICE_COVERAGE_ERROR_FRACTION = 0.02
_PRICE_COVERAGE_MIN_SYMBOLS = 50
_MIN_USABLE_PRICE_HISTORY_SHARE = 0.50
# A newest bar older than this many weekdays (vs SPY's newest bar) is not a
# trailing history any more.
_MAX_BAR_AGE_TRADING_DAYS = 5
# Slack on the broker's 52-week range when checking Yahoo's returns against it.
_RANGE_TOLERANCE = 1.5

_MOMENTUM_FEATURES = (
    "return_5d",
    "return_1m",
    "return_3m",
    "return_6m",
    "realized_vol_3m",
    "above_50dma",
    "above_200dma",
    "rs_1m",
    "rs_3m",
    "rs_6m",
    "risk_adj_momentum_3m",
)


def _price_history_threads() -> int:
    """Concurrent Yahoo requests for the price-history stage.

    PRICE_HISTORY_THREADS=1 restores the original strictly sequential download."""
    raw = os.getenv("PRICE_HISTORY_THREADS", "").strip()
    try:
        threads = int(raw) if raw else _DEFAULT_PRICE_THREADS
    except ValueError:
        threads = _DEFAULT_PRICE_THREADS
    return max(1, threads)


@contextmanager
def _yf_thread_pool(threads: int) -> Iterator[bool]:
    """Bound yfinance's fan-out to ``threads`` concurrent requests; yields whether
    a threaded download is available.

    yfinance fans out through ``multitasking``, whose concurrency limit is fixed
    when a pool is created — ``yf.download(threads=n)`` only calls
    ``set_max_threads``, which never resizes the existing pool (measured: 4, 8 and
    16 behave identically, all at cpu_count). A named pool of our own size is the
    only way to choose the limit; the previous pool is reinstated afterwards so
    no other yfinance caller in the process is affected.
    """
    if threads <= 1:
        yield False
        return
    try:
        import multitasking

        previous = multitasking.config["POOL_NAME"]
        multitasking.createPool(_PRICE_POOL_NAME, threads=threads)
    except Exception as exc:
        logger.warning("Threaded price history unavailable (%s) — downloading sequentially", exc)
        yield False
        return
    try:
        yield True
    finally:
        multitasking.config["POOL_NAME"] = previous


def _download_closes(batch: list[str], *, threaded: bool, start=None) -> dict[str, pd.Series]:
    """Adjusted daily closes (NaN rows dropped) per symbol of ``batch``.

    Symbols Yahoo returned nothing for are absent from the result."""
    # Yahoo spells share classes with a dash (BRK-B); Robinhood with a dot
    # (BRK.B). Request Yahoo's spelling, then rename the columns back so
    # everything downstream stays keyed on the Robinhood symbol.
    yf_batch = [_yf_symbol(s) for s in batch]
    raw = yf.download(
        yf_batch,
        **({"start": start} if start else {"period": _PRICE_HISTORY_PERIOD}),
        progress=False,
        auto_adjust=True,
        threads=threaded,
    )
    if raw.empty:
        return {}
    if isinstance(raw.columns, pd.MultiIndex):
        try:
            closes_df = raw["Close"]
        except KeyError:
            return {}
    else:
        closes_df = raw[["Close"]].rename(columns={"Close": batch[0]})
    if isinstance(closes_df, pd.Series):
        closes_df = closes_df.to_frame(name=batch[0])
    closes_df = closes_df.rename(columns=dict(zip(yf_batch, batch, strict=True)))

    out: dict[str, pd.Series] = {}
    for sym in batch:
        if sym not in closes_df.columns:
            continue
        col = closes_df[sym].dropna()
        if len(col):
            out[sym] = col
    return out


def _momentum_features(
    col: pd.Series, spy_returns: dict[str, float | None]
) -> dict[str, float | bool]:
    """Momentum block for one symbol's close history (oldest → newest, no NaN).

    Only the features the history is long enough for are present."""
    feats: dict[str, float | bool] = {}
    n = len(col)
    if n < 5:
        return feats

    last = float(col.iloc[-1])

    def _ret(lookback: int) -> float | None:
        if n >= lookback:
            prev = float(col.iloc[-lookback])
            return round(last / prev - 1.0, 4) if prev > 0 else None
        return None

    r5d = _ret(5)
    r1m = _ret(21)
    r3m = _ret(63)
    r6m = _ret(126)

    if r5d is not None:
        feats["return_5d"] = r5d
    if r1m is not None:
        feats["return_1m"] = r1m
    if r3m is not None:
        feats["return_3m"] = r3m
    if r6m is not None:
        feats["return_6m"] = r6m

    if n >= 63:
        daily_rets = col.pct_change().dropna()
        if len(daily_rets) >= 20:
            vol_3m = round(float(daily_rets.iloc[-63:].std() * (252**0.5)), 4)
            feats["realized_vol_3m"] = vol_3m
            if r3m is not None and vol_3m > 0:
                feats["risk_adj_momentum_3m"] = round(r3m / vol_3m, 4)

    if n >= 50:
        feats["above_50dma"] = last > float(col.iloc[-50:].mean())
    if n >= 200:
        feats["above_200dma"] = last > float(col.iloc[-200:].mean())

    for horizon, ret in (("1m", r1m), ("3m", r3m), ("6m", r6m)):
        spy_ret = spy_returns[horizon]
        if ret is not None and spy_ret is not None:
            feats[f"rs_{horizon}"] = round(ret - spy_ret, 4)
    return feats


def _spy_reference() -> tuple[dict[str, float | None], datetime.date | None]:
    """SPY trailing returns (for relative strength) and the date of its newest bar
    (the reference every other symbol's newest bar is measured against)."""
    spy_returns: dict[str, float | None] = {"5d": None, "1m": None, "3m": None, "6m": None}
    last_bar: datetime.date | None = None
    try:
        # A transient empty SPY response would bypass reuse for the entire universe.
        for attempt in range(2):
            try:
                spy_raw = yf.download(
                    "SPY",
                    period=_PRICE_HISTORY_PERIOD,
                    progress=False,
                    auto_adjust=True,
                    threads=False,
                )
                if not spy_raw.empty:
                    break
            except Exception:
                if attempt:
                    raise
            if not attempt:
                logger.warning("SPY reference unavailable; backing off before one retry")
                _pause(_RETRY_BACKOFF_SECONDS)
        if not spy_raw.empty:
            spy_closes = spy_raw["Close"].squeeze().dropna()
            n = len(spy_closes)
            for horizon, lookback in (("5d", 5), ("1m", 21), ("3m", 63), ("6m", 126)):
                if n >= lookback:
                    spy_returns[horizon] = round(
                        float(spy_closes.iloc[-1] / spy_closes.iloc[-lookback]) - 1.0, 4
                    )
            last_bar = _last_bar_date(spy_closes)
    except Exception as e:
        logger.warning("SPY reference fetch failed: %s", e)
    return spy_returns, last_bar


def _last_bar_date(col: pd.Series) -> datetime.date | None:
    try:
        return pd.Timestamp(col.index[-1]).date() if len(col) else None
    except Exception:
        return None


def _stale_history(col: pd.Series, reference: datetime.date | None) -> bool:
    """True when the newest bar is more than _MAX_BAR_AGE_TRADING_DAYS weekdays
    behind the reference date: a halted or delisted name whose "trailing" returns
    end weeks ago."""
    last = _last_bar_date(col)
    if last is None or reference is None:
        return False
    return int(np.busday_count(last, reference)) > _MAX_BAR_AGE_TRADING_DAYS


def _contradicts_broker_range(feats: dict, stock: dict) -> bool:
    """True when the Yahoo history disagrees with the broker's own 52-week range.

    Each trailing return implies where the price stood at the start of its
    window: current_price / (1 + return). All of those dates are inside the last
    52 weeks, so every implied price has to sit inside Robinhood's 52-week
    low/high. A reverse split Yahoo has not back-adjusted puts it far outside
    (CAN, 2026-12: +1,089% in a month at 1.6% of its 52-week range). The band is
    widened by _RANGE_TOLERANCE because Yahoo closes are dividend-adjusted and
    the broker's range is not. No verdict without a price and a full range."""
    price = safe_float(
        stock.get("current_price")
        or stock.get("last_trade_price")
        or stock.get("adjusted_open_price")
    )
    low = safe_float(stock.get("low_52w") or stock.get("low_52_weeks"))
    high = safe_float(stock.get("high_52w") or stock.get("high_52_weeks"))
    if not price or not low or not high or price <= 0 or low <= 0 or high < low:
        return False
    for key in ("return_6m", "return_3m", "return_1m", "return_5d"):
        ret = feats.get(key)
        if ret is None or ret <= -1.0:
            continue
        implied = price / (1.0 + ret)
        if implied < low / _RANGE_TOLERANCE or implied > high * _RANGE_TOLERANCE:
            return True
    return False


def _price_activity(cache) -> str:
    stats = cache.stats["Yahoo prices"]
    return (
        f"{stats['hit']:,} reused · {stats['incremental']:,} topped up · "
        f"{stats['full']:,} full pulls"
    )


def _enrich_with_momentum(symbols: list[str], fundamentals: dict[str, dict]) -> None:
    """
    Batch-fetch multi-timeframe returns and momentum features via yfinance.

    Computes for each stock (if data available):
      return_5d, return_1m, return_3m, return_6m
      realized_vol_3m (annualized from 63-day daily stddev)
      above_50dma, above_200dma
      rs_1m, rs_3m, rs_6m (vs SPY)
      risk_adj_momentum_3m = return_3m / realized_vol_3m

    Requests run ``_price_history_threads()`` at a time. A batch that loses a
    throttling-sized share of its symbols drops the rest of the run back to the
    sequential download, and every symbol left unanswered — by a threaded batch or
    by a batch that failed outright — is asked again, one request at a time, in up
    to _RETRY_ROUNDS backed-off rounds. A history that is stale or contradicts the
    broker's 52-week range is discarded rather than scored.
    """
    cache = pc.current()
    if cache:
        symbols = sorted(symbols, key=cache.priority)
    spy_returns, reference_date = _spy_reference()
    logger.info(
        "SPY reference returns: 5d=%s 1m=%s 3m=%s 6m=%s",
        spy_returns["5d"],
        spy_returns["1m"],
        spy_returns["3m"],
        spy_returns["6m"],
    )

    if reference_date is None:
        logger.warning("No SPY date: cannot validate saved prices; requesting full histories")
    else:
        logger.info("Price history reference date: %s", reference_date)

    from core.progress import stage, track

    coverage: dict[str, int] = dict.fromkeys(_MOMENTUM_FEATURES, 0)
    n_sym = len(symbols)
    answered: set[str] = set()
    stale: list[str] = []
    contradicted: list[str] = []

    def _apply(closes: dict[str, pd.Series]) -> None:
        for sym, col in closes.items():
            answered.add(sym)
            try:
                if _stale_history(col, reference_date):
                    stale.append(sym)
                    continue
                feats = _momentum_features(col, spy_returns)
                if _contradicts_broker_range(feats, fundamentals[sym]):
                    if cache:
                        from data.price_history import invalidate

                        invalidate(sym)
                    contradicted.append(sym)
                    continue
            except Exception as e:
                logger.warning("Momentum features failed for %s: %s", sym, str(e)[:80])
                continue
            fundamentals[sym].update(feats)
            for feat in feats:
                coverage[feat] += 1

    def _fetch(batch: list[str], batch_no: int, *, threaded: bool) -> dict[str, pd.Series]:
        try:
            if cache:
                return cache.closes(batch, reference_date, _download_closes, threaded)
            return _download_closes(batch, threaded=threaded)
        except Exception as e:
            logger.warning("Momentum batch %d failed: %s", batch_no, str(e)[:80])
            return {}

    # ~13 minutes of sequential Yahoo downloads that used to print nothing at all.
    stage("Price history", f"{n_sym:,} symbols · adjusted closes · validate and top up")
    retried = recovered = 0
    with (
        _yf_thread_pool(_price_history_threads()) as threaded,
        track(n_sym, "Price history", "symbols") as _bar,
    ):
        start = 0
        batch_no = 0
        while start < n_sym:
            batch = symbols[start : start + (_THREADED_BATCH if threaded else _SEQUENTIAL_BATCH)]
            start += len(batch)
            batch_no += 1
            if not cache:
                _bar.set_note(f"{batch[0]} … {batch[-1]}")
            elif batch_no == 1:
                _bar.set_note("Checking saved closes")
            closes = _fetch(batch, batch_no, threaded=threaded)
            _apply(closes)
            if cache:
                _bar.set_note(_price_activity(cache))
            lost = len(batch) - len(closes)
            if threaded and lost >= max(
                _THROTTLE_MIN_MISSING, _THROTTLE_MISSING_FRACTION * len(batch)
            ):
                threaded = False
                logger.warning(
                    "Price history: %d of %d symbols unanswered in one batch — Yahoo is "
                    "throttling; pausing %.0fs, then downloading sequentially",
                    lost,
                    len(batch),
                    _THROTTLE_COOLDOWN_SECONDS,
                )
                _pause(_THROTTLE_COOLDOWN_SECONDS)
            _bar.advance(len(batch))

        # Second chances, one request at a time. Delisted names land here too and
        # stay empty, so a round is only worth a pause — or a repeat — when more
        # is missing than dead tickers explain.
        for round_no in range(1, _RETRY_ROUNDS + 1):
            unanswered = [s for s in symbols if s not in answered]
            suspicious = len(unanswered) > _EXPECTED_DEAD_FRACTION * n_sym
            if not unanswered or (round_no > 1 and not suspicious):
                break
            if suspicious:
                _pause(_RETRY_BACKOFF_SECONDS * round_no)
            before = len(answered)
            retried += len(unanswered)
            for i in range(0, len(unanswered), _SEQUENTIAL_BATCH):
                batch = unanswered[i : i + _SEQUENTIAL_BATCH]
                batch_no += 1
                _bar.set_note(f"retry {round_no}: {batch[0]} … {batch[-1]}")
                _apply(_fetch(batch, batch_no, threaded=False))
            recovered += len(answered) - before
            logger.info(
                "Price history retry %d: %d symbols unanswered, %d recovered",
                round_no,
                len(unanswered),
                len(answered) - before,
            )

    if cache:
        logger.info("Price history checks: %s", _price_activity(cache))
    for feat, cnt in coverage.items():
        pct = cnt / max(n_sym, 1) * 100
        level = logging.WARNING if pct < 50.0 else logging.INFO
        logger.log(
            level, "Momentum feature %-25s  coverage: %5.1f%% (%d/%d)", feat, pct, cnt, n_sym
        )

    if stale:
        logger.warning(
            "Price history discarded for %d names whose newest bar is more than %d trading "
            "days old: %s",
            len(stale),
            _MAX_BAR_AGE_TRADING_DAYS,
            _name_sample(stale),
        )
    if contradicted:
        logger.warning(
            "Price history discarded for %d names whose Yahoo returns contradict the "
            "broker's 52-week range (unadjusted split?): %s",
            len(contradicted),
            _name_sample(contradicted),
        )
    missing = [s for s in symbols if s not in answered]
    missing_pct = len(missing) / max(n_sym, 1) * 100
    logger.log(
        logging.ERROR if len(missing) > _PRICE_COVERAGE_ERROR_FRACTION * n_sym else logging.INFO,
        "Price history: %d of %d names (%.1f%%) have NO price history after retries and "
        "are scored without trend inputs: %s",
        len(missing),
        n_sym,
        missing_pct,
        _name_sample(missing),
    )
    # A small number of newly listed, stale or delisted names is normal. A broad
    # loss of usable momentum inputs is not; stop before scoring/publishing it.
    usable = coverage["return_1m"]
    below_floor = (
        n_sym >= _PRICE_COVERAGE_MIN_SYMBOLS and usable / n_sym < _MIN_USABLE_PRICE_HISTORY_SHARE
    )
    degraded = len(missing) > _PRICE_COVERAGE_ERROR_FRACTION * n_sym or stale or contradicted
    observe(
        "health",
        source="Yahoo",
        status="failed" if below_floor else "degraded" if degraded else "healthy",
        mode="incremental"
        if cache
        and (cache.stats["Yahoo prices"]["hit"] or cache.stats["Yahoo prices"]["incremental"])
        else "full",
        detail=f"{usable:,}/{n_sym:,} usable 1m · {len(missing)} missing · {len(stale)} stale · {len(contradicted)} inconsistent · {retried} retries / {recovered} recovered",
    )
    if below_floor:
        raise RuntimeError(
            f"Price history coverage too low after retries ({usable}/{n_sym} symbols with "
            f"usable 1-month returns; minimum {_MIN_USABLE_PRICE_HISTORY_SHARE:.0%}). "
            "Scored data was not refreshed."
        )


def _pause(seconds: float) -> None:
    if seconds > 0:
        time.sleep(seconds)


def _name_sample(names: list[str], limit: int = 15) -> str:
    shown = ", ".join(names[:limit])
    return shown + (f", … (+{len(names) - limit} more)" if len(names) > limit else "")


# ---------------------------------------------------------------------------
# Analyst / earnings helpers
# ---------------------------------------------------------------------------


def _paced(fn, symbol):
    robinhood_limiter().acquire()
    return fn(symbol)


def _get_buy_to_sell_ratio(symbol: str, cache=None) -> float | None:
    try:
        ratings = (
            cache.one("ratings", symbol, lambda: _paced(rb.stocks.get_ratings, symbol))
            if cache
            else rb.stocks.get_ratings(symbol)
        )
        if not isinstance(ratings, dict):
            return None
        summary = ratings.get("summary") or {}
        buys = summary.get("num_buy_ratings") or 0
        sells = summary.get("num_sell_ratings") or 0
        if buys + sells == 0:
            # No buy and no sell rating is "no opinion", not a ratio of zero:
            # 0.0 read exactly like "nobody says buy, several say sell".
            return None
        return buys / (sells or 1)
    except Exception as e:
        if "404" not in str(e) and "None" not in str(e):
            logger.warning("Ratings fetch failed for %s: %s", symbol, str(e)[:50])
        return None


def _get_earnings_bonus(symbol: str, cache=None) -> float:
    if not EARNINGS_PARAMS.get("enabled"):
        return 0.0
    try:
        reports = (
            cache.one("earnings", symbol, lambda: _paced(rb.get_earnings, symbol))
            if cache
            else rb.get_earnings(symbol)
        ) or []
        if not reports:
            return 0.0

        pos_bonus = EARNINGS_PARAMS["positive_surprise_bonus"]
        neg_penalty = EARNINGS_PARAMS["negative_surprise_penalty"]
        max_bonus = EARNINGS_PARAMS["max_quality_bonus"]

        bonus = 0.0
        quarters_used = 0
        for report in reports:
            if quarters_used >= 3:
                break
            eps = report.get("eps") or {}
            estimate = safe_float(eps.get("estimate"))
            actual = safe_float(eps.get("actual"))
            if estimate is None or actual is None:
                continue
            quarters_used += 1
            if actual > estimate:
                bonus += pos_bonus
            elif actual < estimate:
                bonus -= neg_penalty

        return max(-max_bonus, min(max_bonus, bonus))
    except Exception as e:
        logger.debug("Earnings bonus fetch failed for %s: %s", symbol, e)
        return 0.0


# ---------------------------------------------------------------------------
# Per-stock scoring
# ---------------------------------------------------------------------------


def _diagnose_stock_filter(symbol: str, stock: dict) -> str:
    required = ["industry", "sector", "volume", "pe_ratio", "pb_ratio"]
    missing = [k for k in required if k not in stock]
    if missing:
        return f"missing required fields: {missing}"
    if not stock.get("industry") and not stock.get("sector"):
        return "no industry/sector returned by API"
    _sector = stock.get("sector", "") or ""
    _industry = stock.get("industry", "") or ""
    if _sector in EXCLUDED_STOCK_SECTORS:
        return f"excluded sector: '{_sector}' (EXCLUDED_STOCK_SECTORS)"
    if _industry in EXCLUDED_STOCK_INDUSTRIES:
        return f"excluded industry: '{_industry}' (EXCLUDED_STOCK_INDUSTRIES)"
    if not safe_float(stock.get("volume"), 0):
        return "volume=0 or None"
    pe = safe_float(stock.get("pe_ratio"))
    if pe is not None and pe < 0 and IGNORE_NEGATIVE_PE:
        return f"negative PE ({pe:.2f}) — set ignore_negative_pe: false in config to include"
    pb = safe_float(stock.get("pb_ratio"))
    if pb is not None and pb < 0 and IGNORE_NEGATIVE_PB:
        return f"negative PB ({pb:.2f}) — set ignore_negative_pb: false in config to include"
    return "passed all filter checks (scored successfully)"


def _passes_stock_filter(stock: object) -> bool:
    """Whether a raw Robinhood fundamentals record gets a scored row.

    Reads only fields of the fundamentals payload itself (classification, volume,
    PE, PB) — never a quote or a price-history feature — so it gives the same
    answer before the price-history download as after it. That is what lets the
    download skip the names this rejects."""
    if not isinstance(stock, dict):
        return False

    required = ["industry", "sector", "volume", "pe_ratio", "pb_ratio"]
    if not all(k in stock for k in required):
        return False
    if not stock.get("industry") and not stock.get("sector"):
        return False

    _sector = stock.get("sector", "") or ""
    _industry = stock.get("industry", "") or ""
    if _sector in EXCLUDED_STOCK_SECTORS or _industry in EXCLUDED_STOCK_INDUSTRIES:
        return False

    if not safe_float(stock.get("volume"), 0):
        return False

    pe_ratio = safe_float(stock.get("pe_ratio"))
    pb_ratio = safe_float(stock.get("pb_ratio"))
    if pe_ratio is not None and pe_ratio < 0 and IGNORE_NEGATIVE_PE:
        return False
    return not (pb_ratio is not None and pb_ratio < 0 and IGNORE_NEGATIVE_PB)


def _momentum_universe(fundamentals: dict[str, dict]) -> list[str]:
    """Symbols worth a price-history request: the ones that will get a scored row.

    A filtered name is written to agg_data with its base fields only (see the
    unscored rows at the end of get_fundamentals_df), so the momentum block
    downloaded for it was always thrown away."""
    return [sym for sym, data in fundamentals.items() if _passes_stock_filter(data)]


def _evaluate_stock(symbol: str, stock: dict) -> list | None:
    if not _passes_stock_filter(stock):
        return None

    volume = safe_float(stock.get("volume"), 0)
    pe_ratio = safe_float(stock.get("pe_ratio"))
    pb_ratio = safe_float(stock.get("pb_ratio"))
    dividend_yield_raw = safe_float(stock.get("dividend_yield"), 0.0)
    dividend_yield = dividend_yield_raw / 100 if dividend_yield_raw else 0.0

    current_price = safe_float(
        stock.get("current_price")
        or stock.get("last_trade_price")
        or stock.get("adjusted_open_price")
    )
    low_52w = safe_float(stock.get("low_52w") or stock.get("low_52_weeks"))
    high_52w = safe_float(stock.get("high_52w") or stock.get("high_52_weeks"))
    pos_52w = _position_52w(current_price, low_52w, high_52w)
    return_1m = safe_float(stock.get("return_1m"))

    pe_threshold, pb_threshold = get_investment_ratios(stock.get("sector"), stock.get("industry"))

    pe_comp_raw = 0.0
    if pe_ratio is not None and MIN_PE_RATIO <= pe_ratio < pe_threshold:
        pe_comp_raw = pe_threshold / pe_ratio
    pe_comp = min(pe_comp_raw, MAX_PE_COMPONENT)

    pb_comp_raw = 0.0
    if pb_ratio is not None and MIN_PB_RATIO <= pb_ratio < pb_threshold:
        pb_comp_raw = pb_threshold / pb_ratio
    pb_comp = min(pb_comp_raw, MAX_PB_COMPONENT)

    if pe_comp_raw > MAX_PE_COMPONENT or pb_comp_raw > MAX_PB_COMPONENT:
        logger.debug(
            "%s: capped PE/PB component pe_raw=%.3f pe_capped=%.3f pb_raw=%.3f pb_capped=%.3f",
            symbol,
            pe_comp_raw,
            pe_comp,
            pb_comp_raw,
            pb_comp,
        )

    missing_value_flag = pe_ratio is None and pb_ratio is None
    # Per-stock component scores default to 0.0 — the batch compute_metric() call at
    # the end of get_fundamentals_df overwrites them with peer-relative values.
    value_score = 0.0
    income_score = 0.0
    yield_trap_flag = False
    quality = 0.0
    momentum = 0.0
    final_metric = 0.0
    buy_to_sell = None
    strategy_bucket = "core_candidate"

    return [
        stock.get("industry"),
        stock.get("sector"),
        volume,
        pe_ratio,
        pb_ratio,
        dividend_yield,
        current_price,
        low_52w,
        high_52w,
        pos_52w,
        return_1m,
        pe_comp,
        pb_comp,
        value_score,
        income_score,
        quality,
        momentum,
        yield_trap_flag,
        final_metric,
        buy_to_sell,
        missing_value_flag,
        strategy_bucket,
        stock.get("return_5d"),
        stock.get("return_3m"),
        stock.get("return_6m"),
        stock.get("rs_1m"),
        stock.get("rs_3m"),
        stock.get("rs_6m"),
        stock.get("realized_vol_3m"),
        stock.get("risk_adj_momentum_3m"),
        stock.get("above_50dma"),
        stock.get("above_200dma"),
    ]


def _compute_reliability_scores(df: pd.DataFrame) -> pd.DataFrame:
    n = len(df)

    def _num(col: str) -> pd.Series:
        return (
            pd.to_numeric(df[col], errors="coerce")
            if col in df.columns
            else pd.Series([float("nan")] * n)
        )

    dq = np.full(n, 0.40)
    pe = _num("pe_ratio")
    pb = _num("pb_ratio")
    dy = _num("dividend_yield")
    bsr = _num("buy_to_sell_ratio")
    pe_c = _num("pe_comp")

    dq += 0.20 * np.where(pe.notna() & (pe > 0), 1.0, 0.0)
    dq += 0.20 * np.where(pb.notna() & (pb > 0), 1.0, 0.0)
    dq += 0.10 * np.where(dy.notna(), 1.0, 0.0)
    dq += 0.10 * np.where(bsr.notna(), 1.0, 0.0)
    dq -= 0.15 * np.where(pe_c.notna() & (pe_c <= 0), 1.0, 0.0)
    dq = np.clip(dq, 0.0, 1.0)

    momentum_cols = [
        "return_1m",
        "return_3m",
        "return_6m",
        "return_5d",
        "rs_3m",
        "rs_6m",
        "realized_vol_3m",
        "above_50dma",
        "above_200dma",
    ]
    present = [c for c in momentum_cols if c in df.columns]
    fc = (
        np.mean([np.where(_num(c).notna(), 1.0, 0.0) for c in present], axis=0)
        if present
        else np.zeros(n)
    )

    lr = np.full(n, 0.50)
    vol_ser = _num("volume").fillna(0)
    log_vol = np.log1p(vol_ser.values)
    log_low = float(np.log1p(500_000))
    log_high = float(np.log1p(5_000_000))
    lr += 0.30 * np.clip((log_vol - log_low) / max(log_high - log_low, 1e-9) - 0.5, -0.5, 0.5)
    rv = _num("realized_vol_3m")
    lr -= 0.15 * np.where(rv.notna() & (rv > 0.60), 1.0, 0.0)
    lr -= 0.10 * np.where(rv.notna() & (rv > 0.40), 1.0, 0.0)
    lr = np.clip(lr, 0.0, 1.0)

    ss = np.full(n, 0.50)
    rv_fill = rv.fillna(0.30).values
    ss -= 0.25 * np.clip(rv_fill / 0.50, 0.0, 1.0)
    r3 = _num("return_3m").fillna(0)
    r6 = _num("return_6m").fillna(0)
    ss += 0.20 * np.where(np.sign(r3) == np.sign(r6), 1.0, 0.0)
    rs3 = _num("rs_3m").fillna(0)
    rs6 = _num("rs_6m").fillna(0)
    ss += 0.20 * np.where(np.sign(rs3) == np.sign(rs6), 1.0, 0.0)
    ss = np.clip(ss, 0.0, 1.0)

    reliability = 0.30 * dq + 0.30 * fc + 0.20 * lr + 0.20 * ss

    df = df.copy()
    df["data_quality_score"] = np.round(dq, 3)
    df["feature_coverage_score"] = np.round(fc, 3)
    df["liquidity_reliability_score"] = np.round(lr, 3)
    df["signal_stability_score"] = np.round(ss, 3)
    df["reliability_score"] = np.round(reliability, 3)

    rel = df["reliability_score"]
    logger.info(
        "Reliability scores: mean=%.3f  high(≥0.70): %.0f%%  feature_coverage mean=%.2f",
        rel.mean(),
        (rel >= 0.70).mean() * 100,
        float(fc.mean()),
    )
    return df


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def _apply_classification_corrections(fundamentals: dict[str, dict], force_refresh: bool) -> None:
    """Correct sector/industry on the raw fundamentals dict IN PLACE, BEFORE scoring,
    so corrections flow into the PE/PB valuation benchmark, the scored columns, and
    every downstream consumer (peer ranking, concentration, UI).

    Two layers: (1) discretionary per-symbol overrides (always win), then (2) the
    config-gated FMP cross-validation second source (fail-closed)."""
    from util import CLASSIFICATION_OVERRIDES

    _n_fields = 0
    _syms: set[str] = set()
    for sym, data in fundamentals.items():
        ov = CLASSIFICATION_OVERRIDES.get(str(sym).upper())
        if not ov:
            continue
        for field in ("sector", "industry"):
            new = ov.get(field)
            if new and data.get(field) != new:
                # Per-symbol detail is DEBUG: the same ~95 lines every run buried
                # the lines that change (set DAILY_INVESTOR_LOG_LEVEL=DEBUG to see them).
                logger.debug(
                    "Classification override: %s %s '%s' → '%s'", sym, field, data.get(field), new
                )
                data[field] = new
                _n_fields += 1
                _syms.add(str(sym))
    if _n_fields:
        logger.info(
            "Classification overrides applied: %d field(s) across %d symbols",
            _n_fields,
            len(_syms),
        )

    try:
        from data.classification_arbiter import cross_validate

        cross_validate(fundamentals, allow_fetch=force_refresh)
    except Exception as exc:
        logger.warning("Classification cross-validation skipped: %s", exc)


def _warm_feature_caches(symbols: list[str], asof: datetime.date) -> tuple:
    """Load the on-disk FMP series the scoring step is about to read.

    Parsing ~6,000 statement files is ~60s of local work that needs nothing but
    the symbols and the date, so it runs while the price-history stage waits on
    Yahoo. The caches come back filled by the very loaders the feature functions
    would have called themselves; the functions then run unchanged on them."""
    from data.fundamental_features import FundamentalsCache, compute_fundamental_features_asof
    from data.volume_features import DollarVolumeCache, compute_features_asof

    volume_cache, statement_cache = DollarVolumeCache(), FundamentalsCache()
    compute_features_asof(symbols, asof, volume_cache)
    compute_fundamental_features_asof(symbols, asof, statement_cache)
    return volume_cache, statement_cache


def _prepare_feature_inputs(symbols, fundamentals, asof, held):
    """Refresh before warming; never score an in-memory copy from before a top-up."""
    from core import progress
    from data.fmp_refresh import maintain

    payers = {s for s in symbols if safe_float(fundamentals[s].get("dividend_yield"), 0) > 0}
    cancel = Event()
    detail = f"{len(symbols):,} names · prices, dividends, filings"
    if serial_mode():
        progress.stage(progress.DATA_FRESHNESS, detail)
        maintain(symbols, asof, payers, held, cancel)
        _enrich_with_momentum(symbols, fundamentals)
        return None, None

    started = Event()

    def prepare():
        with progress.background_stage(progress.DATA_FRESHNESS, detail):
            started.set()
            maintain(symbols, asof, payers, held, cancel)
            if cancel.is_set():
                return None, None
            with progress.track(None, "Loading historical inputs"):
                return _warm_feature_caches(symbols, asof)

    task = BackgroundTask(prepare, "fmp-cache-warm")
    try:
        # Register the parallel step before the main thread advances past it.
        started.wait(timeout=2)
        _enrich_with_momentum(symbols, fundamentals)
        progress.finish_stage("Price history")
        try:
            return task.result()
        except Exception as exc:
            logger.warning(
                "Loading historical inputs failed (FMP; loading inline): %s", type(exc).__name__
            )
            return None, None
    finally:
        cancel.set()


def _load_fundamentals(tickers):
    """Cache only research fields; no intraday volume, prices or account values."""
    cache = pc.current()
    started = time.monotonic()
    fundamentals: dict[str, dict] = {}

    from core.progress import stage, track

    stage("Fundamentals", f"{len(tickers):,} symbols from Robinhood")
    pending = []
    for sym in tickers:
        if cache:
            hit, row = cache.lookup("fundamentals", sym)
            if hit:
                fundamentals[sym] = dict(row)
                continue
        pending.append(sym)
    if cache:
        pending.sort(key=cache.priority)
        cache.note("fundamentals", avoided=(len(tickers) + 49) // 50 - (len(pending) + 49) // 50)
    _failed_batches = 0
    with track(len(tickers), "Fundamentals", "symbols") as _bar:
        if len(tickers) > len(pending):
            _bar.advance(len(tickers) - len(pending))
        for batch_num, batch, result in _map_batches(rb.get_fundamentals, pending):
            _bar.set_note(f"{batch[0]} … {batch[-1]}")
            if isinstance(result, Exception):
                _failed_batches += 1
                logger.warning("Fundamentals batch %d failed: %s", batch_num, str(result)[:60])
            elif result and isinstance(result, list):
                for item in result:
                    if isinstance(item, dict) and item.get("symbol") in batch:
                        _normalize_volume(item)
                        sym = item["symbol"]
                        fundamentals[sym] = item
                        if (
                            cache
                            and all(
                                k in item for k in ("industry", "sector", "pb_ratio", "pe_ratio")
                            )
                            and (
                                safe_float(item.get("average_volume"), 0) > 0
                                or safe_float(item.get("average_volume_2_weeks"), 0) > 0
                            )
                        ):
                            fields = (
                                "symbol",
                                "industry",
                                "sector",
                                "pe_ratio",
                                "pb_ratio",
                                "average_volume",
                                "average_volume_2_weeks",
                                "dividend_yield",
                                "low_52w",
                                "high_52w",
                                "low_52_weeks",
                                "high_52_weeks",
                                "market_cap",
                                "description",
                                "num_employees",
                                "year_founded",
                            )
                            stable = {k: item[k] for k in fields if k in item}
                            _normalize_volume(stable)
                            cache.put("fundamentals", sym, stable)
            _bar.advance(len(batch))

    logger.info(
        "Loaded fundamentals for %d of %d symbols%s",
        len(fundamentals),
        len(tickers),
        f" ({_failed_batches} batch(es) failed)" if _failed_batches else "",
    )

    observe(
        "health",
        source="Robinhood fundamentals",
        status="failed" if not fundamentals else "degraded" if _failed_batches else "healthy",
        detail=f"{len(fundamentals):,}/{len(tickers):,} symbols · {_failed_batches} failed batches",
    )
    observe("funnel", label="Fundamentals", count=len(fundamentals), total=len(tickers))
    if cache:
        cache.fundamentals = {s: dict(v) for s, v in fundamentals.items()}
        missing = len(tickers) - len(fundamentals)
        cache.note(
            "fundamentals",
            refreshed=len(pending) - missing,
            failed=missing,
            seconds=time.monotonic() - started,
        )
        cache.report("fundamentals")
    return {s: fundamentals[s] for s in tickers if s in fundamentals}


def get_fundamentals_df(
    tickers: list[str],
    force_refresh: bool,
    portfolio_symbols: set[str] | None = None,
    on_symbols_fetched: Callable[[list[str]], None] | None = None,
) -> pd.DataFrame | None:
    """Fetch, score, and persist fundamental data for all tickers.

    ``on_symbols_fetched`` is called once, with every symbol the fundamentals
    payload answered for (exactly the symbols of the returned frame), as soon as
    that payload is in — so work that needs only the symbol list can start
    without waiting for price history and scoring."""
    if not force_refresh:
        return read_data_as_pd("robinhood_data")

    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = min(hard, 4096)
        if soft < target:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    except Exception:
        pass

    fundamentals = _load_fundamentals(tickers)
    if on_symbols_fetched is not None and fundamentals:
        try:
            on_symbols_fetched(list(fundamentals))
        except Exception as exc:
            logger.warning("on_symbols_fetched hook failed: %s", exc)

    _apply_classification_corrections(fundamentals, force_refresh)

    _enrich_with_quotes(list(fundamentals.keys()), fundamentals)
    momentum_symbols = _momentum_universe(fundamentals)
    asof = datetime.date.today()
    volume_cache, statement_cache = _prepare_feature_inputs(
        momentum_symbols, fundamentals, asof, portfolio_symbols or set()
    )

    r1m_have = sum(1 for s in momentum_symbols if fundamentals[s].get("return_1m") is not None)
    r1m_pct = r1m_have / max(len(momentum_symbols), 1) * 100
    logger.info("return_1m coverage: %.1f%% (%d/%d)", r1m_pct, r1m_have, len(momentum_symbols))
    if r1m_pct < 50.0:
        logger.warning(
            "return_1m coverage is low (%.1f%%) — momentum scoring will rely on position_52w only",
            r1m_pct,
        )

    from core.progress import stage as _stage
    from core.progress import track as _track

    _stage("Scoring", f"{len(fundamentals):,} symbols · value / quality / income / momentum")
    rows = []
    filtered_stocks: dict[str, str] = {}
    for symbol, data in fundamentals.items():
        metrics = _evaluate_stock(symbol, data)
        if metrics:
            rows.append([symbol] + metrics)
        else:
            filtered_stocks[symbol] = _diagnose_stock_filter(symbol, data)

    df_raw = pd.DataFrame(rows, columns=_BASE_AGG_COLUMNS)
    logger.info(
        "Scoring: %d scored, %d filtered out of %d fetched symbols",
        len(rows),
        len(filtered_stocks),
        len(fundamentals),
    )

    # PIT dollar-volume features for quality/momentum scoring (peer-2). Cache-only
    # (never networks); a stale FMP cache degrades to share-ADV × price for the 21d
    # horizon and logs a coverage warning rather than blocking the daily run.
    try:
        from data.volume_features import add_dollar_volume_features

        add_dollar_volume_features(df_raw, asof=asof, cache=volume_cache, fallback_from_adv=True)
    except Exception as _dv_err:
        logger.warning("dollar-volume features failed (non-fatal): %s", _dv_err)

    # PIT fundamental features for peer-3 quality/income scoring (ROE, FCF/assets,
    # accruals, margins, leverage, share discipline, dividend sustainability).
    # Cache-only over data/fmp_cache_adj/; uncovered symbols stay NaN and score
    # neutral with quality_fallback_reason="no_fundamentals".
    try:
        from data.fmp_refresh import mask_stale_dividends
        from data.fundamental_features import add_fundamental_features

        add_fundamental_features(df_raw, asof=asof, cache=statement_cache)
        mask_stale_dividends(df_raw, asof)
    except Exception as _ff_err:
        logger.warning("fundamental features failed (non-fatal): %s", _ff_err)

    # Regime-aware scoring: in confirmed-bull regime the composite tilts toward
    # momentum (alpha engine). Best-effort — if regime detection fails, score
    # regime-neutral (no tilt) rather than block the pipeline.
    _regime = None
    try:
        from strategy.regimes.detector import get_current_regime

        _regime = get_current_regime()
        logger.info("scoring under regime=%s", _regime)
    except Exception as exc:
        logger.warning("regime detection failed; scoring regime-neutral: %s", exc)

    compute_metric(df_raw, regime=_regime)

    # Strategy-bucket classification. Every row is seeded "core_candidate" in
    # _compute_stock_row(); reclassify confirmed DOWNTREND names (below their 200-day
    # moving average) as "contrarian_watchlist". This is the only place the two buckets
    # are distinguished — without it strategy_bucket is a constant, which (a) makes the
    # factor-map "candidate centroid" the centroid of the whole cheap universe rather
    # than the genuine momentum-confirmed candidates, and (b) leaves the contrarian
    # soft-penalty + position cap in PortfolioManager permanently inert. Names with no
    # 200DMA coverage (NaN) stay "core_candidate" — we only down-weight a confirmed downtrend.
    if "above_200dma" in df_raw.columns:
        _below_200dma = (
            df_raw["above_200dma"]
            .map(lambda v: v is False or v == 0 or str(v).strip().lower() == "false")
            .fillna(False)
            .astype(bool)
        )
        df_raw.loc[_below_200dma, "strategy_bucket"] = "contrarian_watchlist"
        logger.info(
            "strategy_bucket: %d core_candidate / %d contrarian_watchlist (below 200DMA)",
            int((df_raw["strategy_bucket"] == "core_candidate").sum()),
            int(_below_200dma.sum()),
        )

    vm = df_raw["value_metric"].dropna()
    logger.info(
        "value_metric: mean=%.3f  p25=%.3f  p50=%.3f  p75=%.3f  ≥metric_threshold(%s): %d/%d",
        float(vm.mean()),
        float(vm.quantile(0.25)),
        float(vm.quantile(0.50)),
        float(vm.quantile(0.75)),
        METRIC_THRESHOLD,
        int((vm >= METRIC_THRESHOLD).sum()),
        len(vm),
    )

    df_raw = _compute_reliability_scores(df_raw)

    # Snapshot persistence moved to data.market.get_data AFTER the market-structure
    # + graph enrichment merges (peer-2), so historical snapshots carry market_cap /
    # analyst columns the quality factor now reads. Saving here would freeze the
    # pre-enrichment frame forever.

    if "sector" in df_raw.columns:
        sector_counts = df_raw["sector"].value_counts()
        logger.info("Universe composition by sector:\n%s", sector_counts.to_string())
    nan_rates = {
        c: round(df_raw[c].isna().mean() * 100, 1)
        for c in ["pe_ratio", "pb_ratio", "return_1m", "return_3m", "rs_3m", "realized_vol_3m"]
        if c in df_raw.columns
    }
    logger.info("NaN rates %%: %s", nan_rates)

    if portfolio_symbols:
        scored = set(df_raw["symbol"].tolist())
        for sym in sorted(portfolio_symbols):
            if sym in scored:
                continue
            if sym not in fundamentals:
                logger.warning(
                    "HELD %s: Robinhood fundamentals API returned no data — "
                    "stock may be delisted, suspended, or unsupported",
                    sym,
                )
            else:
                reason = filtered_stocks.get(sym) or _diagnose_stock_filter(sym, fundamentals[sym])
                logger.warning("HELD %s: scored data missing — %s", sym, reason)

    df_raw["value_metric"] = pd.to_numeric(df_raw["value_metric"], errors="coerce")
    candidates = df_raw[df_raw["value_metric"] >= METRIC_THRESHOLD]["symbol"].tolist()
    if candidates:
        fetch_earnings = EARNINGS_PARAMS.get("enabled", False)
        label = "analyst ratings + earnings" if fetch_earnings else "analyst ratings"
        logger.info("Fetching %s for %d shortlisted stocks", label, len(candidates))

        for col in ("value_score", "quality_score", "income_score", "momentum_score"):
            df_raw[col] = pd.to_numeric(df_raw[col], errors="coerce")

        cache = pc.current()
        if cache:
            candidates.sort(key=cache.priority)

        def _fetch_one(sym: str) -> tuple[str, float | None, float]:
            ratio = _get_buy_to_sell_ratio(sym, cache)
            bonus = _get_earnings_bonus(sym, cache) if fetch_earnings else 0.0
            if not cache:
                time.sleep(0.3)
            return sym, ratio, bonus

        prefetched = []
        with (
            _track(len(candidates), f"Shortlist {label}", "names") as _sbar,
            ThreadPoolExecutor(max_workers=6) as _pool,
        ):
            for _res in _pool.map(_fetch_one, candidates):
                prefetched.append(_res)
                _sbar.advance(note=_res[0])

        sw = SCORE_WEIGHTS
        has_q = "quality_score" in df_raw.columns
        df_raw = df_raw.set_index("symbol", drop=False)

        for sym, ratio, bonus in prefetched:
            if sym not in df_raw.index:
                continue
            df_raw.at[sym, "buy_to_sell_ratio"] = ratio

            if fetch_earnings and has_q and bonus != 0.0:
                old_q = df_raw.at[sym, "quality_score"]
                new_q = (old_q + bonus) if pd.notna(old_q) else bonus
                df_raw.at[sym, "quality_score"] = new_q
                new_vm = (
                    sw.get("value", 0.08) * df_raw.at[sym, "value_score"]
                    + sw.get("quality", 0.50) * new_q
                    + sw.get("income", 0.08) * df_raw.at[sym, "income_score"]
                    + sw.get("momentum", 0.34) * df_raw.at[sym, "momentum_score"]
                )
                df_raw.at[sym, "value_metric"] = new_vm
                logger.debug(
                    "%s: earnings bonus %+.3f → quality=%.3f  value_metric=%.3f",
                    sym,
                    bonus,
                    new_q,
                    new_vm,
                )

        df_raw = df_raw.reset_index(drop=True)

    # Append filtered (unscored) stocks so they remain visible in research UI
    df_raw["is_scored"] = True
    observe("funnel", label="Scored", count=len(df_raw), total=len(fundamentals))
    df_raw["filter_reason"] = ""

    if filtered_stocks:
        _frows = []
        for sym, reason in filtered_stocks.items():
            d = fundamentals[sym]
            price = safe_float(
                d.get("current_price") or d.get("last_trade_price") or d.get("adjusted_open_price")
            )
            _frows.append(
                {
                    "symbol": sym,
                    "industry": d.get("industry"),
                    "sector": d.get("sector"),
                    "volume": safe_float(d.get("volume"), 0),
                    "pe_ratio": safe_float(d.get("pe_ratio")),
                    "pb_ratio": safe_float(d.get("pb_ratio")),
                    "current_price": price,
                    "low_52w": safe_float(d.get("low_52w") or d.get("low_52_weeks")),
                    "high_52w": safe_float(d.get("high_52w") or d.get("high_52_weeks")),
                    "is_scored": False,
                    "filter_reason": reason,
                }
            )
        df_filtered = pd.DataFrame(_frows).reindex(
            columns=list(_BASE_AGG_COLUMNS) + ["is_scored", "filter_reason"]
        )
        df_raw = pd.concat([df_raw, df_filtered], ignore_index=True)
        logger.info(
            "Output: %d scored + %d unscored = %d total rows in agg_data",
            len(rows),
            len(filtered_stocks),
            len(df_raw),
        )

    _save_cols = list(AGG_DATA_COLUMNS) + ["is_scored", "filter_reason"]
    store_data_as_csv("robinhood_data", _save_cols, df_raw)
    return df_raw
