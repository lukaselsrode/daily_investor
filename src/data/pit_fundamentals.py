"""
data/pit_fundamentals.py — Point-in-time fundamentals from raw FMP statements.

Reconstructs CAUSAL valuation/quality/income factors for any symbol as-of any historical
date, using only company filings AVAILABLE STRICTLY BEFORE `asof` (no same-day
look-ahead) and the survivorship-free split-adjusted price. This is the production
home (the `data/` layer owns FMP access).

Price basis (data.price_levels): the `price` a local caller holds is the cached close,
which is split-AND-dividend-adjusted. Ratios here are formed on the LEVEL close (split-
adjusted, dividend-unadjusted) = cached close × the symbol's level multiplier as of
`asof`. PE, PB and market cap additionally put that close on the STATEMENTS' share basis
(data.statement_basis): the vendor adjusts past prices for a spin-off but leaves the old
share counts and EPS as filed. A payer whose dividend basis is ungrounded gets no PE/PB/market cap and a 0.0
yield. Pass `price_basis=PRICE_AS_TRADED` only for a price that was quoted that day.

Availability is the RESEARCH policy of data.filing_availability on every path in this
module: max(filingDate, acceptedDate), with a vendor placeholder stamp (less than 10
days after the period end) replaced by period end + a reporting-lag floor.

Derivations (all causal):
  TTM EPS   = Σ epsDiluted over the last 4 CONSECUTIVE fiscal quarters (or 2 halves) before `asof`
              (deduped by (fiscalYear, period) so restatements/amendments don't double-count;
              a window with a missing, duplicated or stub period is never summed)
  shares    = weightedAverageShsOutDil of the latest fiscal period   → market_cap = price × shares
  book      = totalStockholdersEquity of the latest balance filed     → PB = market_cap / book
  quality   = TTM ROE (NI/equity), net & gross margin, leverage (debt/assets)
  income    = TTM cash dividends (ex-date strictly before `asof`) / price   → dividend yield

Cache-only (allow_fetch=False) — never hits the network. Returns None / 0.0 on missing data
so the caller can neutral-score exactly as the live path does.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from data import fmp_client as fmp
from data.price_levels import LEVEL_REASONS, PRICE_CACHED_CLOSE, LevelSeries, check_price_basis
from data.statement_basis import STATEMENT_BASIS_REASONS, BasisSeries


def panel_cache_spawn_safe() -> bool:
    """A fresh interpreter must see the same cache, including any path overrides."""
    root = os.environ.get("FMP_CACHE_DIR", "data/fmp_cache_adj")
    return (
        fmp._STMT_DIR == os.path.join(root, "statements")
        and fmp._META_DIR == os.path.join(root, "meta")
        # Workers also read cached closes, for the price-level series (data.price_levels).
        and fmp._PRICE_DIR == os.path.join(root, "prices")
    )


def panel_history(
    symbol: str,
    never_adjusted: bool = True,
) -> tuple[
    dict[str, np.ndarray] | None,
    tuple[np.ndarray, np.ndarray] | None,
    LevelSeries,
    BasisSeries,
    np.ndarray | None,
]:
    """One independent, cache-only PIT panel input, suitable for a spawned worker.

    The third element is the price-level step series (data.price_levels) that turns
    the cached split+dividend-adjusted close into the level close for ratios. The fourth
    (data.statement_basis) puts that level close on the statements' share basis. The fifth
    is the factor per dividend record onto the price's split basis (data.split_basis);
    never_adjusted=False is its "before" arm of D21.

    Keep the canonical timeline (including filer cadence and restatements). Pass
    arrays rather than pandas objects back to the caller and release the cache
    immediately: panels only need a single pass through the distinct symbols.
    """
    from data.filing_availability import AVAILABILITY_RESEARCH
    from data.fundamental_features import FundamentalsCache

    cache = FundamentalsCache(AVAILABILITY_RESEARCH)
    tl = cache.timeline(symbol)
    columns = None
    if tl is not None and len(tl):
        columns = {col: tl[col].to_numpy() for col in tl.columns}
        columns["_fd"] = pd.to_datetime(tl["_fd"]).to_numpy()
    return (
        columns,
        cache.dividends(symbol),
        cache.level(symbol),
        cache.statement_basis(symbol),
        cache.dividend_correction(symbol, never_adjusted),
    )


def price_level(symbol: str) -> LevelSeries:
    """The symbol's price-level steps (data.price_levels), cached bars and dividends only."""
    from data.filing_availability import AVAILABILITY_RESEARCH
    from data.fundamental_features import FundamentalsCache

    return FundamentalsCache(AVAILABILITY_RESEARCH).level(symbol)


def _level_price(
    cache, symbol: str, asof: str, price: float, price_basis: str
) -> tuple[float, str, float, str]:
    """(level price, its basis, multiplier to the statements' share basis, its reason)."""
    if check_price_basis(price_basis) != PRICE_CACHED_CLOSE:
        return price, price_basis, 1.0, price_basis
    day = str(pd.Timestamp(asof).date())
    multiplier, basis = cache.level_multiplier_asof(symbol, day)
    to_statement, reason = cache.statement_multiplier_asof(symbol, day, basis)
    return (
        price * multiplier,
        LEVEL_REASONS[basis],
        to_statement,
        STATEMENT_BASIS_REASONS[reason],
    )


def fundamentals_asof(
    symbol: str, asof: str, price: float, price_basis: str = PRICE_CACHED_CLOSE
) -> dict | None:
    """Causal PE/PB/market_cap/ROE/margins/leverage for `symbol` as-of `asof` (YYYY-MM-DD).

    Same vintage, availability, fiscal ordering, coverage and staleness rules as
    panel_history. `availability_basis` says how the newest income period was dated.
    `ttm_eps` is in the statement's reporting currency. `pe`/`pb` exist only when
    that currency is the listing's (data.valuation_units); `pe_unit`/`pb_unit` name
    the reason otherwise. No FX conversion is attempted.

    `price` is the cached (split+dividend-adjusted) close unless `price_basis` says it
    was as traded; `pe`/`pb`/`market_cap` are formed on the level close and are NaN
    when the level is ungrounded. `price_level_basis` names how it was obtained, and
    `statement_basis` how the price was put on the statements' share basis (spin-offs).
    `split_basis` says whether EPS and share count had to be put on the price's split basis
    (data.split_basis); unsettled ones give no PE/PB/market cap.

    TTM figures come from consecutive fiscal periods only. `ttm_window` is
    "consecutive", or the reason the newest income period could not close a trailing
    year, in which case every value is the last consecutive state (None once stale).
    """
    from data.filing_availability import AVAILABILITY_RESEARCH, BASIS_FILED, BASIS_NAMES
    from data.fundamental_features import (
        TTM_REASONS,
        FundamentalsCache,
        _timeline_row_asof,
        split_basis_inputs,
    )
    from data.split_basis import SPLIT_REASONS
    from data.valuation_units import UNIT_OK, UNIT_REASONS, reasons_or_unknown

    cache = FundamentalsCache(AVAILABILITY_RESEARCH)
    row = _timeline_row_asof(cache.timeline(symbol), pd.Timestamp(asof))
    if row is None:
        return None
    level, level_basis, to_statement, statement_basis = _level_price(
        cache, symbol, asof, price, price_basis
    )
    price = level * to_statement
    basis = row.get("_income_basis")
    gap = row.get("_ttm_gap")
    ttm_eps, shares, split = split_basis_inputs(row, price_basis == PRICE_CACHED_CLOSE)
    mcap = price * shares if shares > 0 else np.nan
    pe_unit = int(reasons_or_unknown(row.get("_pe_unit"), 1)[0])
    pb_unit = int(reasons_or_unknown(row.get("_pb_unit"), 1)[0])
    return {
        "pe": price / ttm_eps if ttm_eps > 0 and pe_unit == UNIT_OK else np.nan,
        "pb": mcap / row["book"] if row["book"] > 0 and pb_unit == UNIT_OK else np.nan,
        "pe_unit": UNIT_REASONS[pe_unit],
        "pb_unit": UNIT_REASONS[pb_unit],
        "availability_basis": BASIS_NAMES[int(basis) if pd.notna(basis) else BASIS_FILED],
        "price_level_basis": level_basis,
        "statement_basis": statement_basis,
        "split_basis": SPLIT_REASONS[split],
        "ttm_window": TTM_REASONS[int(gap) if pd.notna(gap) else 0],
        "market_cap": mcap,
        "roe": row["roe_ttm"],
        "net_margin": row["ttm_ni"] / row["ttm_rev"] if row["ttm_rev"] > 0 else np.nan,
        "gross_margin": row["gross_margin_ttm"],
        "leverage": row["debt_to_assets"],
        "ttm_eps": ttm_eps,
    }


def dividend_yield_asof(
    symbol: str, asof: str, price: float, price_basis: str = PRICE_CACHED_CLOSE
) -> float:
    """Causal TTM cash-dividend yield as-of `asof`: Σ dividends with ex-date in
    [asof-365d, asof) divided by `price`. Strictly before `asof` (no same-day look-ahead).
    Returns 0.0 for non-payers / missing data / non-positive price — matching the live
    income factor's treatment of zero-yield names. Cache-only.

    `price` is the cached (split+dividend-adjusted) close unless `price_basis` says it
    was as traded; the yield is formed on the level close (data.price_levels) and is 0.0
    when a payer's level is ungrounded or its dividends' split basis (data.split_basis) is
    unsettled. Amounts are the vendor's split-adjusted ones, as in the panels.
    """
    if price is None or not np.isfinite(price) or price <= 0:
        return 0.0
    from data.filing_availability import AVAILABILITY_RESEARCH
    from data.fundamental_features import FundamentalsCache

    # adjDividend and the price carry the same share factor: no statement basis here.
    cache = FundamentalsCache(AVAILABILITY_RESEARCH)
    price = _level_price(cache, symbol, asof, price, price_basis)[0]
    records = cache.dividends(symbol)
    if records is None or not np.isfinite(price) or price <= 0:
        return 0.0
    ex, amounts = records
    fix = cache.dividend_correction(symbol) if price_basis == PRICE_CACHED_CLOSE else None
    if fix is not None:
        amounts = amounts * fix
    a = np.datetime64(pd.Timestamp(asof))
    ttm_div = float(amounts[(ex >= a - np.timedelta64(365, "D")) & (ex < a)].sum())
    return ttm_div / price if ttm_div > 0 else 0.0
