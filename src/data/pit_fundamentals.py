"""
data/pit_fundamentals.py — Point-in-time fundamentals from raw FMP statements.

Reconstructs CAUSAL valuation/quality/income factors for any symbol as-of any historical
date, using only company filings whose `filingDate` was public STRICTLY BEFORE `asof`
(no same-day look-ahead) and the survivorship-free split-adjusted price. This is the
production home (the `data/` layer owns FMP access).

Derivations (all causal):
  TTM EPS   = Σ epsDiluted over the last 4 DISTINCT fiscal quarters (or 2 halves) before `asof`
              (deduped by (fiscalYear, period) so restatements/amendments don't double-count)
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


def panel_cache_spawn_safe() -> bool:
    """A fresh interpreter must see the same cache, including any path overrides."""
    root = os.environ.get("FMP_CACHE_DIR", "data/fmp_cache_adj")
    return fmp._STMT_DIR == os.path.join(root, "statements") and fmp._META_DIR == os.path.join(
        root, "meta"
    )


def panel_history(
    symbol: str,
) -> tuple[dict[str, np.ndarray] | None, tuple[np.ndarray, np.ndarray] | None]:
    """One independent, cache-only PIT panel input, suitable for a spawned worker.

    Keep the canonical timeline (including filer cadence and restatements). Pass
    arrays rather than pandas objects back to the caller and release the cache
    immediately: panels only need a single pass through the distinct symbols.
    """
    from data.fundamental_features import FundamentalsCache

    cache = FundamentalsCache()
    tl = cache.timeline(symbol)
    columns = None
    if tl is not None and len(tl):
        columns = {col: tl[col].to_numpy() for col in tl.columns}
        columns["_fd"] = pd.to_datetime(tl["_fd"]).to_numpy()
    return columns, cache.dividends(symbol)


def fundamentals_asof(symbol: str, asof: str, price: float) -> dict | None:
    """Causal PE/PB/market_cap/ROE/margins/leverage for `symbol` as-of `asof` (YYYY-MM-DD).

    Same vintage, fiscal ordering, coverage and staleness rules as panel_history.
    """
    from data.fundamental_features import FundamentalsCache, _timeline_row_asof

    row = _timeline_row_asof(FundamentalsCache().timeline(symbol), pd.Timestamp(asof))
    if row is None:
        return None
    ttm_eps = row["ttm_eps"]
    mcap = price * row["shares"] if row["shares"] > 0 else np.nan
    return {
        "pe": price / ttm_eps if ttm_eps > 0 else np.nan,
        "pb": mcap / row["book"] if row["book"] > 0 else np.nan,
        "market_cap": mcap,
        "roe": row["roe_ttm"],
        "net_margin": row["ttm_ni"] / row["ttm_rev"] if row["ttm_rev"] > 0 else np.nan,
        "gross_margin": row["gross_margin_ttm"],
        "leverage": row["debt_to_assets"],
        "ttm_eps": ttm_eps,
    }


def dividend_yield_asof(symbol: str, asof: str, price: float) -> float:
    """Causal TTM cash-dividend yield as-of `asof`: Σ dividends with ex-date in
    [asof-365d, asof) divided by `price`. Strictly before `asof` (no same-day look-ahead).
    Returns 0.0 for non-payers / missing data / non-positive price — matching the live
    income factor's treatment of zero-yield names. Cache-only.
    """
    if price is None or not np.isfinite(price) or price <= 0:
        return 0.0
    dv = fmp.statement(symbol, "dividends", allow_fetch=False)
    if dv is None or "date" not in dv or "dividend" not in dv:
        return 0.0
    dv = dv.copy()
    dv["_d"] = pd.to_datetime(dv["date"], errors="coerce")
    a = pd.Timestamp(asof)
    win = dv[dv["_d"].notna() & (dv["_d"] < a) & (dv["_d"] >= a - pd.Timedelta(days=365))]
    if win.empty:
        return 0.0
    ttm_div = float(pd.to_numeric(win["dividend"], errors="coerce").fillna(0.0).sum())
    return ttm_div / price if ttm_div > 0 else 0.0
