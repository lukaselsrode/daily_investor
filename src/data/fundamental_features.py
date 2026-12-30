"""data/fundamental_features.py — point-in-time fundamental features from the FMP statement cache.

Computes the peer-3 quality inputs (profitability, cash generation, accruals, margins,
leverage, share-count discipline) and income sustainability inputs (dividend coverage,
growth, streak) strictly as-of a given date: a statement row is usable only if its
`filingDate` was public STRICTLY BEFORE the as-of date (no same-day look-ahead), with
restatements deduped by (fiscalYear, period) keeping the latest filing. The same call
therefore serves today's ETL (`asof=today`) and historical snapshot rescoring.

Also reconstructs valuation ratios (pe/pb/dividend_yield/market_cap) for snapshot
vintages that never stored them, filling ONLY missing cells so Robinhood-sourced
values on healthy vintages are never overwritten.

Read-only over data/fmp_cache_adj/ (never networks). Symbols absent from the cache
stay NaN and the peer machinery drops/renormalizes around them.
"""

from __future__ import annotations

import datetime as _dt
import logging
from itertools import pairwise
from statistics import median

import numpy as np
import pandas as pd

from core.progress import observe

from .fmp_client import _asof_iso, _price_path, statement

logger = logging.getLogger(__name__)

# Quality inputs (statement-derived) + income sustainability inputs (dividend-history).
FUND_FEATURE_COLS = (
    "roe_ttm",
    "gross_margin_ttm",
    "gm_trend_yoy",
    "debt_to_assets",
    "neg_accruals",
    "fcf_to_assets",
    "share_count_shrink_yoy",
    "div_fcf_coverage_ttm",
    "div_growth_1y",
    "div_streak_quarters",
)
_STATEMENT_FEATURES = FUND_FEATURE_COLS[:8]

VALUATION_COLS = ("pe_ratio", "pb_ratio", "dividend_yield", "market_cap")

# A filing older than this at the as-of date is stale (delisted/acquired name still in
# the frame) — treat as uncovered rather than scoring dead fundamentals.
_MAX_FILING_AGE_DAYS = 400

# Payment gaps up to this many days count as "consecutive" (quarterly ~91d with slack;
# semiannual payers still register as consistent).
_DIV_STREAK_MAX_GAP_DAYS = 190
_DIV_STREAK_CAP = 20

_DIV_COVERAGE_CLIP = 5.0

COVERAGE_WARN_THRESHOLD = 0.60


def _statement_events(symbol: str, kind: str) -> pd.DataFrame | None:
    """Keep every vintage. Even an amended filing was once the public version."""
    try:
        df = statement(symbol, kind, allow_fetch=False)
    except Exception:
        return None
    if df is None or "filingDate" not in df:
        return None
    df = df.copy()
    df["_fd"] = pd.to_datetime(df["filingDate"], errors="coerce", format="mixed")
    df = df[df["_fd"].notna()]
    if df.empty:
        return None
    df["_end"] = pd.to_datetime(df.get("date"), errors="coerce", format="mixed")
    return df.sort_values("_fd", kind="stable").reset_index(drop=True)


# FMP files half-year reporters (most foreign private issuers: GFI, NDVLY, ...)
# under period="quarter" as two rows a year (Q2/Q4), each carrying SIX months of
# flows. Median period-end spacing inside this band marks such a filer; a true
# half-year cadence sits at ~181-184 days. The lower bound is kept clear of the
# ~137-day medians produced by quarterly filers with missing quarters, and the
# upper bound of annual-only histories — both stay on the 4-row path.
_SEMIANNUAL_SPACING_DAYS = (150.0, 270.0)


def _cadence(ends: set[int]) -> int:
    ordered = sorted(ends)
    if len(ordered) < 2:
        return 4
    spacing = median(b - a for a, b in pairwise(ordered))
    lo, hi = _SEMIANNUAL_SPACING_DAYS
    return 2 if lo < spacing <= hi else 4


def _periods_per_year(df: pd.DataFrame) -> int:
    """Cadence of a single as-of cross-section of distinct fiscal periods."""
    if "date" not in df:
        return 4
    return _cadence({d.toordinal() for d in pd.to_datetime(df["date"], errors="coerce").dropna()})


def _fiscal_runs(df: pd.DataFrame):
    """Yield append-only runs of fiscal rows and the filing events they cover.

    Normally the entire history is one vectorized rolling pass. A correction or
    late period starts a new pass with the corrected fiscal history, but only its
    NEW outputs are published. Never rebuild a DataFrame per simulation date.
    """
    latest: dict[tuple[str, str], int] = {}
    start = 0
    last_key = None
    keys = df.reindex(columns=["fiscalYear", "period", "_end", "_fd"])
    for i, (fy, period, end, filed) in enumerate(keys.itertuples(index=False, name=None)):
        if pd.notna(fy) and pd.notna(period):
            key = (str(fy).removesuffix(".0"), str(period))
        else:
            # Without a fiscal identifier, only a matching period end provides
            # evidence of a revision. Last resort: use the filing date itself.
            date = end if pd.notna(end) else filed
            key = (str(date.year), f"Q{date.quarter}-{date.date()}")
        if last_key is not None and key <= last_key:
            yield df.iloc[[latest[k] for k in sorted(latest)]], start, i
            start = i
        latest[key] = i
        last_key = max(key, last_key) if last_key is not None else key
    yield df.iloc[[latest[k] for k in sorted(latest)]], start, len(df)


def _history(df: pd.DataFrame, columns: list[str], *, income=False, balance=False) -> pd.DataFrame:
    """At each filing, retain the latest *fiscal* period and both possible TTM windows."""
    parts = []
    numeric = df.reindex(columns=columns).apply(pd.to_numeric, errors="coerce")
    for rows, start, stop in _fiscal_runs(df):
        values = numeric.loc[rows.index]
        out = values.copy()
        if not balance:
            for ppy in (2, 4):
                sums = values.rolling(ppy).sum()
                if income:
                    gm = sums["grossProfit"] / sums["revenue"].where(sums["revenue"] > 0)
                    sums["gm_trend_yoy"] = gm - gm.shift(ppy)
                    shares = values["weightedAverageShsOutDil"]
                    prev = shares.shift(ppy)
                    sums["share_count_shrink_yoy"] = -(shares - prev) / prev.where(prev > 0)
                out = pd.concat([out, sums.add_suffix(f"_{ppy}")], axis=1)
        if income:
            ends = set()
            cadence = []
            for end in rows["_end"]:
                if pd.notna(end):
                    ends.add(end.toordinal())
                cadence.append(_cadence(ends))
            out["_ppy"] = cadence
            out["_covered"] = np.arange(1, len(rows) + 1) >= cadence
            out["_income_fd"] = rows["_fd"]
        # The first event in a run may revise an older period. Its TTM ends
        # at the newest fiscal row, NOT at the amended quarter.
        part = out.iloc[-(stop - start) :].copy()
        part.index = df["_fd"].iloc[start:stop]
        parts.append(part)
    events = pd.concat(parts)
    return events[~events.index.duplicated(keep="last")]


def _feature_timeline(symbol: str) -> pd.DataFrame | None:
    """Per-filing PIT feature rows for one symbol, ascending by filing date (_fd).

    Carries the eight statement-derived FUND_FEATURE_COLS plus ttm_eps/shares/book
    for valuation reconstruction. None when less than one year of distinct periods
    exists (4 quarters, or 2 halves for a semiannual filer).
    """
    inc = _statement_events(symbol, "income-statement")
    if inc is None:
        return None
    history = _history(
        inc,
        ["netIncome", "revenue", "grossProfit", "epsDiluted", "weightedAverageShsOutDil"],
        income=True,
    )
    if not history["_covered"].any():
        return None
    streams = [history]
    cf = _statement_events(symbol, "cash-flow-statement")
    if cf is not None:
        streams.append(_history(cf, ["operatingCashFlow", "freeCashFlow", "commonDividendsPaid"]))
    bal = _statement_events(symbol, "balance-sheet-statement")
    if bal is not None:
        streams.append(
            _history(bal, ["totalAssets", "totalStockholdersEquity", "totalDebt"], balance=True)
        )

    # Reindex whole rows, not cells: a newly reported NaN must supersede the old value.
    events = history.index
    for stream in streams[1:]:
        events = events.union(stream.index)
    events = events[events >= history.index[0]]
    data = pd.concat([s.reindex(events, method="ffill") for s in streams], axis=1)
    out = data[["_income_fd", "_covered"]].copy()

    def annual(name: str) -> np.ndarray:
        # Cash flows follow income cadence even when their own history has gaps.
        return np.where(
            data["_ppy"] == 2, data.get(name + "_2", np.nan), data.get(name + "_4", np.nan)
        )

    out["ttm_ni"] = annual("netIncome")
    out["ttm_eps"] = annual("epsDiluted")
    out["ttm_rev"] = annual("revenue")
    out["shares"] = data["weightedAverageShsOutDil"]
    out["gross_margin_ttm"] = annual("grossProfit") / out["ttm_rev"].where(out["ttm_rev"] > 0)
    out["gm_trend_yoy"] = annual("gm_trend_yoy")
    out["share_count_shrink_yoy"] = annual("share_count_shrink_yoy")
    out["ttm_cfo"] = annual("operatingCashFlow")
    out["ttm_fcf"] = annual("freeCashFlow")
    out["ttm_divpaid"] = -annual("commonDividendsPaid")
    out["assets"] = data.get("totalAssets", np.nan)
    out["book"] = data.get("totalStockholdersEquity", np.nan)
    out["debt"] = data.get("totalDebt", np.nan)

    assets = out["assets"].where(out["assets"] > 0)
    book = out["book"].where(out["book"] > 0)
    out["roe_ttm"] = out["ttm_ni"] / book
    out["debt_to_assets"] = out["debt"] / assets
    out["neg_accruals"] = -((out["ttm_ni"] - out["ttm_cfo"]) / assets)
    out["fcf_to_assets"] = out["ttm_fcf"] / assets
    out["div_fcf_coverage_ttm"] = (
        out["ttm_fcf"] / out["ttm_divpaid"].where(out["ttm_divpaid"] > 0)
    ).clip(lower=0.0, upper=_DIV_COVERAGE_CLIP)
    return out.reset_index()


class FundamentalsCache:
    """Lazy per-symbol loader of PIT feature timelines, dividend records, and closes.

    One instance should be shared across a whole migration run — repeated
    construction rereads thousands of statement JSONs.
    """

    def __init__(self) -> None:
        self._timelines: dict[str, pd.DataFrame | None] = {}
        self._dividends: dict[str, tuple[np.ndarray, np.ndarray] | None] = {}
        self._closes: dict[str, tuple[np.ndarray, np.ndarray] | None] = {}

    def timeline(self, symbol: str) -> pd.DataFrame | None:
        if not symbol or not isinstance(symbol, str):
            return None
        if symbol not in self._timelines:
            self._timelines[symbol] = _feature_timeline(symbol)
        return self._timelines[symbol]

    def dividends(self, symbol: str) -> tuple[np.ndarray, np.ndarray] | None:
        """(ex_dates datetime64 ndarray ascending, split-adjusted amounts) or None."""
        if not symbol or not isinstance(symbol, str):
            return None
        if symbol not in self._dividends:
            self._dividends[symbol] = self._load_dividends(symbol)
        return self._dividends[symbol]

    @staticmethod
    def _load_dividends(symbol: str) -> tuple[np.ndarray, np.ndarray] | None:
        try:
            dv = statement(symbol, "dividends", allow_fetch=False)
        except Exception:
            return None
        if dv is None or "date" not in dv:
            return None
        d = dv.copy()
        d["_d"] = pd.to_datetime(d["date"], errors="coerce")
        d = d.dropna(subset=["_d"]).sort_values("_d")
        if d.empty:
            return None
        amt_col = "adjDividend" if "adjDividend" in d.columns else "dividend"
        d["_amt"] = pd.to_numeric(d[amt_col], errors="coerce").fillna(0.0)
        # FMP repeats some payments (same ex-date AND amount, differing only in
        # metadata) — counted twice they inflate the TTM sum and the streak. Rows
        # sharing an ex-date with DIFFERENT amounts are kept: that is a regular
        # dividend plus a special paid the same day.
        d = d.drop_duplicates(subset=["_d", "_amt"], keep="last")
        return d["_d"].to_numpy(), d["_amt"].to_numpy()

    def close_asof(self, symbol: str, asof_iso: str) -> float:
        """Last cached close dated <= asof, NaN when uncached/empty."""
        if not symbol or not isinstance(symbol, str):
            return float("nan")
        if symbol not in self._closes:
            self._closes[symbol] = self._load_closes(symbol)
        loaded = self._closes[symbol]
        if loaded is None:
            return float("nan")
        dates, close = loaded
        end = int(np.searchsorted(dates, asof_iso, side="right"))
        return float(close[end - 1]) if end > 0 else float("nan")

    @staticmethod
    def _load_closes(symbol: str) -> tuple[np.ndarray, np.ndarray] | None:
        try:
            df = pd.read_parquet(_price_path(symbol), columns=["close"])
        except (FileNotFoundError, OSError):
            return None
        except Exception:
            logger.warning("fundamental_features: unreadable price cache for %s", symbol)
            return None
        if df.empty:
            return None
        return df.index.to_numpy(dtype=str), df["close"].to_numpy(dtype=float)


def dividend_streak_at_ex(ex_dates: np.ndarray) -> np.ndarray:
    """Streak value AS OF each ex-date (for vectorized panel lookups).

    streak[i] = 1 when the gap from the previous ex-date exceeds the max gap,
    else min(streak[i-1] + 1, cap). A caller resolving "streak as of date a"
    takes streak[last ex-date < a], zeroed when a - last_ex exceeds the gap.
    """
    n = len(ex_dates)
    streak = np.ones(n)
    gap = np.timedelta64(_DIV_STREAK_MAX_GAP_DAYS, "D")
    for i in range(1, n):
        streak[i] = (
            1.0
            if (ex_dates[i] - ex_dates[i - 1]) > gap
            else min(streak[i - 1] + 1.0, float(_DIV_STREAK_CAP))
        )
    return streak


def _dividend_history_features(
    records: tuple[np.ndarray, np.ndarray], asof: pd.Timestamp
) -> tuple[float, float]:
    """(div_growth_1y, div_streak_quarters) from ex-dates strictly before asof."""
    ex, amt = records
    a64 = np.datetime64(asof)
    y1 = a64 - np.timedelta64(365, "D")
    y2 = a64 - np.timedelta64(730, "D")

    t1 = float(amt[(ex >= y1) & (ex < a64)].sum())
    t0 = float(amt[(ex >= y2) & (ex < y1)].sum())
    growth = (t1 / t0 - 1.0) if (t0 > 0 and t1 > 0) else np.nan

    before = ex[ex < a64]
    if len(before) == 0:
        return growth, np.nan
    gap_limit = np.timedelta64(_DIV_STREAK_MAX_GAP_DAYS, "D")
    if a64 - before[-1] > gap_limit:
        return growth, 0.0  # payer that stopped — consistency is zero, not unknown
    streak = 1
    for i in range(len(before) - 1, 0, -1):
        if streak >= _DIV_STREAK_CAP:
            break
        if before[i] - before[i - 1] > gap_limit:
            break
        streak += 1
    return growth, float(min(streak, _DIV_STREAK_CAP))


def _timeline_row_asof(
    tl: pd.DataFrame | None, a_ts: pd.Timestamp, max_age_days: int = _MAX_FILING_AGE_DAYS
) -> pd.Series | None:
    """Latest timeline row filed STRICTLY before a_ts and not staler than max_age_days."""
    if tl is None or tl.empty:
        return None
    fd = tl["_fd"].to_numpy()
    idx = int(np.searchsorted(fd, np.datetime64(a_ts), side="left"))
    if idx == 0:
        return None
    row = tl.iloc[idx - 1]
    if not row.get("_covered", True):
        return None
    if (a_ts - pd.Timestamp(row.get("_income_fd", row["_fd"]))).days > max_age_days:
        return None
    return row


def compute_fundamental_features_asof(
    symbols: list[str],
    asof: _dt.date | str,
    cache: FundamentalsCache,
) -> pd.DataFrame:
    """Per-symbol FUND_FEATURE_COLS using only filings/ex-dates strictly before asof.

    Index = symbol, columns = FUND_FEATURE_COLS. All-NaN row when the symbol is
    uncached, has less than one year of distinct periods, or its latest filing is stale.
    """
    a_ts = pd.Timestamp(_asof_iso(asof))
    rows: dict[str, list[float]] = {}
    for sym in symbols:
        vals = {col: np.nan for col in FUND_FEATURE_COLS}
        row = _timeline_row_asof(cache.timeline(sym), a_ts)
        if row is not None:
            for col in _STATEMENT_FEATURES:
                v = row[col]
                vals[col] = float(v) if pd.notna(v) else np.nan
        records = cache.dividends(sym)
        if records is not None:
            vals["div_growth_1y"], vals["div_streak_quarters"] = _dividend_history_features(
                records, a_ts
            )
        rows[sym] = [vals[c] for c in FUND_FEATURE_COLS]
    return pd.DataFrame.from_dict(rows, orient="index", columns=list(FUND_FEATURE_COLS))


# With a live cache some payer in the universe goes ex-dividend every few days, so
# the newest cached ex-date trails `asof` by days. Past this many days the cache has
# simply stopped being refreshed.
_DIVIDEND_CACHE_STALE_DAYS = 45

# Freshness is read off this percentile of the per-symbol LAST ex-date before asof —
# "the date the freshest tenth of payers had already gone ex by". Measured on the
# real cache against the live universe (~2,030 payers, biweekly as-ofs 2019-01 to the
# 2026-06 fetch): 5-31 days old throughout, 48 by 2026-08-05, 184 on 2026-12-23.
# The single newest date cannot be used: issuers pre-declare ex-dates up to a year
# ahead, so 11 symbols kept it "fresh" for six months after the cache froze, and
# even the newest date BEFORE asof was only 7 days old on 2026-12-23. The median
# cannot either: a healthy quarterly payer sits 0-91 days past its last ex-date, so
# the median was 45-77 days on the fresh cache — over the 45-day limit on 99% of
# those as-ofs.
_DIVIDEND_FRESHNESS_PERCENTILE = 90.0
# Below this many payers the percentile is one name's quarterly gap, not a reading
# of the cache (a lone healthy quarterly payer is up to 91 days past its ex-date).
_DIVIDEND_FRESHNESS_MIN_PAYERS = 20


def _guard_stale_dividend_history(
    df: pd.DataFrame, symbols: list[str], asof: _dt.date | str, cache: FundamentalsCache
) -> bool:
    """Blank div_growth_1y / div_streak_quarters when the dividend cache is stale.

    Both features are measured against `asof`. Scoring a frozen cache "as of today"
    reads every missing recent payment as a dividend cut and, past the streak gap, as
    a payer that stopped (2026-12-21: 80% of payers at streak 0, median growth -48%
    off a cache frozen in June). NaN lets the income factor drop the two components
    and renormalise onto yield + coverage. Historical rescoring is untouched: only
    ex-dates strictly before `asof` are read, and there the freshest payers went ex
    days before it.
    """
    a64 = np.datetime64(pd.Timestamp(_asof_iso(asof)))
    ages: list[float] = []
    for sym in dict.fromkeys(symbols):
        records = cache.dividends(sym)
        if records is None:
            continue
        before = records[0][records[0] < a64]
        if len(before):
            ages.append(float((a64 - before.max()) / np.timedelta64(1, "D")))
    if len(ages) < _DIVIDEND_FRESHNESS_MIN_PAYERS:
        return False
    # The Nth percentile of last ex-DATES is the (100-N)th percentile of their AGES.
    age_days = int(np.percentile(ages, 100.0 - _DIVIDEND_FRESHNESS_PERCENTILE))
    observe(
        "health",
        source="Dividend history",
        status="degraded" if age_days > _DIVIDEND_CACHE_STALE_DAYS else "healthy",
        detail=f"Freshness benchmark {age_days}d · {len(ages):,} symbols"
        + (" · growth/streak suppressed" if age_days > _DIVIDEND_CACHE_STALE_DAYS else ""),
    )
    if age_days <= _DIVIDEND_CACHE_STALE_DAYS:
        return False
    newest = a64 - np.timedelta64(age_days, "D")
    logger.error(
        "fundamental_features: dividend cache is STALE — newest ex-date %s (freshest "
        "tenth of %d payers) is %d days before asof=%s. Blanking div_growth_1y/div_streak_quarters. "
        "Check FMP dividend refresh counts; statement age is measured separately.",
        str(newest)[:10],
        len(ages),
        age_days,
        _asof_iso(asof),
    )
    df["div_growth_1y"] = np.nan
    df["div_streak_quarters"] = np.nan
    return True


# Median age of the latest filing across covered symbols. 135 = one quarter (91d)
# plus the ~45-day 10-Q filing lag: past it the typical name has MISSED a whole
# report. Measured on the real cache against the live universe (biweekly as-ofs
# 2019-01 to the 2026-06 fetch): 17-101 days throughout (the peak is the long
# 10-K gap each spring), 232 on 2026-12-23; first crossed 135 on 2026-09-18.
_STATEMENT_STALE_MEDIAN_AGE_DAYS = 135


def _statement_filing_ages(
    symbols: list[str], asof: _dt.date | str, cache: FundamentalsCache
) -> np.ndarray:
    """Days from each covered symbol's latest filing (strictly before asof) to asof."""
    a64 = np.datetime64(pd.Timestamp(_asof_iso(asof)))
    ages: list[float] = []
    for sym in dict.fromkeys(symbols):
        tl = cache.timeline(sym)
        if tl is None or tl.empty:
            continue
        fd = tl["_fd"].to_numpy()
        idx = int(np.searchsorted(fd, a64, side="left"))
        if idx and ("_covered" not in tl or tl["_covered"].iat[idx - 1]):
            filed = tl.get("_income_fd", tl["_fd"]).to_numpy()[idx - 1]
            ages.append(float((a64 - filed) / np.timedelta64(1, "D")))
    return np.asarray(ages, dtype=float)


def _warn_stale_statements(
    symbols: list[str], asof: _dt.date | str, cache: FundamentalsCache
) -> bool:
    """Log at ERROR when the statement cache has stopped being refreshed.

    Logging only — no score changes. Names age out one by one through
    _MAX_FILING_AGE_DAYS, so without this the quality factor silently loses
    coverage and scores year-old fundamentals on the way there.
    """
    ages = _statement_filing_ages(symbols, asof, cache)
    if len(ages) == 0:
        return False
    median_age = float(np.median(ages))
    observe(
        "health",
        source="Statements",
        status="degraded" if median_age > _STATEMENT_STALE_MEDIAN_AGE_DAYS else "healthy",
        detail=f"Median filing age {median_age:.0f}d · {len(ages):,} symbols",
    )
    if median_age <= _STATEMENT_STALE_MEDIAN_AGE_DAYS:
        return False
    logger.error(
        "fundamental_features: statement cache is STALE — median filing age %d days "
        "(limit %d) across %d covered symbols at asof=%s; %d already past the %d-day "
        "cutoff and scored as uncovered. Scores are unchanged. Refresh with "
        "`daily-investor fmp`.",
        int(median_age),
        _STATEMENT_STALE_MEDIAN_AGE_DAYS,
        len(ages),
        _asof_iso(asof),
        int((ages > _MAX_FILING_AGE_DAYS).sum()),
        _MAX_FILING_AGE_DAYS,
    )
    return True


def add_fundamental_features(
    df: pd.DataFrame,
    asof: _dt.date | str,
    cache: FundamentalsCache | None = None,
) -> float:
    """Merge FUND_FEATURE_COLS into df (in place, keyed on df['symbol']); returns coverage.

    Coverage = fraction of rows with a non-null roe_ttm (the headline profitability
    input); the dividend-history columns are payer-only by construction and do not
    count toward coverage.
    """
    if "symbol" not in df.columns or df.empty:
        for col in FUND_FEATURE_COLS:
            df[col] = np.nan
        return 0.0

    cache = cache if cache is not None else FundamentalsCache()
    symbols = ["" if pd.isna(s) else str(s) for s in df["symbol"].tolist()]
    feats = compute_fundamental_features_asof(symbols, asof, cache)
    aligned = feats.reindex(symbols)
    for col in FUND_FEATURE_COLS:
        df[col] = aligned[col].to_numpy()

    _guard_stale_dividend_history(df, symbols, asof, cache)
    _warn_stale_statements(symbols, asof, cache)

    coverage = float(df["roe_ttm"].notna().mean())
    log = logger.warning if coverage < COVERAGE_WARN_THRESHOLD else logger.info
    log(
        "fundamental_features: asof=%s coverage=%.1f%% (n=%d)",
        _asof_iso(asof),
        coverage * 100,
        len(df),
    )
    return coverage


def add_valuation_ratios_asof(
    df: pd.DataFrame,
    asof: _dt.date | str,
    cache: FundamentalsCache | None = None,
    fill_missing_only: bool = True,
) -> float:
    """Reconstruct pe_ratio/pb_ratio/dividend_yield/market_cap from FMP statements + closes.

    For snapshot vintages that never stored broker ratios. With fill_missing_only=True
    (default) only NaN cells are written, so Robinhood-sourced values on healthy
    vintages are never overwritten. Price = the frame's current_price when positive,
    else the cached close as-of. Returns the post-fill pe_ratio coverage fraction.
    """
    if "symbol" not in df.columns or df.empty:
        return 0.0

    cache = cache if cache is not None else FundamentalsCache()
    iso = _asof_iso(asof)
    a_ts = pd.Timestamp(iso)

    for col in VALUATION_COLS:
        if col not in df.columns:
            df[col] = np.nan
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    px_frame = (
        pd.to_numeric(df["current_price"], errors="coerce")
        if "current_price" in df.columns
        else pd.Series(np.nan, index=df.index)
    )

    new_vals: dict[str, list[float]] = {col: [] for col in VALUATION_COLS}
    for i in df.index:
        sym = df.at[i, "symbol"]
        sym = "" if pd.isna(sym) else str(sym)
        price = (
            float(px_frame.at[i])
            if pd.notna(px_frame.at[i]) and px_frame.at[i] > 0
            else (cache.close_asof(sym, iso))
        )
        pe = pb = mcap = dy = np.nan
        if np.isfinite(price) and price > 0:
            row = _timeline_row_asof(cache.timeline(sym), a_ts)
            if row is not None:
                ttm_eps = float(row["ttm_eps"]) if pd.notna(row["ttm_eps"]) else np.nan
                shares = float(row["shares"]) if pd.notna(row["shares"]) else np.nan
                book = float(row["book"]) if pd.notna(row["book"]) else np.nan
                if np.isfinite(ttm_eps) and ttm_eps > 0:
                    pe = price / ttm_eps
                if np.isfinite(shares) and shares > 0:
                    mcap = price * shares
                    if np.isfinite(book) and book > 0:
                        pb = mcap / book
            records = cache.dividends(sym)
            if records is not None:
                ex, amt = records
                a64 = np.datetime64(a_ts)
                ttm_div = float(amt[(ex >= a64 - np.timedelta64(365, "D")) & (ex < a64)].sum())
                dy = ttm_div / price if ttm_div > 0 else 0.0
            else:
                dy = 0.0  # no dividend history in cache → non-payer
        new_vals["pe_ratio"].append(pe)
        new_vals["pb_ratio"].append(pb)
        new_vals["dividend_yield"].append(dy)
        new_vals["market_cap"].append(mcap)

    for col in VALUATION_COLS:
        computed = pd.Series(new_vals[col], index=df.index)
        if fill_missing_only:
            df[col] = df[col].where(df[col].notna(), computed)
        else:
            df[col] = computed

    coverage = float(df["pe_ratio"].notna().mean())
    logger.info(
        "valuation_ratios: asof=%s pe coverage=%.1f%% (n=%d, fill_missing_only=%s)",
        iso,
        coverage * 100,
        len(df),
        fill_missing_only,
    )
    return coverage
