"""data/fundamental_features.py — point-in-time fundamental features from the FMP statement cache.

Computes the peer-3 quality inputs (profitability, cash generation, accruals, margins,
leverage, share-count discipline) and income sustainability inputs (dividend coverage,
growth, streak) strictly as-of a given date: a statement row is usable only if its
availability date (`_fd`) is STRICTLY BEFORE the as-of date (no same-day look-ahead),
with restatements deduped by (fiscalYear, period) keeping the latest filing.

Two availability policies (data.filing_availability), chosen by the caller through
`FundamentalsCache(availability=...)`:
  live (default)  `_fd` = the vendor's `filingDate`, as is. Today's ETL: whatever is in
                  the cache has already been published.
  research        historical / point-in-time callers (simulator panels, fundamentals_asof,
                  snapshot back-fill): `_fd` = max(filingDate, acceptedDate), and a stamp
                  less than 10 days after the period end (a vendor placeholder) is
                  replaced by period end + a reporting-lag floor. Ordering, fiscal runs,
                  TTM windows and the staleness clock all run on that one date.
                  A trailing-year (TTM) figure is formed only from CONSECUTIVE periods
                  (_window_contiguity); otherwise the last consecutive state is held.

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

from .filing_availability import (
    AVAILABILITY_LIVE,
    AVAILABILITY_RESEARCH,
    check_policy,
    research_availability,
)
from .fmp_client import _asof_iso, _price_path, statement
from .price_levels import (
    LEVEL_REASONS,
    LEVEL_UNGROUNDED,
    NO_DIVIDENDS,
    UNGROUNDED,
    LevelSeries,
    level_asof,
    level_series,
)
from .split_basis import (
    SPLIT_OK,
    SPLIT_REASONS,
    SPLIT_REPAIRED,
    RecordedSplits,
    dividend_corrections,
    growth_on_split_basis,
    never_split,
    quarter_multipliers,
    recorded_splits,
)
from .statement_basis import (
    BASIS_CONSISTENT,
    CONSISTENT,
    STATEMENT_BASIS_REASONS,
    BasisSeries,
    basis_asof,
    basis_series,
    has_event,
)
from .valuation_units import (
    LISTING_CURRENCY,
    UNIT_OK,
    UNIT_REASONS,
    currency_ids,
    reasons_or_unknown,
    unit_reasons,
)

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


def _statement_events(
    symbol: str, kind: str, availability: str = AVAILABILITY_LIVE
) -> pd.DataFrame | None:
    """Keep every vintage. Even an amended filing was once the public version.

    `_fd` is the date the row becomes usable: the vendor's filingDate under the live
    policy, the data.filing_availability contract under the research policy (which
    also stamps `_avail_basis`).
    """
    try:
        df = statement(symbol, kind, allow_fetch=False)
    except Exception:
        return None
    if df is None or "filingDate" not in df:
        return None
    df = df.copy()
    df["_fd"] = pd.to_datetime(df["filingDate"], errors="coerce", format="mixed")
    df["_end"] = pd.to_datetime(df.get("date"), errors="coerce", format="mixed")
    if availability == AVAILABILITY_RESEARCH:
        accepted = (
            pd.to_datetime(df["acceptedDate"], errors="coerce", format="mixed").dt.normalize()
            if "acceptedDate" in df
            else pd.Series(pd.NaT, index=df.index)
        )
        period = df["period"] if "period" in df else pd.Series("", index=df.index)
        avail, df["_avail_basis"] = research_availability(df["_end"], df["_fd"], accepted, period)
        # Same dtype as the live stamp, so an untouched row is the same timestamp.
        df["_fd"] = pd.Series(avail, index=df.index).astype(df["_fd"].dtype)
    df = df[df["_fd"].notna()]
    if df.empty:
        return None
    # Reporting currency PER ROW: a filer can change it between vintages, and a
    # missing code is unknown, never the listing currency (data.valuation_units).
    codes = df["reportedCurrency"] if "reportedCurrency" in df else [None] * len(df)
    df["_ccy"] = currency_ids(list(codes))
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


# ── Trailing-year window contiguity (research caches only) ───────────────────────
# A TTM figure is the sum of the rows of ONE trailing year: four consecutive fiscal
# quarters, or two consecutive halves for a half-year filer. "Consecutive" is read off
# the period ends, not the labels (the vendor files halves as Q2/Q4, so a skipped label
# proves nothing): every step between neighbouring period ends inside the window must
# be one cadence step. The quarter band holds 12-, 13-, 14- and 16-week quarters
# (84-112 days) and rejects a missing period (a quarter step of ~182 days), a stub
# period after a change of fiscal year end, and two rows on one period end.
# KNOWN LIMIT: it does NOT hold every 52/53-week calendar. A filer whose long quarter
# is 16 weeks reports a 17-week quarter (119 days) in a 53-week year; 119 > 115, so
# that year's windows are refused and the previous consecutive year is HELD (correct
# but old; nothing wrong is summed). Measured on the training panel: 6 steps in three
# names (PEP, AZO, HCCI), 65 priced cells. Widening the band to 119 would also admit
# 18 other 116-119-day steps, some of them real four-month transition periods; it
# changes panel cells and is a separate, deliberate decision.
# There is no annual fallback: the cache has no full-year rows (4 names with yearly
# spacing carry Q4 labels and cannot be told from a filer missing three quarters).
_STEP_BAND_DAYS = {4: (70, 115), 2: (150, 215)}

TTM_CONSECUTIVE = 0
TTM_GAP = 1  # a step longer than one cadence step: a period is missing or not yet filed
TTM_OVERLAP = 2  # a step shorter than one cadence step: duplicate period end or stub period
TTM_NO_PERIOD_END = 3  # a row in the window has no period end, so nothing can be checked
TTM_REASONS = {
    TTM_CONSECUTIVE: "consecutive",
    TTM_GAP: "gap_in_window",
    TTM_OVERLAP: "duplicate_or_stub_period",
    TTM_NO_PERIOD_END: "no_period_end",
}


def _window_contiguity(ends: pd.Series, ppy: int) -> tuple[np.ndarray, np.ndarray]:
    """(run, reason) per fiscal row for windows of `ppy` rows ending at that row.

    run[p] = number of consecutive in-band period-end steps ending at row p. The window
    at p is consecutive iff run[p] >= ppy - 1 and its oldest row is not itself reached by
    a short step; a year-over-year comparison of row p with row p - ppy needs
    run[p] >= ppy. reason[p] is a TTM_* code (TTM_CONSECUTIVE also for
    rows that do not yet have ppy rows behind them: that is coverage, not a gap).
    """
    days = np.array([e.toordinal() if pd.notna(e) else np.nan for e in ends], dtype=float)
    n = len(days)
    step = np.full(n, np.nan)
    step[1:] = days[1:] - days[:-1]
    lo, hi = _STEP_BAND_DAYS[ppy]
    run = np.zeros(n, dtype=int)
    reason = np.zeros(n, dtype=np.int8)
    for p in range(1, n):
        run[p] = run[p - 1] + 1 if lo <= step[p] <= hi else 0
        if p >= ppy - 1 and run[p] < ppy - 1:
            window = step[p - ppy + 2 : p + 1]
            if np.isnan(window).any():
                reason[p] = TTM_NO_PERIOD_END
            elif (window > hi).any():
                reason[p] = TTM_GAP
            else:
                reason[p] = TTM_OVERLAP
        elif p >= ppy and step[p - ppy + 1] < lo:
            # The step INTO the window's oldest row is short: that row is a stub period
            # or a second copy of a period end, not one full cadence step of flows.
            reason[p] = TTM_OVERLAP
    return run, reason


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


def _history(
    df: pd.DataFrame, columns: list[str], *, income=False, balance=False, contiguous=False
) -> pd.DataFrame:
    """At each filing, retain the latest *fiscal* period and both possible TTM windows.

    contiguous=True (research caches) forms a trailing-year sum only over consecutive
    periods (_window_contiguity). An INCOME event whose window is not consecutive
    publishes nothing new: the last consecutive state stays in force (and keeps ageing
    under the staleness clock), with `_ttm_gap` naming why. Other streams blank the sums
    of a non-consecutive window and record the reason in `_cf_gap_<ppy>`.
    """
    parts = []
    numeric = df.reindex(columns=columns).apply(pd.to_numeric, errors="coerce")
    for rows, start, stop in _fiscal_runs(df):
        values = numeric.loc[rows.index]
        out = values.copy()
        if not balance:
            gap_reason = {}
            for ppy in (2, 4):
                sums = values.rolling(ppy).sum()
                if contiguous:
                    run, gap_reason[ppy] = _window_contiguity(rows["_end"], ppy)
                    sums[gap_reason[ppy] != TTM_CONSECUTIVE] = np.nan
                if income:
                    gm = sums["grossProfit"] / sums["revenue"].where(sums["revenue"] > 0)
                    sums["gm_trend_yoy"] = gm - gm.shift(ppy)
                    shares = values["weightedAverageShsOutDil"]
                    prev = shares.shift(ppy)
                    growth = -(shares - prev) / prev.where(prev > 0)
                    sums["share_count_shrink_yoy"] = growth
                    if "_split_k" in values:
                        # Research: both counts on the price's split basis (D19b).
                        sums["_split_filed_share_growth"] = growth
                        sums["share_count_shrink_yoy"] = growth_on_split_basis(
                            shares, prev, values["_split_k"], values["_split_k"].shift(ppy)
                        )
                    # Every currency inside the TTM window, not just the newest row's.
                    sums["_ccy_lo"] = values["_ccy"].rolling(ppy).min()
                    sums["_ccy_hi"] = values["_ccy"].rolling(ppy).max()
                    if contiguous:
                        # The comparison row must sit exactly one year back, and for the
                        # margin trend its own window must be consecutive too.
                        sums.loc[run < 2 * ppy - 1, "gm_trend_yoy"] = np.nan
                        unusable = ["share_count_shrink_yoy", "_split_filed_share_growth"]
                        sums.loc[run < ppy, sums.columns.intersection(unusable)] = np.nan
                elif contiguous:
                    sums["_cf_gap"] = gap_reason[ppy]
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
            if contiguous:
                out["_ttm_gap"] = np.where(np.array(cadence) == 2, gap_reason[2], gap_reason[4])
            out["_income_fd"] = rows["_fd"]
            if "_avail_basis" in rows:
                out["_income_basis"] = rows["_avail_basis"]
        # The first event in a run may revise an older period. Its TTM ends
        # at the newest fiscal row, NOT at the amended quarter.
        part = out.iloc[-(stop - start) :].copy()
        part.index = df["_fd"].iloc[start:stop]
        parts.append(part)
    events = pd.concat(parts)
    events = events[~events.index.duplicated(keep="last")]
    if income and contiguous and (events["_ttm_gap"] != TTM_CONSECUTIVE).any():
        # Hold the last consecutive state through events that cannot close a trailing year.
        reason = events["_ttm_gap"].to_numpy()
        good = np.where(reason == TTM_CONSECUTIVE, np.arange(len(events)), -1)
        source = np.maximum.accumulate(good)
        held = events.iloc[np.clip(source, 0, None)].copy()
        held.index = events.index
        held["_ttm_gap"] = reason
        held.loc[source < 0, "_covered"] = False  # no consecutive year seen yet
        events = held
    return events


def _feature_timeline(symbol: str, availability: str = AVAILABILITY_LIVE) -> pd.DataFrame | None:
    """Per-filing PIT feature rows for one symbol, ascending by availability date (_fd).

    `availability` picks the data.filing_availability policy for all three statement
    streams; under the research policy `_income_basis` names how the newest income
    period's date was obtained.

    Carries the eight statement-derived FUND_FEATURE_COLS plus ttm_eps/shares/book
    for valuation reconstruction. ttm_eps and book stay in the statement's own
    reporting currency; _pe_unit/_pb_unit (data.valuation_units reason codes) say
    whether a listing-price ratio over them is grounded. None when less than one year of distinct periods
    exists (4 quarters, or 2 halves for a semiannual filer).
    """
    inc = _statement_events(symbol, "income-statement", availability)
    if inc is None:
        return None
    # Research caches also require consecutive periods inside every trailing-year window.
    contiguous = availability == AVAILABILITY_RESEARCH
    columns = [
        "netIncome",
        "revenue",
        "grossProfit",
        "epsDiluted",
        "weightedAverageShsOutDil",
        "_ccy",
    ]
    if contiguous:
        # Share counts and EPS on the split basis of the cached price (data.split_basis).
        ends, k, why = _quarter_split_basis(symbol)
        by_end = pd.DataFrame({"k": k, "why": why}, index=pd.DatetimeIndex(ends))
        by_end = by_end.reindex(pd.DatetimeIndex(inc["_end"]))
        inc["_split_k"] = by_end["k"].where(by_end["why"].notna(), 1.0).to_numpy()
        inc["_split_why"] = by_end["why"].fillna(SPLIT_OK).to_numpy()
        inc["_split_eps"] = pd.to_numeric(inc["epsDiluted"], errors="coerce") / inc["_split_k"]
        columns += ["_split_k", "_split_why", "_split_eps"]
    history = _history(
        inc,
        columns,
        income=True,
        contiguous=contiguous,
    )
    if not history["_covered"].any():
        # A filer that never closes one consecutive year keeps an (unserved) research
        # timeline, so the panel builder can count its cells by reason.
        if not (contiguous and (history["_ttm_gap"] != TTM_CONSECUTIVE).any()):
            return None
    streams = [history]
    cf = _statement_events(symbol, "cash-flow-statement", availability)
    if cf is not None:
        streams.append(
            _history(
                cf,
                ["operatingCashFlow", "freeCashFlow", "commonDividendsPaid"],
                contiguous=contiguous,
            )
        )
    bal = _statement_events(symbol, "balance-sheet-statement", availability)
    if bal is not None:
        streams.append(
            _history(
                bal, ["totalAssets", "totalStockholdersEquity", "totalDebt", "_ccy"], balance=True
            ).rename(columns={"_ccy": "_bal_ccy"})
        )

    # Reindex whole rows, not cells: a newly reported NaN must supersede the old value.
    events = history.index
    for stream in streams[1:]:
        events = events.union(stream.index)
    events = events[events >= history.index[0]]
    data = pd.concat([s.reindex(events, method="ffill") for s in streams], axis=1)
    out = data[["_income_fd", "_covered"]].copy()
    if "_income_basis" in data:
        out["_income_basis"] = data["_income_basis"]
    if contiguous and "_ttm_gap" in data:
        out["_ttm_gap"] = data["_ttm_gap"]

    def annual(name: str) -> np.ndarray:
        # Cash flows follow income cadence even when their own history has gaps.
        return np.where(
            data["_ppy"] == 2, data.get(name + "_2", np.nan), data.get(name + "_4", np.nan)
        )

    out["ttm_ni"] = annual("netIncome")
    out["ttm_eps"] = annual("epsDiluted")
    out["ttm_rev"] = annual("revenue")
    out["shares"] = data["weightedAverageShsOutDil"]
    if contiguous:
        # The same two inputs on the split basis of the cached price; NaN when unsettled.
        # A loss needs no basis: its sign is kept for the negative-EPS penalty.
        eps = annual("_split_eps")
        out["_split_ttm_eps"] = np.where(np.isnan(eps) & (out["ttm_eps"] < 0), out["ttm_eps"], eps)
        out["_split_shares"] = out["shares"] * data["_split_k"]
        out["_split_why"] = data["_split_why"]
    out["gross_margin_ttm"] = annual("grossProfit") / out["ttm_rev"].where(out["ttm_rev"] > 0)
    out["gm_trend_yoy"] = annual("gm_trend_yoy")
    out["share_count_shrink_yoy"] = annual("share_count_shrink_yoy")
    if contiguous:
        out["_split_filed_share_growth"] = annual("_split_filed_share_growth")
    out["ttm_cfo"] = annual("operatingCashFlow")
    out["ttm_fcf"] = annual("freeCashFlow")
    out["ttm_divpaid"] = -annual("commonDividendsPaid")
    if contiguous and "_cf_gap_4" in data:
        out["_cf_gap"] = annual("_cf_gap")
    out["assets"] = data.get("totalAssets", np.nan)
    out["book"] = data.get("totalStockholdersEquity", np.nan)
    out["debt"] = data.get("totalDebt", np.nan)
    out["_pe_unit"] = unit_reasons(annual("_ccy_lo"), annual("_ccy_hi"))
    bal_ccy = data.get("_bal_ccy", pd.Series(np.nan, index=data.index))
    out["_pb_unit"] = unit_reasons(bal_ccy, bal_ccy)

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


def split_basis_inputs(row, cached_price: bool) -> tuple[float, float, int]:
    """(ttm_eps, shares, SPLIT_* reason) to divide a price by, from one timeline row.

    A cached close is adjusted for every later split, so it needs the split-basis columns
    (research timelines only). A price as traded goes with the figures as filed.
    """
    if cached_price and "_split_shares" in row:
        eps, shares = row["_split_ttm_eps"], row["_split_shares"]
        why = int(row["_split_why"]) if pd.notna(row["_split_why"]) else SPLIT_OK
    else:
        eps, shares, why = row["ttm_eps"], row["shares"], SPLIT_OK
    return float(eps), float(shares), why


class FundamentalsCache:
    """Lazy per-symbol loader of PIT feature timelines, dividend records, and closes.

    One instance should be shared across a whole migration run — repeated
    construction rereads thousands of statement JSONs.

    `availability` is the statement availability policy (data.filing_availability).
    The default is the live one; every historical / point-in-time caller must pass
    AVAILABILITY_RESEARCH. One cache holds one policy.
    """

    def __init__(self, availability: str = AVAILABILITY_LIVE) -> None:
        self.availability = check_policy(availability)
        self._timelines: dict[str, pd.DataFrame | None] = {}
        self._dividends: dict[str, tuple[np.ndarray, np.ndarray] | None] = {}
        self._closes: dict[str, tuple[np.ndarray, np.ndarray] | None] = {}
        self._levels: dict[str, LevelSeries] = {}
        self._bases: dict[str, BasisSeries] = {}
        self._corrections: dict[tuple[str, bool], np.ndarray | None] = {}

    def timeline(self, symbol: str) -> pd.DataFrame | None:
        if not symbol or not isinstance(symbol, str):
            return None
        if symbol not in self._timelines:
            self._timelines[symbol] = (
                _feature_timeline(symbol)
                if self.availability == AVAILABILITY_LIVE
                else _feature_timeline(symbol, self.availability)
            )
        return self._timelines[symbol]

    def dividends(self, symbol: str) -> tuple[np.ndarray, np.ndarray] | None:
        """(ex_dates datetime64 ndarray ascending, split-adjusted amounts) or None."""
        if not symbol or not isinstance(symbol, str):
            return None
        if symbol not in self._dividends:
            self._dividends[symbol] = self._load_dividends(symbol)
        return self._dividends[symbol]

    def dividend_correction(self, symbol: str, never_adjusted: bool = True) -> np.ndarray | None:
        """Factor per dividends() row onto the cached price's split basis; None = all 1.

        Research only (data.split_basis). NaN = unsettled. Never applied inside dividends():
        the price-level anchors need the vendor's own amounts. never_adjusted=False is the
        "before" arm of D21 (rows older than a split and its inverse stay as served).
        """
        if self.availability == AVAILABILITY_LIVE:
            return None
        key = symbol, never_adjusted
        if key not in self._corrections:
            self._corrections[key] = _dividend_correction_for(
                symbol, self.dividends(symbol), never_adjusted
            )
        return self._corrections[key]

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
        """Last cached close dated <= asof, NaN when uncached/empty.

        This is the vendor's split+dividend-adjusted close: right for returns, NOT a
        price level. Ratios against statement values use level_close_asof.
        """
        return self._close_bar_asof(symbol, asof_iso)[1]

    def _close_bar_asof(self, symbol: str, asof_iso: str) -> tuple[str | None, float]:
        if not symbol or not isinstance(symbol, str):
            return None, float("nan")
        if symbol not in self._closes:
            self._closes[symbol] = self._load_closes(symbol)
        loaded = self._closes[symbol]
        if loaded is None:
            return None, float("nan")
        dates, close = loaded
        end = int(np.searchsorted(dates, asof_iso, side="right"))
        return (str(dates[end - 1]), float(close[end - 1])) if end > 0 else (None, float("nan"))

    def level(self, symbol: str) -> LevelSeries:
        """As-traded ÷ cached close as a step function of the date (data.price_levels)."""
        if not symbol or not isinstance(symbol, str):
            return UNGROUNDED
        if symbol not in self._levels:
            self._levels[symbol] = _level_series_for(symbol, self._cached_closes)
        return self._levels[symbol]

    def statement_basis(self, symbol: str) -> BasisSeries:
        """Level close → the statements' share basis, by date (data.statement_basis)."""
        if not symbol or not isinstance(symbol, str):
            return CONSISTENT
        if symbol not in self._bases:
            self._bases[symbol] = _statement_basis_for(symbol, self._cached_closes)
        return self._bases[symbol]

    def statement_multiplier_asof(
        self, symbol: str, date_iso: str, level_basis: int
    ) -> tuple[float, int]:
        """(multiplier, BASIS_* reason) for a level close dated `date_iso`."""
        mult, why = basis_asof(
            self.statement_basis(symbol),
            np.array([date_iso], dtype="datetime64[D]"),
            np.array([level_basis]),
        )
        return float(mult[0]), int(why[0])

    def _cached_closes(self, symbol: str) -> tuple[np.ndarray, np.ndarray] | None:
        if symbol not in self._closes:
            self._closes[symbol] = self._load_closes(symbol)
        return self._closes[symbol]

    def level_multiplier_asof(self, symbol: str, date_iso: str) -> tuple[float, int]:
        """(multiplier, LEVEL_* basis) for a cached close dated `date_iso`."""
        mult, basis = level_asof(self.level(symbol), np.array([date_iso], dtype="datetime64[D]"))
        return float(mult[0]), int(basis[0])

    def level_close_asof(self, symbol: str, asof_iso: str) -> tuple[float, int]:
        """(split-adjusted, dividend-UNadjusted close of the last bar <= asof, LEVEL_* basis).

        NaN when uncached or when the dividend basis of that bar is ungrounded.
        """
        bar, close = self._close_bar_asof(symbol, asof_iso)
        if bar is None:
            return float("nan"), LEVEL_UNGROUNDED
        mult, basis = self.level_multiplier_asof(symbol, bar)
        return close * mult, basis

    def statement_basis_asof(
        self, symbol: str, asof_iso: str, level_basis: int
    ) -> tuple[float, int]:
        """statement_multiplier_asof at the bar level_close_asof reads."""
        bar = self._close_bar_asof(symbol, asof_iso)[0]
        if bar is None:
            return 1.0, BASIS_CONSISTENT
        return self.statement_multiplier_asof(symbol, bar, level_basis)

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


def _level_series_for(symbol: str, load_closes) -> LevelSeries:
    """Level steps of one symbol from its cached dividend records and closes.

    Payments on one ex-date are summed (a regular dividend plus a special); only rows
    identical in date, amount AND frequency label are treated as vendor repeats.
    The price file is read only for a symbol that has a cash dividend on record.
    """
    try:
        dv = statement(symbol, "dividends", allow_fetch=False)
    except Exception:
        return UNGROUNDED
    if dv is None or "date" not in dv:
        return NO_DIVIDENDS  # no dividend history in cache: the cached close is the level
    d = dv.copy()
    d["_d"] = pd.to_datetime(d["date"], errors="coerce")
    d = d.dropna(subset=["_d"])
    amt_col = "adjDividend" if "adjDividend" in d.columns else "dividend"
    if d.empty or amt_col not in d:
        return NO_DIVIDENDS
    d["_amt"] = pd.to_numeric(d[amt_col], errors="coerce").fillna(0.0)
    d["_yld"] = pd.to_numeric(d["yield"], errors="coerce") if "yield" in d else np.nan
    d["_freq"] = d["frequency"].astype(str) if "frequency" in d else ""
    d = d.drop_duplicates(subset=["_d", "_amt", "_freq"], keep="last")
    if not (d["_amt"] > 0).any():
        return NO_DIVIDENDS
    per_date = d.groupby("_d", sort=True).agg(amt=("_amt", "sum"), yld=("_yld", "max"))
    closes = load_closes(symbol)
    dates, close = closes if closes is not None else (np.array([], dtype=str), np.array([]))
    return level_series(
        np.asarray(dates, dtype="datetime64[D]"),
        close,
        per_date.index.to_numpy(dtype="datetime64[D]"),
        per_date["amt"].to_numpy(dtype=float),
        per_date["yld"].to_numpy(dtype=float),
    )


# A payment without a payment date is placed this long after its ex-date.
_PAYMENT_LAG = pd.Timedelta(days=25)
_MAX_QUARTER = pd.Timedelta(days=100)
_QUARTER = pd.Timedelta(days=91)


def _share_factors(symbol: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray] | None:
    """(dividend rows ex/raw/adj/paid, ex-dates, raw / adjusted amount per ex-date) or None."""
    try:
        dv = statement(symbol, "dividends", allow_fetch=False)
    except Exception:
        return None  # unreadable dividends: the level close is ungrounded already
    if dv is None or not {"date", "dividend", "adjDividend"} <= set(dv.columns):
        return None
    d = pd.DataFrame({"ex": pd.to_datetime(dv["date"], errors="coerce")})
    d["raw"] = pd.to_numeric(dv["dividend"], errors="coerce")
    d["adj"] = pd.to_numeric(dv["adjDividend"], errors="coerce")
    paid = (
        pd.to_datetime(dv["paymentDate"], errors="coerce")
        if "paymentDate" in dv
        else pd.Series(pd.NaT, index=dv.index)
    )
    d["paid"] = paid.fillna(d["ex"] + _PAYMENT_LAG)
    d["freq"] = dv["frequency"].astype(str) if "frequency" in dv else ""
    d = d[d["ex"].notna() & (d["raw"] > 0) & (d["adj"] > 0)]
    d = d.drop_duplicates(subset=["ex", "adj", "freq"], keep="last").sort_values("ex")
    per_ex = d.groupby("ex", sort=True)[["raw", "adj"]].sum()
    ex = per_ex.index.to_numpy(dtype="datetime64[D]")
    return d, ex, (per_ex["raw"] / per_ex["adj"]).to_numpy()


def _first_by_end(symbol: str, kind: str, column: str) -> pd.Series:
    """The first filed value of one statement column per period end, ascending.

    First, so that an amendment cannot change how earlier dates are read.
    """
    try:
        frame = statement(symbol, kind, allow_fetch=False)
    except Exception:
        frame = None
    if frame is None or not len(frame) or not {"date", column} <= set(frame.columns):
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    if "filingDate" in frame:
        frame = frame.sort_values("filingDate", kind="stable")
    values = pd.Series(
        pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float),
        index=pd.to_datetime(frame["date"], errors="coerce"),
    )
    return values[values.index.notna() & ~values.index.duplicated(keep="first")].sort_index()


def _quarter_split_basis(symbol: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(period ends, share multiplier K, SPLIT_* reason) of one symbol (data.split_basis)."""
    shares = _first_by_end(symbol, "income-statement", "weightedAverageShsOutDil")
    basic = _first_by_end(symbol, "income-statement", "weightedAverageShsOut")
    equity = _first_by_end(symbol, "balance-sheet-statement", "totalStockholdersEquity")
    factors = _share_factors(symbol)
    _, ex, factor = factors if factors is not None else (None, np.array([]), np.array([]))
    closes = FundamentalsCache._load_closes(symbol)
    dates, close = closes if closes is not None else (np.array([], dtype=str), np.array([]))
    k, why = quarter_multipliers(
        shares.index.to_numpy(dtype="datetime64[D]"),
        shares.to_numpy(),
        basic.reindex(shares.index).to_numpy(),
        equity.reindex(shares.index).to_numpy(),
        recorded_splits(ex, factor),
        dates,
        close,
    )
    return shares.index.to_numpy(), k, why


def _dividend_correction_for(
    symbol: str, records: tuple[np.ndarray, np.ndarray] | None, never_adjusted: bool
) -> np.ndarray | None:
    """Split-basis factor per dividend record (data.split_basis)."""
    factors = _share_factors(symbol) if records is not None else None
    if records is None or factors is None:
        return None
    d, ex, factor = factors
    splits = recorded_splits(ex, factor)
    if not len(splits.ratio):
        return None
    basis_ends, k, why = _quarter_split_basis(symbol)
    fix = _cash_correction(symbol, d, ex, factor, splits, basis_ends, k)
    if never_adjusted:
        per_ex = d.groupby("ex", sort=True)["adj"].sum().to_numpy()
        mended = why == SPLIT_REPAIRED  # ascending, so the newest quarter of a ratio stays
        newest = dict(zip(k[mended], basis_ends[mended].astype("datetime64[D]"), strict=True))
        for first, last in never_split(factor, per_ex, splits, ex, newest):
            stretch = fix[first : last + 1]
            stretch[stretch == 1.0] = np.nan  # what the cash corrected stays corrected
    if (fix == 1.0).all():
        return None
    return (
        pd.Series(fix, index=pd.DatetimeIndex(ex))
        .reindex(pd.DatetimeIndex(records[0]), fill_value=1.0)
        .to_numpy()
    )


def _cash_correction(
    symbol: str,
    d: pd.DataFrame,
    ex: np.ndarray,
    factor: np.ndarray,
    splits: RecordedSplits,
    basis_ends: np.ndarray,
    k: np.ndarray,
) -> np.ndarray:
    """Factor per ex-date from cash dividends paid per share; 1.0 where nothing tells."""
    q, _ = _cash_dividends(symbol)
    if q is None:
        return np.ones(len(ex))
    on_price = q["shares"] * pd.Series(k, index=pd.DatetimeIndex(basis_ends)).reindex(q.index)
    per_share = (-q["cash"] / on_price.where(on_price > 0)).to_numpy()
    ends = q.index.to_numpy(dtype="datetime64[D]")
    paid = d["paid"].to_numpy(dtype="datetime64[D]")
    row = np.searchsorted(ex, d["ex"].to_numpy(dtype="datetime64[D]"))
    amount = d["adj"].to_numpy()

    def compare(spans) -> tuple[list[np.ndarray], np.ndarray]:
        rows, ratios = [], []
        for start, end, cash in spans:
            inside = (paid > start) & (paid <= end)
            declared = float(amount[inside].sum())
            rows.append(np.unique(row[inside]))
            ratios.append(cash / declared if declared > 1e-9 else np.nan)
        return rows, np.array(ratios)

    start = ends - np.timedelta64(_QUARTER.days, "D")
    start[1:] = np.maximum(start[1:], ends[:-1])
    quarters = compare(zip(start, ends, per_share, strict=True))
    years = compare(_trailing_years(ends, per_share))
    last = int(np.searchsorted(ex, splits.last_ex[-1]))
    return dividend_corrections(factor, last, splits, *quarters, *years)


def _statement_basis_for(symbol: str, load_closes) -> BasisSeries:
    """Share-basis steps of one symbol from its dividend, income and cash-flow records.

    Statements and closes are read only for a symbol with a material event on record.
    """
    factors = _share_factors(symbol)
    if factors is None:
        return CONSISTENT
    d, ex, factor = factors
    if not has_event(factor):
        return CONSISTENT
    closes = load_closes(symbol)
    dates, close = closes if closes is not None else (np.array([], dtype=str), np.array([]))
    return basis_series(ex, factor, *_dividend_evidence(symbol, d), dates, close)


def _cash_dividends(symbol: str) -> tuple[pd.DataFrame | None, bool]:
    """(basic shares and dividends paid in cash per period end, listing currency?)."""
    try:
        inc = statement(symbol, "income-statement", allow_fetch=False)
        cf = statement(symbol, "cash-flow-statement", allow_fetch=False)
    except Exception:
        return None, True
    if inc is None or cf is None or not len(inc) or not len(cf):
        return None, True
    codes = set(inc["reportedCurrency"].dropna()) if "reportedCurrency" in inc else set()
    if codes - {LISTING_CURRENCY}:
        return None, False
    if "weightedAverageShsOut" not in inc or "commonDividendsPaid" not in cf:
        return None, True
    parts = []
    for frame, col in ((inc, "weightedAverageShsOut"), (cf, "commonDividendsPaid")):
        part = frame.sort_values("filingDate", kind="stable") if "filingDate" in frame else frame
        values = pd.Series(
            pd.to_numeric(part[col], errors="coerce").to_numpy(),
            index=pd.to_datetime(part["date"], errors="coerce"),
        )
        parts.append(values[values.index.notna() & ~values.index.duplicated(keep="last")])
    q = pd.concat(parts, axis=1, join="inner", keys=["shares", "cash"]).sort_index()
    return (None if q.empty else q), True


def _trailing_years(ends: np.ndarray, per_share: np.ndarray):
    """(start, end, cash paid per share) of each year of consecutive periods.

    A year, not a quarter: some vendor rows split a half-year's cash evenly over two quarters.
    """
    steps = np.diff(ends) / np.timedelta64(1, "D")
    for ppy, (lo, hi) in _STEP_BAND_DAYS.items():
        for i in range(ppy, len(ends)):
            year = steps[i - ppy : i]
            if ((year >= lo) & (year <= hi)).all():
                yield ends[i - ppy], ends[i], float(per_share[i - ppy + 1 : i + 1].sum())


def _dividend_evidence(symbol: str, d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, bool]:
    """(quarter ends, paid-per-share ÷ adjusted dividends of the quarter, listing currency?)."""
    q, testable = _cash_dividends(symbol)
    if q is None:
        return np.array([], dtype="datetime64[D]"), np.array([]), testable
    end = q.index.to_series()
    start = end.shift(1)
    start = start.where(end - start <= _MAX_QUARTER, end - _QUARTER)
    when = d["paid"].to_numpy(dtype="datetime64[ns]")
    order = np.argsort(when, kind="stable")
    cum = np.concatenate([[0.0], np.cumsum(d["adj"].to_numpy()[order])])

    def paid_by(t: pd.Series) -> np.ndarray:
        return cum[np.searchsorted(when[order], t.to_numpy(dtype="datetime64[ns]"), side="right")]

    declared = paid_by(end) - paid_by(start)
    with np.errstate(divide="ignore", invalid="ignore"):
        per_share = np.where(q["shares"] > 0, -q["cash"] / q["shares"], np.nan)
        evidence = np.where(declared > 1e-9, per_share / declared, np.nan)
    return end.to_numpy(dtype="datetime64[D]"), evidence, True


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
    """Latest timeline row available STRICTLY before a_ts and not staler than max_age_days.

    Staleness is measured from the availability date of the newest income period
    (`_income_fd`), under whichever policy built the timeline.
    """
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


def timeline_rows_asof(
    tl: pd.DataFrame | None, grid: np.ndarray, max_age_days: int = _MAX_FILING_AGE_DAYS
) -> tuple[np.ndarray, np.ndarray]:
    """`_timeline_row_asof` for a whole date grid: (served mask, row position per date).

    One rule for every vector consumer: the row is the latest event STRICTLY before the
    date, it must be `_covered`, and its age is measured from `_income_fd` (the
    availability of the newest income period of the SERVED state), never from the
    event's own `_fd`. Under the research policy a state held by the contiguity rule is
    re-stamped at every later event; aging the event instead would keep a held year
    alive for as long as the filer keeps filing. Positions are clipped to a valid row
    and are meaningful only where the mask is True.
    """
    grid = np.asarray(grid, dtype="datetime64[ns]")
    if tl is None or tl.empty:
        return np.zeros(len(grid), dtype=bool), np.zeros(len(grid), dtype=np.intp)
    fd = pd.to_datetime(tl["_fd"]).to_numpy().astype("datetime64[ns]")
    pos = np.searchsorted(fd, grid, side="left") - 1
    safe = np.clip(pos, 0, len(fd) - 1)
    clock = (
        pd.to_datetime(tl["_income_fd"]).to_numpy().astype("datetime64[ns]")
        if "_income_fd" in tl
        else fd
    )
    # whole elapsed days, floored: the scalar lookup's `Timedelta.days`
    age = np.floor((grid - clock[safe]) / np.timedelta64(1, "D"))
    served = (pos >= 0) & (age <= max_age_days)
    if "_covered" in tl:
        served &= tl["_covered"].to_numpy().astype(bool)[safe]
    return served, safe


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
    unit_report: dict | None = None,
) -> float:
    """Reconstruct pe_ratio/pb_ratio/dividend_yield/market_cap from FMP statements + closes.

    For snapshot vintages that never stored broker ratios. With fill_missing_only=True
    (default) only NaN cells are written, so Robinhood-sourced values on healthy
    vintages are never overwritten. Price = the frame's current_price when positive (a
    broker quote, as traded), else the LEVEL close as-of: the cached split+dividend-
    adjusted close × the symbol's level multiplier (data.price_levels). A payer whose
    dividend basis is ungrounded gets no reconstructed cell at all; rows priced from the
    cache are counted by level basis into `unit_report["price_level"]`. PE, PB and market
    cap of a cache-priced row are formed on the statements' share basis
    (data.statement_basis), counted into `unit_report["statement_basis"]`. Its share counts,
    EPS and dividends are first put on the split basis of the cached price
    (data.split_basis, research cache only), counted into `unit_report["split_basis"]`.
    Returns the post-fill pe_ratio coverage fraction.

    Unit contract (data.valuation_units): PE/PB are reconstructed only when the
    statement rows behind them are in the listing currency; otherwise the cell stays
    missing (no FX or ADR share-basis data exists locally) and the reason is counted
    into `unit_report` ({"pe_ratio": {reason: n}, "pb_ratio": {...}}) and the log.
    Broker-sourced cells already present are never touched by fill_missing_only.

    Historical by purpose: the default cache uses the research availability policy
    (data.filing_availability), so a statement is not read before it could be public.
    """
    if "symbol" not in df.columns or df.empty:
        return 0.0

    cache = cache if cache is not None else FundamentalsCache(AVAILABILITY_RESEARCH)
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
    units: dict[str, dict[str, int]] = {
        col: dict.fromkeys(UNIT_REASONS.values(), 0) for col in ("pe_ratio", "pb_ratio")
    }
    levels = dict.fromkeys(LEVEL_REASONS.values(), 0)
    bases = dict.fromkeys(STATEMENT_BASIS_REASONS.values(), 0)
    splits = dict.fromkeys(SPLIT_REASONS.values(), 0)
    for i in df.index:
        sym = df.at[i, "symbol"]
        sym = "" if pd.isna(sym) else str(sym)
        if pd.notna(px_frame.at[i]) and px_frame.at[i] > 0:
            price = float(px_frame.at[i])
            to_statement = 1.0
            cached = False
        else:
            price, level_basis = cache.level_close_asof(sym, iso)
            if np.isfinite(cache.close_asof(sym, iso)):
                levels[LEVEL_REASONS[level_basis]] += 1
            to_statement, why = cache.statement_basis_asof(sym, iso, level_basis)
            if np.isfinite(price):
                bases[STATEMENT_BASIS_REASONS[why]] += 1
            cached = True
        pe = pb = mcap = dy = np.nan
        if np.isfinite(price) and price > 0:
            row = _timeline_row_asof(cache.timeline(sym), a_ts)
            if row is not None:
                ttm_eps, shares, why = split_basis_inputs(row, cached)
                if cached:
                    splits[SPLIT_REASONS[why]] += 1
                book = float(row["book"]) if pd.notna(row["book"]) else np.nan
                pe_unit = int(reasons_or_unknown(row.get("_pe_unit"), 1)[0])
                pb_unit = int(reasons_or_unknown(row.get("_pb_unit"), 1)[0])
                if np.isfinite(ttm_eps) and ttm_eps > 0:
                    units["pe_ratio"][UNIT_REASONS[pe_unit]] += 1
                    if pe_unit == UNIT_OK:
                        pe = price * to_statement / ttm_eps
                if np.isfinite(shares) and shares > 0:
                    mcap = price * to_statement * shares
                    if np.isfinite(book) and book > 0:
                        units["pb_ratio"][UNIT_REASONS[pb_unit]] += 1
                        if pb_unit == UNIT_OK:
                            pb = mcap / book
            records = cache.dividends(sym)
            if records is not None:
                ex, amt = records
                a64 = np.datetime64(a_ts)
                fix = cache.dividend_correction(sym) if cached else None
                if fix is not None:
                    amt = amt * fix
                ttm_div = float(amt[(ex >= a64 - np.timedelta64(365, "D")) & (ex < a64)].sum())
                dy = 0.0 if ttm_div <= 0 else ttm_div / price  # unsettled split basis: NaN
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
    if unit_report is not None:
        unit_report.update(units)
        unit_report["price_level"] = levels
        unit_report["statement_basis"] = bases
        unit_report["split_basis"] = splits
    logger.info(
        "valuation_ratios: asof=%s pe coverage=%.1f%% (n=%d, fill_missing_only=%s) "
        "reconstructable units pe=%s pb=%s cache-priced rows by level basis=%s "
        "by statement share basis=%s by split basis=%s",
        iso,
        coverage * 100,
        len(df),
        fill_missing_only,
        units["pe_ratio"],
        units["pb_ratio"],
        levels,
        bases,
        splits,
    )
    return coverage
