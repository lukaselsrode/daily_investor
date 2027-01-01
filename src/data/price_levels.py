"""data/price_levels.py — the price-basis contract for research valuation levels (D06).

The price cache (data/fmp_cache_adj/prices) holds ONE close per day: the vendor's
split-AND-dividend-adjusted close. There is no as-traded column.

  RETURNS, momentum, fills, marks            use the cached close as is. It is a
                                              total-return series, and the simulator
                                              has no dividend cash flow, so this is the
                                              only way dividends reach simulated P&L.
  LEVELS (price ÷ EPS, price × shares ÷ book,  use the LEVEL close: split-adjusted,
  dividends ÷ price, price × shares)          dividend-UNadjusted ("as traded, on
                                              today's split basis"), because EPS, book,
                                              share counts and `adjDividend` carry a
                                              split restatement but no dividend
                                              adjustment. Dividing them by the cached
                                              close makes every past payer look cheaper
                                              and higher-yielding than it was, by an
                                              amount that depends on dividends paid
                                              AFTER the date.

Vendor adjustment (inferred, standard back-adjustment): at each ex-date k every bar
before it is multiplied by (1 − D_k / as-traded close of the session before ex_k). With
H = as-traded ÷ cached close this is ADDITIVE:

    H just before ex_k  =  H from ex_k on  +  D_k / cached close of the session before ex_k

so H is a step function of the date that only moves on ex-dates. Its absolute height
cannot be taken from the end of the series: the cache is topped up in place and its body
keeps the adjustment basis of an unknown earlier fetch date. The height is read from the
vendor's own dividend records instead: each carries `yield` = trailing dividends ÷
as-traded close on the ex-date, i.e. one direct observation ("anchor") of the as-traded
close per ex-date. Anchors are carried between ex-dates with the additive rule, and a
step is grounded only when at least MIN_AGREEING_ANCHORS of them agree.

Per (symbol, date) the level basis is one of:

  no_dividends     no cash dividend anywhere in the file: the cached close IS the level
                   close; multiplier exactly 1.0.
  past_anchors     grounded by anchors at ex-dates ON OR BEFORE the date only. Removing
                   every later dividend row and price bar leaves the multiplier unchanged.
  later_anchors    too few agreeing anchors yet (a name before or early in its dividend
                   history); grounded by the next anchors. Later rows are used ONLY to
                   divide out an adjustment the vendor applied retroactively; the result
                   estimates a past fact. Counted separately.
  end_anchor       no agreeing anchors, but the name stopped paying: no ex-date in the
                   file for at least STOPPED_PAYER_DAYS of cached bars after its last one,
                   so from there on the cached close is the as-traded close, and earlier
                   steps follow from the additive rule. Uses the absence of later rows.
  ungrounded       a payer whose anchors are missing or disagree. NOT guessed: PE, PB,
                   market cap and dividend yield are unavailable for the cell (the cached
                   close would understate the first three and overstate the last).

Live scoring never comes here: it takes PE/PB/yield from the broker.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

LEVEL_NO_DIVIDENDS = 0
LEVEL_PAST_ANCHORS = 1
LEVEL_LATER_ANCHORS = 2
LEVEL_END_ANCHOR = 3
LEVEL_UNGROUNDED = 4

LEVEL_REASONS = {
    LEVEL_NO_DIVIDENDS: "no_dividends",
    LEVEL_PAST_ANCHORS: "past_anchors",
    LEVEL_LATER_ANCHORS: "later_anchors",
    LEVEL_END_ANCHOR: "end_anchor",
    LEVEL_UNGROUNDED: "ungrounded_dividend_basis",
}

# What a caller-supplied price is. Scalar helpers default to the cached close, because
# that is the only close a local caller can hold; a broker quote is already a level.
PRICE_CACHED_CLOSE = "cached_close"
PRICE_AS_TRADED = "as_traded"

# A step is grounded when this many anchors, among the ANCHOR_WINDOW nearest on one side,
# agree within ANCHOR_TOLERANCE once carried to the step with the additive rule.
MIN_AGREEING_ANCHORS = 3
ANCHOR_WINDOW = 8
ANCHOR_TOLERANCE = 0.01

# Longer than any regular cadence (annual payers included): a name with this many days
# of cached bars after its last ex-date, and no later ex-date on file, has stopped paying.
STOPPED_PAYER_DAYS = 400

# The vendor's `yield` sums the trailing year of payments ending at the ex-date, and
# leaves out the payment one year earlier. Fitted on the cache (training dates): a
# 330-day window reproduces consecutive anchors within 0.1% for 87% of quarterly rows;
# monthly payers need the twelfth payment (~335 days back), hence the longer window.
_TRAILING_DAYS = 330
_TRAILING_DAYS_MONTHLY = 350
_MONTHLY_MAX_GAP_DAYS = 45
_CADENCE_LOOKBACK = 6


class LevelSeries(NamedTuple):
    """Step function of the date. Step 0 runs up to the first ex-date; step k+1 starts at ex[k]."""

    ex: np.ndarray  # datetime64[D], ascending ex-dates that moved the cached series
    multiplier: np.ndarray  # len(ex) + 1; NaN where ungrounded
    basis: np.ndarray  # len(ex) + 1, int8 LEVEL_* codes


NO_DIVIDENDS = LevelSeries(
    np.array([], dtype="datetime64[D]"), np.ones(1), np.array([LEVEL_NO_DIVIDENDS], dtype=np.int8)
)
UNGROUNDED = LevelSeries(
    np.array([], dtype="datetime64[D]"),
    np.array([np.nan]),
    np.array([LEVEL_UNGROUNDED], dtype=np.int8),
)


def _consensus(candidates: np.ndarray) -> float:
    """Median of the largest group of candidates agreeing within the tolerance, or NaN."""
    c = candidates[np.isfinite(candidates)]
    if len(c) < MIN_AGREEING_ANCHORS:
        return np.nan
    near = np.abs(c[:, None] / c[None, :] - 1.0) <= ANCHOR_TOLERANCE
    best = int(np.argmax(near.sum(axis=1)))
    group = c[near[best]]
    if len(group) < MIN_AGREEING_ANCHORS:
        return np.nan
    value = float(np.median(group))
    # As-traded >= cached always (the adjustment only ever lowers past bars). A group
    # below that is a consistently mis-windowed yield, not a price.
    if value < 1.0 - ANCHOR_TOLERANCE:
        return np.nan
    return max(value, 1.0)


def level_series(
    price_dates: np.ndarray,
    close: np.ndarray,
    ex_dates: np.ndarray,
    amounts: np.ndarray,
    yields_pct: np.ndarray,
) -> LevelSeries:
    """Level multiplier (as-traded ÷ cached close) as a step function of the date.

    price_dates / close: the symbol's cached sessions (ascending) and adjusted closes.
    ex_dates / amounts / yields_pct: one entry per ex-date (ascending, amounts summed per
    date, split-adjusted), with the vendor's `yield` in percent (NaN when absent).
    """
    price_dates = np.asarray(price_dates, dtype="datetime64[D]")
    close = np.asarray(close, dtype=float)
    ex_all = np.asarray(ex_dates, dtype="datetime64[D]")
    amt_all = np.asarray(amounts, dtype=float)
    yld_all = np.asarray(yields_pct, dtype=float)
    paid = np.isfinite(amt_all) & (amt_all > 0)
    if not paid.any():
        return NO_DIVIDENDS
    if len(price_dates) == 0:
        return UNGROUNDED

    # Trailing-year dividends at every ex-date, on the full dividend history.
    days = ex_all.astype("int64")
    cum = np.concatenate([[0.0], np.cumsum(np.where(paid, amt_all, 0.0))])
    upto = np.arange(1, len(ex_all) + 1)
    gaps = np.diff(days, prepend=days[0] - 10_000).astype(float)
    monthly = np.zeros(len(ex_all), dtype=bool)
    for i in range(1, len(ex_all)):
        recent = gaps[max(1, i - _CADENCE_LOOKBACK + 1) : i + 1]
        monthly[i] = float(np.median(recent)) <= _MONTHLY_MAX_GAP_DAYS
    window = np.where(monthly, _TRAILING_DAYS_MONTHLY, _TRAILING_DAYS)
    trailing = cum[upto] - cum[np.searchsorted(days, days - window, side="right")]

    # Only ex-dates with a cached session before AND on/after them moved a cached bar.
    pos = np.searchsorted(price_dates, ex_all, side="left")
    inside = paid & (pos > 0) & (pos < len(price_dates))
    if not inside.any():
        # Every payment predates the first bar or follows the last one: no cached bar moved.
        return NO_DIVIDENDS
    ex = ex_all[inside]
    pos = pos[inside]
    prev_close = close[pos - 1]
    ex_close = close[pos]
    with np.errstate(divide="ignore", invalid="ignore"):
        step = np.where(prev_close > 0, amt_all[inside] / prev_close, np.nan)
        traded = np.where(yld_all[inside] > 0, trailing[inside] / (yld_all[inside] / 100.0), np.nan)
        anchor = np.where(ex_close > 0, traded / ex_close, np.nan)
    if not np.isfinite(step).all():
        return LevelSeries(
            ex, np.full(len(ex) + 1, np.nan), np.full(len(ex) + 1, LEVEL_UNGROUNDED, dtype=np.int8)
        )
    cum_step = np.cumsum(step)
    # `height[j]` is constant along a coherent series: anchor j carried back to step 0.
    height = anchor + cum_step

    n = len(ex)
    stopped = (
        not (paid & (ex_all > ex[-1])).any()
        and (price_dates[-1] - ex[-1]).astype(int) >= STOPPED_PAYER_DAYS
    )
    multiplier = np.full(n + 1, np.nan)
    basis = np.full(n + 1, LEVEL_UNGROUNDED, dtype=np.int8)
    for seg in range(n + 1):
        # step `seg` starts at ex[seg - 1]; cum_step up to and including that ex-date
        carried = cum_step[seg - 1] if seg else 0.0
        past = height[max(0, seg - ANCHOR_WINDOW) : seg] - carried
        value = _consensus(past)
        if np.isfinite(value):
            multiplier[seg], basis[seg] = value, LEVEL_PAST_ANCHORS
            continue
        value = _consensus(height[seg : seg + ANCHOR_WINDOW] - carried)
        if np.isfinite(value):
            multiplier[seg], basis[seg] = value, LEVEL_LATER_ANCHORS
        elif stopped:
            multiplier[seg], basis[seg] = 1.0 + (cum_step[-1] - carried), LEVEL_END_ANCHOR
    return LevelSeries(ex, multiplier, basis)


def level_asof(series: LevelSeries | None, dates: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(multiplier, basis) for cached closes dated `dates` (an ex-date belongs to its own step)."""
    dates = np.asarray(dates, dtype="datetime64[D]")
    if series is None:
        return np.full(dates.shape, np.nan), np.full(dates.shape, LEVEL_UNGROUNDED, dtype=np.int8)
    seg = np.searchsorted(series.ex, dates, side="right")
    return series.multiplier[seg], series.basis[seg]


def check_price_basis(price_basis: str) -> str:
    if price_basis not in (PRICE_CACHED_CLOSE, PRICE_AS_TRADED):
        raise ValueError(f"unknown price basis: {price_basis!r}")
    return price_basis


def level_counts(basis: np.ndarray, present: np.ndarray) -> dict[str, int]:
    """Cells by level basis among `present` cells."""
    basis = np.asarray(basis)
    return {name: int((present & (basis == code)).sum()) for code, name in LEVEL_REASONS.items()}
