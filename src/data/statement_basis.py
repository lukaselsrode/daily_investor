"""data/statement_basis.py — is a past price on the same share basis as the statements? (D13)

The vendor puts every share event into adjusted prices AND adjusted dividends: splits,
stock dividends and spin-offs. It restates old statements (share count, EPS) for splits,
but usually NOT for a spin-off: a company does not change its share count when it spins
off a unit. Before such an event the cached close is divided by a factor the per-share
statement figures do not carry, so PE, PB and market cap come out too low by that factor.

Everything needed to see this is in the cache. Each dividend row has the amount as paid
(`dividend`) and as adjusted (`adjDividend`):

    F(ex) = dividend / adjDividend = share factor still to come after that ex-date.

A step of F between two consecutive ex-dates is an event; its size k is the vendor's own
number, never an assumption. Which basis the statements are on is MEASURED, per fiscal
quarter, as

    a = (cash dividends paid / weighted shares) / sum of adjDividend paid in the quarter:

a ~ 1 when the count was restated, a ~ F when it is as filed. With M = the part of F the
statements do not carry, `level close x M` is the price on the statements' share basis.

Result per (symbol, date):
  consistent      no material event ahead, or the statements carry it. M = 1 exactly.
  as_filed        measured: statements are as filed. M = the recorded factor. REPAIRED.
  date_unknown    an as-filed event lies between two ex-dates and the date falls in
                  between: either side of the event is possible. Ratios unavailable.
  undetermined    an event with an odd factor and no usable evidence, evidence that matches
                  neither basis, or a one-day move of the cached close that says the price
                  does not carry the factor. Ratios unavailable.
  assumed_split   a plain split ratio (n:1, n:2 or inverse). The vendor restates statements
                  for these, and where `a` disagrees the fault is often in adjDividend
                  itself (a split applied twice or not at all), so `a` is NOT used:
                  M unchanged, counted, not verified.
  stale_record    an undetermined event, more than STALE_RECORD_DAYS after the last ex-date
                  before it. Nothing ties it to this date: the same blind spot as a
                  non-payer. M unchanged, counted, not verified.
  small_event     an undetermined event below MASK_STEP: hiding the ratio would cost more
                  than the error. M unchanged, counted, not verified. Only when the evidence
                  does not say otherwise: F is a NET factor, so a reverse split and a spin-off
                  between the same two ex-dates can cancel to a small step while the
                  statements carry one of them and not the other. Evidence further than
                  MASK_STEP from every basis makes the event undetermined, whatever its size.
                  Steps of 1% to 5% are looked at for this case only (_hidden_events).
  not_testable    the filer does not report in the listing currency, so dividends paid
                  cannot be compared with USD amounts. PE and PB are already unavailable
                  (data.valuation_units); M unchanged, counted.

`a` compares the statements with adjDividend, so M applies to a price on adjDividend's
basis. The level close is on it by construction when it was grounded on dividend anchors
(data.price_levels: past_anchors, later_anchors). On any other level basis an as-filed
cell is not repaired but made unavailable (`price_not_anchored`).

Hindsight, stated once: F on a past row was rewritten by the vendor AFTER the event, like
the price it describes. Both later facts cancel (price/k x k), so a repaired cell is the
price that traded that day. Masking is different: it happens only because an event came
later, so `date_unknown` and `undetermined` cells carry that (counted) knowledge.

NOT covered: a spin-off by a company with no cash dividend on record around it leaves no
trace in the cache. That needs a dated corporate-action file or unadjusted closes.
The dividend yield needs no correction: adjDividend and the price carry the same factor.
Live scoring never comes here.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .price_levels import LEVEL_LATER_ANCHORS, LEVEL_PAST_ANCHORS

BASIS_CONSISTENT = 0
BASIS_AS_FILED = 1
BASIS_DATE_UNKNOWN = 2
BASIS_UNDETERMINED = 3
BASIS_ASSUMED_SPLIT = 4
BASIS_NOT_TESTABLE = 5
BASIS_STALE_RECORD = 6
BASIS_PRICE_NOT_ANCHORED = 7
BASIS_SMALL_EVENT = 8

STATEMENT_BASIS_REASONS = {
    BASIS_CONSISTENT: "consistent",
    BASIS_AS_FILED: "as_filed_repaired",
    BASIS_DATE_UNKNOWN: "event_date_unknown",
    BASIS_UNDETERMINED: "undetermined",
    BASIS_ASSUMED_SPLIT: "assumed_restated_split",
    BASIS_NOT_TESTABLE: "not_testable_currency",
    BASIS_STALE_RECORD: "stale_dividend_record",
    BASIS_PRICE_NOT_ANCHORED: "price_not_anchored",
    BASIS_SMALL_EVENT: "small_event_unverified",
}

# Events smaller than this (log scale) are within the noise of the dividend evidence.
MIN_STEP = 0.05
# Below MIN_STEP a step is an event only if the statements show one; below this, rounding.
NET_STEP = 0.01
# An undetermined event hides the ratios only from this size on.
MASK_STEP = 0.10
# Evidence must match a hypothesis this closely, and be this many times closer to it than
# to the rival one.
MATCH_TOLERANCE = 0.05
MATCH_MARGIN = 3.0
MIN_QUARTERS = 3
MAX_QUARTERS = 8
# Two hypotheses closer than this are the same hypothesis.
_SAME = 0.02
_SPLIT_TOLERANCE = 0.005
# Only a split can cancel a spin-off to under MIN_STEP, and the smallest plain one is 3:2. So
# the spin-off it hides moves the evidence at least this far (log 1.5, less both tolerances).
HIDDEN_GAP = 0.30
# A session move within this share of the event's size marks a price without the factor.
_JUMP_BAND = 0.3
# Longer than any regular payment cadence (same length as price_levels.STOPPED_PAYER_DAYS).
STALE_RECORD_DAYS = 400


class BasisSeries(NamedTuple):
    """Step function of the date: entry i holds from edges[i - 1] (inclusive) to edges[i]."""

    edges: np.ndarray  # datetime64[D], ascending
    multiplier: np.ndarray  # len(edges) + 1; NaN where the ratios are unavailable
    reason: np.ndarray  # len(edges) + 1, int8 BASIS_* codes


CONSISTENT = BasisSeries(
    np.array([], dtype="datetime64[D]"), np.ones(1), np.array([BASIS_CONSISTENT], dtype=np.int8)
)


def is_split_ratio(k: float) -> bool:
    """n:1 or n:2 (or the inverse), within the rounding of the recorded amounts."""
    return any(
        abs(2 * r - round(2 * r)) / (2 * r) <= _SPLIT_TOLERANCE for r in (k, 1.0 / k) if r > 1
    )


def _pick(evidence: float, candidates: list[float]) -> float | None:
    """The one candidate the evidence matches and clearly prefers, or None."""
    distinct: list[float] = []
    for c in candidates:
        if all(abs(np.log(c / seen)) > _SAME for seen in distinct):
            distinct.append(c)
    err = sorted((abs(float(np.log(evidence / c))), c) for c in distinct)
    if err[0][0] > MATCH_TOLERANCE:
        return None
    if len(err) > 1 and err[1][0] < MATCH_MARGIN * err[0][0]:
        return None
    return err[0][1]


def _contradicts(evidence: float, candidates: list[float], gap: float = MASK_STEP) -> bool:
    """Is the evidence further than `gap` from every basis the factors allow?"""
    return min(abs(float(np.log(evidence / c))) for c in candidates) > gap


def _price_jumps(moves: np.ndarray, k: float) -> bool:
    """Does any session move look like the event itself, i.e. is it missing from the price?"""
    return bool((np.abs(moves + np.log(k)) <= _JUMP_BAND * abs(np.log(k))).any())


def _ahead(factor: np.ndarray) -> np.ndarray:
    # After the last ex-date on file nothing is recorded; the end of the cache has F = 1.
    return np.append(factor[1:], 1.0)


def has_event(factor: np.ndarray) -> bool:
    """Is there a step of the factor worth reading the statements for?"""
    factor = np.asarray(factor, dtype=float)
    return len(factor) > 0 and bool((np.abs(np.log(factor / _ahead(factor))) > NET_STEP).any())


def _hidden_events(
    ex: np.ndarray, factor: np.ndarray, material: np.ndarray, ends: np.ndarray, a: np.ndarray
) -> list[int]:
    """Steps of 1% to 5% that hide a larger event: a split and a spin-off nearly cancel.

    The evidence before the step contradicts every basis, and the quarters after it do not
    show the same gap. An equal gap on both sides has a standing cause (preferred dividends,
    a second share class), not an event. Too few quarters after it: not ruled out, so kept.
    """
    ahead = _ahead(factor)
    step = np.abs(np.log(factor / ahead))
    found = []
    for i in np.flatnonzero((step > NET_STEP) & (step <= MIN_STEP)):
        earlier, following = material[material < i], material[material > i]
        since = ex[earlier[-1] + 1] if len(earlier) else np.datetime64("1900-01-01", "D")
        until = ex[following[0]] if len(following) else np.datetime64("9999-01-01", "D")
        before = a[(ends >= since) & (ends <= ex[i])][-MAX_QUARTERS:]
        after = a[(ends > ex[i]) & (ends <= until)][:MAX_QUARTERS]
        if len(before) < MIN_QUARTERS:
            continue
        gap = float(np.median(before))
        if not _contradicts(gap, [1.0, float(factor[i]), float(ahead[i])], HIDDEN_GAP):
            continue
        if len(after) >= MIN_QUARTERS and not _contradicts(gap, [float(np.median(after))]):
            continue
        found.append(int(i))
    return found


def basis_series(
    ex_dates: np.ndarray,
    factor: np.ndarray,
    quarter_ends: np.ndarray,
    evidence: np.ndarray,
    testable: bool,
    price_dates: np.ndarray,
    close: np.ndarray,
) -> BasisSeries:
    """Multiplier from the split-adjusted level close to the statements' share basis.

    ex_dates / factor: F per ex-date, ascending. quarter_ends / evidence: `a` per fiscal
    quarter (NaN when it cannot be formed). testable: statements are in the listing currency.
    price_dates / close: the cached sessions, read only between the two ex-dates of an event.
    """
    ex = np.asarray(ex_dates, dtype="datetime64[D]")
    factor = np.asarray(factor, dtype=float)
    if not has_event(factor):
        return CONSISTENT
    ahead = _ahead(factor)
    events = np.flatnonzero(np.abs(np.log(factor / ahead)) > MIN_STEP)
    ends = np.asarray(quarter_ends, dtype="datetime64[D]")
    evidence = np.asarray(evidence, dtype=float)
    usable = np.isfinite(evidence) & (evidence > 0)
    if testable:
        hidden = _hidden_events(ex, factor, events, ends[usable], evidence[usable])
        events = np.sort(np.append(events, hidden)).astype(int)
    if not len(events):
        return CONSISTENT

    sessions = np.asarray(price_dates, dtype="datetime64[D]")
    close = np.asarray(close, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        moves = np.diff(np.log(np.where(close > 0, close, np.nan)))

    edges: list = []
    mult: list[float] = [1.0]
    why: list[int] = [BASIS_CONSISTENT]
    later, later_why = 1.0, BASIS_CONSISTENT  # basis after the event being looked at
    for n in range(len(events) - 1, -1, -1):
        i = events[n]
        k = factor[i] / ahead[i]
        start = ex[events[n - 1] + 1] if n else np.datetime64("1900-01-01", "D")
        a = evidence[usable & (ends >= start) & (ends <= ex[i])][-MAX_QUARTERS:]
        until = ex[i + 1] if i + 1 < len(ex) else np.datetime64("9999-01-01", "D")
        inside = moves[(sessions[1:] > ex[i]) & (sessions[1:] <= until)]
        value, contradicted = None, False
        if testable and len(a) >= MIN_QUARTERS:
            carried = [later, later * k] if np.isfinite(later) else []
            bases = [*carried, 1.0, float(factor[i])]
            value = _pick(float(np.median(a)), bases)
            contradicted = _contradicts(float(np.median(a)), bases)
        # Statements measured as filed: the event is real for them whatever the price says.
        as_filed = value is not None and not is_split_ratio(k) and value != later
        if as_filed and _price_jumps(inside, k):
            value = None  # the price may lack the factor: no repair
        if not testable:
            value, reason = later, BASIS_NOT_TESTABLE
        elif is_split_ratio(k):
            # Past an undetermined later event the basis stays undetermined.
            value = later
            reason = BASIS_ASSUMED_SPLIT if np.isfinite(later) else BASIS_UNDETERMINED
        elif value is not None:
            reason = BASIS_CONSISTENT if value == 1.0 else BASIS_AS_FILED
        elif abs(np.log(k)) < MASK_STEP and np.isfinite(later) and not contradicted:
            value, reason, as_filed = later, BASIS_SMALL_EVENT, False
        else:
            value, reason = np.nan, BASIS_UNDETERMINED
        if np.isfinite(value) and np.isfinite(later) and abs(np.log(value / later)) <= 1e-9:
            between, between_why = value, later_why
        elif as_filed or (np.isfinite(value) and np.isfinite(later)):
            between, between_why = np.nan, BASIS_DATE_UNKNOWN
        else:
            between, between_why = np.nan, BASIS_UNDETERMINED
        if i + 1 < len(ex):
            edges.insert(0, ex[i + 1])
        else:  # open end: nothing on file after the event, so no date is known to follow it
            mult, why = [], []
        stale = ex[i] + np.timedelta64(STALE_RECORD_DAYS, "D")
        open_ended = i + 1 == len(ex) or stale < ex[i + 1]
        if between_why == BASIS_UNDETERMINED and np.isfinite(later) and open_ended:
            edges.insert(0, stale)
            mult.insert(0, later)
            why.insert(0, BASIS_STALE_RECORD)
        edges.insert(0, ex[i] + np.timedelta64(1, "D"))
        mult[:0] = [float(value), between]
        why[:0] = [reason, between_why]
        later, later_why = float(value), reason
    return BasisSeries(
        np.array(edges, dtype="datetime64[D]"), np.array(mult), np.array(why, dtype=np.int8)
    )


def basis_asof(
    series: BasisSeries, dates: np.ndarray, level_basis: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(multiplier, BASIS_* reason) for level closes dated `dates`.

    level_basis: LEVEL_* code of each close. A factor is applied only to a close that was
    grounded on dividend anchors, because only that one is on adjDividend's basis.
    """
    at = np.searchsorted(series.edges, np.asarray(dates, dtype="datetime64[D]"), side="right")
    mult, reason = series.multiplier[at], series.reason[at]
    loose = (reason == BASIS_AS_FILED) & ~np.isin(
        level_basis, (LEVEL_PAST_ANCHORS, LEVEL_LATER_ANCHORS)
    )
    return np.where(loose, np.nan, mult), np.where(loose, BASIS_PRICE_NOT_ANCHORED, reason)


def basis_counts(reason: np.ndarray, present: np.ndarray) -> dict[str, int]:
    """Cells by reason among `present` cells."""
    reason = np.asarray(reason)
    return {n: int((present & (reason == c)).sum()) for c, n in STATEMENT_BASIS_REASONS.items()}
