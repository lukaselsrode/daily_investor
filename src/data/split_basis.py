"""data/split_basis.py — are old share counts and dividends on the split basis of the price? (D15)

The cached close is adjusted for every split. The vendor usually restates old statements
and `adjDividend` too, but not always: some quarters keep the share count and EPS as filed,
and some dividend rows keep their amount unadjusted. PE, PB, market cap or the dividend
yield are then off by the whole split factor. Two independent repairs, research only:

STATEMENTS, per fiscal quarter. K = factor that puts the quarter's share count on the
price's basis (shares x K, EPS / K). The newest quarter on file is taken as K = 1 and the
count is followed backwards. The count is the diluted one; a jump the basic count does not
make too is never a split (units or convertibles counted in some quarters only) and changes
nothing. Otherwise a jump of more than JUMP between neighbouring quarters is
  a split restated on one side only    the dividend file records a plain split of that size,
                                       later than the older quarter (or several in a row, ALL
                                       later, by their product). K changes by the
                                       RECORDED size, never by the measured jump. REPAIRED.
  a return                             an opposite jump of the recorded size, or of an
                                       unsettled one: back on the basis before it.
  unsettled, K = NaN                   * a drop to 1/n with steady equity and no recorded
                                         split: looks like a reverse split, but nothing on
                                         file gives its size (every non-payer);
                                       * a count that leaves and comes back within
                                         SPIKE_QUARTERS (a broken row);
                                       * a recorded split and a jump that does not fit it,
                                         or a jump across missing quarters. A jump of the
                                         INVERSE size hides every quarter before the split:
                                         nothing tells which side is right.
                                       It ends where the count is back at its settled level.
                                       Ratios unavailable. CONTAINED.
  anything else                        an issue, a merger, a buyback: K unchanged. A RISE
                                       without a recorded split is always read this way:
                                       locally it cannot be told from a forward split.

DIVIDENDS, per group of ex-dates with the same recorded factor F = dividend / adjDividend.
Cash dividends paid / shares (on the basis above) is measured against `adjDividend`. A
group that is off by a plain split ratio recorded in the file, relative to the quarters after
the last split, was not adjusted like the rest (unless the same comparison over whole years
shows no gap: some rows spread a half-year's cash evenly over two quarters):
  corrected F is the F of other rows before that split    amounts x that ratio. REPAIRED.
  no row before the split carries that F                  amount NaN, no yield. CONTAINED
                                       (an inverted record, or a spin-off of a plain size).
Rows BEFORE a step of F and its exact inverse carry the same F as the rows after the pair
(D21). If the rows between carry MORE adjustment, they alone were adjusted for the split and
those before never were; the other way round the rows before are fine. They are withheld when
the split is confirmed and the cash did not already correct them, by either
  a statement repair of the same ratio whose newest quarter lies between them and the split,
  or, for a split of 4:1 or more, adjDividend: the rows before differ from those between by
  over half the split, and those between agree with the rows after (a true pair leaves no gap).
Known limit: a real cut of that size at exactly the row where the record breaks looks the same.
A gap that is the same before and after (partnership units), or one that wanders (preferred
dividends), is not a split and is left.

Hindsight. Repairs and masks both read filings later than the cell, and the price check
(`price_took_it`) reads later closes. This is accepted for a unit check, and only for that:
  why it is needed   the fault itself is made later: the vendor divides the past price by a
                     later split and leaves the old count. On the cell's own date nothing on
                     file shows it, so a point-in-time mask would be empty and would keep the
                     wrong ratio, which carries the same later split.
  what enters        which quarters are on another unit, and for a repair the recorded ratio.
                     No return, later earnings or later price level becomes a cell value.
  what it does NOT   prove absence of leakage. That a cell is hidden says that a later filing
                     broke the count; reverse splits follow falling prices, so hidden cells are
                     not a random sample. A hidden cell scores as the existing neither-ratio
                     floor. Never use the reason as a feature or a filter, and report counts of
                     hidden cells with any result that compares the two arms.
Live scoring never comes here.
"""

from __future__ import annotations

from itertools import pairwise
from typing import NamedTuple

import numpy as np

from .statement_basis import is_split_ratio

# Share-count moves below this (log) are ordinary; the smallest plain split, 3:2, is 0.41.
JUMP = 0.30
# A jump equals a recorded split within this (log): the count also moves for other reasons.
JUMP_TOLERANCE = 0.10
# Equity may move this much (log) across a pure restatement.
STEADY_EQUITY = 0.35
# An unrecorded drop must at least halve the count (less the tolerance) ...
MIN_DROP = float(np.log(2.0)) - JUMP_TOLERANCE
# ... and sit this close to 1/n.
PLAIN_TOLERANCE = 0.03
SPIKE_QUARTERS = 3
SPIKE_RETURN = 0.22
# One session moving by this share of the jump: the price itself was not adjusted.
_PRICE_BAND = 0.3
# Neighbouring period ends further apart than this have a missing quarter between them.
_GAP_DAYS = 200
# Dividend evidence, as in data.statement_basis.
MATCH_TOLERANCE = 0.05
MIN_QUARTERS = 3
# Two recorded factors are the same within this (log).
F_TOLERANCE = 0.02
# A recorded split of at least this size (log) shows in the dividends themselves.
LARGE_SPLIT = float(np.log(4.0)) - F_TOLERANCE
NEAR_ROWS = 4
AFTER = np.iinfo(int).max  # label of the ex-dates after the last plain split

SPLIT_OK = 0
SPLIT_REPAIRED = 1
SPLIT_UNRECORDED_DROP = 2
SPLIT_SPIKE = 3
SPLIT_MISFIT = 4
SPLIT_REASONS = {
    SPLIT_OK: "consistent",
    SPLIT_REPAIRED: "split_repaired",
    SPLIT_UNRECORDED_DROP: "unrecorded_reverse_split",
    SPLIT_SPIKE: "share_count_spike",
    SPLIT_MISFIT: "jump_does_not_fit_split",
}


def growth_on_split_basis(shares, prev, k, k_prev):
    """-(change in the share count over a year), both counts on the price's split basis (D19b).

    Across an unsettled quarter (K = NaN) a change larger than JUMP may be a split and gives
    no figure. A smaller one cannot be one: both counts are on the same basis, whichever.
    """
    prev = prev.where(prev > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        plain = (np.log(shares / prev).abs() <= JUMP) & (k.isna() | k_prev.isna())
    now, then = (shares * k).where(~plain, shares), (prev * k_prev).where(~plain, prev)
    return -(now - then) / then


class RecordedSplits(NamedTuple):
    """Plain split steps of F: the event lies after `last_ex` and on or before `next_ex`."""

    last_ex: np.ndarray  # datetime64[D]
    next_ex: np.ndarray
    ratio: np.ndarray


def recorded_splits(ex_dates: np.ndarray, factor: np.ndarray) -> RecordedSplits:
    ex = np.asarray(ex_dates, dtype="datetime64[D]")
    factor = np.asarray(factor, dtype=float)
    step = factor / np.append(factor[1:], 1.0) if len(factor) else factor
    at = [i for i, k in enumerate(step) if abs(np.log(k)) > JUMP and is_split_ratio(float(k))]
    following = np.append(ex[1:], np.datetime64("9999-01-01", "D")) if len(ex) else ex
    return RecordedSplits(ex[at], following[at], step[at])


def _runs(splits: RecordedSplits) -> list[tuple]:
    """(last_ex and next_ex of the first member, next_ex of the last, ratio) of every recorded
    split and of every product of neighbours."""
    n = len(splits.ratio)
    return [
        (
            splits.last_ex[i],
            splits.next_ex[i],
            splits.next_ex[j],
            float(np.prod(splits.ratio[i : j + 1])),
        )
        for i in range(n)
        for j in range(i, n)
    ]


def _near_one_over_n(drop: float) -> bool:
    n = float(np.exp(-drop))
    return n > 1 and abs(n - round(n)) / n <= PLAIN_TOLERANCE


def quarter_multipliers(
    ends: np.ndarray,
    shares: np.ndarray,
    basic: np.ndarray,
    equity: np.ndarray,
    splits: RecordedSplits,
    price_dates: np.ndarray,
    close: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """(K, SPLIT_* reason) per fiscal quarter, ascending by `ends`.

    shares: diluted count, the one EPS and market cap use. basic: the undiluted count; a
    split moves both. An unknown one does not object.
    """
    ends = np.asarray(ends, dtype="datetime64[D]")
    shares = np.asarray(shares, dtype=float)
    basic = np.asarray(basic, dtype=float)
    equity = np.asarray(equity, dtype=float)
    K = np.ones(len(ends))
    why = np.zeros(len(ends), dtype=np.int8)
    valid = np.flatnonzero(np.isfinite(shares) & (shares > 0))
    if len(valid) < 2:
        return K, why
    sessions = np.asarray(price_dates, dtype="datetime64[D]")[1:]
    close = np.asarray(close, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        moves = np.diff(np.log(np.where(close > 0, close, np.nan)))
        size = np.log(shares)
        undiluted = np.log(np.where(basic > 0, basic, np.nan))
        worth = np.log(np.where(equity > 0, equity, np.nan))

    def price_took_it(jump: float, start, stop) -> bool:
        m = moves[(sessions > start) & (sessions <= stop)]
        return bool((np.abs(m + jump) <= _PRICE_BAND * abs(jump)).any())

    def basic_agrees(move: float, old: int, new: int, jump: float) -> bool:
        """The undiluted count moved by `move` too, to within half of the jump at hand."""
        return not abs(undiluted[new] - undiluted[old] - move) > abs(jump) / 2

    runs = _runs(splits)
    k, state, owed = 1.0, SPLIT_OK, 0.0  # owed: jump (log) that would undo the last break
    settled = 0.0  # share count (log) on the basis before the last break
    skip_to = None  # oldest quarter of a spike, where the count is back
    for a in range(len(valid) - 2, -1, -1):
        old, new = valid[a], valid[a + 1]
        if skip_to is not None and a > skip_to:
            K[old], why[old] = np.nan, SPLIT_SPIKE
            continue
        if skip_to is not None:  # back where the count was before the spike
            skip_to = None
            K[old], why[old] = k, state
            continue
        jump = size[new] - size[old]
        if abs(jump) > JUMP:
            moved = worth[new] - worth[old]
            steady = not abs(moved) > STEADY_EQUITY  # unknown equity does not object
            # Every member of a product lies after the older quarter, not only its last one.
            open_runs = [u for u in runs if steady and ends[old] < u[1]]
            fits = [
                ratio
                for last, _, nxt, ratio in open_runs
                if abs(jump - np.log(ratio)) <= JUMP_TOLERANCE
                and abs(np.log(ratio)) > JUMP
                and not price_took_it(jump, last, nxt)
            ]
            inverse = [
                nxt for *_, nxt, ratio in open_runs if abs(jump + np.log(ratio)) <= JUMP_TOLERANCE
            ]
            back = [
                b
                for b in range(a - 1, max(a - 1 - SPIKE_QUARTERS, -1), -1)
                if abs(size[valid[b]] - size[new]) <= SPIKE_RETURN
                and basic_agrees(0.0, valid[b], new, jump)
            ]
            gap = (ends[new] - ends[old]) / np.timedelta64(1, "D") > _GAP_DAYS
            recorded = bool((splits.next_ex > ends[old]).any())
            if state == SPLIT_OK:
                settled = size[new]
            if state != SPLIT_OK and (
                (owed and abs(jump - owed) <= 2 * JUMP_TOLERANCE)
                or abs(size[old] - settled) <= JUMP_TOLERANCE
            ):
                k, state, owed = 1.0, SPLIT_OK, 0.0
            elif not basic_agrees(jump, old, new, jump):
                pass  # units or convertibles counted in some quarters only: no split
            elif fits and state == SPLIT_OK:
                k, state, owed = k * fits[0], SPLIT_REPAIRED, -jump
            elif back and abs(jump) > MIN_DROP:
                # Broken rows between two equal counts; the basis itself did not change.
                skip_to = back[0]
                K[old], why[old] = np.nan, SPLIT_SPIKE
                continue
            elif inverse and state == SPLIT_OK:
                before = ends < max(inverse)
                K[before], why[before] = np.nan, SPLIT_MISFIT
                break
            elif state in (SPLIT_UNRECORDED_DROP, SPLIT_MISFIT):
                pass
            elif state == SPLIT_REPAIRED:
                k, state, owed = np.nan, SPLIT_MISFIT, 0.0
            elif recorded and (gap or (-jump >= MIN_DROP and not moved < jump / 2)):
                k, state, owed = np.nan, SPLIT_MISFIT, -jump
            elif (
                -jump >= MIN_DROP
                and abs(moved) <= STEADY_EQUITY
                and _near_one_over_n(jump)
                and not price_took_it(jump, ends[old], ends[new] + np.timedelta64(200, "D"))
            ):
                k, state, owed = np.nan, SPLIT_UNRECORDED_DROP, -jump
        K[old], why[old] = k, state
    return K, why


def dividend_corrections(
    factor: np.ndarray,
    last_split: int,
    splits: RecordedSplits,
    quarter_rows: list[np.ndarray],
    evidence: np.ndarray,
    year_rows: list[np.ndarray],
    year_evidence: np.ndarray,
) -> np.ndarray:
    """Factor per ex-date onto the price's split basis (1.0 = leave, NaN = unsettled).

    factor: F per ex-date. last_split: index of the last ex-date before the last plain
    split. quarter_rows / evidence: per fiscal quarter, the ex-dates paid in it and cash
    paid per share (split basis) / adjDividend. year_rows / year_evidence: the same over
    trailing years. Some rows spread a half-year's cash evenly over two quarters, so a quarter
    can show a gap that is not there: where the years show none, the group is left.
    """
    factor = np.asarray(factor, dtype=float)
    out = np.ones(len(factor))
    if not len(splits.ratio):
        return out
    # Ex-dates with the same F (1%) share one adjustment, wherever they lie before the split.
    label = np.round(np.log(factor) / 0.01).astype(int)
    label[last_split + 1 :] = AFTER

    def by_group(all_rows, ratios) -> dict[int, list[float]]:
        seen: dict[int, list[float]] = {}
        for rows, a in zip(all_rows, ratios, strict=True):
            groups = {int(label[r]) for r in rows}
            if len(groups) == 1 and np.isfinite(a) and a > 0:
                seen.setdefault(groups.pop(), []).append(float(np.log(a)))
        return seen

    def settled(seen: dict[int, list[float]]) -> dict[int, float]:
        return {
            g: float(np.median(v))
            for g, v in seen.items()
            if len(v) >= MIN_QUARTERS and np.median(np.abs(v - np.median(v))) <= MATCH_TOLERANCE
        }

    seen = by_group(quarter_rows, evidence)
    level, years = settled(seen), settled(by_group(year_rows, year_evidence))
    if len(seen.pop(AFTER, [])) >= MIN_QUARTERS and AFTER not in level:
        return out  # dividends after the last split do not follow the cash paid either
    usual = level.pop(AFTER, 0.0)
    before = np.log(factor[: last_split + 1])
    sizes = [c for *_, r in _runs(splits) if abs(np.log(r)) > JUMP for c in (r, 1.0 / r)]
    if not sizes:
        return out
    for group, value in level.items():
        off = value - usual
        fit = min(sizes, key=lambda c: abs(off - np.log(c)))
        if abs(off - np.log(fit)) > MATCH_TOLERANCE:
            continue
        if group in years:
            over_years = years[group] - years.get(AFTER, 0.0)
            if abs(over_years) < abs(over_years - np.log(fit)):
                continue
        mine = label == group
        corrected = np.log(factor[mine][0] / fit)
        known = (np.abs(before - corrected) <= F_TOLERANCE).any()
        out[mine] = fit if known else np.nan
    return out


def never_split(
    factor: np.ndarray,
    amount: np.ndarray,
    splits: RecordedSplits,
    ex_dates: np.ndarray,
    repaired: dict[float, np.datetime64],
) -> list[tuple[int, int]]:
    """[first, last] ex-date index of each stretch whose adjDividend never got a later split.

    factor / amount: F and adjDividend per ex-date. repaired: each ratio by which share
    counts were put right (quarter_multipliers) and the newest quarter that needed it; it
    belongs to this split only when that quarter lies between the stretch and the split.
    """
    log_f = np.log(np.append(np.asarray(factor, dtype=float), 1.0))  # no row: nothing later
    size_of = np.log(np.asarray(amount, dtype=float))
    ex = np.asarray(ex_dates, dtype="datetime64[D]")
    steps = np.searchsorted(ex, splits.last_ex)
    out = []
    for (old, back), split_by in zip(pairwise(steps), splits.next_ex[1:], strict=True):
        split = float(log_f[back] - log_f[back + 1])
        if abs(log_f[old] - log_f[back + 1]) > F_TOLERANCE:
            continue  # the rows before are not on the basis of the rows after the split
        if abs(log_f[old]) >= abs(log_f[old + 1]):
            continue  # the rows before carry the split, those between lack it
        first = int(old)
        while first > 0 and abs(log_f[first - 1] - log_f[old]) < abs(split) / 2:
            first -= 1
        confirmed = any(
            abs(np.log(ratio) - split) <= F_TOLERANCE and ex[old] <= newest < split_by
            for ratio, newest in repaired.items()
        )
        after = size_of[back + 1 : back + 1 + NEAR_ROWS]
        if not confirmed and abs(split) >= LARGE_SPLIT and len(after):
            between = float(np.median(size_of[old + 1 : back + 1]))
            before = float(np.median(size_of[max(first, old + 1 - NEAR_ROWS) : old + 1]))
            gap, same = before - between, between - float(np.median(after))
            confirmed = gap / split > 0.5 and abs(same / split) < 0.5
        if confirmed:
            out.append((first, int(old)))
    return out


def split_counts(reason: np.ndarray, present: np.ndarray) -> dict[str, int]:
    """Cells by reason among `present` cells."""
    reason = np.asarray(reason)
    return {n: int((present & (reason == c)).sum()) for c, n in SPLIT_REASONS.items()}
