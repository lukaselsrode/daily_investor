"""data/filing_availability.py — when a cached statement row may be used by RESEARCH paths.

One contract for every historical / point-in-time consumer of the FMP statement cache:
the simulator panels (backtesting.pit_precompute via data.pit_fundamentals.panel_history),
the scalar helper (data.pit_fundamentals.fundamentals_asof) and the snapshot back-fill
(strategy.snapshots.rescore_snapshots). Those callers select it explicitly with
`FundamentalsCache(availability=AVAILABILITY_RESEARCH)`.

LIVE scoring does NOT use it. Live asks "what does the vendor have today": a row that
is in the cache has, by construction, already been published, so the vendor's
`filingDate` stamp is only an ordering key there and `AVAILABILITY_LIVE` (the default)
keeps it exactly as before.

Why research needs more than `filingDate`
-----------------------------------------
The cache was fetched in 2026 and holds one vintage per period. For 29.7% of the rows
with dates up to 2025-06-04 (86.9% of non-USD rows) the vendor has no filing record and
stamps `filingDate` with the fiscal period end itself, or a few days around it. Read
as a publication date that serves a statement on the day after the period closed,
weeks to months before the company could have reported it.

The rule (research only)
------------------------
    a0 = max(filingDate, date(acceptedDate))            # whichever exist
    credible  <=>  a0 exists and a0 - period_end >= MIN_CREDIBLE_LAG_DAYS
    credible      ->  availability = a0
    not credible  ->  availability = min(period_end + FLOOR, CAP)
    FLOOR = INTERIM_FLOOR_DAYS  for a Q1-Q3 row with quarterly-cadence evidence
            LONG_FLOOR_DAYS     for Q4 / FY rows, half-year filers, unknown cadence
    CAP   = the earliest credible availability of a LATER period of the same statement

Direction. Availability is never earlier than the vendor's `filingDate`; the rule only
delays (a floored date is at least MIN_CREDIBLE_LAG_DAYS past the period end, a
suspect stamp is less). A credible row whose `acceptedDate` is not later than its
`filingDate` keeps its date bit for bit, so a filer with only such rows has an
unchanged timeline.

Timing. Dates are calendar days. A row is usable at as-of date d iff availability < d
(strictly before, unchanged), which already covers an acceptance after the close on
the filing day. `acceptedDate` is the vendor's US-Eastern acceptance timestamp; only
its date is used. Placeholder timestamps (00:00:00, or 19:00/20:00 on the previous
day: midnight shifted by a timezone offset) give a date <= `filingDate` and are
neutralised by the max(). It is later than `filingDate` on 263 of 706,794 rows.

Cadence evidence. A half-year filer's first-half row is labelled Q2 by the vendor, so
the label alone cannot grant the short floor. A Q1-Q3 row gets it only when an earlier
period of the same statement, ending at most QUARTERLY_SPACING_MAX_DAYS before it, is
itself available no later than this row's own short-floor date. The evidence is
therefore always older than the date it unlocks: removing every row that is not yet
available at d never changes the availability of a row that is (prefix invariance).
A filer's cadence is not looked up from its whole, future-inclusive history.

Fiscal order. A floor is an assumption; a credible date on a later period is evidence.
A company does not report a quarter before the one preceding it, so once a later
period is credibly public the floored period is taken as public too (the CAP). Without
it a floored Q4 (period end + LONG_FLOOR_DAYS) would land after a next Q1 filed on a
real date, and the TTM would be summed over non-contiguous quarters for the weeks in
between. The capped row and its evidence become available on the same date, so the
cap is prefix-invariant as well.

Staleness. Freshness is judged on the AVAILABILITY date of the newest income period
(`_income_fd`), against the same `_MAX_FILING_AGE_DAYS` limit as before. The guard
detects a filer that stopped reporting by the gap since the last arrival; a floor
shifts every arrival of a placeholder filer by the same amount, so measuring from the
shifted date keeps the guard's slack the same as for a filer with real dates.
Consequence: a floored statement can be served until period end + floor + limit.

Where the constants come from. Measured on the 706,794 cached rows with every date
<= 2025-06-04; lag = filingDate - period end; credible rows are the 10-180 day lags.
The placeholder population is mostly foreign filers (58% of it reports in a non-USD
currency, 25% sits at half-year spacing), so each floor is the 95th percentile of the
credible lags of its WEAKEST comparable class, rounded up:

    MIN_CREDIBLE_LAG_DAYS 10   98.3% of the stamps below 10 days are exactly the period
                               end; real filings (rows with a real acceptance time) only
                               ramp up from ~16 days.
    INTERIM_FLOOR_DAYS    90   Q1-Q3 at quarterly spacing, non-USD reporters: p90 = 67,
                               p95 = 88; 60 days would cover 86.5%, 90 days 96.2%.
                               (USD reporters: p95 = 46.)
    LONG_FLOOR_DAYS      150   half-year / gapped rows: p95 = 138 (non-USD), 146 (USD);
                               120 days would cover 75-84%, 150 days 96%. Q4 at quarterly
                               spacing, non-USD: p95 = 124, 120 days covers 90.2% (the
                               20-F deadline, period end + 4 months, is day 120-121 and
                               is the mode), 150 days 99.1%.

LONG_FLOOR_DAYS must stay below INTERIM_FLOOR_DAYS + ~89 (one quarter): otherwise a
floored Q4 lands after the next floored Q1 and the TTM window is assembled from
non-contiguous quarters.

Not knowable from the cache: the true publication date of a placeholder row, and
whether a cached value was later restated. A dated earnings-release / 6-K calendar
would replace the floors with facts.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

AVAILABILITY_LIVE = "live"
AVAILABILITY_RESEARCH = "research"
AVAILABILITY_POLICIES = (AVAILABILITY_LIVE, AVAILABILITY_RESEARCH)

MIN_CREDIBLE_LAG_DAYS = 10
INTERIM_FLOOR_DAYS = 90
LONG_FLOOR_DAYS = 150
# Two period ends further apart than this are not consecutive quarters (the lower
# bound of fundamental_features._SEMIANNUAL_SPACING_DAYS).
QUARTERLY_SPACING_MAX_DAYS = 150

# Basis of each row's availability date. BASIS_FILED rows are bit-identical to live.
BASIS_FILED = 0
BASIS_ACCEPTED_LATER = 1
BASIS_FLOOR_INTERIM = 2
BASIS_FLOOR_LONG = 3
BASIS_ORDER_CAP = 4
FLOORED_BASES = (BASIS_FLOOR_INTERIM, BASIS_FLOOR_LONG, BASIS_ORDER_CAP)
BASIS_NAMES = {
    BASIS_FILED: "filing_date",
    BASIS_ACCEPTED_LATER: "accepted_after_filing",
    BASIS_FLOOR_INTERIM: "floored_interim",
    BASIS_FLOOR_LONG: "floored_long",
    BASIS_ORDER_CAP: "floored_capped_by_later_period",
}

_INTERIM_PERIODS = frozenset({"Q1", "Q2", "Q3"})
_DAY = np.timedelta64(1, "D")


def check_policy(availability: str) -> str:
    if availability not in AVAILABILITY_POLICIES:
        raise ValueError(
            f"unknown statement availability policy {availability!r}; "
            f"expected one of {AVAILABILITY_POLICIES}"
        )
    return availability


def research_availability(
    period_end: pd.Series, filed: pd.Series, accepted: pd.Series, period: pd.Series
) -> tuple[np.ndarray, np.ndarray]:
    """(availability datetime64[us], basis int8) per statement row, in input order.

    `period_end`, `filed` and `accepted` are datetime Series (NaT when missing;
    `accepted` already reduced to its date), `period` the vendor's Q1..Q4 / FY label.
    Availability is NaT only when a row has neither a usable date nor a period end.
    """
    end = period_end.to_numpy(dtype="datetime64[us]")
    fd = filed.to_numpy(dtype="datetime64[us]")
    acc = accepted.to_numpy(dtype="datetime64[us]")
    labels = [str(p).strip().upper() for p in period]

    has_fd, has_acc, has_end = ~np.isnat(fd), ~np.isnat(acc), ~np.isnat(end)
    later = has_acc & (~has_fd | (acc > fd))
    a0 = np.where(later, acc, fd)
    has_a0 = has_fd | has_acc
    basis = np.where(later, BASIS_ACCEPTED_LATER, BASIS_FILED).astype(np.int8)

    lag_days = np.full(len(end), np.nan)
    known = has_a0 & has_end
    lag_days[known] = (a0[known] - end[known]) / _DAY
    # Without a period end there is nothing to judge a date against: keep it as is.
    suspect = has_end & ~(lag_days >= MIN_CREDIBLE_LAG_DAYS)

    avail = a0.copy()
    interim = INTERIM_FLOOR_DAYS * _DAY
    long_ = LONG_FLOOR_DAYS * _DAY
    spacing = QUARTERLY_SPACING_MAX_DAYS * _DAY
    # Ascending period end (NaT last): an earlier period's availability is final
    # before it is used as cadence evidence for a later one.
    order = np.argsort(end, kind="stable")
    # cap[i] = earliest credible availability among periods ending strictly after i.
    credible = has_end & has_a0 & ~suspect
    never = np.iinfo(np.int64).max
    stamp = np.where(credible, a0.astype(np.int64), never)[order]
    earliest_from = np.append(np.minimum.accumulate(stamp[::-1])[::-1], never)
    n_dated = int(has_end.sum())
    after = np.searchsorted(end[order][:n_dated], end, side="right")
    cap = earliest_from[np.where(has_end, after, len(order))]
    for pos, i in enumerate(order):
        if not suspect[i]:
            continue
        floor, code = end[i] + long_, BASIS_FLOOR_LONG
        if labels[i] in _INTERIM_PERIODS:
            short = end[i] + interim
            for j in order[:pos][::-1]:
                if not has_end[j] or end[j] >= end[i]:
                    continue
                if end[i] - end[j] > spacing:
                    break
                if not np.isnat(avail[j]) and avail[j] <= short:
                    floor, code = short, BASIS_FLOOR_INTERIM
                    break
        if cap[i] < floor.astype(np.int64):
            floor, code = cap[i].astype("datetime64[us]"), BASIS_ORDER_CAP
        # A suspect stamp is less than MIN_CREDIBLE_LAG_DAYS after the period end; a
        # floor or a later period's credible date is always more: never earlier.
        avail[i], basis[i] = floor, code
    return avail, basis
