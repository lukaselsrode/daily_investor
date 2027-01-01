"""D04 — data.filing_availability, the research availability rule in isolation.

Integration through the vector / scalar / snapshot paths lives in
tests/test_filing_availability_contract.py. Floors are read from the module.
"""

import inspect

import numpy as np
import pandas as pd
import pytest

from data import filing_availability as fa
from data import fundamentals as live_etl
from data.fundamental_features import FundamentalsCache

DAY = np.timedelta64(1, "D")


def _avail(rows):
    """rows = [(period_end, filed, accepted, period)], strings or None."""
    frame = pd.DataFrame(rows, columns=["end", "filed", "accepted", "period"])
    for col in ("end", "filed", "accepted"):
        frame[col] = pd.to_datetime(frame[col], errors="coerce")
    avail, basis = fa.research_availability(
        frame["end"], frame["filed"], frame["accepted"], frame["period"]
    )
    return [None if np.isnat(a) else str(a.astype("datetime64[D]")) for a in avail], list(basis)


def _plus(date, days):
    return str((pd.Timestamp(date) + pd.Timedelta(days=days)).date())


def test_floor_constants_keep_fiscal_order_and_direction():
    assert 0 < fa.MIN_CREDIBLE_LAG_DAYS < fa.INTERIM_FLOOR_DAYS < fa.LONG_FLOOR_DAYS
    # A floored Q4 must land before the next floored Q1 (shortest quarter: 89 days).
    assert fa.LONG_FLOOR_DAYS < fa.INTERIM_FLOOR_DAYS + 89
    assert fa.INTERIM_FLOOR_DAYS < fa.QUARTERLY_SPACING_MAX_DAYS


def test_credible_rows_keep_their_filing_date():
    rows = [("2023-03-31", "2023-05-05", "2023-05-05", "Q1"),
            ("2023-06-30", "2023-08-04", "2023-08-03", "Q2"),      # accepted the evening before
            ("2023-09-30", _plus("2023-09-30", fa.MIN_CREDIBLE_LAG_DAYS), None, "Q3"),
            ("2023-12-31", "2025-01-15", "2025-01-15", "Q4")]      # very late is still a date
    avail, basis = _avail(rows)
    assert avail == [r[1] for r in rows]
    assert basis == [fa.BASIS_FILED] * 4


def test_accepted_date_is_used_only_when_later():
    avail, basis = _avail([("2023-03-31", "2023-05-05", "2023-05-08", "Q1"),
                           ("2023-06-30", None, "2023-08-04", "Q2")])
    assert avail == ["2023-05-08", "2023-08-04"]
    assert basis == [fa.BASIS_ACCEPTED_LATER] * 2


def test_late_acceptance_cannot_rescue_a_placeholder_into_credibility_early():
    """max() first: a stamp at period end accepted 3 days later is still a placeholder."""
    avail, basis = _avail([("2023-03-31", "2023-03-31", "2023-04-03", "Q4")])
    assert avail == [_plus("2023-03-31", fa.LONG_FLOOR_DAYS)]
    assert basis == [fa.BASIS_FLOOR_LONG]


@pytest.mark.parametrize("filed", ["2023-06-30", "2023-06-01", "2023-07-05", None])
def test_placeholder_interim_with_quarterly_evidence_gets_the_interim_floor(filed):
    avail, basis = _avail([("2023-03-31", "2023-05-05", None, "Q1"),
                           ("2023-06-30", filed, None, "Q2")])
    assert avail[1] == _plus("2023-06-30", fa.INTERIM_FLOOR_DAYS)
    assert basis == [fa.BASIS_FILED, fa.BASIS_FLOOR_INTERIM]


@pytest.mark.parametrize("label", ["Q4", "FY", "q4", None, "", "H1"])
def test_annual_or_unlabelled_rows_get_the_long_floor(label):
    avail, basis = _avail([("2023-09-30", "2023-11-05", None, "Q3"),
                           ("2023-12-31", "2023-12-31", None, label)])
    assert avail[1] == _plus("2023-12-31", fa.LONG_FLOOR_DAYS)
    assert basis[1] == fa.BASIS_FLOOR_LONG


def test_interim_without_quarterly_evidence_gets_the_long_floor():
    long_ = fa.LONG_FLOOR_DAYS
    # no earlier period at all
    assert _avail([("2023-06-30", "2023-06-30", None, "Q2")]) == (
        [_plus("2023-06-30", long_)], [fa.BASIS_FLOOR_LONG])
    # half-year spacing
    avail, basis = _avail([("2022-12-31", "2023-04-20", None, "Q4"),
                           ("2023-06-30", "2023-06-30", None, "Q2")])
    assert (avail[1], basis[1]) == (_plus("2023-06-30", long_), fa.BASIS_FLOOR_LONG)
    # the previous quarter exists but only becomes available after the short-floor date
    late = _plus("2023-06-30", fa.INTERIM_FLOOR_DAYS + 1)
    avail, basis = _avail([("2023-03-31", late, None, "Q1"),
                           ("2023-06-30", "2023-06-30", None, "Q2")])
    assert (avail[1], basis[1]) == (_plus("2023-06-30", long_), fa.BASIS_FLOOR_LONG)
    # ... and exactly on the short-floor date it counts
    on = _plus("2023-06-30", fa.INTERIM_FLOOR_DAYS)
    avail, basis = _avail([("2023-03-31", on, None, "Q1"),
                           ("2023-06-30", "2023-06-30", None, "Q2")])
    assert (avail[1], basis[1]) == (on, fa.BASIS_FLOOR_INTERIM)


def test_evidence_chains_through_floored_rows_in_any_input_order():
    rows = [("2023-09-30", "2023-09-30", None, "Q3"),
            ("2023-03-31", "2023-03-31", None, "Q1"),
            ("2023-12-31", "2023-12-31", None, "Q4"),
            ("2023-06-30", "2023-06-30", None, "Q2"),
            ("2024-03-31", "2024-03-31", None, "Q1")]
    avail, basis = _avail(rows)
    interim, long_ = fa.INTERIM_FLOOR_DAYS, fa.LONG_FLOOR_DAYS
    assert avail == [_plus("2023-09-30", interim), _plus("2023-03-31", long_),
                     _plus("2023-12-31", long_), _plus("2023-06-30", interim),
                     _plus("2024-03-31", interim)]
    assert basis == [fa.BASIS_FLOOR_INTERIM, fa.BASIS_FLOOR_LONG, fa.BASIS_FLOOR_LONG,
                     fa.BASIS_FLOOR_INTERIM, fa.BASIS_FLOOR_INTERIM]


def test_floored_row_is_capped_by_a_later_credible_period():
    """Fiscal order: once a later period is credibly public, the floored one is too."""
    avail, basis = _avail([("2022-12-31", "2022-12-31", None, "Q4"),
                           ("2023-03-31", "2023-05-02", None, "Q1"),
                           ("2023-06-30", "2023-08-01", None, "Q2")])
    assert avail == ["2023-05-02", "2023-05-02", "2023-08-01"]
    assert basis == [fa.BASIS_ORDER_CAP, fa.BASIS_FILED, fa.BASIS_FILED]
    assert pd.Timestamp(avail[0]) < pd.Timestamp("2022-12-31") + pd.Timedelta(days=fa.LONG_FLOOR_DAYS)


def test_cap_needs_a_strictly_later_and_credible_period():
    long_ = _plus("2022-12-31", fa.LONG_FLOOR_DAYS)
    # an EARLIER period's date, a twin row for the SAME period end, and a later
    # period that is itself floored are not evidence
    avail, basis = _avail([("2022-09-30", "2022-11-01", None, "Q3"),
                           ("2022-12-31", "2022-12-31", None, "Q4"),
                           ("2022-12-31", "2023-02-01", None, "Q4"),
                           ("2023-03-31", "2023-03-31", None, "Q1")])
    assert (avail[1], basis[1]) == (long_, fa.BASIS_FLOOR_LONG)
    assert basis[3] == fa.BASIS_FLOOR_INTERIM
    # a later credible date beyond the floor changes nothing either
    avail, basis = _avail([("2022-12-31", "2022-12-31", None, "Q4"),
                           ("2023-03-31", _plus("2022-12-31", fa.LONG_FLOOR_DAYS + 1), None, "Q1")])
    assert (avail[0], basis[0]) == (long_, fa.BASIS_FLOOR_LONG)


def test_capped_date_is_still_later_than_the_suspect_stamp():
    # the closest a later credible period can be: next period, minimum credible lag
    avail, basis = _avail([("2023-03-31", _plus("2023-03-31", fa.MIN_CREDIBLE_LAG_DAYS - 1), None, "Q1"),
                           ("2023-04-01", _plus("2023-04-01", fa.MIN_CREDIBLE_LAG_DAYS), None, "Q2")])
    assert basis[0] == fa.BASIS_ORDER_CAP
    assert pd.Timestamp(avail[0]) > pd.Timestamp(_plus("2023-03-31", fa.MIN_CREDIBLE_LAG_DAYS - 1))


def test_rows_without_a_period_end_or_any_date():
    avail, basis = _avail([(None, "2023-05-05", None, "Q1"),      # nothing to judge against
                           (None, None, None, "Q2"),              # unusable
                           ("2023-06-30", None, None, "Q2")])     # floored, not dropped
    assert avail == ["2023-05-05", None, _plus("2023-06-30", fa.LONG_FLOOR_DAYS)]
    assert basis[0] == fa.BASIS_FILED and basis[2] == fa.BASIS_FLOOR_LONG


def _random_file(rng):
    """A statement history with every pathology: placeholders, negative and short lags,
    missing stamps, late arrivals, half-year stretches, late acceptances."""
    n = int(rng.integers(3, 30))
    step = rng.choice([91, 182]) if rng.random() < 0.8 else None
    end = pd.Timestamp("2015-03-31")
    rows = []
    for _ in range(n):
        gap = int(step if step else rng.choice([91, 182, 273]))
        end = end + pd.Timedelta(days=gap + int(rng.integers(-2, 3)))
        kind = rng.random()
        if kind < 0.35:
            filed = end
        elif kind < 0.45:
            filed = end + pd.Timedelta(days=int(rng.integers(-40, fa.MIN_CREDIBLE_LAG_DAYS)))
        elif kind < 0.50:
            filed = None
        elif kind < 0.60:
            filed = end + pd.Timedelta(days=int(rng.integers(150, 500)))
        else:
            filed = end + pd.Timedelta(days=int(rng.integers(fa.MIN_CREDIBLE_LAG_DAYS, 130)))
        accepted = None
        if filed is not None and rng.random() < 0.3:
            accepted = filed + pd.Timedelta(days=int(rng.integers(-1, 4)))
        label = rng.choice(["Q1", "Q2", "Q3", "Q4", "FY", ""])
        rows.append((end, filed, accepted, label))
    order = rng.permutation(n)
    return [rows[i] for i in order]


def _frame(rows):
    frame = pd.DataFrame(rows, columns=["end", "filed", "accepted", "period"])
    for col in ("end", "filed", "accepted"):
        frame[col] = pd.to_datetime(frame[col], errors="coerce")
    return frame


def _run(frame):
    return fa.research_availability(frame["end"], frame["filed"], frame["accepted"], frame["period"])


def test_randomised_never_earlier_and_credible_untouched():
    rng = np.random.default_rng(404)
    for _ in range(300):
        frame = _frame(_random_file(rng))
        avail, basis = _run(frame)
        filed = frame["filed"].to_numpy(dtype="datetime64[us]")
        accepted = frame["accepted"].to_numpy(dtype="datetime64[us]")
        end = frame["end"].to_numpy(dtype="datetime64[us]")
        assert not np.isnat(avail).any()
        has = ~np.isnat(filed)
        assert (avail[has] >= filed[has]).all()
        has_acc = ~np.isnat(accepted)
        assert (avail[has_acc] >= accepted[has_acc]).all()
        # Every availability date is at least the minimum credible lag after the period end.
        assert ((avail - end) / DAY >= fa.MIN_CREDIBLE_LAG_DAYS).all()
        credible = has & ((filed - end) / DAY >= fa.MIN_CREDIBLE_LAG_DAYS)
        untouched = credible & (~has_acc | (accepted <= filed))
        assert (avail[untouched] == filed[untouched]).all()
        assert (basis[untouched] == fa.BASIS_FILED).all()
        floored = np.isin(basis, fa.FLOORED_BASES)
        assert (floored == ~(credible | (has_acc & ((accepted - end) / DAY >= fa.MIN_CREDIBLE_LAG_DAYS)))).all()


def test_randomised_prefix_invariance():
    """Dropping every row not yet available at d never changes a row that is."""
    rng = np.random.default_rng(405)
    checked = 0
    for _ in range(300):
        frame = _frame(_random_file(rng))
        avail, basis = _run(frame)
        for cutoff in rng.choice(np.sort(avail), size=min(6, len(avail)), replace=False):
            keep = avail < cutoff
            if not keep.any():
                continue
            part = frame[keep].reset_index(drop=True)
            cut_avail, cut_basis = _run(part)
            np.testing.assert_array_equal(cut_avail, avail[keep])
            np.testing.assert_array_equal(cut_basis, basis[keep])
            checked += 1
    assert checked > 500


def test_policy_names_and_default():
    assert FundamentalsCache().availability == fa.AVAILABILITY_LIVE
    assert FundamentalsCache(fa.AVAILABILITY_RESEARCH).availability == fa.AVAILABILITY_RESEARCH
    assert fa.check_policy(fa.AVAILABILITY_LIVE) == fa.AVAILABILITY_LIVE
    with pytest.raises(ValueError):
        fa.check_policy("")


def test_live_etl_never_selects_the_research_policy():
    """data.fundamentals is the live call path: it must construct default caches only."""
    source = inspect.getsource(live_etl)
    assert "FundamentalsCache()" in source
    assert "AVAILABILITY_RESEARCH" not in source and "filing_availability" not in source
