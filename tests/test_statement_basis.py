"""Unit tests of the share-basis estimator (data.statement_basis, D13)."""

import numpy as np
import pandas as pd
import pytest

from data import statement_basis as sb
from data.price_levels import LEVEL_END_ANCHOR, LEVEL_PAST_ANCHORS

EX = pd.date_range("2020-02-15", periods=20, freq="91D").to_numpy(dtype="datetime64[D]")
ENDS = pd.date_range("2019-12-31", periods=21, freq="91D").to_numpy(dtype="datetime64[D]")
DAY = np.timedelta64(1, "D")
DAYS = pd.bdate_range("2020-01-02", "2025-06-04").to_numpy(dtype="datetime64[D]")


def _series(factor, evidence, *, testable=True, close=None):
    close = np.full(len(DAYS), 50.0) if close is None else close
    return sb.basis_series(EX, np.asarray(factor, float), ENDS, np.asarray(evidence, float),
                           testable, DAYS, close)


def _at(series, date, level=LEVEL_PAST_ANCHORS):
    m, r = sb.basis_asof(series, np.array([date], dtype="datetime64[D]"), np.array([level]))
    return float(m[0]), sb.STATEMENT_BASIS_REASONS[int(r[0])]


def _step(k, n=10, size=20):
    return [k] * n + [1.0] * (size - n)


def test_no_event_returns_the_shared_constant():
    assert _series([1.0] * 20, [1.0] * 21) is sb.CONSISTENT
    assert _series(_step(1.04), _step(1.04, size=21)) is sb.CONSISTENT
    assert not sb.has_event(np.array([]))


@pytest.mark.parametrize("k", [1.196, 1.385, 2.126, 6.665, 0.8])
def test_as_filed_event_is_repaired_by_the_recorded_factor_not_by_the_evidence(k):
    s = _series(_step(k), _step(k * 1.01, size=21))
    assert _at(s, EX[5]) == (pytest.approx(k), "as_filed_repaired")
    assert _at(s, EX[9])[1] == "as_filed_repaired"  # on the last ex-date before the event
    assert np.isnan(_at(s, EX[9] + DAY)[0]) and _at(s, EX[9] + DAY)[1] == "event_date_unknown"
    assert _at(s, EX[10]) == (1.0, "consistent")


def test_evidence_between_the_hypotheses_settles_nothing():
    s = _series(_step(1.25), _step(1.12, size=21))
    assert np.isnan(_at(s, EX[5])[0]) and _at(s, EX[5])[1] == "undetermined"


def test_too_few_quarters_settle_nothing():
    evidence = np.full(21, np.nan)
    evidence[3:5] = 1.25
    assert _at(_series(_step(1.25), evidence), EX[5])[1] == "undetermined"


def test_evidence_closer_to_one_basis_but_not_clearly_settles_nothing():
    """Both bases lie within the tolerance: nearer is not enough (MATCH_MARGIN)."""
    s = _series(_step(1.07), _step(1.04, size=21))
    assert _at(s, EX[5]) == (1.0, "small_event_unverified")


@pytest.mark.parametrize("net", [0.954, 1.09, 0.93])
def test_small_net_step_with_contradicting_evidence_is_undetermined(net):
    s = _series(_step(net), _step(2.0, size=21))
    for day in (EX[5], EX[9] + DAY):
        assert np.isnan(_at(s, day)[0]) and _at(s, day)[1] == "undetermined"
    assert _at(s, EX[10]) == (1.0, "consistent")


def test_a_gap_that_outlives_a_tiny_step_is_not_an_event():
    """Preferred dividends or a second share class: the same gap on both sides of the step."""
    assert _series(_step(0.97), [1.75] * 21) is sb.CONSISTENT
    assert _series(_step(0.97), _step(1.75, size=21)) is not sb.CONSISTENT


def test_a_tiny_step_without_a_gap_is_not_an_event():
    assert _series(_step(0.97), _step(1.05, size=21)) is sb.CONSISTENT
    # 20% off: too small for the split that would have to hide it (noise of a second class).
    assert _series(_step(0.97), _step(1.20, size=21)) is sb.CONSISTENT
    assert _series(_step(0.97), _step(1.75, size=21), testable=False) is sb.CONSISTENT


def test_contradiction_needs_enough_quarters():
    evidence = np.full(21, np.nan)
    evidence[3:5] = 2.0
    assert _at(_series(_step(0.93), evidence), EX[5])[1] == "small_event_unverified"
    assert _series(_step(0.954), evidence) is sb.CONSISTENT


def test_cumulative_factors_are_matched_step_by_step():
    factor = [1.458 * 1.806] * 6 + [1.806] * 6 + [1.0] * 8
    evidence = [1.458 * 1.806] * 7 + [1.806] * 6 + [1.0] * 8
    s = _series(factor, evidence)
    assert _at(s, EX[3]) == (pytest.approx(1.458 * 1.806), "as_filed_repaired")
    assert _at(s, EX[8]) == (pytest.approx(1.806), "as_filed_repaired")


def test_earlier_cells_wait_for_an_unsettled_later_event():
    factor = [2.0 * 1.3] * 6 + [1.3] * 6 + [1.0] * 8
    s = _series(factor, [np.nan] * 21)
    assert _at(s, EX[8])[1] == "undetermined"
    assert np.isnan(_at(s, EX[3])[0])  # a plain split in front of it does not unmask


def test_factor_is_applied_only_to_a_dividend_anchored_close():
    s = _series(_step(1.25), _step(1.25, size=21))
    mult, why = _at(s, EX[5], LEVEL_END_ANCHOR)
    assert np.isnan(mult) and why == "price_not_anchored"


def test_open_event_after_the_last_ex_date():
    s = _series([1.25] * 20, [1.25] * 21)
    assert _at(s, EX[3])[0] == pytest.approx(1.25)
    assert _at(s, EX[-1] + 30 * DAY)[1] == "event_date_unknown"
    blind = _series([1.25] * 20, [np.nan] * 21)
    assert _at(blind, EX[-1] + 30 * DAY)[1] == "undetermined"
    assert _at(blind, EX[-1] + sb.STALE_RECORD_DAYS * DAY) == (1.0, "stale_dividend_record")


def test_currency_that_cannot_be_compared_is_named():
    assert _at(_series(_step(1.25), _step(1.25, size=21), testable=False), EX[5]) == (
        1.0, "not_testable_currency")


@pytest.mark.parametrize("k,plain", [(2.0, True), (1.5, True), (0.1, True), (1 / 1.5, True),
                                     (1.196, False), (1.385, False), (2.126, False)])
def test_split_ratio(k, plain):
    assert sb.is_split_ratio(k) is plain


def test_counts_cover_every_reason():
    reason = np.array([0, 1, 1, 8], dtype=np.int8)
    got = sb.basis_counts(reason, np.array([True, True, False, True]))
    assert set(got) == set(sb.STATEMENT_BASIS_REASONS.values())
    assert got["as_filed_repaired"] == 1 and sum(got.values()) == 3
