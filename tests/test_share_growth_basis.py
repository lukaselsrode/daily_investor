"""D19b — share growth compared counts on both sides of an unrestated split (research only)."""

import numpy as np
import pandas as pd
import pytest

from backtesting import pit_precompute as pit
from data.fundamental_features import FundamentalsCache
from tests import test_price_level_contract as levels
from tests.test_price_level_contract import _col
from tests.test_split_basis_contract import JUMP_AT, _company, _edit

vendor, frames = levels.vendor, levels.frames  # shared fixtures

LATER = pd.bdate_range("2025-06-02", "2025-06-27")  # newest quarter restated, year-ago as filed


def _growth(vendor, frames, symbol, **arms):
    pit.build_pit_factor_panels([symbol], LATER, vendor.prices([symbol], LATER), ["S"], ["I"],
                                None, None, 5, levels.SCORING_PARAMS, **arms)
    return _col(frames, symbol, "share_count_shrink_yoy")


@pytest.mark.parametrize("k", [1.5, 2.0, 0.1])
def test_a_recorded_split_is_not_share_growth(vendor, frames, k):
    _company(vendor, "OLD", k=k, as_filed=k)
    assert _growth(vendor, frames, "OLD") == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("arm", ["share_growth_basis", "split_basis"])
def test_before_arms_compare_the_filed_counts(vendor, frames, arm):
    _company(vendor, "OLD", k=2.0, as_filed=2.0)
    assert _growth(vendor, frames, "OLD", **{arm: False}) == pytest.approx(-1.0)


def test_an_unsettled_jump_gives_no_growth(vendor, frames):
    """A count that falls to a tenth with no split on file: neither buyback nor split is proven."""
    _company(vendor, "QUIET", payer=False, as_filed=0.1)
    assert np.isnan(_growth(vendor, frames, "QUIET")).all()


def test_ordinary_growth_survives_unsettled_quarters(vendor, frames):
    """Both counts inside the unsettled stretch: one basis, so the small change is real."""
    _company(vendor, "QUIET", payer=False, as_filed=0.1, until=pd.Timestamp("2025-09-30"))

    def issue(row, end):
        if end >= JUMP_AT:
            row["weightedAverageShsOutDil"] *= 1.05

    _edit(vendor, "QUIET", "income-statement", issue)
    assert _growth(vendor, frames, "QUIET") == pytest.approx(-0.05)


def test_a_real_issue_still_counts_as_dilution(vendor, frames):
    _company(vendor, "ISSUE", as_filed=2.0, equity=0.5)
    assert _growth(vendor, frames, "ISSUE") == pytest.approx(-1.0)


def test_live_share_growth_is_untouched(vendor):
    _company(vendor, "OLD", k=2.0, as_filed=2.0)
    live = FundamentalsCache().timeline("OLD")
    assert "_split_filed_share_growth" not in live
    assert live["share_count_shrink_yoy"].min() == pytest.approx(-1.0)
    research = FundamentalsCache("research").timeline("OLD")
    assert research["_split_filed_share_growth"].min() == pytest.approx(-1.0)
    assert research["share_count_shrink_yoy"].dropna().abs().max() == pytest.approx(0.0, abs=1e-9)


def test_the_switch_moves_share_growth_only(vendor, frames):
    _company(vendor, "OLD", k=2.0, as_filed=2.0)
    after, before = (
        pit.build_pit_factor_panels(["OLD"], LATER, vendor.prices(["OLD"], LATER), ["S"], ["I"],
                                    None, None, 5, levels.SCORING_PARAMS, share_growth_basis=on)
        for on in (True, False)
    )
    for name in set(after) - {"quality_scores_daily"}:
        np.testing.assert_array_equal(after[name], before[name])
    columns = ["pe_ratio", "pb_ratio", "dividend_yield"]
    n = len(frames) // 2
    for one, other in zip(frames[:n], frames[n:], strict=True):
        pd.testing.assert_frame_equal(one[columns], other[columns])
