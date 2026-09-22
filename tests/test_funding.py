"""
tests/test_funding.py — weekly deposit planning (portfolio/funding.py).

Automated op-mode pulls the weekly contribution without a prompt (2026-09-21),
so the guards around that pull are what keep a bug from draining a bank account:
one request per calendar day, capped at the contribution-timing ceiling, and
nothing at all when cash already covers the target.
"""

import dataclasses
import datetime as dt
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest

from portfolio.funding import (
    DepositPlan,
    deposit_marker_path,
    plan_deposit,
    read_last_deposit_date,
    record_deposit,
)
from util import CONTRIBUTION_TIMING_PARAMS, WEEKLY_INVESTMENT

TODAY = dt.date(2026, 9, 22)
MAX_DEP = float(CONTRIBUTION_TIMING_PARAMS["max_weekly_contribution"])
TARGET = float(WEEKLY_INVESTMENT)


def _plan(available, target=TARGET, last=None, max_deposit=MAX_DEP, today=TODAY):
    return plan_deposit(available, target, max_deposit=max_deposit, last_deposit_date=last, today=today)


class TestPlanDeposit:

    def test_covers_exact_shortfall(self):
        p = _plan(0.46)
        assert p.needed
        assert p.amount == pytest.approx(round(TARGET - 0.46, 2))

    def test_no_deposit_when_cash_covers_target(self):
        p = _plan(TARGET)
        assert not p.needed
        assert "no deposit needed" in p.reason

    def test_one_deposit_per_day(self):
        p = _plan(0.0, last=TODAY)
        assert not p.needed
        assert "already requested today" in p.reason

    def test_yesterdays_deposit_does_not_block(self):
        assert _plan(0.0, last=TODAY - dt.timedelta(days=1)).needed

    def test_capped_at_max_deposit(self):
        assert MAX_DEP > 0, "cap must be configured for the automated pull to be bounded"
        p = _plan(0.0, target=MAX_DEP * 3)
        assert p.amount == pytest.approx(MAX_DEP)
        assert "capped" in p.reason

    def test_tiny_shortfall_skipped(self):
        p = _plan(TARGET - 0.40)
        assert not p.needed

    def test_negative_cash_treated_as_zero(self):
        assert _plan(-5.0).amount == pytest.approx(min(TARGET, MAX_DEP))

    def test_zero_target_never_deposits(self):
        assert not _plan(0.0, target=0.0).needed

    def test_plan_is_frozen(self):
        p = DepositPlan(1.0, "x")
        with pytest.raises(dataclasses.FrozenInstanceError):
            p.amount = 2.0  # type: ignore[misc]


class TestDepositMarker:

    def test_round_trip(self, tmp_path):
        path = deposit_marker_path(str(tmp_path))
        assert read_last_deposit_date(path) is None
        record_deposit(path, TODAY, 399.54, "pending")
        assert read_last_deposit_date(path) == TODAY
        assert not os.path.exists(path + ".tmp")

    def test_corrupt_marker_reads_as_none(self, tmp_path):
        path = deposit_marker_path(str(tmp_path))
        with open(path, "w") as fh:
            fh.write("{not json")
        assert read_last_deposit_date(path) is None

    def test_marker_blocks_second_pull_same_day(self, tmp_path):
        path = deposit_marker_path(str(tmp_path))
        record_deposit(path, TODAY, 400.0, "pending")
        p = _plan(0.0, last=read_last_deposit_date(path))
        assert not p.needed
