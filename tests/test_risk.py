"""
tests/test_risk.py — RiskManager and portfolio sizing tests.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# RiskManager tests
# ---------------------------------------------------------------------------
from portfolio.risk import BuyDecision, RiskManager
from util import RISK_LIMITS


class TestRiskManagerCanBuy:

    def _agg(self, symbol: str, volume: float = 1_000_000, sector: str = "Technology") -> pd.DataFrame:
        return pd.DataFrame([{"symbol": symbol, "volume": volume, "sector": sector}])

    def _rm(self) -> RiskManager:
        return RiskManager()

    def test_approves_valid_buy(self):
        d = self._rm().can_buy("AAPL", 100.0, {}, self._agg("AAPL"), 10_000.0, 500.0)
        assert d.approved
        assert d.adjusted_allocation > 0

    def test_rejects_below_min_order(self):
        min_order = RISK_LIMITS["min_order_amount"]
        d = self._rm().can_buy("AAPL", min_order * 0.5, {}, self._agg("AAPL"), 10_000.0, 500.0)
        assert not d.approved
        assert "min_order" in d.reason

    def test_rejects_low_liquidity(self):
        min_vol = RISK_LIMITS["min_liquidity_volume"]
        d = self._rm().can_buy("TINY", 100.0, {}, self._agg("TINY", volume=min_vol * 0.5), 10_000.0, 500.0)
        assert not d.approved
        assert "volume" in d.reason.lower()

    def test_rejects_low_dollar_volume_despite_share_volume(self):
        """Share gate is price-skewed: a penny stock can pass 500k shares on ~$1.6k/day
        of real turnover. The min_dollar_volume floor (ANDed) must catch it."""
        min_dv = RISK_LIMITS["min_dollar_volume"]
        if min_dv <= 0:
            pytest.skip("min_dollar_volume disabled in live config")
        agg = self._agg("PNNY", volume=RISK_LIMITS["min_liquidity_volume"] * 2)
        agg["dollar_vol_21d"] = min_dv * 0.5
        d = self._rm().can_buy("PNNY", 100.0, {}, agg, 10_000.0, 500.0)
        assert not d.approved
        assert "dollar volume" in d.reason.lower()

    def test_approves_when_dollar_volume_clears_floor(self):
        min_dv = RISK_LIMITS["min_dollar_volume"]
        agg = self._agg("AAPL")
        agg["dollar_vol_21d"] = max(min_dv, 1.0) * 10
        d = self._rm().can_buy("AAPL", 100.0, {}, agg, 10_000.0, 500.0)
        assert d.approved

    def test_caps_to_max_order_pct(self):
        max_pct = RISK_LIMITS["max_order_pct_of_cash"]
        cash = 1_000.0
        large_alloc = cash * max_pct * 2
        d = self._rm().can_buy("AAPL", large_alloc, {}, self._agg("AAPL"), 20_000.0, cash)
        assert d.approved
        assert d.adjusted_allocation <= cash * max_pct + 1e-6

    def test_cap_never_rejects_when_cash_covers_min_order(self):
        """2026-09-02: a $40 ladder budget was halved to $20 < $30 min_order and the
        top-ranked names were skipped; only the last bench name (uncapped at n == 1)
        ever bought. When cash covers one order, the cap must not push a min_order
        order below min_order."""
        min_order = RISK_LIMITS["min_order_amount"]
        cash = min_order * 1.3
        d = self._rm().can_buy(
            "AAPL", min_order, {}, self._agg("AAPL"), 100_000.0, cash,
            n_remaining_candidates=3,
        )
        assert d.approved, d.reason
        assert d.adjusted_allocation == pytest.approx(min_order)

    def test_cap_relaxes_to_one_over_affordable(self):
        """The cap fragments cash into at most `affordable` slices (cash // min_order),
        so no slice can fall below min_order."""
        min_order = RISK_LIMITS["min_order_amount"]
        max_pct = RISK_LIMITS["max_order_pct_of_cash"]
        cash = min_order * 2.5   # affordable = 2
        d = self._rm().can_buy(
            "AAPL", cash, {}, self._agg("AAPL"), 100_000.0, cash,
            n_remaining_candidates=5,
        )
        assert d.approved, d.reason
        expected = cash * max(max_pct, 1.0 / 5, 1.0 / 2)
        assert d.adjusted_allocation == pytest.approx(expected)
        assert d.adjusted_allocation >= min_order

    def test_sector_cap_blocks_oversized_sector(self):
        max_sector = RISK_LIMITS["max_sector_pct"]
        portfolio_value = 10_000.0
        sector_exposure = {"Technology": portfolio_value * max_sector}
        d = self._rm().can_buy(
            "AAPL", 100.0, {}, self._agg("AAPL"), portfolio_value, 1_000.0,
            sector_exposure=sector_exposure,
        )
        assert not d.approved
        assert "sector" in d.reason.lower()

    def test_single_position_cap_blocks_oversize(self):
        max_single = RISK_LIMITS["max_single_position_pct"]
        portfolio_value = 10_000.0
        # Already at the cap
        holdings = {"AAPL": {"equity": str(portfolio_value * max_single)}}
        d = self._rm().can_buy("AAPL", 100.0, holdings, self._agg("AAPL"), portfolio_value, 1_000.0)
        assert not d.approved
        assert "position cap" in d.reason

    def test_returns_buy_decision_dataclass(self):
        d = self._rm().can_buy("AAPL", 100.0, {}, self._agg("AAPL"), 10_000.0, 500.0)
        assert isinstance(d, BuyDecision)

    def test_get_sector_exposure_sums_by_sector(self):
        holdings = {
            "AAPL": {"equity": "300.0"},
            "MSFT": {"equity": "200.0"},
        }
        agg = pd.DataFrame([
            {"symbol": "AAPL", "sector": "Technology"},
            {"symbol": "MSFT", "sector": "Technology"},
        ])
        exp = self._rm().get_sector_exposure(holdings, agg)
        assert exp.get("Technology", 0.0) == pytest.approx(500.0)

    def test_get_sector_exposure_no_agg(self):
        holdings = {"AAPL": {"equity": "100.0"}}
        exp = self._rm().get_sector_exposure(holdings, None)
        assert exp.get("Unknown", 0.0) == pytest.approx(100.0)


class TestCashBufferCap:
    """Robinhood rejects a buy that consumes 100% of cash (fractional paid from
    cash, rounded quantity re-priced at the ask). The gate trims to
    cash / (1 + buffer) and lets the min_order check reject honestly when the
    trimmed slice is too small."""

    def _agg(self, symbol="AAPL"):
        return pd.DataFrame([{"symbol": symbol, "volume": RISK_LIMITS["min_liquidity_volume"] * 10,
                              "dollar_vol_21d": max(RISK_LIMITS.get("min_dollar_volume", 0.0), 1.0) * 10,
                              "sector": "Technology"}])

    def test_no_buffer_spends_to_the_cent(self):
        cash = RISK_LIMITS["min_order_amount"] * 1.33
        d = RiskManager().can_buy("AAPL", cash, {}, self._agg(), 100_000.0, cash, n_remaining_candidates=1)
        assert d.approved and d.adjusted_allocation == pytest.approx(cash)

    def test_buffer_trims_full_cash_order(self):
        cash = RISK_LIMITS["min_order_amount"] * 1.33
        d = RiskManager().can_buy("AAPL", cash, {}, self._agg(), 100_000.0, cash,
                                  n_remaining_candidates=1, cash_buffer_pct=0.05)
        assert d.approved
        assert d.adjusted_allocation <= cash / 1.05 + 1e-9
        assert d.adjusted_allocation * 1.05 <= cash + 1e-9
        assert d.adjusted_allocation >= RISK_LIMITS["min_order_amount"]

    def test_buffer_rejects_when_trimmed_slice_falls_below_min_order(self):
        cash = RISK_LIMITS["min_order_amount"]
        d = RiskManager().can_buy("AAPL", cash, {}, self._agg(), 100_000.0, cash,
                                  n_remaining_candidates=1, cash_buffer_pct=0.05)
        assert not d.approved and "min_order" in d.reason

    def test_buffer_does_not_touch_small_orders(self):
        cash = RISK_LIMITS["min_order_amount"] * 20
        alloc = RISK_LIMITS["min_order_amount"] * 2
        d = RiskManager().can_buy("AAPL", alloc, {}, self._agg(), 100_000.0, cash,
                                  n_remaining_candidates=20, cash_buffer_pct=0.05)
        assert d.approved and d.adjusted_allocation == pytest.approx(alloc)
