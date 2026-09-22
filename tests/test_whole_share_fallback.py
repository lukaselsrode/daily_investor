"""
tests/test_whole_share_fallback.py — sizing of the whole-share fallback.

2026-09-16: a $40 ladder budget into HMY ($19.41) was re-checked as a one-share
$19.41 order and lost to the $30 min_order, although 2 shares ($38.82) fit. The
fallback must size to the allocation, respect the broker's cash buffer, and skip
honestly when no whole-share quantity clears min_order.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd
import pytest

from execution.base import BrokerAdapter, OrderResult
from portfolio.harvest import HarvestManager
from portfolio.manager import PortfolioManager
from portfolio.risk import RiskManager
from util import RISK_LIMITS

MIN_ORDER = float(RISK_LIMITS["min_order_amount"])


class _Broker(BrokerAdapter):
    is_live = False

    def __init__(self, cash: float, buffer: float = 0.0):
        self._cash = cash
        self.buy_cash_buffer_pct = buffer
        self.whole_orders: list[tuple[str, int]] = []

    def buy_fractional(self, symbol, amount):
        return OrderResult(symbol, "buy", amount, 0.0, False, None, "rejected", "not fractional")

    def buy_whole(self, symbol, quantity):
        self.whole_orders.append((symbol, int(quantity)))
        return OrderResult(symbol, "buy", 0.0, float(quantity), True, "id", "filled")

    def sell(self, symbol, quantity):
        raise NotImplementedError

    def get_holdings(self):
        return {}

    def get_cash(self):
        return self._cash

    def get_portfolio_value(self):
        return 10_000.0

    def get_open_orders(self):
        return []

    def clear_orders_cache(self):
        pass


def _agg(symbol: str, price: float) -> pd.DataFrame:
    return pd.DataFrame([{
        "symbol": symbol,
        "current_price": price,
        "volume": RISK_LIMITS["min_liquidity_volume"] * 10.0,
        "dollar_vol_21d": max(RISK_LIMITS.get("min_dollar_volume", 0.0), 1.0) * 10.0,
        "sector": "Materials",
    }])


def _run(broker: _Broker, symbol: str, price: float, alloc: float, tmp_path):
    pm = PortfolioManager(broker=broker, risk=RiskManager(), harvest=HarvestManager(),
                          auto_approve=True, use_sentiment=False)
    pm._BUY_HISTORY_CSV = str(tmp_path / "buys.csv")
    purchased, failed, skipped = [], [], []
    pm._process_whole_share_queue(
        [(symbol, alloc)], _agg(symbol, price), {}, purchased, failed, skipped,
        holdings={}, portfolio_value=10_000.0,
    )
    return purchased, failed, skipped


@pytest.fixture(autouse=True)
def _fallback_enabled(monkeypatch):
    monkeypatch.setitem(RISK_LIMITS, "allow_whole_share_fallback", True)
    monkeypatch.setitem(RISK_LIMITS, "max_whole_share_buys_per_run", 3)


class TestWholeShareSizing:

    def test_buys_as_many_shares_as_the_allocation_covers(self, tmp_path):
        # one share is below min_order, two clear it — the 2026-09-16 HMY shape
        price = MIN_ORDER * 0.65
        alloc = MIN_ORDER * 1.33
        b = _Broker(cash=alloc)
        purchased, failed, skipped = _run(b, "HMY", price, alloc, tmp_path)
        assert purchased == ["HMY"] and not failed and not skipped
        assert b.whole_orders == [("HMY", 2)]

    def test_cash_buffer_reduces_share_count(self, tmp_path):
        # 2 × price fits the cash to the cent, but not once the broker's buffer applies
        price = MIN_ORDER * 0.65
        alloc = 2 * price
        b = _Broker(cash=alloc, buffer=0.05)
        _run(b, "HMY", price, alloc, tmp_path)
        assert b.whole_orders == []  # 1 share < min_order → skipped, never a doomed order

    def test_skips_when_one_share_is_below_min_order_and_two_do_not_fit(self, tmp_path):
        price = MIN_ORDER * 0.87          # BWLP shape: 1 share $25.99 vs $30 min
        alloc = MIN_ORDER * 1.33
        b = _Broker(cash=alloc)
        purchased, failed, skipped = _run(b, "BWLP", price, alloc, tmp_path)
        assert skipped == ["BWLP"] and not purchased
        assert b.whole_orders == []

    def test_skips_when_one_share_exceeds_cash(self, tmp_path):
        price = MIN_ORDER * 1.43          # B shape: $42.90 vs $40 cash
        alloc = MIN_ORDER * 1.33
        b = _Broker(cash=alloc)
        purchased, failed, skipped = _run(b, "B", price, alloc, tmp_path)
        assert skipped == ["B"] and not purchased
        assert b.whole_orders == []

    def test_single_share_may_overshoot_within_multiplier(self, tmp_path):
        mult = float(RISK_LIMITS["max_whole_share_allocation_multiplier"])
        alloc = MIN_ORDER * 1.2
        price = alloc * min(mult, 1.4) * 0.99   # > alloc, within mult× and within cash
        # cash well above the order so the live max_order_pct_of_cash / 1-per-affordable
        # cap does not trim it (that cap is exercised by the risk tests)
        b = _Broker(cash=MIN_ORDER * 20)
        purchased, *_ = _run(b, "X", price, alloc, tmp_path)
        assert purchased == ["X"]
        assert b.whole_orders == [("X", 1)]

    def test_never_exceeds_the_allocation_with_more_than_one_share(self, tmp_path):
        price = MIN_ORDER * 0.5
        alloc = MIN_ORDER * 2.9           # 5 shares fit, 6 would not
        b = _Broker(cash=alloc * 3)
        _run(b, "Y", price, alloc, tmp_path)
        assert b.whole_orders == [("Y", 5)]
