"""Run the real rebalance loop, with simulated cash and immutable source data."""

from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from cli.run_dashboard import RunState
from core import progress
from execution.paper import PaperBroker
from execution.robinhood import RobinhoodBroker
from portfolio import manager
from portfolio.harvest import HarvestManager
from portfolio.risk import RiskManager


def _manager(broker):
    return manager.PortfolioManager(
        broker=broker,
        risk=RiskManager(),
        harvest=HarvestManager(),
        auto_approve=True,
        use_sentiment=False,
    )


def test_buy_universe_and_screen_counts(monkeypatch):
    broker = PaperBroker(starting_cash=10000, price_lookup=lambda s: 50)
    pm = _manager(broker)
    monkeypatch.setattr(manager, "read_data_as_pd", lambda *a: pd.DataFrame())
    df = pd.DataFrame(
        {
            "symbol": ["AAA", "BBB", "CCC"],
            "instrument_type": ["etp", "stock", "stock"],
            "volume": [100000000, 0, 100000000],
            "value_metric": [0.0, 0.0, 0.0],
        }
    )
    state = RunState()
    with progress.reporting_to(state):
        pm.buy_cycle(df, is_first_iteration=False, regime="bullish")
    funnel = {f["label"]: f["count"] for f in state.snapshot()["funnel"]}
    assert funnel["Buy universe"] == 3 and funnel["Non-funds"] == 2 and funnel["Share volume"] == 1
    assert any(k.startswith("Score") and n == 0 for k, n in funnel.items())
    assert state.book.allocation["stock_budget"] == 10000 and not state.book.orders


def test_sweep_is_a_real_order_not_a_decision(monkeypatch):
    monkeypatch.setattr(manager, "ETFS", ["ETF"])
    monkeypatch.setattr(manager, "log_cash_sweep", lambda *a, **kw: None)
    monkeypatch.setattr(manager, "read_data_as_pd", lambda *a: pd.DataFrame())
    monkeypatch.setattr("execution.robinhood.time.sleep", lambda s: None)
    broker = object.__new__(RobinhoodBroker)
    broker.get_cash = Mock(side_effect=[1000.0, 1000.0, 920.0])
    broker.get_holdings = Mock(side_effect=[{}, {"ETF": {"equity": 80}}])
    broker.get_portfolio_value = lambda: 1000.0
    broker.clear_orders_cache = lambda: None
    post = Mock(return_value={"id": "sweep", "state": "confirmed"})
    read = Mock(
        return_value={"id": "sweep", "state": "filled", "executed_notional": {"amount": "80.00"}}
    )
    broker._rb = SimpleNamespace(
        orders=SimpleNamespace(order_buy_fractional_by_price=post, get_stock_order_info=read)
    )
    pm = _manager(broker)
    monkeypatch.setattr(pm, "_compute_etf_sweep_amount", lambda *a: 80)
    monkeypatch.setattr(pm, "_etf_weighted_split", lambda *a: {"ETF": 80})
    monkeypatch.setattr(manager, "MAX_ITERATIONS", 0)  # the sweep alone
    state = RunState()
    with progress.reporting_to(state):
        pm.rebalance(pd.DataFrame(), regime="bullish")
        broker.reconcile_run_orders()
    r = state.snapshot()
    assert r["opening"]["cash"] == 1000 and r["allocation"]["cash"] == 920
    assert r["allocation"]["etf"] == 80 and r["allocation"]["sweep_budget"] == 80
    assert r["confirmed_by_sleeve"] == {"ETF": pytest.approx(80)} and not r["decisions"]
    assert post.call_count == read.call_count == 1
