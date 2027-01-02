"""An open-order list that cannot be read is not an empty one (D39c)."""

import logging

import pytest

from execution.base import UnknownCash
from tests.live_rig import robinhood  # noqa: F401


def order_list(method, url, form):
    return method == "GET" and "/orders/" in url


def _account(rig, cash=400, extra=None, prices=None):
    positions, book = rig.usual_book()
    broker = rig.account(cash, positions | (extra or {}), book | {"AAA": 20, "BBB": 20} | (prices or {}))
    broker.fill = False  # every order stays open, and the cash stays in the account
    return broker


def _week(rig, fail, **kw):
    broker = _account(rig, **kw)
    broker.fail = list(fail)
    rig.rebalance(rig.scores({"AAA": {}, "BBB": {}}))
    return broker


def _bought(broker):
    return sum(o["dollars"] for o in broker.orders if o["side"] == "buy")


@pytest.mark.parametrize("answer", ["503", "429", "lost"])
def test_waiting_purchases_are_not_spent_twice(robinhood, answer):  # noqa: F811
    broker = _week(robinhood, [[order_list, answer]] * 999)
    assert _bought(broker) <= 400


@pytest.mark.parametrize("answer", ["503", "lost"])
def test_unread_orders_make_the_cash_unknown(robinhood, caplog, answer):  # noqa: F811
    broker = _account(robinhood)
    broker.fail = [[order_list, answer]] * 999
    assert isinstance(robinhood.broker.get_cash(), UnknownCash)
    assert any(r.levelno >= logging.ERROR and "CASH UNKNOWN" in r.getMessage() for r in caplog.records)
    broker.fail = []
    assert robinhood.broker.get_cash() == 400, "readable again"


def test_sales_still_run(robinhood):  # noqa: F811
    broker = _week(robinhood, [[order_list, "503"]] * 999, extra={"DROP": [3, 100]}, prices={"DROP": 60})
    assert broker.log() == [("sell", "DROP", 180.0)]


@pytest.mark.parametrize("failures", [1, 2])
def test_a_short_failure_changes_nothing(robinhood, failures):  # noqa: F811
    want = _week(robinhood, []).log()
    for path in ("_BUY_HISTORY_CSV", "_SELL_HISTORY_CSV"):
        import pathlib

        pathlib.Path(getattr(robinhood.mgr.PortfolioManager, path)).unlink(missing_ok=True)
    got = _week(robinhood, [[order_list, "503"]] * failures).log()
    assert got == want and want


def test_tries_are_bounded(robinhood):  # noqa: F811
    broker = _account(robinhood)
    broker.fail = [[order_list, "503"]] * 999
    tried = []
    for _ in range(3):
        before = len(broker.requests)
        robinhood.broker.get_cash()
        tried.append(sum(order_list(m, u, {}) for m, u in broker.requests[before:]))
    assert tried == [3, 1, 1]


@pytest.mark.parametrize("gap", [{"price": None}, {"quantity": None}, {"price": "market"}])
def test_an_order_without_a_usable_amount_is_named(robinhood, caplog, gap):  # noqa: F811
    """A limit order by dollar amount, placed in the app, blocks every run while it waits."""
    _account(robinhood)
    row = {"side": "buy", "state": "confirmed", "type": "limit", "quantity": "2", "price": "20",
           "cancel": "x", "created_at": "2025-03-04T15:00:00Z"} | gap
    sound = row | {"instrument": "https://api.robinhood.com/instruments/BBB/", "quantity": "1", "price": "5"}
    row["instrument"] = sound["instrument"].replace("BBB", "AAA")
    robinhood.patch.setattr(robinhood.broker._rb.orders, "get_all_open_stock_orders", lambda: [sound, row])
    assert isinstance(robinhood.broker.get_cash(), UnknownCash)
    (line,) = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert "limit order to buy AAA, placed 2025-03-04" in line and "cancel it in the app" in line
    assert "BBB" not in line


def test_profit_money_stays_cash_while_the_orders_are_unread(robinhood):  # noqa: F811
    """Cash is unknown then too, and the shared check keeps the fund money back."""
    take = dict(should_sell=True, severity="soft", exit_type="harvest_exit", reason="x", percent_change=1.2)
    hold = dict(should_sell=False, severity=None, exit_type=None, reason="", percent_change=0.1)
    robinhood.patch.setattr(robinhood.mgr, "evaluate_sell_candidate",
                            lambda s, *a, **k: dict(take if s == "WIN" else hold))
    broker = _week(robinhood, [[order_list, "503"]] * 999, extra={"WIN": [6, 40]}, prices={"WIN": 90})
    assert broker.log() == [("sell", "WIN", 540.0)]
