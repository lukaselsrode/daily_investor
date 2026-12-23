from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from cli.run_dashboard import RunState
from core import progress
from execution.robinhood import RobinhoodBroker


@pytest.mark.parametrize(
    "method,side", [("buy_fractional", "buy"), ("buy_whole", "buy"), ("sell", "sell")]
)
def test_reconcile_only_unsettled_run_ids(monkeypatch, method, side):
    monkeypatch.setattr("execution.robinhood.time.sleep", lambda _: None)
    broker = object.__new__(RobinhoodBroker)
    broker._ORDER_SETTLE_TIMEOUT_S = 0
    post = Mock(return_value={"id": "exact", "state": "confirmed"})
    poll = Mock(
        side_effect=[
            {"id": "exact", "state": "queued"},
            {"id": "exact", "state": "filled", "average_price": "12.5", "cumulative_quantity": "2"},
        ]
    )
    broker._rb = SimpleNamespace(
        orders=SimpleNamespace(
            order_buy_fractional_by_price=post, order_buy_market=post, get_stock_order_info=poll
        ),
        order_sell_market=post,
        get_instruments_by_symbols=lambda s: [],
        get_open_stock_positions=lambda: [{"symbol": "ABC", "quantity": "2"}],
    )
    state = RunState()
    with progress.reporting_to(state):
        result = getattr(broker, method)("ABC", 2)
        assert result.success and state.snapshot()["orders_by_state"] == {"pending": 1}
        broker.reconcile_run_orders()
        broker.reconcile_run_orders()
    (rec,) = state.snapshot()["orders"]
    assert rec["side"] == side and rec["state"] == "filled" and rec["filled_amount"] == 25
    assert rec["filled_quantity"] == 2
    assert post.call_count == 1 and poll.call_count == 2


def test_reconciliation_unknown_and_partial(monkeypatch):
    monkeypatch.setattr("execution.robinhood.time.sleep", lambda _: None)
    broker = object.__new__(RobinhoodBroker)
    broker._ORDER_SETTLE_TIMEOUT_S = 0
    broker._rb = SimpleNamespace(
        orders=SimpleNamespace(
            order_buy_market=Mock(
                side_effect=[{"id": "a", "state": "queued"}, {"detail": "rejected"}]
            ),
            get_stock_order_info=Mock(
                side_effect=[
                    {
                        "id": "a",
                        "state": "partially_filled",
                        "cumulative_quantity": "1",
                        "average_price": "10",
                    },
                    {"id": "wrong", "state": "filled"},
                ]
            ),
        )
    )
    state = RunState()
    with progress.reporting_to(state):
        broker.buy_whole("ABC", 2)
        broker.buy_whole("XYZ", 3)
        broker.reconcile_run_orders()
    assert state.snapshot()["orders_by_state"] == {"partial": 1, "failed": 1}
    assert state.snapshot()["confirmed_buy_amount"] == 10


def test_timeout_without_id_is_not_a_rejection_and_never_retried_by_observer():
    from execution.order_observer import OrderObserver

    state = RunState()
    read = Mock()
    with progress.reporting_to(state):
        observer = OrderObserver(state)
        observer.submitted("AAA", "buy", {"detail": "timeout"}, amount=80)
        observer.reconcile(read)
    read.assert_not_called()
    state.finish_stages()
    r = state.snapshot()
    assert r["submitted"] == 0 and r["confirmed_buy_amount"] is None
    assert r["outcome"] == "BLOCKED" and r["orders_by_state"] == {"unknown": 1}


def test_reused_broker_does_not_poll_prior_run():
    broker = object.__new__(RobinhoodBroker)
    read = Mock()
    broker._rb = SimpleNamespace(orders=SimpleNamespace(get_stock_order_info=read))
    with progress.reporting_to(RunState()):
        broker._report_order(
            "submitted", "AAA", "sell", {"id": "old", "state": "confirmed"}, quantity=2
        )
    state = RunState()
    with progress.reporting_to(state):
        broker.reconcile_run_orders()
    read.assert_not_called()
    assert not state.book.orders


def test_fractional_sell_partial_then_cancelled(monkeypatch):
    monkeypatch.setattr("execution.robinhood.time.sleep", lambda s: None)
    broker = object.__new__(RobinhoodBroker)
    broker._ORDER_SETTLE_TIMEOUT_S = 0
    post = Mock(return_value={"id": "s", "state": "confirmed"})
    read = Mock(
        side_effect=[
            {
                "id": "s",
                "state": "partially_filled",
                "cumulative_quantity": "0.2",
                "average_price": "25",
            },
            {"id": "s", "state": "cancelled"},
        ]
    )
    broker._rb = SimpleNamespace(
        orders=SimpleNamespace(order_sell_fractional_by_quantity=post, get_stock_order_info=read),
        get_instruments_by_symbols=lambda s: [],
        get_open_stock_positions=lambda: [{"symbol": "AAA", "quantity": "0.5"}],
    )
    state = RunState()
    with progress.reporting_to(state):
        broker.sell("AAA", 1)
        broker.reconcile_run_orders()
    state.finish_stages()
    r = state.snapshot()
    assert r["orders_by_state"] == {"cancelled": 1} and r["outcome"] == "PARTIALLY EXECUTED"
    assert r["orders"][0]["requested_quantity"] == 0.5 and r["orders"][0]["filled_amount"] == 5
    assert r["confirmed_buy_amount"] is None and post.call_count == 1
