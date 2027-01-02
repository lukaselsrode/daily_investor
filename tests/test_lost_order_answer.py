"""An order whose answer is lost is looked up at the broker and never simply sent again (D36)."""

import logging

import pandas as pd
import pytest

from tests.live_rig import robinhood  # noqa: F401


def order_post(method, url, form):
    return method == "POST" and url.endswith("/orders/")


def sell_post(method, url, form):
    return order_post(method, url, form) and form["side"] == "sell"


def order_list(method, url, form):
    return method == "GET" and "/orders/?" in url


def _account(rig, cash=400, **extra):
    positions, prices = rig.usual_book()
    for symbol, (shares, cost, price) in extra.items():
        prices[symbol] = price
        if shares:
            positions[symbol] = [shares, cost]
    broker = rig.account(cash, positions, prices)
    broker.now = pd.Timestamp.now("UTC")  # its orders carry the time of day, as at the broker
    return broker


CALLS = {
    "fractional buy": (lambda b: b.buy_fractional("AAA", 50), "buy"),
    "whole buy": (lambda b: b.buy_whole("AAA", 2), "buy"),
    "fractional sale": (lambda b: b.sell("DROP", 2.5), "sell"),
    "whole sale": (lambda b: b.sell("DROP", 2), "sell"),
}


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("answer", ["lost", "502"])
def test_an_accepted_order_is_found_and_sent_once(robinhood, call, answer):  # noqa: F811
    broker = _account(robinhood, AAA=(0, 0, 20), DROP=(3, 100, 60))
    place, side = CALLS[call]
    if answer == "502":  # carried out, then a gateway error
        real = broker._answer

        def gateway(request, data, status):
            lost = order_post(request.method, request.url, {})
            if order_list(request.method, request.url, {}):  # the real list may lack the symbol
                rows = [{k: v for k, v in o.items() if k != "symbol"} for o in data["results"]]
                data = {**data, "results": rows}
            return real(request, None, 502) if lost else real(request, data, status)

        robinhood.patch.setattr(broker, "_answer", gateway)
    else:
        broker.fail = [[order_post, "lost"]]
    result = place(robinhood.broker)
    assert len(broker.orders) == 1 and broker.orders[0]["side"] == side
    assert result.success and result.order_id == broker.orders[0]["id"]


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("what, list_readable", [
    ("lost", False), ("never_arrived", False), ("never_arrived", True), ("503", False), ("503", True),
])
def test_an_order_that_cannot_be_found_is_unknown(robinhood, caplog, call, what, list_readable):  # noqa: F811
    broker = _account(robinhood, AAA=(0, 0, 20), DROP=(3, 100, 60))
    broker.fail = [[order_post, what]] + [[order_list, "503"]] * (0 if list_readable else 99)
    posts = lambda: sum(m == "POST" for m, _ in broker.requests)  # noqa: E731
    place, side = CALLS[call]
    result = place(robinhood.broker)
    assert posts() == 1, "never sent twice"
    assert (result.success, result.state, result.order_id) == (True, "unknown", None)
    assert any(r.levelno >= logging.ERROR and "UNKNOWN" in r.getMessage() for r in caplog.records)
    if side == "buy":
        spent = {"fractional buy": 50, "whole buy": 40}[call]
        assert robinhood.broker.get_cash() <= 400 - spent + 0.01
    again = place(robinhood.broker)
    assert posts() == 1 and not again.success, "nor by a later request of the same run"


def test_a_whole_share_purchase_holds_back_its_price(robinhood):  # noqa: F811
    broker = _account(robinhood, AAA=(0, 0, 20))
    broker.fail = [[order_post, "never_arrived"]]
    robinhood.broker.buy_whole("AAA", 2)
    assert robinhood.broker.get_cash() == pytest.approx(360)
    robinhood.patch.setattr(robinhood.broker._rb, "get_latest_price", lambda s: [None])
    broker.fail = [[order_post, "never_arrived"]]
    robinhood.broker.buy_whole("SPY", 1)
    assert robinhood.broker.get_cash() == 0, "price unknown: nothing more is spent"


@pytest.mark.parametrize("status, tries", [("408", 1), ("429", 3), ("404", 3), ("400", 1), ("403", 1)])
def test_a_clear_refusal_is_handled_as_before(robinhood, status, tries):  # noqa: F811
    broker = _account(robinhood, AAA=(0, 0, 20))
    broker.fail = [[order_post, status]] * 9
    result = robinhood.broker.buy_fractional("AAA", 50)
    assert sum(m == "POST" for m, _ in broker.requests) == tries
    if status == "408":  # a time-out told by the server is no refusal
        assert result.state == "unknown"
        return
    assert not result.success and result.state == "rejected"
    assert not any(order_list(m, u, {}) for m, u in broker.requests)
    broker.fail = [[order_post, "429"]]
    assert robinhood.broker.buy_fractional("AAA", 50).success and len(broker.orders) == 1


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("minutes", [-1, 0, 1])
@pytest.mark.parametrize("state", ["filled", "cancelled"])
def test_an_order_placed_by_hand_is_never_taken(robinhood, call, minutes, state):  # noqa: F811
    """Same name, side and share count, placed in the app around the same minute."""
    broker = _account(robinhood, AAA=(0, 0, 20), DROP=(5, 100, 60))
    place, side = CALLS[call]
    symbol = "AAA" if side == "buy" else "DROP"
    broker.now += pd.Timedelta(minutes=minutes)
    for shares in {"whole buy": [2], "fractional buy": [2.5, 2.625]}.get(call, [2, 2.5]):
        broker._order({"symbol": symbol, "side": side, "quantity": str(shares), "ref_id": "app"})
        broker.orders[-1]["state"] = state
    broker.fail = [[order_post, "never_arrived"]]
    result = place(robinhood.broker)
    assert (result.state, result.order_id) == ("unknown", None)


def _order_posts(robinhood):  # noqa: F811
    """The forms the real library sends to the order address."""
    forms, real = [], robinhood.broker._rb.helper.SESSION.post
    robinhood.patch.setattr(robinhood.broker._rb.helper.SESSION, "post", lambda url, *a, **k: (
        forms.append(k.get("json") or k.get("data")) if url.endswith("/orders/") else None,
        real(url, *a, **k))[1])
    return forms


@pytest.mark.parametrize("call", CALLS)
def test_the_installed_library_sends_our_ref_id(robinhood, monkeypatch, caplog, call):  # noqa: F811
    """If this fails after an update of robin_stocks, lost orders are no longer recognised."""
    _account(robinhood, AAA=(0, 0, 20), DROP=(3, 100, 60))
    library = robinhood.broker._rb.orders
    before, forms = library.uuid4, _order_posts(robinhood)
    monkeypatch.setattr("execution.robinhood.uuid4", lambda: "our-own-id")
    CALLS[call][0](robinhood.broker)
    assert [f["ref_id"] for f in forms] == ["our-own-id"]
    assert library.uuid4 is before, "given back"
    assert not any("ref_id" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("change", ["renamed", "unused"])
def test_a_changed_library_is_reported_and_matches_nothing(robinhood, caplog, change):  # noqa: F811
    broker = _account(robinhood, AAA=(0, 0, 20))
    library = robinhood.broker._rb.orders
    if change == "renamed":
        real = library.uuid4
        robinhood.patch.delattr(library, "uuid4")
        robinhood.patch.setitem(vars(__import__("builtins")), "uuid4", real)
    else:  # it makes the id some other way
        source = library.order_buy_fractional_by_price

        def other_way(*args, **kwargs):
            ours, library.uuid4 = library.uuid4, lambda: "made by the library"
            try:
                return source(*args, **kwargs)
            finally:
                library.uuid4 = ours

        robinhood.patch.setattr(library, "order_buy_fractional_by_price", other_way)
    broker._order({"symbol": "AAA", "side": "buy", "quantity": "1"})  # listed without a ref_id
    broker.fail = [[order_post, "lost"]]
    result = robinhood.broker.buy_fractional("AAA", 50)
    assert len(broker.orders) == 2, "the order itself still goes out"
    assert result.state == "unknown"
    assert any(r.levelno >= logging.ERROR and "ref_id" in r.getMessage() for r in caplog.records)


def test_a_late_listing_frees_the_money(robinhood):  # noqa: F811
    """The order shows up minutes later: from then on the broker's own figures count."""
    broker = _account(robinhood, AAA=(0, 0, 20))
    broker.fail = [[order_post, "lost"]] + [[order_list, "503"]] * 99
    robinhood.broker.buy_fractional("AAA", 50)
    assert robinhood.broker.get_cash() == pytest.approx(300)  # taken and still held back
    broker.fail = []
    assert robinhood.broker.get_cash() == pytest.approx(350)


def test_a_late_listing_of_an_order_still_open(robinhood):  # noqa: F811
    broker = _account(robinhood, AAA=(0, 0, 20))
    broker.fill = False
    assert robinhood.broker.get_open_orders() == []  # read once per run and kept
    broker.fail = [[order_post, "lost"]] + [[order_list, "503"]] * 99
    robinhood.broker.buy_fractional("AAA", 50)
    broker.fail = []
    robinhood.broker.get_cash()
    assert [o["id"] for o in robinhood.broker.get_open_orders()] == [broker.orders[0]["id"]]


def _run(rig, fail, **extra):
    broker = _account(rig, **extra)
    broker.fail = list(fail)
    rows = {s: {} for s in extra if s not in ("DROP",)}
    if "DROP" in extra:
        rows["DROP"] = {"value_metric": 1.2, "sector": "Finance"}
    rig.rebalance(rig.scores(rows))
    return broker


@pytest.mark.parametrize("lost", [1, 3])
@pytest.mark.parametrize("list_readable", [True, False])
def test_a_week_with_lost_answers_spends_the_same(robinhood, lost, list_readable):  # noqa: F811
    stocks = {"AAA": (0, 0, 20), "BBB": (0, 0, 20)}
    fail = [[order_post, "lost"]] * lost
    fail += [[order_list, "503"]] * (0 if list_readable else 999)
    broker = _run(robinhood, fail, **stocks)
    per_name = pd.Series([o["dollars"] for o in broker.orders],
                         [o["symbol"] for o in broker.orders]).groupby(level=0).agg(["sum", "size"])
    assert (per_name["size"] == 1).all(), per_name
    assert per_name["sum"]["SPY"] == pytest.approx(48, abs=0.5)
    etf = sum(o[2] for o in broker.log() if o[1] in robinhood.etfs)
    assert etf == pytest.approx(360, abs=1)


@pytest.mark.parametrize("list_readable", [True, False])
def test_a_lost_sale_is_not_bought_back(robinhood, list_readable):  # noqa: F811
    fail = [[sell_post, "lost"]] + [[order_list, "503"]] * (0 if list_readable else 999)
    broker = _run(robinhood, fail, DROP=(2, 100, 60), AAA=(0, 0, 20))
    assert [o for o in broker.log() if o[1] == "DROP"] == [("sell", "DROP", 120.0)]
    assert robinhood.manager()._load_sell_history()["DROP"][1] is True, "the loss is on record"


@pytest.mark.parametrize("list_readable", [True, False])
def test_a_sale_that_never_arrived(robinhood, list_readable):  # noqa: F811
    """Nothing is sent again in this run, whatever the list says. The sale is for a human."""
    fail = [[sell_post, "never_arrived"]] + [[order_list, "503"]] * (0 if list_readable else 999)
    broker = _run(robinhood, fail, DROP=(2, 100, 60), AAA=(0, 0, 20))
    assert [o for o in broker.log() if o[1] == "DROP"] == []
    assert sum(m == "POST" for m, _ in broker.requests) == len(broker.orders) + 1


def test_the_end_of_the_run_names_what_is_unknown(robinhood, caplog):  # noqa: F811
    broker = _account(robinhood, AAA=(0, 0, 20))
    broker.fail = [[order_post, "never_arrived"]]
    robinhood.broker.buy_fractional("AAA", 50)
    caplog.clear()
    robinhood.broker.reconcile_run_orders()
    assert any("AAA" in r.getMessage() and r.levelno >= logging.ERROR for r in caplog.records)
    assert robinhood.broker.get_cash() == pytest.approx(400), "the next run starts afresh"
