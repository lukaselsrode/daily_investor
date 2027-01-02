"""In the manual modes a "no" to an ETF purchase holds for the whole run (D34)."""

import pytest

from tests.live_rig import robinhood  # noqa: F401

STOCKS = {"AAA": 52, "BBB": 20, "CCC": 30}


def _run(rig, answer, cash=400, extra=None, prices=None, scores=None, fail=()):
    """One run in manual mode; (questions asked, broker)."""
    positions, book = rig.usual_book()
    positions |= extra or {}
    broker = rig.account(cash, positions, book | STOCKS | (prices or {}))
    broker.fail = list(fail)
    asked = []

    def reply(question):
        asked.append(question.strip())
        return "y" if answer(question) else "n"

    rig.rebalance(rig.scores({s: {} for s in STOCKS} | (scores or {})), reply)
    return asked, broker


def test_no_to_everything_places_no_order(robinhood):  # noqa: F811
    asked, broker = _run(robinhood, lambda q: False)
    assert broker.log() == [] and broker.cash == 400
    assert sum("Buy ETFs" in q for q in asked) == 1, "a declined purchase is not asked again"


def test_declined_etf_money_stays_cash(robinhood):  # noqa: F811
    """$400 with the core at target: $360 for ETFs, $40 for stocks."""
    asked, broker = _run(robinhood, lambda q: "ETF" not in q)
    assert not {o[1] for o in broker.log()} & set(robinhood.etfs)
    assert 0 < sum(o[2] for o in broker.log()) <= 40.01, broker.log()
    assert broker.cash >= 359.99
    assert all(float(q.split("$")[1].split(" ")[0]) <= 40.01 for q in asked if " of " in q)


def test_one_declined_fund_is_not_bought_by_the_sweep(robinhood):  # noqa: F811
    asked, broker = _run(robinhood, lambda q: "of SPY" not in q)
    bought = {o[1]: o[2] for o in broker.log()}
    assert "SPY" not in bought and "VOO" in bought
    assert sum(v for s, v in bought.items() if s in STOCKS) <= 40.01
    assert broker.cash >= 47.99, "the $48 meant for SPY stay cash"


@pytest.mark.parametrize("answer", ["yes", "no", "no to VOO"])
def test_the_sweep_asks(robinhood, answer):  # noqa: F811
    """The broker refuses the approved ETF orders. The sweep may try again, after a new question."""
    def reply(question):
        if question.startswith("Buy ETFs ("):
            reply.first = True
        if "left over" in question:
            reply.first = False
            return answer != "no"
        if "VOO" in question and not reply.first:
            return answer == "yes"
        return not any(f"of {s}?" in question for s in STOCKS)

    order = lambda m, u, f: m == "POST" and u.endswith("/orders/")  # noqa: E731
    fail = [[order, "403"] for _ in robinhood.etfs]
    asked, broker = _run(robinhood, reply, fail=fail)
    assert sum("left over" in q for q in asked) == 1
    swept = broker.log()
    assert {o[1] for o in broker.log()} <= set(robinhood.etfs)
    spent = {"yes": 360, "no": 0, "no to VOO": 360 - 48}[answer]
    assert 400 - broker.cash == pytest.approx(spent, abs=1)
    assert bool(swept) == (answer != "no") and ("VOO" in {o[1] for o in swept}) == (answer == "yes")


@pytest.mark.parametrize("cash", [0, 400])
@pytest.mark.parametrize("yes", [True, False])
def test_harvest_purchases_ask(robinhood, yes, cash):  # noqa: F811
    """A profit taken: the sale is approved, the harvest purchase is a question of its own."""
    import portfolio.manager as manager

    decision = {
        "should_sell": True, "severity": "soft", "exit_type": "harvest_exit", "reason": "profit",
        "percent_change": 1.5,
    }
    real = manager.evaluate_sell_candidate
    robinhood.patch.setattr(
        manager, "evaluate_sell_candidate",
        lambda symbol, *a, **k: decision if symbol == "WIN" else real(symbol, *a, **k),
    )
    share = manager.HARVEST_PARAMS["harvest_to_etfs_pct"] * 500
    asked, broker = _run(
        robinhood, lambda q: "harvest" not in q.lower() or yes, cash=cash,
        extra={"WIN": [2, 100]}, prices={"WIN": 250}, scores={"WIN": {"value_metric": 0.1}},
    )
    assert ("sell", "WIN", 500.0) in broker.log()
    assert sum("harvest ETFs" in q for q in asked) == 1
    stocks = sum(o[2] for o in broker.log() if o[0] == "buy" and o[1] in STOCKS)
    assert stocks <= 500 - share + 0.1 * cash + 0.01, "harvest money never becomes stock money"
    if not yes:
        assert broker.cash >= share - 0.01


def test_a_whole_share_does_not_reach_into_declined_money(robinhood):  # noqa: F811
    """$40 for stocks, one share costs $45: allowed as a fallback only if the $360 were free."""
    refuse = [lambda m, u, f: m == "POST" and "." in f.get("quantity", ""), "403"]
    asked, broker = _run(
        robinhood, lambda q: "ETF" not in q, fail=[refuse] * 9,
        scores={"ONE": {"value_metric": 1.3, "current_price": 45}}, prices={"ONE": 45},
    )
    assert any("of ONE" in q for q in asked) and broker.log() == []


def test_automated_mode_asks_nothing(robinhood):  # noqa: F811
    def never(question):
        raise AssertionError(question)

    robinhood.patch.setattr(robinhood.mgr, "_progress_read_input", never)
    positions, prices = robinhood.usual_book()
    broker = robinhood.account(400, positions, prices | STOCKS)
    robinhood.rebalance(robinhood.scores({s: {} for s in STOCKS}))
    assert sum(o[2] for o in broker.log() if o[1] in robinhood.etfs) == pytest.approx(360, abs=1)
