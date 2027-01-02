"""Profit-taking on an incomplete holdings list: the sale goes on, its fund purchase waits (D35)."""

import pytest

from tests.live_rig import robinhood  # noqa: F401

HARVEST = dict(should_sell=True, severity="soft", exit_type="harvest_exit", reason="x", percent_change=1.2)
TRIM = HARVEST | dict(exit_type="trim_exit", trim_fraction=0.5)
KEPT = {"harvest": 360 * 0.85, "trim": 180 * 0.85 * 0.85}


def _book(rig, cash=0, lacking="H1", lasts=lambda look: True):
    """WIN is worth $360. `lacking` has no quote at the looks at the holdings chosen by `lasts`."""
    positions, prices = rig.usual_book()
    broker = rig.account(cash, positions | {"WIN": [4, 40]}, prices | {"WIN": 90, "AAA": 20, "BBB": 20})
    real, looks = rig.broker.get_holdings, []
    dead = lambda m, u, f: "/quotes/" in u and f"symbols={lacking}" in u  # noqa: E731

    def look():
        looks.append(1)
        broker.fail = [[dead, "404"]] * 50 if lasts(len(looks)) else []
        try:
            return real()
        finally:
            broker.fail = []

    rig.patch.setattr(rig.broker, "get_holdings", look)
    return broker


def _week(rig, kind, decisions=None):
    decide = {"WIN": HARVEST if kind == "harvest" else TRIM} if decisions is None else decisions
    hold = dict(should_sell=False, severity=None, exit_type=None, reason="", percent_change=0.1)
    rig.patch.setitem(rig.mgr.EXIT_DECISION_PARAMS, "trim_enabled", True)
    rig.patch.setattr(rig.mgr, "evaluate_sell_candidate", lambda s, *a, **k: dict(decide.get(s, hold)))
    rig.rebalance(rig.scores({"AAA": {}, "BBB": {}, "WIN": {"value_metric": 0.5}}))


def _funds(rig, broker):
    return sum(o[2] for o in broker.log() if o[0] == "buy" and o[1] in rig.etfs)


@pytest.mark.parametrize("kind", KEPT)
@pytest.mark.parametrize("lacking", ["H1", "SPY"])
def test_the_sale_goes_on_and_nothing_is_bought(robinhood, caplog, kind, lacking):  # noqa: F811
    """Parity's case: $306 of two core funds were bought from a harvest of $360."""
    broker = _book(robinhood, lacking=lacking)
    _week(robinhood, kind)
    sales = broker.log()
    assert sales and all(o[:2] == ("sell", "WIN") for o in sales)
    assert broker.cash == pytest.approx(sum(o[2] for o in sales), abs=0.05)
    first = f"${KEPT[kind]:,.2f} of sale money meant for ETFs"
    assert any(first in r.getMessage() for r in caplog.records)


def test_a_whole_list_buys_as_before(robinhood):  # noqa: F811
    broker = _book(robinhood, lasts=lambda look: False)
    _week(robinhood, "harvest")
    assert _funds(robinhood, broker) >= 305


@pytest.mark.parametrize("core, used", [(12240, True), (14000, False)])
def test_money_kept_early_in_a_run_does_not_go_to_stocks(robinhood, core, used):  # noqa: F811
    """Looks: 1 start, 2 sell phase (short), then whole again. Stocks get the free $54 only, also
    when the funds are above their target and the rest therefore stays cash."""
    broker = _book(robinhood, lasts=lambda look: look == 2)
    for etf in robinhood.etfs:
        broker.pos[etf][0] = core / len(robinhood.etfs) / 100
    _week(robinhood, "harvest")
    stocks = sum(o[2] for o in broker.log(*robinhood.etfs) if o[0] == "buy")
    assert 0 < stocks <= 360 - KEPT["harvest"] + 0.01
    assert ("sell", "WIN", 360.0) in broker.log()
    assert (_funds(robinhood, broker) > 100) is used and (broker.cash > 300) is not used


def test_the_next_run_deposits_less_and_splits_as_usual(robinhood):  # noqa: F811
    """$360 wait. Next week only $40 are deposited, and $400 are spent once: as with any cash."""
    rig = robinhood
    broker = _book(rig)
    _week(rig, "harvest")
    assert broker.cash == pytest.approx(360)
    rig.patch.setattr(rig.broker, "get_holdings", type(rig.broker).get_holdings.__get__(rig.broker))
    rig.patch.setattr(rig.main, "AUTO_APPROVE", True)
    rig.main.add_funds_to_account(target_amount=400)
    assert broker.transfers == pytest.approx([40])
    done = len(broker.orders)
    _week(rig, "harvest", decisions={})
    later = broker.orders[done:]
    funds = sum(o["dollars"] for o in later if o["symbol"] in rig.etfs)
    spent = sum(o["dollars"] for o in later)
    assert 390 <= spent <= 400 and funds == pytest.approx(360, abs=12)
