"""One check decides whether anything may be bought; profit-taking money obeys it too (D35, D37)."""

import pytest

from tests.live_rig import robinhood  # noqa: F401

HARVEST = dict(should_sell=True, severity="soft", exit_type="harvest_exit", reason="x", percent_change=1.2)
HOLD = dict(should_sell=False, severity=None, exit_type=None, reason="", percent_change=0.1)


def _sell_win(rig):
    positions, prices = rig.usual_book()
    broker = rig.account(0, positions | {"WIN": [4, 40]}, prices | {"WIN": 90})
    rig.patch.setattr(rig.mgr, "evaluate_sell_candidate",
                      lambda s, *a, **k: dict(HARVEST if s == "WIN" else HOLD))
    rig.scores({"WIN": {"value_metric": 0.5}})
    return rig.manager(), broker


@pytest.mark.parametrize("name, why", [
    ("_holdings_short", "Holdings list incomplete"), ("cash_unknown", "Cash unknown"),
])
def test_either_reason_keeps_the_sale_money_apart(robinhood, name, why):  # noqa: F811
    manager, broker = _sell_win(robinhood)
    if name == "cash_unknown":
        robinhood.patch.setattr(robinhood.broker, name, True, raising=False)
    else:  # reading the list sets this one, so it is set after the read
        judge = robinhood.mgr.evaluate_sell_candidate

        def after_the_read(*args, **kwargs):
            manager._holdings_short = True
            return judge(*args, **kwargs)

        robinhood.patch.setattr(robinhood.mgr, "evaluate_sell_candidate", after_the_read)
    manager.sell_cycle()
    assert broker.log() == [("sell", "WIN", 360.0)]
    assert manager._purchases_off() == why and manager._purchases_blocked()
    assert manager._etf_unfilled_this_run == pytest.approx(306)


def test_without_a_reason_nothing_changes(robinhood):  # noqa: F811
    manager, broker = _sell_win(robinhood)
    manager.sell_cycle()
    assert manager._purchases_off() is None and not manager._purchases_blocked()
    assert manager._etf_unfilled_this_run == 0
    assert sum(o[2] for o in broker.log() if o[0] == "buy") == pytest.approx(306, abs=0.1)
