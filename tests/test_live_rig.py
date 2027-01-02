"""The invented Robinhood of `live_rig.py` behaves like an account, so the tests built on it mean something."""

from tests.live_rig import robinhood  # noqa: F401


def test_a_whole_week(robinhood):  # noqa: F811
    positions, prices = robinhood.usual_book()
    positions["DROP"], prices["DROP"], prices["AAA"] = [3, 100], 60, 20
    broker = robinhood.account(400, positions, prices)
    value = broker.equity()
    robinhood.rebalance(robinhood.scores({"DROP": {"value_metric": 0.2}, "AAA": {}}))
    assert ("sell", "DROP", 180.0) in broker.log()
    assert "AAA" in {o[1] for o in broker.log(*robinhood.etfs)} and "DROP" not in broker.pos
    assert set(robinhood.etfs) & {o[1] for o in broker.log()}
    assert broker.cash >= -0.01 and abs(broker.equity() - value) < 1e-6
