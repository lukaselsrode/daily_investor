"""A holding missing from the broker's list is noticed, retried and never traded around (D35)."""

import logging

import pandas as pd
import pytest

from tests.live_rig import robinhood  # noqa: F401


def quote(symbol):
    return lambda method, url, form: "/quotes/" in url and f"symbols={symbol}" in url


def leave_out(rig, builds):
    """{number of the build: symbol}: that build_holdings() call comes back without the symbol.
    A failed quote does this too, but sale and purchase orders ask for quotes as well."""
    rb, calls = rig.broker._rb, []
    real = rb.build_holdings

    def build():
        calls.append(1)
        return {s: h for s, h in real().items() if s != builds.get(len(calls))}

    rig.patch.setattr(rb, "build_holdings", build)
    return calls


def positions_call(method, url, form):
    return "/positions/" in url


def _week(rig, fail, extra=None, prices=None, scores=None, cash=400, core=12240.0):
    positions, book = rig.usual_book()
    positions |= extra or {}
    broker = rig.account(cash, positions, book | {"AAA": 20} | (prices or {}))
    for etf in rig.etfs:
        broker.pos[etf][0] = core / len(rig.etfs) / 100
    broker.fail = list(fail)
    rig.rebalance(rig.scores({"AAA": {}} | (scores or {})))
    return broker


def _peaks(rig):
    table = pd.read_csv(rig.mgr.PortfolioManager._PEAK_PRICES_CSV)
    return dict(zip(table["symbol"], table["peak_price"]))


def _save_peaks(rig, peaks):
    path = rig.mgr.PortfolioManager._PEAK_PRICES_CSV
    pd.DataFrame(peaks.items(), columns=["symbol", "peak_price"]).to_csv(path, index=False)


def _forget(rig):
    import os

    for name in ("_SELL_HISTORY_CSV", "_BUY_HISTORY_CSV"):
        path = getattr(rig.mgr.PortfolioManager, name)
        if os.path.exists(path):
            os.unlink(path)


DROP = {"extra": {"DROP": [3, 100]}, "prices": {"DROP": 60}, "scores": {"DROP": {"value_metric": 0.2}}}


@pytest.mark.parametrize("n", range(1, 9))
def test_one_failed_request_changes_no_order(robinhood, n):  # noqa: F811
    want = _week(robinhood, [], **DROP).log()
    _forget(robinhood)
    leave_out(robinhood, {n: "DROP"})
    got = _week(robinhood, [], **DROP).log()
    assert got == want and ("sell", "DROP", 180.0) in want


def test_a_peak_survives_while_its_holding_cannot_be_read(robinhood, caplog):  # noqa: F811
    """Cost 100, peak 200, price 170. The quote fails all week; at 150 a week later it is sold."""
    win = {"extra": {"WIN": [3, 100]}, "scores": {"WIN": {"value_metric": 0.2}}}
    _save_peaks(robinhood, {"WIN": 200.0, "GONE": 50.0})
    broker = _week(robinhood, [[quote("WIN"), "429"]] * 500, prices={"WIN": 170}, **win)
    assert broker.log() == [], "no purchase rests on a list without WIN"
    assert _peaks(robinhood)["WIN"] == 200.0
    loud = [r for r in caplog.records if r.levelno >= logging.ERROR and "WIN" in r.getMessage()]
    assert loud
    broker = _week(robinhood, [], prices={"WIN": 150}, **win)
    assert ("sell", "WIN", 450.0) in broker.log() and "GONE" not in _peaks(robinhood)


def test_other_names_are_still_sold(robinhood):  # noqa: F811
    both = {
        "extra": {"DROP": [3, 100], "WIN": [3, 100]}, "prices": {"DROP": 60, "WIN": 170},
        "scores": {"DROP": {"value_metric": 0.2}, "WIN": {"value_metric": 0.2}},
    }
    broker = _week(robinhood, [[quote("WIN"), "429"]] * 500, **both)
    assert broker.log() == [("sell", "DROP", 180.0)]


@pytest.mark.parametrize("symbol", ["SPY", "H3"])
def test_a_missing_name_stops_every_purchase(robinhood, symbol):  # noqa: F811
    assert _week(robinhood, [[quote(symbol), "503"]] * 500).log() == []


@pytest.mark.parametrize("status", ["503", "lost"])
def test_positions_list_unreadable(robinhood, caplog, status):  # noqa: F811
    _save_peaks(robinhood, {"DROP": 200.0})
    broker = _week(robinhood, [[positions_call, status]] * 500, **DROP)
    assert broker.log() == [] and _peaks(robinhood) == {"DROP": 200.0}
    assert any("could not be read" in r.getMessage() for r in caplog.records)


def test_only_the_check_fails(robinhood):  # noqa: F811
    """The holdings arrive, the list to compare them with does not: sales yes, purchases no."""
    robinhood.patch.setattr(robinhood.broker, "_open_positions", lambda: None)
    broker = _week(robinhood, [], **DROP)
    assert broker.log() == [("sell", "DROP", 180.0)]


@pytest.mark.parametrize("later", [1, 2])
def test_the_list_recovers_during_the_run(robinhood, later):  # noqa: F811
    """H3 is missing in the sell phase (1) and when the money is split (2). Case 2: pass 1 sells
    DROP and buys nothing, and pass 2 splits the new money between ETFs and stocks as a normal
    first pass does, instead of giving all of it to stocks."""
    tries = robinhood.broker._HOLDINGS_TRIES  # the snapshot takes all of them, the sell phase one
    normal = _week(robinhood, [], core=13200, **DROP)
    _forget(robinhood)
    leave_out(robinhood, dict.fromkeys(range(1, tries + later + 1), "H3"))
    broker = _week(robinhood, [], core=13200, **DROP)
    etf, late = (sum(o[2] for o in b.log() if o[1] in robinhood.etfs) for b in (normal, broker))
    assert broker.log()[0] == ("sell", "DROP", 180.0)
    assert late == pytest.approx(etf) == pytest.approx(360, abs=1)
    assert sorted(broker.log()) == sorted(normal.log())


@pytest.mark.parametrize("cooldown", [0, 21])
def test_no_stock_purchase_in_a_later_pass(robinhood, cooldown):  # noqa: F811
    """The list goes short after the split. With and without a cooldown it is read elsewhere."""
    positions, prices = robinhood.usual_book()
    params = {**robinhood.mgr.CANDIDATE_ROTATION_PARAMS, "buy_cooldown_days": cooldown}
    robinhood.patch.setattr(robinhood.mgr, "CANDIDATE_ROTATION_PARAMS", params)
    table = robinhood.scores({"AAA": {}})
    for failures in (0, 99):
        broker = robinhood.account(400, positions, prices | {"AAA": 20})
        broker.fail = [[quote("H3"), "429"]] * failures
        bought, _, _ = robinhood.manager().buy_cycle(table, is_first_iteration=False)
        assert bought == ([] if failures else ["AAA"]) and len(broker.log()) == len(bought)
        _forget(robinhood)


def test_tries_that_each_lack_another_name(robinhood):  # noqa: F811
    positions, prices = robinhood.usual_book()
    robinhood.account(400, positions, prices)
    calls = leave_out(robinhood, {1: "H3", 2: "H4", 3: "H5"})
    whole = robinhood.broker.get_holdings()
    assert type(whole) is dict and set(whole) == set(positions) and len(calls) == 2


def test_tries_are_bounded(robinhood):  # noqa: F811
    """Three tries for a name without a quote, then one per later look at the list."""
    positions, prices = robinhood.usual_book()
    broker = robinhood.account(400, positions, prices)
    broker.fail = [[quote("H3"), "429"]] * 100
    tried = []
    for _ in range(3):
        before = len(broker.fail)
        assert robinhood.broker.get_holdings().missing.keys() == {"H3"}
        tried.append(before - len(broker.fail))
    assert tried == [3 + 1, 1 + 1, 1 + 1], "each time one more to tell why it is missing"
    broker.fail = []
    whole = robinhood.broker.get_holdings()
    assert type(whole) is dict and set(whole) == set(positions)
    broker.fail = [[positions_call, "503"]] * 100
    assert robinhood.broker.get_holdings().missing == {} and len(broker.fail) == 100 - 6


def test_an_empty_account_can_start(robinhood):  # noqa: F811
    broker = robinhood.account(400, {}, {"AAA": 20} | dict.fromkeys(robinhood.etfs, 100.0))
    robinhood.rebalance(robinhood.scores({"AAA": {}}))
    assert len(broker.log()) > 3


def test_a_thesis_streak_survives(robinhood):  # noqa: F811
    from portfolio.thesis_confirm_tracker import load_weak_streak, save_weak_streak

    save_weak_streak({"WIN": 1, "GONE": 1})
    _week(robinhood, [[quote("WIN"), "429"]] * 500, extra={"WIN": [3, 100]}, prices={"WIN": 99})
    assert load_weak_streak().get("WIN") == 1


def test_requests(robinhood):  # noqa: F811
    """30 positions, nothing fails. Before D35: more than 2,000 requests."""
    extra = {f"K{i}": [0.9, 90] for i in range(13)}
    broker = _week(robinhood, [], extra=extra, prices=dict.fromkeys(extra, 100),
                   scores={"AAA": {"value_metric": 0}})
    assert len(broker.pos) == 30 and len(broker.requests) < 1000
