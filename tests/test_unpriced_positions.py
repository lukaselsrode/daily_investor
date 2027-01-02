"""One position the broker can never price stops purchases for two weekly runs, not for good (D35)."""

import datetime
import json
import pathlib

import pytest

import util
from portfolio import unpriced
from tests.live_rig import robinhood  # noqa: F401

DAY = datetime.date(2025, 1, 6)


def quote(symbol):
    return lambda method, url, form: "/quotes/" in url and f"symbols={symbol}" in url


def _position(reason="no price", quantity="3", cost="100"):
    return {"quantity": quantity, "average_buy_price": cost, "reason": reason}


def _counts(days, reasons=None, symbol="GONE", funds=(), last=None):
    """Whether the name still stops purchases on each of the days."""
    reasons = reasons or ["no price"] * len(days)
    return [
        not unpriced.note({symbol: _position(why)} if why else {}, lambda: last or {}, funds,
                          DAY + datetime.timedelta(days=d))
        for d, why in zip(days, reasons)
    ]


@pytest.mark.parametrize("days, blocked", [
    ([0, 7, 14, 21], [True, True, False, False]),
    ([0, 0, 0, 0], [True] * 4),  # repeated on one day
    ([0, 1, 2, 3, 4], [True] * 5),
    ([0, 5, 10], [True, True, False]),
    ([0, 4, 8, 12], [True] * 4),  # counted on days 0 and 8
    ([0, 4, 8, 13], [True] * 3 + [False]),
])
def test_three_weekly_runs(days, blocked):
    assert _counts(days) == blocked


def test_the_count_starts_again_after_a_price_or_another_reason():
    assert _counts([0, 7, 14, 21, 28], ["no price"] * 2 + [None] + ["no price"] * 2) == [True] * 5
    days, reasons = [35, 42, 49, 56, 63], [None, "no price", "no price", "a request failed", "no price"]
    assert _counts(days, reasons) == [True] * 5


def test_other_reasons_and_core_funds_never_qualify():
    assert _counts([0, 7, 14, 21], ["a request failed"] * 4) == [True] * 4
    assert _counts([0, 7, 14, 21], symbol="FUND", funds=["FUND"]) == [True] * 4


@pytest.mark.parametrize("last, value", [({}, 300), ({"GONE": 40.0}, 300), ({"GONE": 250.0}, 750)])
def test_the_value_is_the_higher_of_cost_and_last_price(last, value):
    _counts([0, 7], last=last)
    rows = unpriced.note({"GONE": _position()}, dict, (), DAY + datetime.timedelta(days=14))
    assert float(rows["GONE"]["equity"]) == value


def test_a_broken_store_starts_the_count_again():
    _counts([0, 7])
    pathlib.Path(unpriced._STORE).write_text("{torn")
    assert _counts([14]) == [True]


GOOD_ROW = {"reason": "no price", "since": "2025-01-06", "runs": 2, "last_price": 40.0,
            "last_counted": "2025-01-13"}


@pytest.mark.parametrize("damage", [
    *({k: None} for k in GOOD_ROW if k != "last_price"), {"runs": "2"}, {"last_price": "40"},
    {"runs": True}, {"last_price": float("nan")}, {"last_counted": "2031-01-01"}, {"since": "soon"}, "row",
    *(f"without {k}" for k in GOOD_ROW),
])
def test_a_damaged_row_starts_that_name_afresh(damage, caplog):
    """One warning, the file is whole again, and the other name keeps its count."""
    row = dict(GOOD_ROW)
    if isinstance(damage, dict):
        row |= damage
    elif damage == "row":
        row = ["no price", 2]
    else:
        del row[damage.removeprefix("without ")]
    pathlib.Path(unpriced._STORE).write_text(json.dumps({"GONE": row, "OTHER": GOOD_ROW}))
    missing = {"GONE": _position(), "OTHER": _position()}
    for days, released in ((14, {"OTHER"}), (21, {"OTHER"}), (28, {"GONE", "OTHER"})):
        day = DAY + datetime.timedelta(days=days)
        assert unpriced.note(missing, dict, (), day).keys() == released, days
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1 and "GONE" in warnings[0] and "OTHER" not in warnings[0]


@pytest.mark.parametrize("price", [float("nan"), float("inf"), None])
def test_an_unusable_last_price_does_not_damage_the_row(price, caplog):
    assert _counts([0, 7, 14], last={"GONE": price}) == [True, True, False]
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


def test_a_damaged_row_of_a_name_that_is_back_is_removed(caplog):
    pathlib.Path(unpriced._STORE).write_text(json.dumps({"GONE": {"runs": 1}}))
    for days in (14, 21):
        unpriced.note({}, dict, (), DAY + datetime.timedelta(days=days))
    assert json.loads(pathlib.Path(unpriced._STORE).read_text()) == {} and len(caplog.records) == 1


def test_the_error_lines_say_what_to_do_by_hand(caplog):
    _counts([0, 7, 14])
    _counts([21, 28, 35], symbol="FUND", funds=["FUND"])
    stock, fund = (r.getMessage() for r in caplog.records if r.levelname == "ERROR")
    assert "GONE" in stock and "By hand: sell it in the app" in stock
    assert "FUND" in fund and "ALL purchases" in fund and "`etfs` and `harvest_etfs`" in fund


# ── the real run ────────────────────────────────────────────────────────────────


def _a_week_passes():
    path = pathlib.Path(unpriced._STORE)
    store = json.loads(path.read_text())
    for row in store.values():
        for key in ("since", "last_counted"):
            row[key] = str(datetime.date.fromisoformat(row[key]) - datetime.timedelta(days=7))
    path.write_text(json.dumps(store))


def _weeks(rig, n, gone=(3, 100.0), fail=(), cash=400, sector="Retail Trade"):
    """The run of week n with GONE unpriced all along, and the log of that run."""
    positions, prices = rig.usual_book()
    table = rig.scores({"AAA": {"sector": sector}, "DROP": {"value_metric": 0.2}})
    for week in range(1, n + 1):
        if week > 1:
            _a_week_passes()
        broker = rig.account(cash, positions | {"GONE": list(gone), "DROP": [3, 100]},
                             prices | {"AAA": 20, "DROP": 60, "GONE": 50})
        broker.fail = [[quote("GONE"), "404"]] * 500 + (list(fail) if week == n else [])
        manager = rig.rebalance(table)
        for path in (manager._SELL_HISTORY_CSV, manager._BUY_HISTORY_CSV):
            pathlib.Path(path).unlink(missing_ok=True)
    return broker


def test_the_third_week_buys_again(robinhood, caplog):  # noqa: F811
    for week, buys in ((1, False), (2, False), (3, True), (4, True)):
        pathlib.Path(unpriced._STORE).unlink(missing_ok=True)
        caplog.clear()
        broker = _weeks(robinhood, week)
        assert ("sell", "DROP", 180.0) in broker.log()
        assert any(o[0] == "buy" for o in broker.log()) is buys, week
        assert not any(o[1] == "GONE" for o in broker.log())
        assert any("GONE" in r.getMessage() for r in caplog.records), "named on every run"


def test_another_missing_name_still_stops_purchases(robinhood):  # noqa: F811
    broker = _weeks(robinhood, 3, fail=[[quote("H3"), "429"]] * 500)
    assert broker.log() == [("sell", "DROP", 180.0)]


def test_a_position_whose_name_is_unknown_never_qualifies(robinhood, caplog):  # noqa: F811
    unnamed = lambda m, url, f: "/instruments/" in url and "GONE" in url  # noqa: E731
    positions, prices = robinhood.usual_book()
    for week in range(4):
        if week:
            _a_week_passes()
        broker = robinhood.account(400, positions | {"GONE": [3, 100]}, prices | {"AAA": 20, "GONE": 50})
        broker.fail = [[unnamed, "404"]] * 500
        robinhood.rebalance(robinhood.scores({"AAA": {}}))
        assert broker.log() == []
    (row,) = json.loads(pathlib.Path(unpriced._STORE).read_text()).values()
    assert row["runs"] == 4 and row["reason"] == "name unknown" and "name unknown" in caplog.text


def test_its_peak_and_streak_stay(robinhood):  # noqa: F811
    import pandas as pd

    from portfolio.thesis_confirm_tracker import load_weak_streak, save_weak_streak

    path = robinhood.mgr.PortfolioManager._PEAK_PRICES_CSV
    pd.DataFrame({"symbol": ["GONE"], "peak_price": [200.0]}).to_csv(path, index=False)
    save_weak_streak({"GONE": 1})
    _weeks(robinhood, 3)
    peaks = pd.read_csv(path).set_index("symbol")["peak_price"]
    assert peaks["GONE"] == 200.0 and load_weak_streak()["GONE"] == 1


@pytest.mark.parametrize("known", [False, True])
def test_its_value_takes_room_under_every_sector_cap(robinhood, known):  # noqa: F811
    """GONE counts as $300, every sector may hold $260. Its sector is unknown, so no sector has
    room. Once the table knows the sector, only that one is full."""
    robinhood.patch.setitem(robinhood.mgr.RISK_LIMITS, "max_sector_pct", 0.02)
    scores = robinhood.scores
    if known:
        robinhood.patch.setattr(robinhood, "scores", lambda rows: scores(
            rows | {"GONE": {"sector": "Energy"}}))
    broker = _weeks(robinhood, 3)
    assert bool([o for o in broker.log(*robinhood.etfs) if o[0] == "buy"]) is known


@pytest.mark.parametrize("known", [False, True])
def test_its_value_counts_in_every_cluster(robinhood, known):  # noqa: F811
    """$300 on top of the cluster of each candidate, unless the table knows the name."""
    import dataclasses

    from portfolio.exposure import cluster_concentration as cc
    from portfolio.exposure import cluster_enforcement as ce

    check = cc.run_concentration_check  # the invented table is too small to form clusters
    robinhood.patch.setattr(cc, "run_concentration_check", lambda *a, **k: dataclasses.replace(
        check(*a, **k), universe_cluster_lookup={"AAA": "cluster_1"}))
    for key, value in (("enabled", True), ("warn_only", False)):
        robinhood.patch.setitem(util.CONCENTRATION_LIMIT_PARAMS, key, value)
    plain, used = [], []
    weigh, decide = ce.current_cluster_weight, ce.cluster_buy_decision

    def weight(holdings, lookup, sleeve, cluster):
        plain.append((weigh(holdings, lookup, sleeve, cluster), 300 / sleeve))
        return plain[-1][0]

    def decision(**kwargs):
        if kwargs["cluster_id"] == "cluster_1":
            used.append(kwargs["current_weight"])
        return decide(**kwargs)

    robinhood.patch.setattr(ce, "current_cluster_weight", weight)
    robinhood.patch.setattr(ce, "cluster_buy_decision", decision)
    scores = robinhood.scores
    if known:
        robinhood.patch.setattr(robinhood, "scores", lambda rows: scores(
            rows | {"GONE": {"sector": "Energy"}}))
    _weeks(robinhood, 3)
    assert used and used == pytest.approx([w + (0 if known else gone) for w, gone in plain])


@pytest.mark.parametrize("shares, line", [(3, False), (70, True)])
def test_a_large_one_says_that_it_stops_stock_purchases(robinhood, caplog, shares, line):  # noqa: F811
    broker = _weeks(robinhood, 3, gone=(shares, 100.0))
    bought = [o for o in broker.log(*robinhood.etfs) if o[0] == "buy"]
    assert any("NO STOCK PURCHASES" in r.getMessage() for r in caplog.records) is line
    assert bool(bought) is not line
