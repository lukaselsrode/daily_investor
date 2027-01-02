"""Sell checks need neither cash nor a data table, and an unreadable balance is not $0 (D37)."""

import pathlib

import pandas as pd
import pytest

from tests.live_rig import robinhood  # noqa: F401

LOSER = {"DROP": (3, 100, 60)}  # -40%: past the loss stop of every type


def cash_read(method, url, form):
    return "/accounts/" in url


def deposit(method, url, form):
    return method == "POST" and "/ach/transfers/" in url


def unreadable(rig, first, last=999):
    """The balance is missing from the answers number `first` to `last`. Only the balance: an
    order needs the same account request, and with that one gone nobody could sell anything."""
    account, calls = rig.broker._rb.account, []
    real = account.build_user_profile

    def profile():
        calls.append(1)
        answer = real()
        if first <= len(calls) <= last:
            answer.pop("cash")
        return answer

    rig.patch.setattr(account, "build_user_profile", profile)


def _day(rig, cash=400, table="good", fail=(), extra=LOSER, scores=None, core=12240.0):
    """One run_daily_strat() in automated mode, with fresh data that is good, empty or failing."""
    positions, prices = rig.usual_book()
    prices["AAA"] = 20
    for symbol, (shares, cost, price) in extra.items():
        positions[symbol], prices[symbol] = [shares, cost], price
    broker = rig.account(cash, positions, prices)
    for etf in rig.etfs:
        broker.pos[etf][0] = core / len(rig.etfs) / 100
    broker.fail = list(fail)
    rows = {"AAA": {}} | {s: {"value_metric": 0.2} for s in extra} | (scores or {})
    saved = rig.scores({s: row for s, row in rows.items() if row is not None})

    def data(refresh):
        if table == "raises":
            raise OSError("invented: no data")
        return saved if table == "good" else pd.DataFrame()

    rig.patch.setattr(rig.main, "generate_daily_undervalued_stocks", data)
    rig.patch.setattr(rig.main, "AUTO_APPROVE", True)
    rig.main.run_daily_strat()
    return broker


def _save_peaks(rig, peaks):
    path = rig.mgr.PortfolioManager._PEAK_PRICES_CSV
    pd.DataFrame(peaks.items(), columns=["symbol", "peak_price"]).to_csv(path, index=False)


def _sales(broker):
    return [o for o in broker.log() if o[0] == "sell"]


THESIS_GONE = {"value_metric": -0.9, "momentum_score": -0.9, "quality_score": -0.1}
DROP_SOLD = [("sell", "DROP", 180.0)]


# ── an unreadable balance ───────────────────────────────────────────────────────


@pytest.mark.parametrize("status", ["503", "429", "lost"])
def test_one_failed_read_changes_nothing(robinhood, status):  # noqa: F811
    normal = _day(robinhood).log()
    for path in (robinhood.mgr.PortfolioManager._SELL_HISTORY_CSV,
                 robinhood.mgr.PortfolioManager._BUY_HISTORY_CSV):
        pathlib.Path(path).unlink(missing_ok=True)
    broker = _day(robinhood, fail=[[cash_read, status]])
    assert broker.transfers == [] and _sales(broker) == DROP_SOLD and len(normal) > 3
    assert sorted(broker.log()) == sorted(normal)


def test_no_deposit_and_no_purchase_on_an_unknown_balance(robinhood, caplog):  # noqa: F811
    unreadable(robinhood, 1)
    broker = _day(robinhood)
    assert broker.transfers == [] and broker.log() == DROP_SOLD
    assert any("CASH UNKNOWN" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("failed_reads", [0, 1, 2])
def test_an_empty_account_is_still_filled(robinhood, failed_reads):  # noqa: F811
    unreadable(robinhood, 1, failed_reads)
    broker = _day(robinhood, cash=0)
    assert broker.transfers == [400.0] and _sales(broker) == DROP_SOLD


@pytest.mark.parametrize("first", range(2, 24, 3))
def test_the_balance_fails_during_the_run(robinhood, first):  # noqa: F811
    """Whenever it fails for good: the sale happens, and stocks never get the ETF money."""
    unreadable(robinhood, first)
    broker = _day(robinhood, core=13200)
    assert broker.transfers == [] and _sales(broker) == DROP_SOLD
    stocks = sum(o[2] for o in broker.log(*robinhood.etfs) if o[0] == "buy")
    assert stocks <= 40 + 180 + 1


@pytest.mark.parametrize("first", range(1, 24))
def test_three_failed_tries_in_a_row_then_well_again(robinhood, first):  # noqa: F811
    unreadable(robinhood, first, first + 2)
    broker = _day(robinhood, core=13200)
    assert _sales(broker) == DROP_SOLD and broker.transfers == []
    stocks = sum(o[2] for o in broker.log(*robinhood.etfs) if o[0] == "buy")
    assert stocks <= 40 + 180 + 1


# ── no cash, no table ───────────────────────────────────────────────────────────


def test_sales_without_cash(robinhood):  # noqa: F811
    """The bank refuses the deposit. All sell rules run, as the table is good."""
    extra = LOSER | {"WEAK": (3, 100, 99)}
    broker = _day(robinhood, cash=0, fail=[[deposit, "403"]], extra=extra,
                  scores={"WEAK": THESIS_GONE})
    assert sorted(_sales(broker)) == DROP_SOLD + [("sell", "WEAK", 297.0)]


@pytest.mark.parametrize("table", ["empty", "raises"])
@pytest.mark.parametrize("cash", [0, 400])
def test_without_a_table_only_the_price_rules_run(robinhood, table, cash):  # noqa: F811
    """Every other rule is due too, by the scores saved last time. None of them may sell."""
    _save_peaks(robinhood, {"TRAIL": 200.0})
    extra = LOSER | {
        "TRAIL": (1, 100, 150),  # -25% from its peak
        "WEAK": (1, 100, 99), "TRAP": (1, 100, 99), "POOR": (1, 100, 99),
        "GAIN": (1, 100, 190),
    }
    scores = {
        "WEAK": THESIS_GONE, "POOR": {"quality_score": -0.9},
        "TRAP": {"value_metric": -0.9, "yield_trap_flag": True}, "GAIN": {"value_metric": 0.1},
    }
    refused = [[deposit, "403"]]
    broker = _day(robinhood, cash=cash, table=table, fail=refused, extra=extra, scores=scores)
    assert sorted(_sales(broker)) == DROP_SOLD + [("sell", "TRAIL", 150.0)]
    bought = [o for o in broker.log() if o[0] == "buy"]
    assert {o[1] for o in bought} <= set(robinhood.etfs), "no stock without a table"
    assert table == "empty" or not bought, "and nothing at all when the setup failed"


def test_an_empty_table_still_lets_the_sweep_fill_the_funds(robinhood):  # noqa: F811
    """As before D37: the sweep needs no scores and stops at the target."""
    broker = _day(robinhood, table="empty", core=12000, extra={})
    bought = [o for o in broker.log() if o[0] == "buy"]
    assert 0 < sum(o[2] for o in bought) <= 400 and {o[1] for o in bought} <= set(robinhood.etfs)


def test_with_a_table_those_rules_do_sell(robinhood):  # noqa: F811
    """Counter-check of the test above."""
    extra = {"WEAK": (1, 100, 99), "POOR": (1, 100, 99), "GAIN": (1, 100, 190)}
    scores = {"WEAK": THESIS_GONE, "POOR": {"quality_score": -0.9},
              "GAIN": {"value_metric": 0.1}}
    broker = _day(robinhood, extra=extra, scores=scores)
    assert {o[1] for o in _sales(broker)} == {"WEAK", "POOR", "GAIN"}


@pytest.mark.parametrize("row, sold", [("compounder", False), (None, False), ("other", True)])
def test_the_type_comes_from_the_last_saved_table(robinhood, row, sold):  # noqa: F811
    """-30%: past the stop of most types, not past that of a quality compounder. Without a row
    the type is unknown and the widest stop counts."""
    rows = {"compounder": {"quality_score": 1.5, "momentum_score": 0.3, "sector": "Technology",
                           "market_cap": 2e11},
            "other": {"quality_score": -0.1, "momentum_score": 1.5}, None: None}
    broker = _day(robinhood, table="empty", extra={"NAME": (1, 100, 70)},
                  scores={"NAME": rows[row]})
    assert bool(_sales(broker)) is sold


def test_weak_score_counts_stay_as_they_are(robinhood):  # noqa: F811
    from portfolio.thesis_confirm_tracker import load_weak_streak, save_weak_streak

    save_weak_streak({"H1": 1})
    _day(robinhood, table="empty", scores={"H1": {"value_metric": -0.9}})
    assert load_weak_streak() == {"H1": 1}


def test_the_manual_mode_waits_for_enter_after_the_sales(robinhood):  # noqa: F811
    asked = []
    robinhood.patch.setattr(robinhood.main._progress, "read_input",
                            lambda q: asked.append(q) or "y")
    robinhood.patch.setattr(robinhood.mgr, "_progress_read_input",
                            lambda q: asked.append(q) or "y")
    real = robinhood.main.run_daily_strat

    def manual():
        robinhood.patch.setattr(robinhood.main, "AUTO_APPROVE", False)
        real()

    robinhood.patch.setattr(robinhood.main, "run_daily_strat", manual)
    assert _day(robinhood, table="raises").log() == DROP_SOLD
    assert "Sell 3.0 shares of DROP" in asked[-2] and "Enter" in asked[-1]


# ── profit-taking and the run report with an unknown balance ─────────────────────


WIN = {"WIN": (6, 40, 90)}
HARVEST = dict(should_sell=True, severity="soft", exit_type="harvest_exit", reason="x", percent_change=1.2)


def _take_profit(rig, kind):
    decision = HARVEST if kind == "harvest" else HARVEST | dict(exit_type="trim_exit", trim_fraction=0.5)
    hold = dict(should_sell=False, severity=None, exit_type=None, reason="", percent_change=0.1)
    rig.patch.setitem(rig.mgr.EXIT_DECISION_PARAMS, "trim_enabled", True)
    rig.patch.setattr(rig.mgr, "evaluate_sell_candidate",
                      lambda s, *a, **k: dict(decision if s == "WIN" else hold))


@pytest.mark.parametrize("kind, kept", [("harvest", 540 * 0.85), ("trim", 270 * 0.85 * 0.85)])
def test_profit_money_stays_cash_while_the_balance_is_unknown(robinhood, caplog, kind, kept):  # noqa: F811
    """Parity's case: $458 of a $540 sale bought two funds. The sale goes on."""
    _take_profit(robinhood, kind)
    unreadable(robinhood, 1)
    broker = _day(robinhood, extra=WIN)
    assert broker.log() and all(o[:2] == ("sell", "WIN") for o in broker.log())
    assert broker.transfers == []
    assert any(f"Cash unknown: ${kept:,.2f} of sale money" in r.getMessage() for r in caplog.records)


def test_profit_money_buys_funds_when_the_balance_is_known(robinhood):  # noqa: F811
    _take_profit(robinhood, "harvest")
    broker = _day(robinhood, extra=WIN)
    assert sum(o[2] for o in broker.log() if o[0] == "buy" and o[1] in robinhood.etfs) >= 455


@pytest.mark.parametrize("known", [False, True])
def test_the_run_report_says_unknown_and_not_zero(robinhood, tmp_path, known):  # noqa: F811
    import json

    from cli import run_dashboard, run_views
    from reporting import run_review

    robinhood.patch.setattr(run_review, "directory", lambda: tmp_path / "reports")
    if not known:
        unreadable(robinhood, 1)
    with run_dashboard.capture_run("run", "automated") as state:
        _day(robinhood)
    (path,) = (tmp_path / "reports").glob("*.json")
    report, page = json.loads(path.read_text()), path.with_suffix(".md").read_text()
    for part in (report["opening"], report["allocation"]):
        assert (part["cash"] == "unknown") is not known
        assert (part["active"] == "unknown") is not known
    assert (state.metrics["Cash"] == "unknown") is not known
    assert ("Available cash: unknown → unknown" in page) is not known
    shown = run_views.headline(report)
    assert ("Cash unknown" in shown) is not known and ("Active" in shown) is known
    assert "$unknown" not in page + shown


def test_a_balance_lost_during_the_run_replaces_the_old_number(robinhood, tmp_path):  # noqa: F811
    from cli import run_dashboard
    from reporting import run_review

    robinhood.patch.setattr(run_review, "directory", lambda: tmp_path / "reports")
    with run_dashboard.capture_run("run", "automated") as state:
        _day(robinhood)
        unreadable(robinhood, 1)
        robinhood.broker.get_cash()
    assert state.book.allocation["cash"] == "unknown" == state.metrics["Cash"]


def test_a_balance_that_can_be_read_again_switches_purchases_on(robinhood):  # noqa: F811
    _day(robinhood)
    unreadable(robinhood, 1, 3)
    manager = robinhood.manager()
    robinhood.broker.get_cash()
    assert manager._purchases_off() == "Cash unknown"
    robinhood.broker.get_cash()
    assert manager._purchases_off() is None
