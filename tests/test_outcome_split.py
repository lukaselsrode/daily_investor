"""Forward returns of the decision ledger across a stock split. Invented prices, no network: the
shape of the real vendor answer is an assumption here.

Each name is decided at 100 (as traded) and is worth 10% more 30 days later in money, whatever
the split does to the price. The right 30-day return is therefore 0.10 in every row."""

import datetime
from types import SimpleNamespace

import pandas as pd
import pytest
import yfinance

import portfolio.outcome_tracker as ot

TODAY = datetime.date.today()
ROWS = [  # record_type, decision_state
    ("candidate", "BUY"), ("candidate", "SKIP"), ("holding", "EXIT"), ("holding", "HOLD"), ("holding", "TRIM"),
]
SPLITS = [2, 1.5, 0.1]
RETURNS = [c for c in ot._SCHEMA if c.startswith("future_")]
VERDICTS = ["outperformed_hold", "premature_exit", "bad_hold", "good_trim", "good_exit"]


def _ledger(age):
    day = (TODAY - datetime.timedelta(days=age)).isoformat()
    rows = [{**dict.fromkeys(ot._SCHEMA), "record_type": kind, "decision_state": state, "symbol": state,
             "timestamp": f"{day}T12:00:00", "decision_date": day, "price": 100.0} for kind, state in ROWS]
    ot._save_outcomes(pd.DataFrame(rows))


def _vendor(monkeypatch, age, ratio, split_day, dividend=0.0, dividend_day=0, edit=None):
    """yfinance as we believe it answers: in money 100 until day 25 after the decision, then 110.
    auto_adjust=True gives one close, lowered for later splits and dividends; False gives the
    close lowered for splits only, the fully adjusted one and, with actions, the splits."""
    days = pd.to_datetime([TODAY - datetime.timedelta(days=age - i) for i in range(age + 1)])
    close = pd.Series([100.0 if i < 25 else 110.0 for i in range(age + 1)], days) / ratio
    adjusted = close.where([i >= dividend_day for i in range(age + 1)], close * (1 - dividend))
    split = pd.Series([ratio if ratio != 1 and i == split_day else 0.0 for i in range(age + 1)], days)
    asked = []

    def download(symbols, auto_adjust=True, actions=False, **kw):
        asked.append({"symbols": symbols, **kw})
        spy = pd.Series(50.0, days)
        columns = {"Close": (adjusted, spy)} if auto_adjust else {
            "Close": (close, spy), "Adj Close": (adjusted, spy)}
        if actions:
            columns["Stock Splits"] = (split, spy * 0)
        table = pd.concat({name: pd.DataFrame({s: spys if s == "SPY" else own for s in symbols})
                           for name, (own, spys) in columns.items()}, axis=1)
        return edit(table) if edit else table

    monkeypatch.setattr(yfinance, "download", download)
    return asked


def _daily_run():
    import main

    main._maybe_fill_outcomes()


def _command():
    from cli.commands import cmd_update_outcomes

    cmd_update_outcomes()


def _filled():
    return ot.load_outcomes().set_index("symbol")


@pytest.mark.parametrize("ratio", SPLITS)
@pytest.mark.parametrize("split_day", [10, 35])  # inside the 30 days; after them, before the fill
def test_split_through_the_daily_run(monkeypatch, ratio, split_day):
    _ledger(40)
    _vendor(monkeypatch, 40, ratio, split_day)
    _daily_run()
    assert dict(_filled()["future_30d_return"]) == pytest.approx({s: 0.10 for _, s in ROWS})


@pytest.mark.parametrize("ratio", SPLITS)
def test_split_through_update_outcomes_todays_price(monkeypatch, ratio):
    """update-outcomes passes no price history for the stock: today's price stands in."""
    _ledger(31)
    _vendor(monkeypatch, 31, ratio, 10)
    _command()
    assert dict(_filled()["future_30d_return"]) == pytest.approx({s: 0.10 for _, s in ROWS})


@pytest.mark.parametrize("ratio", SPLITS)
def test_the_verdicts(monkeypatch, ratio):
    _ledger(40)
    _vendor(monkeypatch, 40, ratio, 10)
    _daily_run()
    out = _filled()
    assert bool(out.at["EXIT", "premature_exit"]) is True and bool(out.at["EXIT", "good_exit"]) is False
    assert bool(out.at["HOLD", "bad_hold"]) is False and bool(out.at["TRIM", "good_trim"]) is False


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("dividend_day, expected", [(35, 0.10), (15, 1.10 / 0.98 - 1)])
def test_a_return_is_a_total_return(monkeypatch, ratio, dividend_day, expected):
    """2% dividend after the 30 days: no part of them. Inside them: part of the return."""
    _ledger(40)
    _vendor(monkeypatch, 40, ratio, 10, dividend=0.02, dividend_day=dividend_day)
    _daily_run()
    out = _filled().loc["HOLD"]
    assert out["future_30d_return"] == pytest.approx(expected, abs=1e-5)
    assert out["future_30d_vs_spy"] == pytest.approx(expected, abs=1e-5), "SPY: flat, no dividend"


@pytest.mark.parametrize("fill, age", [(_daily_run, 40), (_command, 31)])
def test_control_without_a_split(monkeypatch, fill, age):
    _ledger(age)
    _vendor(monkeypatch, age, 1, 0)
    fill()
    out = _filled()
    assert dict(out["future_30d_return"]) == pytest.approx({s: 0.10 for _, s in ROWS})
    assert bool(out.at["EXIT", "premature_exit"]) is True


def _set(name, value):
    def edit(table):
        for column in table.columns:
            if column[0] == name and column[1] != "SPY":
                table[column] = value
        return table
    return edit


def _first_day(factor):
    def edit(table):
        for column in table.columns:
            if column[0] in ("Close", "Adj Close") and column[1] != "SPY":
                table.iloc[0, table.columns.get_loc(column)] *= factor
        return table
    return edit


@pytest.mark.parametrize("name, edit", [
    ("empty", lambda t: t.iloc[:0]),
    ("None", lambda t: None),
    ("no split column", lambda t: t.drop(columns="Stock Splits", level=0)),
    ("one close only", lambda t: t[["Close"]]),
    ("no SPY", lambda t: t.drop(columns="SPY", level=1)),
    ("SPY only", lambda t: t.loc[:, t.columns.get_level_values(1) == "SPY"]),
    ("one level of columns", lambda t: t.set_axis([" ".join(c) for c in t.columns], axis=1)),
    ("levels swapped", lambda t: t.swaplevel(axis=1)),
    ("dates as numbers", lambda t: t.reset_index(drop=True)),
    ("days twice", lambda t: pd.concat([t, t])),
    ("text", _set("Close", "n/a")),
    ("negative split", _set("Stock Splits", -2.0)),
    ("no decision day", lambda t: t.iloc[1:]),
    ("ends after the decision", lambda t: t.iloc[:3]),
    ("split not recorded", _set("Stock Splits", 0.0)),
    ("split recorded, prices not adjusted", lambda t: _unadjusted(t)),
])
@pytest.mark.parametrize("fill, age", [(_daily_run, 40), (_command, 31)])
def test_an_unusable_answer_leaves_the_rows_empty(monkeypatch, name, edit, fill, age):
    _ledger(age)
    _vendor(monkeypatch, age, 2, 10, edit=edit)
    fill()
    assert _filled()[[*RETURNS, *VERDICTS]].isna().all(axis=None), name


def _unadjusted(table):
    for column in table.columns:
        if column[0] in ("Close", "Adj Close") and column[1] != "SPY":
            table[column] *= 2
    return table


def test_a_series_that_ended_long_before_the_horizon(monkeypatch):
    """Its last price is no 30-day return; the 7 days are complete."""
    _ledger(40)
    _vendor(monkeypatch, 40, 2, 10, edit=lambda t: t.iloc[:15])
    _daily_run()
    out = _filled()
    assert out["future_30d_return"].isna().all() and (out["future_7d_return"] == 0).all()


@pytest.mark.parametrize("day, spy", [(15, 1 / 0.98 - 1), (35, 0.0)])
def test_spy_is_a_total_return_too(monkeypatch, day, spy):
    """SPY: flat, with a 2% dividend inside the 30 days or after them."""
    def edit(table):
        table.loc[table.index[:day], ("Adj Close", "SPY")] *= 0.98
        return table

    _ledger(40)
    _vendor(monkeypatch, 40, 1, 0, edit=edit)
    _daily_run()
    assert _filled()["future_30d_vs_spy"].tolist() == pytest.approx([0.10 - spy] * 5, abs=1e-5)


def test_update_outcomes_says_that_the_download_failed(monkeypatch, capsys):
    def download(*args, **kw):
        raise ConnectionError("no answer")

    _ledger(40)
    monkeypatch.setattr(yfinance, "download", download)
    _command()
    assert "Price download failed: no answer" in capsys.readouterr().out


def test_one_name_missing_does_not_stop_the_others(monkeypatch):
    _ledger(40)
    _vendor(monkeypatch, 40, 2, 10, edit=lambda t: t.drop(columns=[c for c in t if c[1] == "EXIT"]))
    _daily_run()
    out = _filled()["future_30d_return"]
    assert pd.isna(out["EXIT"]) and out.drop("EXIT").tolist() == pytest.approx([0.10] * 4)


@pytest.mark.parametrize("factor, filled", [(1.14, True), (1 / 1.14, True), (1.16, False), (1 / 1.16, False)])
def test_where_the_tolerance_is(monkeypatch, caplog, factor, filled):
    """The close of the decision day is `factor` times the price stored that day."""
    _ledger(40)
    _vendor(monkeypatch, 40, 1, 0, edit=_first_day(factor))
    _daily_run()
    assert _filled()["future_30d_return"].notna().all() == filled
    assert ("far from that day's close\": 10" in caplog.text) is not filled, "5 rows, 2 horizons, counted"


def test_a_decision_at_the_weekend_before_the_split(monkeypatch):
    """No session on the decision day: the last one before it, and the split after that counts."""
    _ledger(40)
    _vendor(monkeypatch, 42, 2, 4, edit=lambda t: t.drop(index=t.index[[1, 2, 3]]))
    _daily_run()
    assert _filled()["future_30d_return"].tolist() == pytest.approx([0.10] * 5)


def test_a_decision_on_the_day_of_the_split(monkeypatch):
    """The price stored that day is already the new one."""
    _ledger(40)
    ot._save_outcomes(ot.load_outcomes().assign(price=50.0))
    _vendor(monkeypatch, 40, 2, 0)
    _daily_run()
    assert _filled()["future_30d_return"].tolist() == pytest.approx([0.10] * 5)


def test_a_row_that_cannot_be_filled_is_not_asked_for_ever(monkeypatch):
    for age in (6, 7, 29, 30, 42, 43, 65, 66, 89, 90, 125, 126, 400):
        _ledger(age)
        asked = _vendor(monkeypatch, 5, 1, 0)
        _daily_run()
        due = any(h <= age <= h + ot._RETRY_DAYS for h in (7, 30, 90))
        assert len(asked) == due, age
    assert 90 + ot._RETRY_DAYS <= ot._HISTORY_DAYS, "the decision day is in the history until the end"


@pytest.mark.parametrize("trouble", ["raises", "ledger broken", None])
def test_the_step_comes_after_the_orders_and_cannot_stop_the_run(monkeypatch, trouble):
    import main

    done = []
    monkeypatch.setattr(main.sys, "argv", ["main.py", "--skip-data"])
    monkeypatch.setattr(main, "_contribution_timing_recommendation", lambda: None)
    monkeypatch.setattr(main, "generate_daily_undervalued_stocks", lambda refresh: pd.DataFrame())
    monkeypatch.setattr(main, "get_current_regime", lambda: "bullish")
    monkeypatch.setattr(main, "AUTO_APPROVE", True)
    monkeypatch.setattr(main, "_broker", SimpleNamespace(
        get_cash=lambda: 1e6, reconcile_run_orders=lambda: done.append("orders read back")))
    monkeypatch.setattr(main, "PortfolioManager", lambda *a, **k: SimpleNamespace(
        rebalance=lambda *a: done.append("sells and buys")))
    _ledger(40)
    _vendor(monkeypatch, 40, 2, 10)
    real = yfinance.download

    def download(*args, **kw):
        done.append("outcome download")
        done.append(kw["timeout"])
        if trouble == "raises":
            raise ConnectionError("no answer")
        return real(*args, **kw)

    monkeypatch.setattr(yfinance, "download", download)
    if trouble == "ledger broken":
        monkeypatch.setattr(ot, "_save_outcomes", lambda df: 1 / 0)
    main.run_daily_strat()
    assert done == ["sells and buys", "orders read back", "outcome download", 10]


def test_a_resolved_ledger_still_gives_no_calibration_file(monkeypatch, tmp_path):
    """The returns must not reach live selling (see the comment in research/decision_calibration.py).
    If this fails, the owner has to decide first."""
    from research import decision_calibration
    from ui.components import model_calibration as page

    monkeypatch.setattr(decision_calibration, "_data_dir", lambda: tmp_path)
    _ledger(40)
    ledger = ot.load_outcomes()
    ot._save_outcomes(pd.concat([ledger.assign(timestamp=str(i)) for i in range(4)], ignore_index=True))
    _vendor(monkeypatch, 40, 2, 10)
    _daily_run()
    assert ot.load_outcomes()["future_30d_return"].notna().sum() == 20
    with pytest.raises(KeyError, match="outperformed_spy_30d"):
        decision_calibration.compute_calibration()
    buttons = []
    monkeypatch.setattr(page.st, "button", lambda *a, **k: buttons.append(a) or True)
    page._load_calibration.clear()
    page.render()
    assert not buttons and not (tmp_path / "calibration_state.json").exists()
