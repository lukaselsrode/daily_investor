"""Exercise the real backtest graph and launcher, with no network or orders."""

import asyncio
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tests.test_backtest_fixes import _make_precomp

ROOT = Path(__file__).resolve().parents[1]


def test_make_does_not_swallow_mistyped_days():
    def dry(*args):
        return subprocess.run(
            ["make", "-n", "backtest", *args], cwd=ROOT, text=True, capture_output=True
        )

    bad = dry("DAYA=720")
    assert bad.returncode and "DAYS" in bad.stderr
    assert "backtest 720" in dry("DAYS=720").stdout


@pytest.fixture
def result(monkeypatch):
    from backtesting import engine
    from cli import commands, run_dashboard
    from core import progress

    dates = tuple(f"Day {i + 1}" for i in range(80))
    pc = _make_precomp(80, 4, dates=dates)
    monkeypatch.setattr(engine, "load_and_precompute", lambda *a, **kw: pc)
    state = run_dashboard.RunState()
    with progress.reporting_to(state):
        commands.cmd_backtest(80, scope="active_sleeve_compounding")
    return state.backtest


def test_return_is_not_cash_growth(result):
    from cli.backtest_chart import curve

    tr = result.report.train_result
    assert tr.equity_curve[-1] > tr.equity_curve[0]
    assert curve(tr.ca_equity_curve, False)[-1] == pytest.approx(tr.total_return)
    assert min(curve(tr.ca_equity_curve, True)) == pytest.approx(tr.max_drawdown)
    assert curve(tr.active_equity_curve, False)[-1] == pytest.approx(tr.active_total_return)
    assert curve(tr.benchmark_ca_equity, False)[-1] == pytest.approx(tr.benchmark_twr)
    assert curve([10, 12, 9], True)[-1] == pytest.approx(-0.25)
    assert curve([1, float("nan")], False) is None


def test_report_distinguishes_training_days_and_active_return(result, capsys):
    from backtesting.reports import print_backtest_report

    print_backtest_report(result.report)
    text = capsys.readouterr().out
    assert "80 trading days (56 train / 24 validation)" in text
    assert "Active sleeve TWR:" in text


def test_chart_navigation(result):
    from cli.backtest_chart import BacktestChart

    async def go():
        app = BacktestChart(result)
        async with app.run_test(size=(110, 30)) as p:
            await p.pause()
            assert "Validation" in app.frame.plain and "Day 80" in app.frame.plain
            await p.press("left", "d")
            assert "Day 79" in app.frame.plain and "Drawdown" in app.frame.plain
            await p.press("tab", "home", "plus", "a")
            assert "Day 1 " in app.frame.plain and "Train" in app.frame.plain
            assert "Portfolio" in app.frame.plain and app.span < 56
            await p.resize_terminal(66, 17)
            await p.pause()
            assert max(map(len, app.frame.plain.splitlines())) <= 66
            assert len(app.frame.plain.splitlines()) <= 17
            await p.click("#plot", offset=(32, 7))
            assert app.cursor > 0
            await p.press("end", "minus")
            assert "Day 56" in app.frame.plain
            await p.press("q")

    asyncio.run(go())


def test_no_validation_or_benchmark(result):
    from cli.backtest_chart import BacktestChart

    result.report.validation_result = None
    result.report.train_result.benchmark_ca_equity = np.array([])

    async def go():
        app = BacktestChart(result)
        async with app.run_test(size=(80, 20)) as p:
            await p.press("tab", "d")
            assert "Train" in app.frame.plain and "unavailable" in app.frame.plain
            await p.press("escape")

    asyncio.run(go())


def test_quick_interactive_backtest_opens_graph_then_keeps_report(result, monkeypatch, capsys):
    from cli import run_dashboard as rd
    from cli.backtest_chart import BacktestChart
    from core import progress

    seen = []
    monkeypatch.setattr(BacktestChart, "run", lambda self: seen.append(self.result))

    def pipeline():
        print("backtest text remains available")
        progress.observe("backtest_result", result=result)

    for interactive in (False, True):
        monkeypatch.setattr(rd, "dashboard_enabled", lambda enabled=interactive: enabled)
        rd.run_with_dashboard(pipeline, title="backtest", grace_s=3, replay_output=True)
        assert "backtest text remains available" in capsys.readouterr().out
        assert len(seen) == int(interactive)
    assert seen[0] is result


def test_sparse_history_preserves_missing_and_unrelated_warnings():
    import warnings

    from backtesting.data_loader import _window_stat

    values = np.array([[np.nan, 2], [np.nan, 4]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for func, expected in ((np.nanmin, 2), (np.nanmax, 4), (np.nanmean, 3), (np.nanstd, 1)):
            out = _window_stat(func, values)
            assert np.isnan(out[0]) and out[1] == expected

    def other(values, axis):
        warnings.warn("unrelated problem", RuntimeWarning, stacklevel=2)

    with pytest.warns(RuntimeWarning, match="unrelated problem"):
        _window_stat(other, values)


def test_launcher():
    from cli.launcher import Launcher

    async def go():
        app = Launcher()
        async with app.run_test(size=(80, 24)) as p:
            days = app.query_one("#days")
            days.value = "0"
            await p.pause()
            assert app.query_one("#start").disabled
            days.value = "720"
            app.query_one("#scope").value = "active_sleeve_compounding"
            await p.pause()
            await p.click("#start")
        assert app.return_value == [
            "backtest",
            "DAYS=720",
            "SCOPE=active_sleeve_compounding",
            "BT_MODE=liquid_universe_full",
        ]
        app = Launcher()
        async with app.run_test(size=(70, 18)) as p:
            await p.press("escape")
        assert app.return_value is None

    asyncio.run(go())
