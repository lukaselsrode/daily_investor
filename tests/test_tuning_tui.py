"""Tuning observations must not alter ranking, gating or the command-line contract."""

import asyncio
from types import SimpleNamespace as NS

import numpy as np

from cli.run_dashboard import RunState
from core import progress
from tuning.constants import _current_params
from tuning.telemetry import Study, matched, track_search


def test_live_trace_preserves_loss_and_separates_objectives():
    state = RunState()
    state.study = Study()
    with progress.reporting_to(state):
        for name in ["Sharpe", "Calmar"]:
            with track_search(lambda v: v[0], name, 1.5, [(0, 1)], 2, 3) as fn:
                assert [fn([x]) for x in [1, -2, 0]] == [1, -2, 0]
                assert state.study.live()["best"] == 2
            assert state.study.live() is None
    assert [s.name for s in state.study.searches] == ["Sharpe", "Calmar"]
    assert state.study.searches[0].scores == [-1, 2, 2]
    assert state.study.searches[1].budget == 15


def test_pairs_require_exact_boundaries():
    def win(start, excess):
        return NS(window_id=0, start_day=start, end_day=start + 5, excess_return=excess)

    assert matched([win(1, 0.1), win(2, 0.03)], [win(2, 0.01), win(3, 0.07)]) == {
        (2, 7): 0.03 - 0.01
    }
    assert not matched([win(0, np.nan)], [win(0, 0.1)])


def sim(xs):
    return NS(
        ca_equity_curve=np.array(xs),
        scope="overall_strategy",
        total_return=xs[-1] / xs[0] - 1,
        sharpe=1.0,
        calmar=2.0,
        turnover_estimate=0.5,
        friction_cost=4.0,
    )


def study_fixture():
    study = Study()
    base = _current_params()
    new = base.copy()
    new[0] += 0.2
    a, b = sim([10, 12, 11]), sim([10, 11, 13])
    data = NS(
        dates=np.arange(6),
        regime_labels_daily=["bullish", "neutral", "neutral", "neutral", "defensive", "bullish"],
    )
    study.compare(
        "blend",
        base,
        new,
        data,
        NS(train_result=a, validation_result=b),
        NS(train_result=b, validation_result=a),
        True,
        [],
    )
    return study


def test_no_holdout_is_not_a_pass():
    study = Study()
    v = _current_params()
    s = sim([1, 2])
    study.compare(
        "fit",
        v,
        v,
        NS(dates=None, regime_labels_daily=None),
        NS(train_result=s, validation_result=None),
        NS(train_result=s, validation_result=None),
        True,
        [],
    )
    assert study.cases[0].verdict == "INCONCLUSIVE"


def test_explorer():
    from cli.tuning_chart import TuningChart

    async def run():
        study = study_fixture()
        study.pairs = {(1, 5): 0.01, (2, 6): -0.02}
        app = TuningChart(study)
        async with app.run_test(size=(96, 26)) as p:
            await p.press("2")
            assert "Validation" in app.frame.plain and "Friction" in app.frame.plain
            await p.press("tab", "d", "left")
            assert "Train" in app.frame.plain and "Drawdown" in app.frame.plain
            await p.press("3", "down")
            assert "Stability" in app.frame.plain
            await p.press("4")
            assert (
                "PASS" in app.frame.plain
                and "defensive" in app.frame.plain
                and "1/2" in app.frame.plain
            )
            await p.resize_terminal(72, 18)
            await p.press("1", "q")

    asyncio.run(run())


def test_offline_solver_unchanged():
    from tests.test_backtest_fixes import _make_precomp
    from tuning.objective import _run_single

    pc = _make_precomp(32, 5)

    def solve():
        return _run_single(pc, "calmar", 10000, 1, 3, preset="active_regime_tilt")

    plain, result = solve()
    state = RunState()
    state.study = Study(single=True)
    with progress.reporting_to(state):
        observed, tracked = solve()
    np.testing.assert_array_equal(plain, observed)
    np.testing.assert_array_equal(result.ca_equity_curve, tracked.ca_equity_curve)
    assert state.study.searches[0].incumbent is not None
    case = state.study.cases[0]
    assert case.verdict == "INCONCLUSIVE"
    assert case.windows["Train"][1] is tracked


def test_stability_scan_reports_both_horizons(monkeypatch, tmp_path):
    import reporting
    from tests.test_backtest_fixes import _make_precomp
    from tuning import stability

    monkeypatch.setattr(stability, "load_and_precompute", lambda days, mode, **kw: _make_precomp(days, 4))
    monkeypatch.setattr(
        stability,
        "_run_single",
        lambda *a, **kw: (
            _current_params(),
            NS(total_return=0.0, sharpe=0.0, calmar=0.0, trades_made=0),
        ),
    )
    monkeypatch.setattr(reporting, "generate_all_reports", lambda *a: {})
    state = RunState()
    state.study = Study()
    with progress.reporting_to(state):
        stability.run_stability_scan(windows=[60, 80], output_dir=str(tmp_path))
    assert [c.name for c in state.study.cases] == ["60d scan", "80d scan"]
    assert state.study.history
    assert len(state.study.cases[1].windows["Validation"][0].ca_equity_curve) == 24


def test_research_launcher_prevents_apply(monkeypatch):
    import subprocess
    from pathlib import Path

    import pytest

    import util
    from cli.launcher import Launcher
    from cli.main import _cmd_auto_tune

    async def go():
        app = Launcher()
        async with app.run_test(size=(80, 25)) as p:
            app.query_one("#job").value = "auto-tune"
            await p.pause()
            args = app.command()
            assert "RESEARCH_ONLY=1" in args
            line = subprocess.check_output(
                ["make", "-n", "APPLY=1", "LLM=1", *args],
                text=True,
                cwd=Path(__file__).resolve().parents[1],
            )
            assert "--research-only" in line and "--apply" not in line
            await p.press("escape")

    asyncio.run(go())
    monkeypatch.setitem(util.BACKTEST_PARAMS, "auto_apply_if_valid", True)
    with pytest.raises(SystemExit, match="auto-apply"):
        _cmd_auto_tune(["80", "--research-only"])


def test_replay_and_plain_output(monkeypatch, capsys):
    from cli import run_dashboard as rd
    from cli.tuning_chart import TuningChart
    from tuning.telemetry import current

    charts = []
    monkeypatch.setattr(TuningChart, "run", lambda self: charts.append(self.study))

    def job():
        if current():
            current().cases = study_fixture().cases
        print("Tuning summary")

    for interactive in [False, True]:
        monkeypatch.setattr(rd, "dashboard_enabled", lambda on=interactive: on)
        rd.run_with_dashboard(job, title="daily-investor auto-tune", grace_s=2, replay_output=True)
        assert len(charts) == int(interactive)
        assert "Tuning summary" in capsys.readouterr().out


def test_staged_tune_capture(monkeypatch):
    from backtesting import data_loader, random_walk, simulator
    from cli.commands import cmd_auto_tune_all
    from tests.test_backtest_fixes import _make_precomp
    from tests.test_fast_validation import _simulate

    def one_evaluation(fn, bounds, **kw):
        x = np.mean(bounds, axis=1)
        return NS(x=x, fun=fn(x))

    pc = _make_precomp(1250, 5)._replace(dates=tuple(range(1250)))
    monkeypatch.setattr(data_loader, "load_and_precompute", lambda *a, **k: pc)
    monkeypatch.setattr(random_walk, "run_simulation", _simulate)
    monkeypatch.setattr(simulator, "run_simulation", _simulate)
    monkeypatch.setattr("scipy.optimize.differential_evolution", one_evaluation)
    state = RunState()
    state.study = Study()
    with progress.reporting_to(state):
        cmd_auto_tune_all(profile="quick", n_days=1250, clusters=["active_regime_tilt"])
    search = state.study.searches[0]
    assert search.scores and search.incumbent is not None
    case = state.study.cases[0]
    assert case.verdict == "REJECT" and "Validation" in case.windows
    assert case.windows["Train"][2][0] == 200
    assert case.windows["Validation"][2][0] == 875


def test_prior_scan_is_labeled(tmp_path, monkeypatch):
    from cli.tuning_chart import load_history
    from util import STABILITY_PARAMS

    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(STABILITY_PARAMS, "output_dir", str(tmp_path))
    path = tmp_path / "stability_summary_2026.csv"
    path.write_text("param,mean,cv,stability\nquality,0.2,0.1,STABLE\n")
    study = Study()
    load_history(study)
    assert study.source == path.name and study.history["quality"]["cv"] == "0.1"


def test_lag_and_nonfinite_data():
    from cli.tuning_chart import regime_rows

    rows = list(
        regime_rows(sim([100, 101, 101]), sim([100, 102, 102]), ["neutral", "bullish", "defensive"])
    )
    assert len(rows) == 2 and "neutral" in rows[1] and "+200.00" in rows[1]
    assert not list(regime_rows(sim([100, 101]), sim([100, np.nan]), ["bullish", "neutral"]))
