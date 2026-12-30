"""Work estimates and observation must match the serial solver, not affect it."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from backtesting import data_loader, random_walk, simulator
from cli.commands import cmd_auto_tune_all
from cli.run_dashboard import RunState
from core import progress
from tests.test_backtest_fixes import _make_precomp
from tuning import profiles, telemetry
from tuning.robust_scan import run_robust_scan


def test_free_dimensions_min_population_and_conditional_work():
    matrix = profiles.expand_run_matrix("quick", "short")
    args = dict(maxiter=6, popsize=4)
    one = profiles.projected_tune_cost(matrix, **args, n_params=[1])
    assert one["evals_per_stage"] == [35]
    assert one["sims_total"] == 35 * 15  # DE only, as in the single-search UI
    assert one["joint_sims"] == 0
    assert one["baseline_sims"] == 2 * 15
    assert one["replication_sims"] == one["anti_ratchet_sims"] == 15
    assert one["confirmation_per_arm"] == 180
    assert one["polish_sims"] is None  # neither zero nor a fixed multiple of DE
    many = profiles.projected_tune_cost(matrix, **args, n_params=[0, 3], joint_params=3)
    assert many["evals_per_stage"] == [35, 84]
    assert many["joint_sims"] == 84 * 15
    assert many["replication_sims"] == 3 * 15  # includes conditional joint replication
    assert "requested" in profiles.effort_caption("standard", "mixed")


def test_preflight_only_one_group(monkeypatch, capsys):
    def stop(*args, **kwargs):
        raise RuntimeError("stop before data")

    monkeypatch.setattr(data_loader, "load_and_precompute", stop)
    cmd_auto_tune_all(profile="quick", clusters=["active_regime_tilt"])
    text = capsys.readouterr().out.lower()
    assert "inconclusive" in text and "stop before data" in text
    assert "35 evaluations" in text and "525" in text and "joint" not in text
    for label in ("baseline", "replication", "anti-ratchet", "polish", "180", "control"):
        assert label in text


def test_live_eta_expires_and_work_is_counted_at_source(monkeypatch):
    state = RunState()
    state.study = telemetry.Study()
    pc = _make_precomp(12, 2)
    # Each cell requests five windows, can draw only three and shares those three.
    matrix = [dict(horizon_days=10, seed=s, n_windows=5) for s in (1, 2)]
    simulate = Mock(wraps=random_walk.run_simulation)
    monkeypatch.setattr(random_walk, "run_simulation", simulate)

    def objective(x):
        return -run_robust_scan(pc, None, matrix).overall_robust_score

    with (
        progress.reporting_to(state),
        telemetry.track_search(objective, "test", None, [(0, 1), (0, 0)], 6, 4) as fn,
    ):
        search = state.study.searches[0]
        clock = SimpleNamespace(monotonic=lambda: search.started + 2)
        monkeypatch.setattr(telemetry, "time", clock)
        assert fn(None) == fn(None)
        live = state.study.live()
        assert live["budget"] == 35 and live["eta"] == 33
        clock.monotonic = lambda: search.started + 70
        assert state.study.live()["eta"] is None
        assert live["sims"] == simulate.call_count == 6
        assert live["requested"] == 20 and live["hits"] == 6
    assert state.study.live() is None


def test_cli_work_matches_solver_and_simulators(monkeypatch, capsys):
    from scipy import optimize

    from cli.tuning_chart import TuningChart

    pc = _make_precomp(1250, 5)
    monkeypatch.setattr(data_loader, "load_and_precompute", lambda *a, **kw: pc)
    matrix = [dict(seed=7, horizon_days=15, n_windows=2)]
    expand = profiles.expand_run_matrix
    monkeypatch.setattr(profiles, "expand_run_matrix", lambda *a: matrix if a[0] == "quick" else expand(*a))
    window = Mock(wraps=random_walk.run_simulation)
    report = Mock(wraps=simulator.run_simulation)
    monkeypatch.setattr(random_walk, "run_simulation", window)
    monkeypatch.setattr(simulator, "run_simulation", report)
    solve = optimize.differential_evolution
    results = []
    frames = []

    def observed(fn, *args, **kwargs):
        def evaluate(x):
            frames.append(telemetry.current().live())
            return fn(x)

        results.append(solve(evaluate, *args, **kwargs))
        return results[-1]

    monkeypatch.setattr(optimize, "differential_evolution", observed)
    state = RunState()
    state.study = telemetry.Study()
    for interactive in (False, True):
        frames.clear()
        window.reset_mock()
        report.reset_mock()
        with progress.reporting_to(state if interactive else None):
            cmd_auto_tune_all(profile="quick", clusters=["active_regime_tilt"], max_seconds=0)
        assert telemetry.current() is None
        result = results[-1]
        assert result.nit == 1
        de = (result.nit + 1) * 5
        assert len(frames) == result.nfev > de
        assert all(f["phase"] == "polish" and f["eta"] is None for f in frames[de:])
        text = capsys.readouterr().out.lower()
        assert f"{result.nfev} objective calls" in text
        assert f"{window.call_count + report.call_count} sims" in text
        assert "cache hits" in text and "polish" in text and "final joint" not in text
    np.testing.assert_array_equal(results[0].x, results[1].x)
    assert results[0].fun == results[1].fun
    phases = state.study.phases
    assert sum(p.sims for p in phases) == window.call_count + report.call_count
    assert sum(p.calls for p in phases) == result.nfev
    assert sum(p.requested for p in phases if p.search) == result.nfev * 2
    assert all(p.done and p.elapsed > 0 for p in phases)
    names = {p.name for p in phases}
    assert names >= {"baseline", "replication baseline", "incumbent", "incumbent OOS report"}
    assert not {"replication", "confirmation", "control"} & names  # no gain: no duplicate work
    assert next(p for p in phases if p.name == "incumbent").requested == 180
    rows = []
    TuningChart(state.study).optimization(rows)
    view = " ".join(r.plain for r in rows)
    assert f"DE {de}/35" in view and f"polish {result.nfev - de}" in view
    assert "sims" in view and "hits" in view


@pytest.mark.parametrize("maxiter", [0, 6])
def test_polish_without_generation_or_after_convergence(maxiter):
    from tuning.interaction_screen import _tune_subset

    # Empty scan has constant score: immediate convergence without a time limit.
    args = (None, "active_regime_tilt", [], "active_sleeve_compounding", maxiter, 4)
    plain = _tune_subset(*args)
    study = telemetry.Study()
    tracked = study.run(_tune_subset, *args)
    np.testing.assert_array_equal(plain.params, tracked.params)
    search = study.searches[0]
    assert search.de.calls == (5 if maxiter == 0 else 10)
    assert search.polish.calls == len(search.scores) - search.de.calls > 0


def test_live_dashboard_clears_de_eta_for_polish():
    import asyncio
    import threading

    from cli.run_dashboard import _build_app

    async def check():
        state = RunState()
        state.study = telemetry.Study()
        state.plan([("Tune clusters", 0), ("Validate", 0)])
        state.stage(1, "Tune clusters", "")
        app = _build_app(state, lambda: None, "auto-tune-all", "")
        app.worker = threading.current_thread()
        pc = _make_precomp(12, 2)
        matrix = [dict(seed=7, horizon_days=10, n_windows=2)]

        def score(x):
            return run_robust_scan(pc, None, matrix).overall_robust_score

        with (
            progress.reporting_to(state),
            telemetry.track_search(score, "Test", None, [(0, 1)], 2, 5) as fn,
        ):
            fn(None)
            async with app.run_test(size=(100, 30)):
                label = app.query_one("#spark-label")
                assert "DE ETA" in str(label.render()) and "2/2 sims" in str(label.render())
                state.study.start_polish()
                fn(None)
                app._poll()
                assert "polish 1" in str(label.render()) and "ETA" not in str(label.render())
                assert "left" not in str(app.query_one("#overall-text").render())

    asyncio.run(check())
