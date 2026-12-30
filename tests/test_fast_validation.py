"""Repeated draws must be cheaper, not fewer observations or different gates."""

from dataclasses import asdict
from unittest.mock import Mock

import numpy as np
import pytest

import util
from backtesting import cluster_tracker
from backtesting import random_walk as rw
from backtesting.types import SimResult
from tests.test_backtest_fixes import _make_precomp
from tuning import interaction_screen, staged_tune
from tuning.constants import PARAM_NAMES, _current_params
from tuning.robust_scan import _reuse_window_slices, run_robust_scan


def _matrix(days=10, count=3):
    return [{"horizon_days": days, "seed": s, "n_windows": count} for s in (1, 2, 3)]


def _simulate(window, params, **kw):
    curve = window.benchmark_prices.copy()
    ret = float(params[0]) + curve[0] / kw["starting_capital"]
    return SimResult(
        final_value=curve[-1],
        total_return=ret,
        sharpe=ret,
        calmar=ret,
        max_drawdown=-0.1,
        trades_made=1,
        average_positions=1.0,
        equity_curve=curve,
        ca_equity_curve=curve + 1,
        active_total_return=ret,
        active_excess_return=ret / 2,
        active_equity_curve=curve + 2,
        active_sharpe=ret,
        active_max_drawdown=-0.2,
        active_turnover_estimate=0.1,
    )


@pytest.mark.parametrize("scope", ["overall_strategy", "active_sleeve_compounding"])
def test_overlap_matches_independent_draws_and_owns_curves(monkeypatch, scope):
    pc = _make_precomp(14, 2)
    params = _current_params()
    matrix = _matrix() + _matrix(11, 6)
    simulate = Mock(side_effect=_simulate)
    monkeypatch.setattr(rw, "run_simulation", simulate)
    expected = [
        rw.random_window_backtest(
            pc, params, cell["n_windows"], cell["horizon_days"], cell["seed"], scope=scope
        )
        for cell in matrix
    ]
    simulate.reset_mock()
    labels = Mock(wraps=rw.regime_labels)
    monkeypatch.setattr(rw, "regime_labels", labels)
    got = run_robust_scan(pc, params, matrix, scope=scope)
    seen = {}
    assert len(got.cells) == len(expected)
    for cell, ref in zip(got.cells, expected):
        np.testing.assert_equal(asdict(cell.summary), asdict(ref))
        for w in cell.summary.window_results:
            key = w.start_day, w.end_day
            if key in seen:
                assert seen[key] is not w
                for field in ("equity_curve", "benchmark_equity", "active_equity_curve"):
                    assert not np.shares_memory(getattr(w, field), getattr(seen[key], field))
            seen[key] = w
    assert simulate.call_count == len(seen) < sum(s.n_windows for s in expected)
    assert labels.call_count == 1
    assert pc.regime_labels_daily is None


def test_staged_de_reuses_views_and_fits_but_not_candidate_results(monkeypatch):
    # 212 train rows: 200 context + the same three eligible 10d starts.
    pc = _make_precomp(1060, 2)
    matrix = _matrix(count=3)
    monkeypatch.setattr(util, "CONCENTRATION_LIMIT_PARAMS", {"enabled": True, "warn_only": False})
    monkeypatch.setattr(cluster_tracker, "_LABEL_CACHE", {})
    monkeypatch.setattr(cluster_tracker, "_LABEL_CACHE_REFS", {})
    fit = Mock(wraps=cluster_tracker._compute_cluster_labels)
    monkeypatch.setattr(cluster_tracker, "_compute_cluster_labels", fit)
    simulate = Mock(wraps=rw.run_simulation)
    monkeypatch.setattr(rw, "run_simulation", simulate)
    slicer = Mock(wraps=rw._slice_precomp)
    monkeypatch.setattr(rw, "_slice_precomp", slicer)

    def evaluate(precomp, preset, run_matrix, scope, *args, baseline, **kwargs):
        candidate = baseline.copy()
        candidate[0] += 0.01
        run_robust_scan(precomp, candidate, run_matrix, scope)
        candidate[PARAM_NAMES.index("rb_rebalance_frequency_days")] = 2
        run_robust_scan(precomp, candidate, run_matrix, scope)

    monkeypatch.setattr(interaction_screen, "_tune_subset", evaluate)
    for run in (1, 2):
        result = staged_tune.run_staged_tune(pc, ["active_buy_gate"], matrix, train_frac=0.2)
        assert result.baseline_score != -1e6
        # Both baselines and proposals simulate all starts. Only cadence changes refit.
        assert simulate.call_count == 12 * run
        assert slicer.call_count == 3 * run
        assert fit.call_count == 6 * run


def test_control_uses_holdout_views_but_fresh_simulations(monkeypatch):
    pc = _make_precomp(800, 2)
    params = _current_params()
    params[:4] = [0.1, 0.2, 0.3, 0.4]
    simulate = Mock(side_effect=_simulate)
    monkeypatch.setattr(rw, "run_simulation", simulate)
    monkeypatch.setattr("backtesting.simulator.run_simulation", _simulate)
    verdict = staged_tune.validate_full_windowed(pc, params, _matrix(), holdout_start_frac=0.5)
    assert verdict["control_robust_score"] != verdict["robust_score"]
    n = len(
        {(w.start_day, w.end_day) for c in verdict["scan"].cells for w in c.summary.window_results}
    )
    assert simulate.call_count == 3 * n
    calls = simulate.call_args_list
    for base, cand, control in zip(calls[:n], calls[n : 2 * n], calls[2 * n :], strict=True):
        assert base.args[0] is cand.args[0] is control.args[0]
        assert base.args[0].benchmark_prices[0] >= pc.benchmark_prices[400]
        np.testing.assert_array_equal(cand.args[1], params)
        np.testing.assert_array_equal(control.args[1][:4], 0.25)


def test_cell_callback_can_change_config_and_params(monkeypatch):
    pc = _make_precomp(12, 2)
    params = _current_params()
    simulate = Mock(side_effect=_simulate)
    monkeypatch.setattr(rw, "run_simulation", simulate)
    progress = []

    def update(index, count):
        progress.append((index, count))
        monkeypatch.setitem(util.BACKTEST_PARAMS, "starting_capital", 1000.0 + index)
        params[0] = index / 10

    result = run_robust_scan(pc, params, _matrix(), progress_callback=update)
    assert progress == [(i, 3) for i in range(4)]
    for i, cell in enumerate(result.cells):
        assert cell.summary.window_results[0].strategy_return == i / 10 + 100 / (1000.0 + i)


def test_failed_windows_retry_and_keep_exception_chain(monkeypatch):
    pc = _make_precomp(12, 2)
    params = _current_params()
    attempts = []

    def simulate(window, *args, **kwargs):
        attempts.append(window.benchmark_prices[0])
        if len(attempts) == 2:
            raise ValueError("transient")
        return _simulate(window, *args, **kwargs)

    monkeypatch.setattr(rw, "run_simulation", simulate)
    result = run_robust_scan(pc, params, _matrix()[:2], on_cell_error="skip")
    assert result.failed_cells == 1 and [c.seed for c in result.cells] == [2]
    assert attempts[:2] == attempts[2:4]
    monkeypatch.setattr(rw, "run_simulation", Mock(side_effect=ValueError("persistent")))
    with pytest.raises(RuntimeError, match="horizon=10, seed=1") as exc:
        run_robust_scan(pc, params, _matrix())
    assert "Random window 0" in str(exc.value.__cause__)
    assert str(exc.value.__cause__.__cause__) == "persistent"
    with pytest.raises(RuntimeError, match="horizon=10, seed=1") as exc:
        staged_tune._robust_score(pc, params, _matrix(), "overall_strategy")
    assert str(exc.value.__cause__.__cause__) == "persistent"


def test_frozen_eligibility_is_not_active_labels_or_sibling_data(monkeypatch):
    pc = _make_precomp(212, 2)
    sibling = pc._replace(quality_scores=np.zeros(2))  # shares prices, not factors
    params = _current_params()
    eligible = Mock(wraps=rw.eligible_window_starts)
    monkeypatch.setattr(rw, "eligible_window_starts", eligible)
    simulate = Mock(side_effect=_simulate)
    monkeypatch.setattr(rw, "run_simulation", simulate)
    label = "neutral"
    monkeypatch.setattr(rw, "regime_labels", lambda _: np.full(212, label, dtype=object))
    with _reuse_window_slices():
        for source, label in [(pc, "neutral"), (pc, "defensive"), (sibling, "defensive")]:
            scan = run_robust_scan(source, params, _matrix(), regime_scope="bullish")
            assert [w.start_day for w in scan.cells[0].summary.window_results] == [200, 201, 202]
            window = simulate.call_args.args[0]
            assert window.quality_scores is source.quality_scores
            assert set(window.regime_labels_daily) == {label}
    assert eligible.call_count == 2


def test_bad_horizon_cannot_hit_valid_window(monkeypatch):
    monkeypatch.setattr(rw, "run_simulation", _simulate)
    matrix = _matrix()[:1] + _matrix(10.0)[:1]
    with pytest.raises(RuntimeError, match="Random window 0"):
        run_robust_scan(_make_precomp(12, 2), _current_params(), matrix)
