"""Tournament-local evaluation reuse and selected training simulation parity."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from backtesting import simulator
from backtesting.types import SimResult
from tests.test_backtest_fixes import _make_precomp
from tuning import tuner

SCOPE = "active_sleeve_compounding"


def _report(excess):
    return SimpleNamespace(
        validation_result=SimResult(11000, excess, 1, 1, -0.05, 2, turnover_estimate=1),
        validation_benchmark_return=0.0,
    )


def test_exact_duplicates_keep_rows_sources_and_first_winner(monkeypatch):
    best = np.array([0.25, 0.5])
    close = best.copy()
    close[1] = np.nextafter(close[1], 1.0)
    pool = {
        "sharpe_opt": {"params": best},
        "avg_50_50": {"params": close, "source": "blend"},
        "lead": {"params": best.copy(), "source": "lead"},
    }
    report = Mock(side_effect=lambda pc, p, *a, **kw: _report(0.2 if p[1] == 0.5 else 0.1))
    gates = Mock(wraps=tuner.validate_tuned_params)
    monkeypatch.setattr(tuner, "run_backtest_report", report)
    monkeypatch.setattr(tuner, "validate_tuned_params", gates)
    args = (object(), pool, slice(0, 10), slice(10, 20), SCOPE, {}, _report(0.05))
    rows = tuner.run_candidate_tournament(*args, oc_enabled_override=True)
    assert [r["candidate_id"] for r in rows] == list(pool)
    assert [r["source"] for r in rows] == ["de", "blend", "lead"]
    assert rows[2]["params"] is pool["lead"]["params"]
    assert rows[0]["score"] == rows[2]["score"] > rows[1]["score"]
    assert tuner._select_tournament_winner(rows) == (rows[0], True)
    assert rows[0]["reasons"] is not rows[2]["reasons"]
    assert rows[0]["metrics"] is not rows[2]["metrics"]
    assert report.call_count == gates.call_count == 2

    # Even identical inputs in a second tournament must be evaluated afresh.
    tuner.run_candidate_tournament(*args, oc_enabled_override=True)
    assert report.call_count == gates.call_count == 4


@pytest.fixture
def auto_tune(monkeypatch):
    """Real report and simulator on a tiny panel; no optimizer, persistence or external gates."""
    pc = _make_precomp(30, 2)
    # Binary fractions make every blend exactly equal to the incumbent.
    params = np.round(tuner._current_params() * 1024) / 1024
    bp = dict(
        tuner.BACKTEST_PARAMS,
        starting_capital=5000,
        train_pct=0.7,
        use_out_of_sample_validation=True,
        auto_apply_if_valid=False,
        llm_review_enabled=False,
        random_window_gate={"enabled": False},
        multi_horizon_confirm={"enabled": False},
        stress_gauntlet={"enabled": False},
    )
    monkeypatch.setattr(tuner, "BACKTEST_PARAMS", bp)
    monkeypatch.setattr(simulator, "BACKTEST_PARAMS", bp)
    monkeypatch.setattr(tuner, "_load_tune_precomp", lambda *a: (pc, len(pc.prices)))
    monkeypatch.setattr(tuner, "_current_params", lambda: params.copy())
    monkeypatch.setattr(tuner, "_run_single", lambda *a, **kw: (params.copy(), None))
    monkeypatch.setattr(tuner, "_save_selected_lead", Mock())
    monkeypatch.setattr(tuner, "oc_force_enable_for", lambda active: True)
    monkeypatch.setattr(tuner, "_LAST_GATE_OUTCOME", None)
    reports = []

    def report(*args, **kwargs):
        assert kwargs == {"scope": SCOPE, "oc_enabled_override": True}
        result = simulator.run_backtest_report(*args, **kwargs)
        reports.append(result)
        return result

    monkeypatch.setattr(tuner, "run_backtest_report", report)
    rerun = Mock(wraps=simulator.run_simulation)
    monkeypatch.setattr(tuner, "run_simulation", rerun)
    return reports, rerun


def test_random_topk_inherits_tournament_override(auto_tune, monkeypatch):
    from tuning import random_tune

    search = Mock(return_value=SimpleNamespace(candidates=[]))
    monkeypatch.setattr(random_tune, "run_random_weight_tune", search)
    tuner.run_auto_tune(scope=SCOPE, starting_capital=5000, random_topk=1)
    search.assert_called_once()
    assert search.call_args.kwargs.get("oc_enabled_override") is True


def test_auto_tune_reuses_incumbent_and_matching_train_result(auto_tune):
    reports, rerun = auto_tune
    result = tuner.run_auto_tune(scope=SCOPE, starting_capital=5000)
    assert len(reports) == 1
    rerun.assert_not_called()
    assert result[3] is reports[0].train_result
    assert result[3].scope == SCOPE
    assert tuner._LAST_GATE_OUTCOME[0] is False


def test_reuse_is_from_winning_candidate_not_incumbent(auto_tune, monkeypatch):
    reports, rerun = auto_tune
    challenger = tuner._current_params()
    challenger[0] += 0.125
    original = tuner.run_backtest_report

    def ranked_report(pc, params, *args, **kwargs):
        report = original(pc, params, *args, **kwargs)
        excess = 0.2 if np.array_equal(params, challenger) else 0.05
        report.validation_result = _report(excess).validation_result
        return report

    monkeypatch.setattr(tuner, "run_backtest_report", ranked_report)
    result = tuner.run_auto_tune(
        scope=SCOPE, starting_capital=5000, extra_candidates={"manual": challenger}
    )
    np.testing.assert_array_equal(result[0], challenger)
    assert len(reports) == 2
    assert result[3] is reports[1].train_result
    rerun.assert_not_called()


@pytest.mark.parametrize("mismatch", ["capital", "slippage", "window", "scope"])
def test_selected_rerun_preserves_training_inputs(auto_tune, monkeypatch, mismatch):
    reports, rerun = auto_tune
    capital = 7500 if mismatch == "capital" else 5000
    if mismatch == "slippage":
        monkeypatch.setattr(
            simulator, "BACKTEST_PARAMS", dict(tuner.BACKTEST_PARAMS, slippage_bps=99)
        )
    if mismatch in ("window", "scope"):
        original = tuner.run_backtest_report

        def different_report(*args, **kwargs):
            report = original(*args, **kwargs)
            if mismatch == "window":
                report.n_days -= 1
            else:
                report.train_result.scope = "overall_strategy"
            return report

        monkeypatch.setattr(tuner, "run_backtest_report", different_report)

    result = tuner.run_auto_tune(scope=SCOPE, starting_capital=capital)
    rerun.assert_called_once()
    pc, params, actual_capital = rerun.call_args.args
    assert len(pc.prices) == 21
    assert params is result[0]
    assert actual_capital == capital
    assert rerun.call_args.kwargs["scope"] == SCOPE
    assert rerun.call_args.kwargs["oc_enabled_override"] is True
    assert rerun.call_args.kwargs["slippage_bps"] == tuner.BACKTEST_PARAMS["slippage_bps"]
    assert result[3].scope == SCOPE
    assert result[3] is not reports[0].train_result
