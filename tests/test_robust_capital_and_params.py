"""
tests/test_robust_capital_and_params.py — the robust-score harness must simulate the
CONFIGURED strategy under the CONFIGURED capital schedule.

Bug history:
  * random_window_backtest defaulted to $10,000 / $0-per-week while gate_simulation
    (tuning/objective.py) used backtest.starting_capital / weekly_contribution, so robust
    scores described a lump-sum strategy the weekly-deploying live account never runs.
  * params=None fell back to the 16-slot get_default_params(); every slot past 15
    (regime tilt at 46, candidate filters, sizing/exit overrides) was silently dropped.

All expected values come from the live config, not hardcoded numbers.
"""
import os
import sys
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pytest

from backtesting.random_walk import random_window_backtest
from backtesting.simulator import SimResult, get_default_params
from tests.test_backtest_fixes import _make_precomp  # tiny synthetic precomp
from tuning.constants import _current_params
from util import BACKTEST_PARAMS

CFG_CAPITAL = float(BACKTEST_PARAMS["starting_capital"])
CFG_WEEKLY = float(BACKTEST_PARAMS["weekly_contribution"])


class _Spy:
    def __init__(self):
        self.calls: list[tuple[np.ndarray, dict]] = []

    def __call__(self, win_precomp, params, **kw):
        self.calls.append((np.asarray(params), kw))
        return SimResult(final_value=10_100, total_return=0.01, sharpe=0.5, calmar=0.5,
                         max_drawdown=-0.03, trades_made=1, average_positions=1.0,
                         equity_curve=np.array([10_000.0, 10_100.0]))


@pytest.fixture
def spy():
    s = _Spy()
    with patch("backtesting.random_walk.run_simulation", side_effect=s):
        yield s


def _assert_config_schedule(spy):
    assert spy.calls, "no simulation ran"
    for _, kw in spy.calls:
        assert kw["starting_capital"] == pytest.approx(CFG_CAPITAL)
        assert kw["weekly_contribution"] == pytest.approx(CFG_WEEKLY)


def test_config_actually_contributes_weekly():
    """Guards the premise: if the config stops contributing, these tests prove nothing."""
    assert CFG_WEEKLY > 0


class TestCapitalSchedule:

    def test_random_windows_default_to_config_schedule(self, spy):
        random_window_backtest(_make_precomp(40, 2), _current_params(),
                               n_windows=2, window_days=10, seed=1)
        _assert_config_schedule(spy)

    def test_explicit_overrides_still_win(self, spy):
        random_window_backtest(_make_precomp(40, 2), _current_params(),
                               n_windows=2, window_days=10, seed=1,
                               starting_capital=1234.0, weekly_contribution=0.0)
        for _, kw in spy.calls:
            assert kw["starting_capital"] == 1234.0
            assert kw["weekly_contribution"] == 0.0

    def test_robust_scan_uses_config_schedule(self, spy):
        from tuning.robust_scan import run_robust_scan
        matrix = [{"horizon_days": 10, "seed": 1, "n_windows": 2}]
        run_robust_scan(_make_precomp(40, 2), _current_params(), matrix)
        _assert_config_schedule(spy)

    def test_robust_scan_passes_overrides_through(self, spy):
        from tuning.robust_scan import run_robust_scan
        matrix = [{"horizon_days": 10, "seed": 1, "n_windows": 2}]
        run_robust_scan(_make_precomp(40, 2), _current_params(), matrix,
                        starting_capital=777.0, weekly_contribution=11.0)
        for _, kw in spy.calls:
            assert (kw["starting_capital"], kw["weekly_contribution"]) == (777.0, 11.0)

    def test_tuner_random_window_gate_uses_backtest_cfg_schedule(self, spy):
        """The gate takes a backtest_cfg dict; ITS schedule must reach the windows."""
        from tuning.tuner import paired_random_window_gate
        cfg = dict(BACKTEST_PARAMS)
        cfg["starting_capital"] = CFG_CAPITAL + 111.0
        cfg["weekly_contribution"] = CFG_WEEKLY + 7.0
        cfg["random_window_gate"] = {"enabled": True, "n_windows": 2, "window_days": 10}
        p = _current_params()
        paired_random_window_gate(p, p, cfg, precomp=_make_precomp(40, 2))
        assert spy.calls
        for _, kw in spy.calls:
            assert kw["starting_capital"] == pytest.approx(CFG_CAPITAL + 111.0)
            assert kw["weekly_contribution"] == pytest.approx(CFG_WEEKLY + 7.0)

    def test_service_random_windows_use_config_schedule(self, spy):
        import ui.services.backtest_service as svc
        with patch.object(svc, "load_precomp", return_value=_make_precomp(40, 2)):
            svc.run_random_windows(n_days=40, n_windows=2, window_days=10)
        _assert_config_schedule(spy)


class TestNoneParamsAreTheFullLiveVector:

    def test_premise_default_vector_is_shorter_than_live(self):
        # Slot 46 (regime tilt) must exist in the live vector and not in the 16-slot base.
        assert len(get_default_params()) <= 46 < len(_current_params())

    def test_random_windows_none_params(self, spy):
        random_window_backtest(_make_precomp(40, 2), None, n_windows=2, window_days=10, seed=1)
        assert spy.calls
        for params, _ in spy.calls:
            np.testing.assert_array_equal(params, _current_params())

    def test_robust_scan_none_params(self, spy):
        from tuning.robust_scan import run_robust_scan
        matrix = [{"horizon_days": 10, "seed": 1, "n_windows": 2}]
        run_robust_scan(_make_precomp(40, 2), None, matrix)
        assert spy.calls
        for params, _ in spy.calls:
            np.testing.assert_array_equal(params, _current_params())

    def test_service_none_params(self, spy):
        import ui.services.backtest_service as svc
        with patch.object(svc, "load_precomp", return_value=_make_precomp(40, 2)):
            svc.run_random_windows(n_days=40, n_windows=2, window_days=10)
        for params, _ in spy.calls:
            np.testing.assert_array_equal(params, _current_params())
