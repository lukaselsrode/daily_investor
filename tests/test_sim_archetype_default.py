"""
tests/test_sim_archetype_default.py — the simulator follows archetype_management.enabled
by default, so the robust scan / tuner objective simulate the exit ladder live runs.
"""

import os
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import backtesting.simulator as sim
from backtesting.simulator import resolve_archetype_aware


def test_live_config_has_archetypes_enabled():
    from util import ARCHETYPE_PARAMS
    assert ARCHETYPE_PARAMS.get("enabled") is True, "these tests assume the live archetype ladder is on"


class TestResolver:

    def test_none_follows_config_enabled(self, monkeypatch):
        monkeypatch.setattr(sim, "ARCHETYPE_PARAMS", {"enabled": True})
        assert resolve_archetype_aware(None) is True

    def test_none_follows_config_disabled(self, monkeypatch):
        monkeypatch.setattr(sim, "ARCHETYPE_PARAMS", {"enabled": False})
        assert resolve_archetype_aware(None) is False
        monkeypatch.setattr(sim, "ARCHETYPE_PARAMS", {})
        assert resolve_archetype_aware(None) is False

    def test_explicit_flag_wins(self, monkeypatch):
        monkeypatch.setattr(sim, "ARCHETYPE_PARAMS", {"enabled": True})
        assert resolve_archetype_aware(False) is False
        monkeypatch.setattr(sim, "ARCHETYPE_PARAMS", {"enabled": False})
        assert resolve_archetype_aware(True) is True


def test_run_simulation_signature_defaults_to_none():
    import inspect
    assert inspect.signature(sim.run_simulation).parameters["archetype_aware"].default is None


def test_robust_scan_windows_do_not_pin_archetype_aware_off():
    """random_window_backtest must leave archetype_aware unset (or True) so the
    robust score is computed on the live exit ladder."""
    from backtesting.random_walk import random_window_backtest
    from backtesting.simulator import SimResult
    from tests.test_backtest_fixes import _make_precomp  # tiny synthetic precomp

    seen: list[dict] = []

    def _fake(win_precomp, params, **kw):
        seen.append(kw)
        return SimResult(final_value=10_100, total_return=0.01, sharpe=0.5, calmar=0.5,
                         max_drawdown=-0.03, trades_made=1, average_positions=1.0,
                         equity_curve=np.array([10_000.0, 10_100.0]))

    pc = _make_precomp(40, 2)
    with patch("backtesting.random_walk.run_simulation", side_effect=_fake):
        random_window_backtest(pc, params=None, n_windows=2, window_days=10, seed=1, regime_scope="all")
    assert seen, "no simulation ran"
    for kw in seen:
        assert kw.get("archetype_aware", None) is not False


def test_tuner_objective_does_not_pin_archetype_aware_off():
    """The DE objective tunes archetype lifecycle slots; it must simulate them."""
    import inspect

    import tuning.objective as obj
    src = inspect.getsource(obj)
    assert "archetype_aware=False" not in src
