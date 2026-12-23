"""
tests/test_reporting.py — Reporting and attribution tests (Phase 8).
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


import numpy as np
import pandas as pd
import pytest

from backtesting.results import BacktestResult as BtResult
from backtesting.types import BacktestReport as BtReport
from backtesting.types import SimResult
from backtesting.types import SimResult as BtSim
from reporting.attribution import classify_stability, compute_parameter_stability

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

_PARAM_NAMES = ["sw_quality", "sw_momentum", "index_pct"]
_N = len(_PARAM_NAMES)


def _window_results(n: int = 2) -> list[dict]:
    rng = np.random.default_rng(0)
    return [
        {
            "window": 30 * (i + 1),
            "params_avg":    rng.uniform(0.1, 0.5, _N),
            "params_sharpe": rng.uniform(0.1, 0.5, _N),
            "params_calmar": rng.uniform(0.1, 0.5, _N),
            "val_excess_return": 0.05,
            "val_sharpe":        0.80,
            "val_drawdown":     -0.07,
            "turnover":          0.30,
            "trades":            20,
            "unstable_params":   1,
            "validation_passed": True,
        }
        for i in range(n)
    ]


def _make_bt_report(
    total_return=0.20, sharpe=1.2, calmar=0.8, max_drawdown=-0.08,
    trades_made=20, benchmark_return=0.15, n_symbols=300, excess=0.05,
) -> BtReport:
    sim = BtSim(
        final_value=12000.0, total_return=total_return,
        sharpe=sharpe, calmar=calmar, max_drawdown=max_drawdown,
        trades_made=trades_made,
    )
    return BtReport(
        mode="liquid_universe_full",
        universe_selection="liquid_all",
        lookahead_bias_level="LOW",
        n_symbols=n_symbols,
        n_days=63,
        train_result=sim,
        validation_result=None,
        benchmark_return=benchmark_return,
        benchmark_sharpe=0.60,
        benchmark_max_drawdown=-0.06,
        excess_return=excess,
        validation_benchmark_return=0.0,
        notes=[],
    )


class TestSimResultExtended:

    def test_sim_result_extended_fields(self):
        r = SimResult(
            final_value=12000.0,
            total_return=0.20,
            sharpe=1.2,
            calmar=0.9,
            max_drawdown=-0.08,
            trades_made=25,
            stopout_count=2,
            trim_count=3,
            harvest_count=5,
        )
        assert r.stopout_count == 2
        assert r.trim_count == 3
        assert r.harvest_count == 5
        assert r.sells_made == 0  # default


class TestBacktestResult:

    def _make_result(self) -> BtResult:
        return BtResult(
            report=_make_bt_report(total_return=0.20, sharpe=1.2, max_drawdown=-0.08,
                                   benchmark_return=0.15, excess=0.05),
            n_days=365,
            mode="liquid_universe_full",
        )

    def test_excess_return(self):
        result = self._make_result()
        assert result.excess_return == pytest.approx(0.05)

    def test_summary_dict_keys(self):
        result = self._make_result()
        d = result.summary_dict()
        assert "total_return" in d
        assert "sharpe" in d
        assert "max_drawdown" in d
        assert "trades" in d

    def test_str_representation(self):
        result = self._make_result()
        s = str(result)
        assert "365d" in s
        assert "sharpe" in s


# ---------------------------------------------------------------------------
# Phase 8: parameter stability
# ---------------------------------------------------------------------------

class TestParameterStability:

    def test_compute_stability_returns_dataframe(self):
        result = compute_parameter_stability(_window_results(3), _PARAM_NAMES)
        assert isinstance(result, pd.DataFrame)
        assert "param" in result.columns

    def test_classify_stable(self):
        assert classify_stability(0.1, 0.05) == "STABLE"

    def test_classify_unstable(self):
        assert classify_stability(0.5, 0.3) == "UNSTABLE"

    def test_classify_moderately_stable(self):
        # cv between 0.18 (0.6 * 0.30) and 0.30 → MODERATELY_STABLE
        assert classify_stability(0.20, 0.05) == "MODERATELY_STABLE"
