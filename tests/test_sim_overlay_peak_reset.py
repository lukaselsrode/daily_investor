"""
tests/test_sim_overlay_peak_reset.py — a full de-risk rotation-out must reset the peak.

Bug history: the regime de-risk overlay (and the SVO de-risk) decrement shares directly
instead of going through the exit ladder, and never reset `stock_peak`. The rebuy path
keeps `max(stock_peak, p)`, so a name rotated out fully near its high and rebought far
lower inherited the old peak: the profit-armed trailing stop saw "peak >= cost x (1+arm)"
and "price far below peak" on a position that had never made a cent, and sold it at once.

Thresholds come from the live config so the scenario tracks what is deployed.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pytest

import backtesting.simulator as sim
from backtesting.simulator import run_simulation
from tests.test_regime_derisk_overlay import _OPEN_CS, _make_precomp, _no_exit_params

# The module constants the simulator actually applies (derived from the live config).
ARM = sim._TRAIL_ARM_GAIN
STOP = sim._STOP_LOSS_PCT
STOP_TIGHTEN = sim._STOP_TIGHTEN
TRAIL = -0.20

_RISE_DAYS, _FLAT_DAYS, _TAIL_DAYS = 221, 250, 40
_CRASH_DAY = _RISE_DAYS


def _scenario():
    """Benchmark (stocks track it): rise to just UNDER the arm gain, gap down, sit flat
    until the 200DMA catches down (defensive clears → rebuy at the low), then drift up.

    Returns (bench, peak_mult, low_mult) with prices as multiples of the day-0 price.
    """
    peak = 1.0 + 0.9 * ARM            # never armed on the first leg
    low = 0.85
    bench = 300.0 * np.concatenate([
        np.linspace(1.0, peak, _RISE_DAYS),
        np.full(_FLAT_DAYS, low),
        np.linspace(low, low * 1.10, _TAIL_DAYS),
    ])
    return bench, peak, low


@pytest.mark.skipif(ARM <= 0, reason="trailing stop is not profit-armed in this config")
def test_rebuy_after_full_rotation_out_is_not_trail_armed_by_the_old_peak():
    bench, peak, low = _scenario()
    # Scenario preconditions — if a config change breaks one, the test must say so
    # rather than pass (or fail) for an unrelated reason.
    assert low - 1.0 > STOP + STOP_TIGHTEN, "crash must not trip the hard stop on its own"
    assert peak >= low * (1.0 + ARM), "stale peak must be able to arm the trail at the rebuy cost"
    assert low / peak - 1.0 <= TRAIL, "rebuy price must sit below the stale peak's trail"

    pc = _make_precomp(len(bench), bench)
    params = _no_exit_params()
    params[8] = TRAIL

    # The dict the simulator itself holds (a reload of util elsewhere rebinds util's).
    defensive = sim.REGIME_PARAMS["defensive"]
    saved = dict(defensive)
    defensive.update(
        backtest_derisk_frac=1.0, backtest_derisk_switch_bps=0.0, backtest_derisk_lag=0,
    )
    try:
        res = run_simulation(
            pc, params, starting_capital=5000.0, slippage_bps=0.0,
            weekly_contribution=0.0, rebalance_frequency_days=5,
            cs_params=_OPEN_CS, archetype_aware=False,
            scope="active_sleeve_compounding",
        )
    finally:
        defensive.clear()
        defensive.update(saved)

    # The scenario really did rotate out and buy back in.
    assert res.overlay_telemetry["rotations"] >= 1
    rebuys = [t for t in res.trade_log if t.side == "buy" and int(t.date) > _CRASH_DAY]
    assert rebuys, "overlay never unwound into a rebuy — scenario did not exercise the path"

    # Rebought at the low and only ever rising since: nothing has earned an exit.
    sells = [(t.date, t.symbol, t.exit_type) for t in res.trade_log if t.side == "sell"]
    assert not sells, f"rebought positions were sold off a stale pre-rotation peak: {sells}"
