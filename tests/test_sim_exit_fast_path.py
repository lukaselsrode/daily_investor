"""Exit-only work follows the check cadence; observation and accounting stay daily."""

import numpy as np
import pytest

from backtesting import simulator as sim
from portfolio.position_archetypes import ARCHETYPE_LABELS
from tests.test_sim_live_parity_exits import LOOSE, _mk_precomp, _params


def _sells(result):
    return [(int(t.date), t.symbol, t.exit_type, t.price) for t in result.trade_log if t.side == "sell"]


def test_pit_reads_only_for_scoring_or_exit_checks(monkeypatch):
    reads = set()
    original = sim._pit_or_static

    def record(precomp, day):
        reads.add(day)
        return original(precomp, day)

    monkeypatch.setattr(sim, "_pit_or_static", record)
    sim.run_simulation(
        _mk_precomp(n_days=14), _params(), cs_params=LOOSE, archetype_aware=False,
        rebalance_frequency_days=3, exit_check_frequency_days=5,
    )
    assert reads == {0, 3, 6, 9, 12} | {5, 10}


@pytest.mark.parametrize("rebalance", [3, 5])
def test_daily_reference_matches_curves_and_exits(monkeypatch, rebalance):
    # All breaches land on check days. Daily evaluation is therefore an exact
    # reference, but the peak, last valid print and overlay edges are off-cycle.
    monkeypatch.setattr(sim, "REGIME_PARAMS", {"defensive": {"backtest_derisk_frac": 0.25}})
    monkeypatch.setitem(sim.EXIT_DECISION_PARAMS, "trim_enabled", False)
    prices = np.full((14, 3), 100.0)
    prices[4, 0] = 140.0
    prices[9, 1] = 91.0
    prices[10:, 1] = np.nan
    prices[13, 2] = 30.0
    quality = np.full_like(prices, 0.5)
    quality[10:, 1] = sim._SELL_LOW_QUALITY_BELOW - 0.1
    regimes = np.full(14, "bullish", dtype=object)
    regimes[1:4] = "defensive"
    pre = _mk_precomp(
        n_days=14, n_stocks=3, prices=prices, quality_daily=quality, etf_symbols=("IDX",),
        regime_labels_daily=regimes, benchmark_prices=np.arange(300.0, 314.0),
    )

    def run(cadence):
        trace = []
        result = sim.run_simulation(
            pre, _params(index_pct=0.3, trail=-0.15), cs_params=LOOSE, archetype_aware=False,
            rebalance_frequency_days=rebalance, exit_check_frequency_days=cadence,
            scope="active_sleeve_compounding", accounting_trace=trace, weekly_contribution=200.0,
            slippage_bps=10.0, commission_per_trade=0.1, oc_enabled_override=False,
            live_run_peak=False, live_exit_days=False,
        )
        return result, trace

    daily, reference = run(1)
    weekly, trace = run(5)
    assert _sells(weekly) == [
        (5, "S0", "trailing_stop", 100.0),
        (10, "S1", "quality_floor", 91.0),
        (13, "S2", "stop_loss", 30.0),
    ]
    assert weekly.trade_log == daily.trade_log
    assert trace == reference
    assert trace[1]["overlay_value"] > 0 and trace[4]["overlay_value"] == 0
    assert weekly.net_contributions == daily.net_contributions > 10_000
    assert weekly.friction_cost == daily.friction_cost > 0
    np.testing.assert_array_equal(weekly.equity_curve, daily.equity_curve)
    np.testing.assert_array_equal(weekly.ca_equity_curve, daily.ca_equity_curve)
    np.testing.assert_array_equal(weekly.active_equity_curve, daily.active_equity_curve)


@pytest.mark.parametrize("same_run, sold", [(True, 10), (False, 11)])
def test_stall_clock_uses_the_last_momentum_read_on_skipped_days(monkeypatch, same_run, sold):
    # Price stalls after entry. Strong momentum counts up to day 2: day 3 refreshes it before
    # anything else, as live does, so day 10 is the eighth stalled day. Before D22 the refresh
    # came after the day's observation and the exit one day later.
    monkeypatch.setitem(sim.EXIT_DECISION_PARAMS, "opportunity_cost", {
        "stall_max_days": 8, "progress_momentum_floor": 0.1, "reclaim_band": 0.03,
    })
    monkeypatch.setattr(sim, "_MIN_HOLD_DAYS", 1)
    pre = _mk_precomp(n_days=12)
    pre.prices[1:] = 90.0
    pre.bin_indices_daily[0] = np.argmax(sim._MBIN_SCORES)
    pre.bin_indices_daily[1:] = np.argmin(sim._MBIN_SCORES)
    result = sim.run_simulation(
        pre, _params(), cs_params=LOOSE, archetype_aware=False, oc_enabled_override=True,
        rebalance_frequency_days=3, exit_check_frequency_days=5, same_run_exit_scores=same_run,
        live_run_peak=False, live_exit_days=False,
    )
    assert _sells(result) == [(sold, "S0", "opportunity_cost", 90.0)]


def test_nonexit_rebalance_breaks_weak_confirmation_streak(monkeypatch):
    policy = {"thesis_exit_requires_confirmation": True, "minimum_hold_days": 1}
    monkeypatch.setattr(sim, "ARCHETYPE_PARAMS", {
        "enabled": True, **dict.fromkeys(ARCHETYPE_LABELS, policy),
    })
    monkeypatch.setattr(sim, "_MIN_DAYS_HELD_BEFORE_VALUE_EXIT", 1)
    monkeypatch.setattr(sim, "_THESIS_CONFIRM_EVALS", 2)
    quality = np.full((10, 1), -0.25)
    quality[0] = 0.9
    pre = _mk_precomp(n_days=10, quality_daily=quality)
    pre.prices[1:] = 90.0

    def run(cadence, **kw):
        return sim.run_simulation(
            pre, _params(sell_weak=0.2), cs_params=LOOSE, archetype_aware=True,
            rebalance_frequency_days=2, exit_check_frequency_days=cadence,
            oc_enabled_override=False, **kw,
        )

    # Weak on 2 and 4 when aligned (4 and 6 when the checks read the previous scores);
    # checking every 4 instead must reset at 6, not confirm on 8 or 9.
    assert _sells(run(2)) == [(4, "S0", "weak_value", 90.0)]
    assert _sells(run(2, same_run_exit_scores=False)) == [(6, "S0", "weak_value", 90.0)]
    assert _sells(run(4)) == []


def test_partial_exits_wait_for_check_even_on_rebalance(monkeypatch):
    monkeypatch.setattr(sim, "_MIN_HOLD_DAYS", 1)
    monkeypatch.setattr(sim, "EXIT_DECISION_PARAMS", {
        "trim_enabled": True, "trim_score_below": 0.7, "trim_min_gain_pct": 0.1,
    })
    pre = _mk_precomp(n_days=6, n_stocks=2)
    pre.prices[3:] = [160.0, 115.0]
    result = sim.run_simulation(
        pre, _params(), cs_params=LOOSE, archetype_aware=False,
        rebalance_frequency_days=3, exit_check_frequency_days=5,
    )
    assert _sells(result) == [
        (5, "S0", "harvest_exit", 160.0), (5, "S1", "trim_exit", 115.0),
    ]
