"""
tests/test_sim_live_parity_exits.py — sim/live parity regression tests for the EXIT path
(2026-12 parity audit fixes).

Covers:
  Fix 1 — take-profit full-exit proceeds route harvest_to_etfs_pct into the ETF sleeve
          (live labels TP exits harvest_exit and routes them via HarvestManager).
  Fix 2 — the live hard exits exist in the sim: quality floor breach (sell_low_quality_below)
          and yield-trap + weak value, both with NO hold-day gate.
  Fix 3 — a partial harvest records a sell event, so the post-sell cooldown blocks the
          same-day rebuy/cost-basis churn.
  Fix 6b — an ARMED trailing stop fires with no hold-day gate (live sell_engine has none).
  Fix 6c — take-profit has no day gate (minimum_days_before_take_profit is live-inert).
  Fix 7 — no partial harvest for names live would HOLD (still fundamentally cheap).
  Fix 9 — dead (non-tradeable) names are excluded from the momentum rank pool and get a
          -1.0 hard-floor momentum; static loads (no tradeable mask) are unchanged.

All thresholds come from the LIVE config (util constants) — never hardcoded.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from backtesting.simulator import _momentum_score_at_day, run_simulation
from backtesting.types import PrecomputedData
from util import BACKTEST_PARAMS, HARVEST_PARAMS, RISK_LIMITS, SELL_RULES

# Fully-open candidate gates (floors <= 0 are disabled — live _apply_factor_floors).
LOOSE = {
    "mode": "percentile",
    "top_percentile": 1.0,
    "max_candidates": 50,
    "min_candidates": 1,
    "use_absolute_score_floor": False,
    "absolute_score_floor": -99.0,
    "min_quality_score": -99.0,
    "min_momentum_score": -99.0,
    "min_conditional_momentum_score": -99.0,
    "allow_income_defensive_exception": False,
}


def _mk_precomp(
    n_days=30,
    n_stocks=1,
    *,
    prices=None,
    quality=0.5,
    income=0.5,
    yield_trap=None,
    quality_daily=None,
    etf_symbols=(),
    etf_price=100.0,
    mode="liquid_universe_full",
    **extra,
):
    """Minimal synthetic precomp (pattern from tests/test_pit_wiring.py)."""
    if prices is None:
        prices = np.full((n_days, n_stocks), 100.0)
    z = np.zeros(n_stocks)
    n_etfs = len(etf_symbols)
    kw = dict(
        symbols=[f"S{i}" for i in range(n_stocks)],
        prices=np.asarray(prices, dtype=np.float64),
        pe_comp=z.copy(),
        pb_comp=z.copy(),
        quality_scores=np.full(n_stocks, float(quality)),
        income_scores=np.full(n_stocks, float(income)),
        yield_trap_mask=(
            np.zeros(n_stocks, bool) if yield_trap is None else np.asarray(yield_trap, bool)
        ),
        bin_indices=np.zeros(n_stocks, np.int32),
        has_position_52w=np.ones(n_stocks, bool),
        position_52w_arr=z.copy(),
        return_1m_arr=z.copy(),
        etf_symbols=list(etf_symbols),
        etf_prices=np.full((n_days, n_etfs), float(etf_price)),
        baseline_scores=z.copy(),
        sector_labels=[f"SEC{i}" for i in range(n_stocks)],
        volume_arr=np.ones(n_stocks) * 1e6,
        mode=mode,
        universe_selection="test",
        lookahead_bias_level="LOW",
        benchmark_prices=np.full(n_days, 300.0),
        benchmark_symbol="SPY",
        position_52w_daily=np.zeros((n_days, n_stocks)),
        return_1m_daily=np.zeros((n_days, n_stocks)),
        bin_indices_daily=np.zeros((n_days, n_stocks), np.int32),
        has_position_52w_daily=np.ones((n_days, n_stocks), bool),
    )
    if quality_daily is not None:
        kw.update(
            pe_comp_daily=np.zeros((n_days, n_stocks)),
            pb_comp_daily=np.zeros((n_days, n_stocks)),
            quality_scores_daily=np.asarray(quality_daily, dtype=np.float64),
            income_scores_daily=np.full((n_days, n_stocks), float(income)),
        )
    kw.update(extra)
    return PrecomputedData(**kw)


def _params(
    sw=(0.0, 1.0, 0.0, 0.0),
    index_pct=0.0,
    metric_thr=0.716,
    take_profit=0.8,
    sell_weak=-0.5,
    trail=-0.9,
):
    """16-slot vector with quality-only score weights: composite == quality score."""
    p = np.zeros(16)
    p[0:4] = sw
    p[4] = index_pct
    p[5] = metric_thr
    p[6] = take_profit
    p[7] = sell_weak
    p[8] = trail
    p[9] = 0.5
    p[10:16] = [0.25, 0.25, 0.20, 0.15, 0.10, 0.05]
    return p


def _run(precomp, params, capital, exit_freq=1, cs=None, **kw):
    return run_simulation(
        precomp,
        params,
        starting_capital=capital,
        slippage_bps=0.0,
        commission_per_trade=0.0,
        weekly_contribution=0.0,
        rebalance_frequency_days=5,
        exit_check_frequency_days=exit_freq,
        archetype_aware=False,
        cs_params=cs if cs is not None else LOOSE,
        **kw,
    )


# ---------------------------------------------------------------------------
# Fix 1 (+6c) — take-profit routes harvest_to_etfs_pct to ETFs, with no day gate
# ---------------------------------------------------------------------------


def test_take_profit_proceeds_split_cash_etf_by_harvest_pct():
    n_days, jump_day = 12, 2
    px = np.full((n_days, 1), 100.0)
    px[jump_day:] = 200.0  # +100% in one step → straight to take_profit (no harvest first)
    pre = _mk_precomp(n_days=n_days, prices=px, etf_symbols=("IDX",))
    trace: list = []
    r = _run(pre, _params(take_profit=0.8), 1000.0, accounting_trace=trace)

    tps = [t for t in r.trade_log if t.side == "sell" and t.exit_type == "take_profit"]
    assert len(tps) == 1
    tp = tps[0]
    # Fix 6c: live has NO take-profit day gate — fires on the jump day even though
    # sell_rules.minimum_days_before_take_profit / risk.minimum_hold_days are larger.
    assert int(tp.date) == jump_day

    # Fix 1: proceeds × harvest_to_etfs_pct deployed to the ETF sleeve (rest stays cash).
    pct = float(HARVEST_PARAMS["harvest_to_etfs_pct"])
    etf_after = trace[jump_day + 1]["etf_value"]  # ETF price flat → value == routed $
    assert etf_after == pytest.approx(tp.amount * pct, rel=1e-9)

    # The accounting invariant must keep holding with the new routing.
    for t in trace:
        total = t["cash"] + t["stock_value"] + t["etf_value"] + t["overlay_value"]
        assert total == pytest.approx(t["port_val"], abs=1e-9)


# ---------------------------------------------------------------------------
# Fix 2a — quality-floor hard exit (no hold-day gate)
# ---------------------------------------------------------------------------


def test_quality_floor_hard_exit_fires_without_day_gate():
    n_days, drop_day = 16, 10
    sell_lq = float(SELL_RULES["sell_low_quality_below"])
    qd = np.full((n_days, 1), 0.5)
    qd[drop_day:] = sell_lq - 0.1  # PIT quality breaches the live floor mid-hold
    pre = _mk_precomp(n_days=n_days, quality_daily=qd)
    r = _run(pre, _params(), 1000.0)

    sells = [t for t in r.trade_log if t.side == "sell"]
    assert sells and sells[0].exit_type == "quality_floor"
    assert int(sells[0].date) == drop_day
    # Hard sell — live applies no min-days gate (unlike the weak-value soft exit).
    assert sells[0].hold_days < int(SELL_RULES["min_days_held_before_value_exit"])


# ---------------------------------------------------------------------------
# Fix 2b — yield-trap + weak-value hard exit (trap-gated, no hold-day gate)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not SELL_RULES.get("sell_yield_trap", False), reason="sell_rules.sell_yield_trap disabled"
)
def test_yield_trap_weak_value_hard_exit():
    n_days, drop_day = 16, 10
    # Composite (quality-only weights) drops to 0.0: above the quality floor, but
    # below this run's sell_weak threshold → only the yield-trap leg can fire.
    qd = np.full((n_days, 2), 0.5)
    qd[drop_day:] = 0.0
    assert 0.0 > float(SELL_RULES["sell_low_quality_below"])  # quality floor stays silent
    traps = np.zeros_like(qd, dtype=bool)
    traps[drop_day:, 0] = True
    pre = _mk_precomp(
        n_days=n_days, n_stocks=2, quality_daily=qd, yield_trap=np.array([False, True]),
        yield_trap_mask_daily=traps,  # Opposite of today's flags; only S0 was a trap then.
    )
    r = _run(pre, _params(sell_weak=0.2), 2000.0)

    sells = [t for t in r.trade_log if t.side == "sell"]
    assert [t.symbol for t in sells] == ["S0"], "only the yield-trap name is force-sold"
    assert sells[0].exit_type == "yield_trap"
    # drop_day is a rebalance day: its exit pass reads that day's composite, as live's sell
    # cycle reads the data the same run has just refreshed (D22).
    assert int(sells[0].date) == drop_day
    late = _run(pre, _params(sell_weak=0.2), 2000.0, same_run_exit_scores=False)
    assert next(int(t.date) for t in late.trade_log if t.side == "sell") == drop_day + 1
    # The non-trap name has the SAME weak score but is protected by the weak-value
    # min-days gate — proving this is the hard leg, not the soft thesis exit.
    assert sells[0].hold_days < int(SELL_RULES["min_days_held_before_value_exit"])


# ---------------------------------------------------------------------------
# Fix 3 — partial harvest sets the sell cooldown: no same-day rebuy churn
# ---------------------------------------------------------------------------


def test_no_same_day_rebuy_after_harvest():
    n_days = 60
    px = np.array([[100.0 * (1.0 + 0.02 * d)] for d in range(n_days)])
    pre = _mk_precomp(n_days=n_days, prices=px, etf_symbols=("IDX",))
    # tp pushed out of reach so the partial-harvest leg is the only profit exit.
    r = _run(pre, _params(index_pct=0.9, take_profit=5.0), 10_000.0, exit_freq=5)

    harv = [t for t in r.trade_log if t.side == "sell" and t.exit_type == "harvest_exit"]
    assert harv, "test setup broken — no harvest fired"
    assert r.stopout_count == 0  # all sells here are non-stopout → 3d sell cooldown applies

    sell_cd = int(BACKTEST_PARAMS["cooldown_days_after_sell"])
    sell_days: dict[str, list[int]] = {}
    for t in r.trade_log:
        if t.side == "sell":
            sell_days.setdefault(t.symbol, []).append(int(t.date))
    for t in r.trade_log:
        if t.side != "buy":
            continue
        for sd in sell_days.get(t.symbol, []):
            gap = int(t.date) - sd
            if gap >= 0:
                assert gap >= sell_cd, (
                    f"{t.symbol} rebought {gap}d after a sell — cooldown not enforced"
                )
    # The block actually engaged (a same-day rebuy was attempted and skipped).
    assert r.cooldown_skips > 0


# ---------------------------------------------------------------------------
# Fix 6b — an ARMED trail fires before the archetype/global min-hold elapses
# ---------------------------------------------------------------------------


def test_armed_trail_fires_before_min_hold_days():
    min_hold = int(RISK_LIMITS["minimum_hold_days"])
    if min_hold < 4:
        pytest.skip("risk.minimum_hold_days too small to prove the gate removal")
    arm = float(SELL_RULES["trailing_stop_arm_gain"])
    n_days, drop_day = 10, 3
    peak_px = 100.0 * (1.0 + max(arm, 0.0) + 0.10)  # safely clears the arm gain
    px = np.full((n_days, 1), 100.0)
    px[1:drop_day] = peak_px
    px[drop_day:] = peak_px * 0.85  # -15% from peak, still well above cost
    pre = _mk_precomp(n_days=n_days, prices=px)
    r = _run(pre, _params(trail=-0.10, take_profit=5.0, metric_thr=2.0), 1000.0, live_run_peak=False)

    trails = [t for t in r.trade_log if t.side == "sell" and t.exit_type == "trailing_stop"]
    assert trails, "armed trail did not fire"
    # Live fires an armed trail immediately — the sim must not wait out min-hold.
    assert int(trails[0].date) == drop_day
    assert trails[0].hold_days < min_hold


# ---------------------------------------------------------------------------
# Fix 7 — no partial harvest for names live would HOLD (fundamentally cheap)
# ---------------------------------------------------------------------------


def test_harvest_holds_fundamentally_cheap_names():
    n_days = 40
    px = np.array([[100.0 + 2.0 * min(d, 30)] for d in range(n_days)])  # ramps to +60%
    pre = _mk_precomp(n_days=n_days, prices=px, quality=0.9)  # composite == 0.9
    floor_mult = float(SELL_RULES["take_profit_value_floor_multiplier"])

    # metric_threshold × multiplier BELOW the composite → still fundamentally cheap
    # → live holds through the harvest threshold; the sim must not partial-harvest.
    p_cheap = _params(metric_thr=(0.9 / floor_mult) * 0.95, take_profit=5.0)
    r_cheap = _run(pre, p_cheap, 1000.0, exit_freq=5)
    assert r_cheap.harvest_count == 0
    assert not [t for t in r_cheap.trade_log if t.side == "sell"]

    # Control: not cheap → the harvest leg still works.
    p_rich = _params(metric_thr=(0.9 / floor_mult) * 1.10, take_profit=5.0)
    r_rich = _run(pre, p_rich, 1000.0, exit_freq=5)
    assert r_rich.harvest_count > 0


# ---------------------------------------------------------------------------
# Fix 9 — zombie names: out of the rank pool, -1.0 momentum; static loads unchanged
# ---------------------------------------------------------------------------


def _mk_mom_precomp(cols: list[int], n_days: int, mask=None):
    """Multifactor momentum precomp over the chosen input columns."""
    base = {
        "rs_3m": [0.30, 0.10, -0.05, 0.15],
        "rs_6m": [0.20, 0.00, 0.10, 0.15],
        "ret_3m": [0.10, 0.05, 0.02, 0.04],
        "vol_3m": [0.20, 0.25, 0.30, 0.22],
        "ret_5d": [0.01, 0.02, -0.01, 0.015],
        "ret_1m": [0.05, 0.00, 0.02, 0.03],
    }

    def _panel(key):
        row = np.array([base[key][c] for c in cols], dtype=np.float64)
        return np.tile(row, (n_days, 1))

    n = len(cols)
    pre = _mk_precomp(
        n_days=n_days,
        n_stocks=n,
        ret_5d_daily=_panel("ret_5d"),
        ret_3m_daily=_panel("ret_3m"),
        ret_6m_daily=_panel("ret_3m"),
        rs_3m_daily=_panel("rs_3m"),
        rs_6m_daily=_panel("rs_6m"),
        vol_3m_daily=_panel("vol_3m"),
        tradeable_mask_daily=mask,
    )
    return pre._replace(return_1m_daily=_panel("ret_1m"))


def test_zombie_names_excluded_from_momentum_rank_pool():
    n_days, day = 10, 6
    dead_col = 3
    mask = np.ones((n_days, 4), dtype=bool)
    mask[5:, dead_col] = False  # name delists on day 5

    p = _params()
    masked = _mk_mom_precomp([0, 1, 2, 3], n_days, mask=mask)
    alive_only = _mk_mom_precomp([0, 1, 2], n_days)  # ground truth: dead name never existed
    unmasked = _mk_mom_precomp([0, 1, 2, 3], n_days, mask=None)  # static-load path

    s_masked = _momentum_score_at_day(masked, p, day)
    s_alive = _momentum_score_at_day(alive_only, p, day)
    s_unmasked = _momentum_score_at_day(unmasked, p, day)

    # Held zombie gets the hard floor — defined (never NaN-silent) and exit-tripping.
    assert s_masked[dead_col] == -1.0
    # Alive names rank exactly as if the dead name never entered the pool.
    assert np.allclose(s_masked[:3], s_alive, atol=1e-12)
    # The dead name WAS contaminating the shared rank pool (scores differ without the gate)…
    assert not np.allclose(s_unmasked[:3], s_masked[:3], atol=1e-12)
    # …and with tradeable_mask_daily=None (static loads/tests) behavior is ungated:
    # the dead column scores normally, no -1.0 floor is applied.
    assert np.isfinite(s_unmasked[dead_col]) and s_unmasked[dead_col] != -1.0
