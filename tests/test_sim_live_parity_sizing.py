"""
tests/test_sim_live_parity_sizing.py — sim/live parity regression tests for BUY SIZING,
candidate-gate semantics, and active-sleeve accounting (2026-12 parity audit fixes).

Covers:
  Fix 4a — every allocation floored at risk.min_candidate_allocation_pct × stock budget.
  Fix 4b — the cash cap relaxes to max(max_order_pct, 1/n_remaining, 1/affordable),
           mirroring RiskManager.can_buy (the sim was missing the 1/n_remaining term).
  Fix 4c — the stock budget SHRINKS as buys fill (live: (score/total) × remaining).
  Fix 5  — a factor floor <= 0.0 disables that gate (NaN passes), mirroring live
           manager._apply_factor_floors; floors > 0 keep NaN fail-closed.
  Fix 10 — an ETF deployment shortfall (sub-min_order slice skipped) is NOT credited
           as active-sleeve return in the contribution-adjusted active TWR.
  Fix 12 — walk_forward_price_only_test disables the quality floor (the mode zeroes
           quality at load, so the floor rejected every name and it could never buy).
  Fix 11 — SimResult exposes ca_equity_curve and active_turnover_estimate.

All thresholds come from the LIVE config (util constants) — never hardcoded.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from backtesting.simulator import run_simulation, select_candidates
from backtesting.types import PrecomputedData
from util import RISK_LIMITS


@pytest.fixture(autouse=True)
def _no_concentration_caps(monkeypatch):
    """Disable the (config-enforcing) cluster/sector active-sleeve caps.

    They are orthogonal to the sizing rules under test here and, enforcing at
    0.4-0.6 of a small synthetic active sleeve, they bind before the caps these
    tests assert on (every flat-priced synthetic stock lands in one KMeans cluster).
    """
    import util

    monkeypatch.setitem(util.CONCENTRATION_LIMIT_PARAMS, "enabled", False)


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
    n_days=10,
    n_stocks=1,
    *,
    quality=0.5,
    income=0.5,
    etf_symbols=(),
    mode="liquid_universe_full",
    **extra,
):
    """Minimal synthetic precomp (pattern from tests/test_pit_wiring.py). Flat prices."""
    z = np.zeros(n_stocks)
    n_etfs = len(etf_symbols)
    kw = dict(
        symbols=[f"S{i}" for i in range(n_stocks)],
        prices=np.full((n_days, n_stocks), 50.0),
        pe_comp=z.copy(),
        pb_comp=z.copy(),
        quality_scores=np.full(n_stocks, float(quality)),
        income_scores=np.full(n_stocks, float(income)),
        yield_trap_mask=np.zeros(n_stocks, bool),
        bin_indices=np.zeros(n_stocks, np.int32),
        has_position_52w=np.ones(n_stocks, bool),
        position_52w_arr=z.copy(),
        return_1m_arr=z.copy(),
        etf_symbols=list(etf_symbols),
        etf_prices=np.full((n_days, n_etfs), 100.0),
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
    kw.update(extra)
    return PrecomputedData(**kw)


def _params(index_pct=0.0):
    """Quality-only score weights: composite == quality score. 16 base slots."""
    p = np.zeros(16)
    p[0:4] = [0.0, 1.0, 0.0, 0.0]
    p[4] = index_pct
    p[5] = 0.716
    p[6] = 5.0  # take-profit out of reach — these tests target the buy path
    p[7] = -0.5
    p[8] = -0.9
    p[9] = 0.5
    p[10:16] = [0.25, 0.25, 0.20, 0.15, 0.10, 0.05]
    return p


def _run(precomp, params, capital, cs=None, **kw):
    return run_simulation(
        precomp,
        params,
        starting_capital=capital,
        slippage_bps=0.0,
        commission_per_trade=0.0,
        weekly_contribution=0.0,
        rebalance_frequency_days=5,
        exit_check_frequency_days=1,
        archetype_aware=False,
        cs_params=cs if cs is not None else LOOSE,
        **kw,
    )


# ---------------------------------------------------------------------------
# Fix 4a — min_candidate_allocation_pct floor
# ---------------------------------------------------------------------------


def test_allocations_floored_at_min_candidate_allocation_pct():
    floor_pct = float(RISK_LIMITS["min_candidate_allocation_pct"])
    max_order_pct = float(RISK_LIMITS["max_order_pct_of_cash"])
    n = 10
    if floor_pct <= 1.0 / n:
        pytest.skip("min_candidate_allocation_pct too small — floor inert for 10 candidates")
    if floor_pct >= max_order_pct:
        pytest.skip("floor above the cash cap — its effect is masked")
    capital, index_pct = 10_000.0, 0.9
    budget = capital * (1.0 - index_pct)
    pre = _mk_precomp(n_stocks=n, etf_symbols=("IDX",))
    r = _run(pre, _params(index_pct=index_pct), capital)

    amounts = sorted(
        (t.amount for t in r.trade_log if t.side == "buy" and int(t.date) == 0), reverse=True
    )
    assert amounts, "day-0 deployment produced no buys"
    # The floor lifts the top orders from the proportional share (budget / n) to
    # min_candidate_allocation_pct × budget. (Down the ranks live's cash cap —
    # max_order_pct of the REMAINING budget — may cut below the floor; that cut is
    # live behavior and is not asserted against here.)
    assert amounts[0] == pytest.approx(floor_pct * budget)
    assert amounts[0] > budget / n + 1e-6, "old sim: top order was the bare proportional share"
    # Budget conservation: floored orders must never overspend the stock budget.
    assert sum(amounts) <= budget + 1e-6


# ---------------------------------------------------------------------------
# Fix 4b — cash cap relaxes to 1/n_remaining (RiskManager.can_buy parity)
# ---------------------------------------------------------------------------


def test_cash_cap_relaxes_to_one_over_n_remaining():
    max_order_pct = float(RISK_LIMITS["max_order_pct_of_cash"])
    max_single = float(RISK_LIMITS["max_single_position_pct"])
    if max_order_pct >= 1.0:
        pytest.skip("max_order_pct_of_cash >= 1 — the cap never binds")
    capital, index_pct = 5000.0, 0.9
    budget = capital * (1.0 - index_pct)
    expected = min(budget, max_single * capital)  # single-position cap may bind after relax
    if expected <= max_order_pct * budget:
        pytest.skip("position cap tighter than the unrelaxed cash cap — relax unobservable")

    pre = _mk_precomp(n_stocks=1, etf_symbols=("IDX",))
    r = _run(pre, _params(index_pct=index_pct), capital)

    buys = [t for t in r.trade_log if t.side == "buy"]
    assert len(buys) == 1
    # With one remaining candidate live relaxes the order cap to 100% of cash; the
    # old sim capped at max_order_pct × budget and stranded the rest.
    assert buys[0].amount == pytest.approx(expected)
    assert buys[0].amount > max_order_pct * budget


# ---------------------------------------------------------------------------
# Fix 4c — budget shrinks as buys fill
# ---------------------------------------------------------------------------


def test_budget_shrinks_as_buys_fill():
    floor_pct = float(RISK_LIMITS["min_candidate_allocation_pct"])
    if floor_pct >= 0.5:
        pytest.skip("allocation floor >= 1/2 — shrinkage indistinguishable from the floor")
    capital, index_pct = 10_000.0, 0.9
    budget = capital * (1.0 - index_pct)
    pre = _mk_precomp(n_stocks=2, etf_symbols=("IDX",))
    r = _run(pre, _params(index_pct=index_pct), capital)

    day0 = sorted(
        (t.amount for t in r.trade_log if t.side == "buy" and int(t.date) == 0), reverse=True
    )
    assert len(day0) == 2
    # Equal scores: 1st gets half the FULL budget; the 2nd gets half of what REMAINS
    # (floored) — the old fixed-budget sim gave both candidates budget/2.
    first = budget / 2.0
    second = max((budget - first) / 2.0, floor_pct * budget)
    assert day0[0] == pytest.approx(first)
    assert day0[1] == pytest.approx(second)
    assert sum(day0) < budget  # live genuinely deploys less than the fixed-budget sim did


# ---------------------------------------------------------------------------
# Fix 5 — floor <= 0 disables the gate (NaN passes); floor > 0 stays fail-closed
# ---------------------------------------------------------------------------


def test_factor_floor_leq_zero_passes_nan_names():
    pre = _mk_precomp(n_stocks=3)
    pre = pre._replace(quality_scores=np.array([0.9, np.nan, 0.9]))
    scores = np.array([1.0, 1.0, 1.0])
    p = _params()

    m0, _ = select_candidates(5, scores, pre, p, dict(LOOSE, min_quality_score=0.0))
    assert m0[1], "floor <= 0 must disable the gate — NaN passes (live _apply_factor_floors)"
    m_neg, _ = select_candidates(5, scores, pre, p, dict(LOOSE, min_quality_score=-1.0))
    assert m_neg[1]

    m_pos, _ = select_candidates(5, scores, pre, p, dict(LOOSE, min_quality_score=0.5))
    assert bool(m_pos[0]) and bool(m_pos[2])
    assert not m_pos[1], "a positive floor keeps NaN fail-closed"


# ---------------------------------------------------------------------------
# Fix 12 — price-only mode disables the quality floor (it zeroes quality at load)
# ---------------------------------------------------------------------------


def test_price_only_mode_disables_quality_floor():
    scores = np.array([1.0, 1.0])
    cs = dict(LOOSE, min_quality_score=0.01)  # the live entry floor is > 0
    p = _params()

    pre_po = _mk_precomp(n_stocks=2, quality=0.0, income=0.0, mode="walk_forward_price_only_test")
    m_po, _ = select_candidates(5, scores, pre_po, p, cs)
    assert m_po.all(), "price-only mode zeroed quality — the floor must be disabled"

    # Any other mode keeps the floor live: zeroed quality fails a positive floor.
    m_full, _ = select_candidates(5, scores, pre_po._replace(mode="liquid_universe_full"), p, cs)
    assert not m_full.any()


# ---------------------------------------------------------------------------
# Fix 10 — ETF deployment shortfall is not credited as active return
# ---------------------------------------------------------------------------


def test_etf_shortfall_not_credited_to_active_return():
    min_order = float(RISK_LIMITS["min_order_amount"])
    n_days, index_pct = 40, 0.9
    # Two ETFs: each contribution slice = contrib × index_pct / 2 < min_order → the
    # whole ETF tranche is skipped and stays in (active-counted) cash.
    contrib = min_order  # slice = 0.45 × min_order < min_order
    pre = _mk_precomp(n_days=n_days, n_stocks=2, quality=0.0, etf_symbols=("A", "B"))
    cs = dict(LOOSE, min_quality_score=0.5)  # no stock is ever buyable → active == cash

    r = run_simulation(
        pre,
        _params(index_pct=index_pct),
        starting_capital=5000.0,
        slippage_bps=0.0,
        commission_per_trade=0.0,
        weekly_contribution=contrib,
        rebalance_frequency_days=5,
        exit_check_frequency_days=1,
        archetype_aware=False,
        cs_params=cs,
        scope="active_sleeve_compounding",
    )
    # Every price is flat and the active sleeve holds only cash, so its
    # contribution-adjusted TWR must be exactly flat. Before the fix the ETF
    # shortfall (contrib × index_pct that never deployed) was booked as a fake
    # active gain on every contribution day.
    assert r.active_total_return == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------------------
# Fix 11 — harness exposure: ca_equity_curve + active_turnover_estimate
# ---------------------------------------------------------------------------


def test_result_exposes_ca_curve_and_active_turnover():
    n_days = 10
    pre = _mk_precomp(n_days=n_days, n_stocks=1, etf_symbols=("IDX",))
    r = _run(pre, _params(index_pct=0.9), 5000.0)

    assert len(r.ca_equity_curve) == n_days
    assert r.active_turnover_estimate is not None
    assert r.active_turnover_estimate > 0
    # Same traded notional over a smaller (ETF-free) base → active >= whole-portfolio.
    assert r.active_turnover_estimate >= r.turnover_estimate
