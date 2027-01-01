"""Parity with the Python stable sort and day-zero-only pool reporting."""

from unittest.mock import Mock

import numpy as np
import pytest

import backtesting.simulator as sim
import util
from tests.test_sim_live_parity_sizing import LOOSE, _mk_precomp, _params


def _legacy_top(eligible, scores, cap):
    return sorted(np.where(eligible)[0], key=lambda i: -scores[i])[:cap]


@pytest.mark.parametrize("cap", [0, 1, 7, 100])
def test_capped_mask_and_diagnostics_match_index_order(cap, monkeypatch):
    monkeypatch.setitem(sim.RISK_LIMITS, "max_sentiment_candidates", cap)
    # Non-contiguous ties across the cut, with the highest score late in the array.
    scores = np.array([0.8, 0.7, 0.8, 0.9, 0.8, 0.6] * 8 + [1.0, np.nan])
    n = len(scores)
    alive = np.ones((2, n), bool)
    alive[1, 3] = False
    excluded = np.arange(n) == 9
    pc = _mk_precomp(n_days=2, n_stocks=n, tradeable_mask_daily=alive, excluded_mask=excluded)
    pc.quality_scores[15] = 0.1
    mom = np.linspace(0.71, 0.99, n)
    mom[[21, 27]] = [0.1, 0.4]
    cs = dict(
        LOOSE,
        use_absolute_score_floor=True,
        absolute_score_floor=0.7,
        min_quality_score=0.3,
        min_momentum_score=0.3,
        min_conditional_momentum_score=0.5,
    )
    eligible = (scores >= 0.7) & alive[1] & ~excluded
    eligible[[15, 21, 27]] = False
    selected = sorted(_legacy_top(eligible, scores, cap))

    args = (1, scores, pc, _params(), cs)
    mask, diag = sim.select_candidates(*args, mom_scores=mom)
    assert np.flatnonzero(mask).tolist() == selected
    assert diag == sim.CandidatePoolDiagnostics(
        n_candidates=len(selected),
        score_cutoff=0.6,
        avg_quality=0.5 if selected else 0.0,
        avg_momentum=float(mom[selected].mean()) if selected else 0.0,
        avg_income=0.5 if selected else 0.0,
        avg_value=0.0,
        sector_counts={pc.sector_labels[i]: 1 for i in selected},
        n_income_trap_excluded=1,
        n_quality_gate_excluded=1,
        n_momentum_gate_excluded=1,
        n_floor_excluded=8,
        excluded_high_income_low_momentum=["S27"],
    )
    assert list(diag.sector_counts) == [pc.sector_labels[i] for i in selected]
    fast_mask, skipped = sim.select_candidates(*args, mom_scores=mom, include_diagnostics=False)
    np.testing.assert_array_equal(fast_mask, mask, strict=True)
    assert skipped is None


def test_rebalances_keep_purchase_order_but_only_build_initial_diagnostics(monkeypatch):
    monkeypatch.setitem(util.CONCENTRATION_LIMIT_PARAMS, "enabled", False)
    monkeypatch.setitem(sim.RISK_LIMITS, "min_dollar_volume", 100.0)
    monkeypatch.setitem(sim.RISK_LIMITS, "max_buys_per_rebalance", 3)
    monkeypatch.setitem(sim.RISK_LIMITS, "max_sentiment_candidates", 3)
    monkeypatch.setattr(sim, "MAX_ITERATIONS", 1)  # a later pass draws three more names
    monkeypatch.setitem(sim.RISK_LIMITS, "max_single_position_pct", 1.0)
    monkeypatch.setitem(sim.RISK_LIMITS, "max_sector_pct", 1.0)
    scores = np.array([0.8, 1.0, 0.8, 0.9, 0.8, 0.8])
    # Day zero uses ADV x price; later panel rows swap which high scorer is thin.
    panel = np.full((11, len(scores)), 200.0)
    panel[0] = np.nan
    panel[5, 3] = 0.0
    pc = _mk_precomp(
        n_days=11, n_stocks=len(scores), quality_scores=scores, dollar_vol_21d_daily=panel
    )
    pc.volume_arr[1] = 0.0
    build = Mock(wraps=sim.CandidatePoolDiagnostics)
    monkeypatch.setattr(sim, "CandidatePoolDiagnostics", build)
    result = sim.run_simulation(
        pc,
        _params(),
        cs_params=LOOSE,
        archetype_aware=False,
        starting_capital=5000.0,
        weekly_contribution=5000.0,
        rebalance_frequency_days=5,
    )
    expected = []
    for day in (0, 5, 10):
        liquid = pc.volume_arr * pc.prices[0] >= 100 if day == 0 else panel[day] >= 100
        expected.extend((str(day), pc.symbols[i]) for i in _legacy_top(liquid, scores, 3))
    assert [(t.date, t.symbol) for t in result.trade_log if t.side == "buy"] == expected
    assert list(result.pool_diagnostics.sector_counts) == ["SEC0", "SEC2", "SEC3"]
    assert build.call_count == 1
