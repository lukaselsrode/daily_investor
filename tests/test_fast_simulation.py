"""Optimization invariants: full cross-sections, causal policies and search-local reuse."""

import numpy as np

from backtesting import simulator as sim
from tests.test_backtest_fixes import _make_precomp, _permissive_cs
from tuning.constants import _current_params


def test_lazy_policy_classifies_each_candidate_once_and_matches_eager(monkeypatch):
    import portfolio.position_archetypes as ar
    import util

    monkeypatch.setattr(util, "CONCENTRATION_LIMIT_PARAMS", {})

    pc = _make_precomp(15, 64, prices=np.random.default_rng(1).uniform(50, 100, (15, 64)))
    params = _current_params()[:16].copy()
    params[:4] = [0, 1, 0, 0]
    cs = _permissive_cs()
    monkeypatch.setitem(sim.RISK_LIMITS, "max_sentiment_candidates", 3)
    monkeypatch.setattr(sim, "MAX_ITERATIONS", 1)  # a later pass draws three more names
    args = dict(archetype_aware=True, cs_params=cs, weekly_contribution=500)
    original = ar.classify_archetype_full_from_scores
    calls = []

    def counting(**kw):
        calls.append(kw)
        return original(**kw)

    monkeypatch.setattr(ar, "classify_archetype_full_from_scores", counting)
    new = sim.run_simulation(pc, params, 10000, **args)
    assert 0 < len(calls) <= 3 * 3 * 2  # three rebalances: at most the picks and the holdings
    assert new.trades_made > 0
    calls.clear()
    sim.run_simulation(pc, params, 10000, type_every_rebalance=False, **args)
    assert 0 < len(calls) <= 3 * 3  # three rebalances
    build = sim._build_archetype_thresholds

    def eager(*a, **kw):
        t = build(*a, **kw)
        refresh = t["refresh"]

        def refresh_all(day, momentum):
            refresh(day, momentum)
            t["ensure"](np.ones(64, dtype=bool))

        t["refresh"] = refresh_all
        return t

    monkeypatch.setattr(sim, "_build_archetype_thresholds", eager)
    old = sim.run_simulation(pc, params, 10000, **args)
    from dataclasses import asdict

    np.testing.assert_equal(asdict(new), asdict(old))


def test_rank_reuse_matches_reference_even_on_mutation_and_ties():
    from backtesting.search_workspace import reuse_ranks

    x = np.array([1.0, 1.0, np.nan, -1.0, 0.0, 1.0, np.inf, 0.0])

    def reference():
        out = np.zeros(len(x))
        ok = np.isfinite(x)
        out[ok] = ((x[ok].argsort().argsort() + 1) / (ok.sum() + 1)) * 2 - 1
        return out

    with reuse_ranks():
        a = sim._pct_rank_vec(x)
        np.testing.assert_array_equal(a, reference())
        assert a is sim._pct_rank_vec(x.copy())
        x[0] = -2.0
        np.testing.assert_array_equal(sim._pct_rank_vec(x), reference())
    x[0] = 1.0
    assert sim._pct_rank_vec(x) is not a


def test_multifactor_scores_only_once_per_rebalance(monkeypatch):
    from unittest.mock import patch

    import util

    monkeypatch.setattr(util, "CONCENTRATION_LIMIT_PARAMS", {})

    pc = _make_precomp(15, 64, ret_3m_daily=np.zeros((15, 64)))
    with patch.object(
        sim, "_momentum_score_multifactor_vec", wraps=sim._momentum_score_multifactor_vec
    ) as m:
        sim.run_simulation(
            pc,
            _current_params(),
            10000,
            weekly_contribution=250,
            archetype_aware=False,
            rebalance_frequency_days=5,
        )
        assert [c.args[0] for c in m.call_args_list] == [0, 5, 10]
