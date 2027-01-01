import json

import numpy as np
import pytest

from backtesting import simulator as sim
from tests.test_sim_live_parity_sizing import LOOSE, _mk_precomp, _params
from tuning.constants import _current_params
from tuning.genetic.domains import FLOOR, MODE, genes, overrides, resolve
from tuning.genetic.run import Policy

SCOPE = "active_sleeve_compounding"
VALUE = "candidate_selection.absolute_score_floor"


def test_domains_and_inheritance(recorded_domain):
    g = genes(SCOPE)
    assert {v.kind for v in g.values()} == {"int", "bool", "choice", "float"}
    assert "index_pct" not in g and "index_pct" in genes("overall_strategy")
    assert "scoring.momentum_residual_blend" not in g
    assert "backtest.slippage_bps" not in g
    v, e = resolve({"risk.max_buys_per_rebalance": 5, MODE: "absolute"}, SCOPE)
    expected = _current_params().copy()
    expected[44] = 5
    np.testing.assert_array_equal(v, expected)
    assert e == {MODE: "absolute"}
    for bad in (
        {FLOOR: 0},
        {MODE: "other"},
        {VALUE: 0.2, FLOOR: False},
        {"risk.max_buys_per_rebalance": 5.5},
        {"exit_decision.hard_exit_score_below": 0.35},
        {"index_pct": 0.77},
    ):
        with pytest.raises(ValueError):
            resolve(bad, SCOPE)
    p = Policy(g, [FLOOR, VALUE], {})
    assert p.effective({FLOOR: False, VALUE: 0.9}) == p.effective({FLOOR: False, VALUE: 0.1})
    assert Policy(g, [VALUE], {FLOOR: True}).genes[VALUE].when is None


def test_real_floor_true_default_false_pin_and_search_change_buy_trace(
    monkeypatch, recorded_domain
):
    import util

    monkeypatch.setitem(util.CONCENTRATION_LIMIT_PARAMS, "enabled", False)
    for k, v in dict(LOOSE, use_absolute_score_floor=True, absolute_score_floor=0.75).items():
        monkeypatch.setitem(sim.CANDIDATE_SELECTION_PARAMS, k, v)
    g = genes(SCOPE)
    assert g[FLOOR].default is True
    panel = _mk_precomp(n_days=10, n_stocks=4)

    def trace(policy, proposal):
        payload = json.loads(json.dumps(policy.effective(proposal)))
        _, extras = resolve(payload, SCOPE)
        with overrides(extras):
            result = sim.run_simulation(
                panel, _params(), starting_capital=5000.0, archetype_aware=False
            )
        return [t.symbol for t in result.trade_log if t.side == "buy"]

    assert not trace(Policy(g, [], {}), {})
    buys = trace(Policy(g, [], {FLOOR: False}), {})
    assert buys
    assert not trace(Policy(g, [], {FLOOR: True}), {})
    assert trace(Policy(g, [FLOOR], {}), {FLOOR: False}) == buys
    assert not trace(Policy(g, [FLOOR], {}), {FLOOR: True})
    assert sim.CANDIDATE_SELECTION_PARAMS["use_absolute_score_floor"] is True


SCOPES = ("overall_strategy", SCOPE)
GENERAL_LEVELS = {"sell_rules.take_profit_pct", "sell_rules.trailing_stop_pct"}
ONE_SIDED = {
    "regime.defensive.mean_reversion_blend",
    "scoring.momentum_residual_blend",
    "scoring.factors.value.benchmark_blend",
    "candidate_selection.max_candidates",
    "candidate_selection.top_percentile",
    "backtest.rebalance_frequency_days",
}
WITHOUT_A_SLOT = {  # D27, D29
    MODE, FLOOR, VALUE, "candidate_selection.allow_income_defensive_exception",
    "exit_decision.trim_requires_positive_momentum",
}


@pytest.mark.parametrize("scope", SCOPES)
def test_levels_the_simulator_ignores_are_not_genes(monkeypatch, scope):
    """D20: with per-type levels on, the general take-profit and trail are dead dimensions."""
    from tuning import constants as tc

    monkeypatch.setitem(tc.ARCHETYPE_PARAMS, "enabled", True)
    assert not GENERAL_LEVELS & genes(scope).keys()
    for name in GENERAL_LEVELS:
        with pytest.raises(ValueError, match="Frozen or unknown gene"):
            resolve({name: 0.5}, scope)
    monkeypatch.setitem(tc.ARCHETYPE_PARAMS, "enabled", False)
    assert GENERAL_LEVELS <= genes(scope).keys()


@pytest.mark.parametrize("scope", SCOPES)
def test_one_sided_knobs_are_never_genes(monkeypatch, scope):
    """Live and the simulator do not both read them; the operator's list is not the only guard."""
    from tuning import constants as tc

    assert {tc._CONFIG_PATH_TO_PARAM_IDX[n] for n in ONE_SIDED} == tc._NON_PROMOTABLE_SLOTS
    monkeypatch.setitem(tc.TUNING_PARAMS, "frozen_parameters", [])
    assert not (ONE_SIDED | WITHOUT_A_SLOT) & genes(scope).keys()
    for name in WITHOUT_A_SLOT:
        with pytest.raises(ValueError, match="Frozen or unknown gene"):
            resolve({name: True}, scope)
    monkeypatch.setattr(tc, "_ONE_SIDED_SETTINGS", ())
    assert genes(scope).keys() >= WITHOUT_A_SLOT


def test_the_freezes_take_only_the_retired_settings_from_the_v4_and_v5_domains(monkeypatch):
    """Saved founders, manifests and archives name these domains; they must read the same."""
    from dataclasses import asdict

    from research.evolution import seeding
    from research.v4_base import policy
    from tuning import constants as tc

    def domains(without=()):
        rows = [
            {k: asdict(g) for k, g in policy().genes.items()},
            {r["name"]: r for r in seeding.registry()},
            dict.fromkeys(seeding.domain({})),
        ]
        return [{k: v for k, v in row.items() if k not in without} for row in rows]

    now = domains()
    retired = WITHOUT_A_SLOT | {
        "candidate_selection.max_candidates", "candidate_selection.top_percentile",
    }
    searched = {
        "candidate_selection.min_quality_score", "candidate_selection.min_momentum_score",
        "exit_decision.positive_pnl_exit_downgrade",
    }
    assert now[0].keys() == searched == {n for n, r in now[1].items() if r["evolve"]}
    assert not any(retired & row.keys() for row in now)
    monkeypatch.setattr(tc, "typed_exit_level_frozen_paths", lambda: ())
    monkeypatch.setattr(tc, "_NON_PROMOTABLE_SLOTS", frozenset())
    monkeypatch.setattr(tc, "_ONE_SIDED_SETTINGS", ())
    assert GENERAL_LEVELS <= genes(SCOPE).keys()
    before = domains()
    assert all("candidate_selection.max_candidates" in row for row in before)
    never_recorded = {
        "candidate_selection.allow_income_defensive_exception",
        "exit_decision.trim_requires_positive_momentum",
    }
    assert retired - never_recorded <= before[1].keys()
    assert domains(without=retired) == now


def test_a_recorded_domain_with_the_frozen_levels_still_replays():
    """Archive imports rebuild the recorded schema, never today's list of genes."""
    from dataclasses import asdict

    from research.evolution.archive_history import _policy
    from tuning.genetic.types import Gene

    name = "sell_rules.take_profit_pct"
    recorded = {name: asdict(Gene(name, "float", 0.4, 0.1, 1.0))}
    assert _policy(json.loads(json.dumps(recorded))).effective({name: 0.7}) == {name: 0.7}
