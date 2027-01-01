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


def test_domains_and_inheritance():
    g = genes(SCOPE)
    assert {v.kind for v in g.values()} == {"int", "bool", "choice", "float"}
    assert "index_pct" not in g and "index_pct" in genes("overall_strategy")
    assert "scoring.momentum_residual_blend" not in g
    assert "backtest.slippage_bps" not in g
    v, e = resolve({"candidate_selection.max_candidates": 13, MODE: "absolute"}, SCOPE)
    expected = _current_params().copy()
    expected[45] = 13
    np.testing.assert_array_equal(v, expected)
    assert e == {MODE: "absolute"}
    for bad in (
        {FLOOR: 0},
        {MODE: "other"},
        {VALUE: 0.2, FLOOR: False},
        {"candidate_selection.max_candidates": 5.5},
        {"exit_decision.hard_exit_score_below": 0.35},
        {"index_pct": 0.77},
    ):
        with pytest.raises(ValueError):
            resolve(bad, SCOPE)
    p = Policy(g, [FLOOR, VALUE], {})
    assert p.effective({FLOOR: False, VALUE: 0.9}) == p.effective({FLOOR: False, VALUE: 0.1})
    assert Policy(g, [VALUE], {FLOOR: True}).genes[VALUE].when is None


def test_real_floor_true_default_false_pin_and_search_change_buy_trace(monkeypatch):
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
