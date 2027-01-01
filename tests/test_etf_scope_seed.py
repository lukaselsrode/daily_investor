"""D17 — the etf_allocation scope must start from the ETF mix production trades.

The scope reads its weights from the vector's 21 slots. `_current_params()` filled them from
`etf_allocation.regime_weights` or a code default, while production runs `static_weights`, so
the scope's "incumbent" was a mix nobody trades and a worse-than-production candidate could
beat it. Expectations come from the live config and from a patched one, never literals.
"""

import copy

import numpy as np
import pytest

from portfolio import etf_allocation as ea
from tests.test_sim_cash_routing import (
    CAPITAL,
    CONTRIBUTION,
    ETFS,
    FREQ,
    N_DAYS,
    _digest,
    _market,
)
from tuning import constants as tc
from util import ETF_ALLOCATION_PARAMS

UNIVERSE = list(ETF_ALLOCATION_PARAMS["configured_universe"])
REGIMES = ("bullish", "neutral", "defensive")
SLOTS = sorted(tc._etf_weight_slot_indices())


@pytest.fixture
def config(monkeypatch):
    """A private copy of the allocation config; edits reach the allocator and the tuner."""
    cfg = copy.deepcopy(ETF_ALLOCATION_PARAMS)
    monkeypatch.setattr("util.ETF_ALLOCATION_PARAMS", cfg)
    monkeypatch.setattr(ea, "ETF_ALLOCATION_PARAMS", cfg)
    monkeypatch.setattr(tc, "ETF_ALLOCATION_PARAMS", cfg)
    return cfg


def _scope_weights(regime, params=None):
    params = tc._current_params() if params is None else params
    return ea.etf_target_weights(regime, UNIVERSE, params=tc.etf_alloc_params_from_params(params))


def _production(regime, cfg=ETF_ALLOCATION_PARAMS):
    return ea.etf_target_weights(regime, UNIVERSE, params=cfg)


@pytest.mark.parametrize("regime", REGIMES)
def test_scope_incumbent_is_the_production_mix(regime):
    assert _scope_weights(regime) == pytest.approx(_production(regime), abs=1e-12)


def test_the_seed_follows_the_config(config):
    w = dict(config["default_weights"])
    w["QQQ"], w["SMH"] = w["QQQ"] + 0.05, w["SMH"] - 0.05
    config["default_weights"] = w
    for regime in REGIMES:
        assert _scope_weights(regime) == pytest.approx(_production(regime, config), abs=1e-12)


def test_a_bucket_missing_from_a_regime_mix_is_zero_as_in_production(config):
    config["mode"] = "regime_weights"
    config["regime_weights"] = {
        r: {"core_market": 0.7, "growth": 0.3} for r in REGIMES}
    for regime in REGIMES:
        assert _scope_weights(regime) == pytest.approx(_production(regime, config), abs=1e-12)


def _simulate(scope, params):
    from backtesting.simulator import run_simulation

    drift = 1.0 + np.linspace(-0.25, 0.35, len(ETFS))
    prices = 200.0 * drift[None, :] ** (np.arange(N_DAYS) // FREQ)[:, None]
    trace: list = []
    result = run_simulation(
        _market()._replace(etf_symbols=list(ETFS), etf_prices=prices), params,
        starting_capital=100 * CAPITAL, weekly_contribution=100 * CONTRIBUTION,
        rebalance_frequency_days=FREQ, scope=scope, accounting_trace=trace)
    return result, trace


def test_scope_incumbent_earns_what_the_overall_scope_earns():
    """Same whole portfolio, same ETF mix: same result, on ETFs that drift apart."""
    params = tc._current_params()
    (_, etf), (_, overall) = (
        _simulate(s, params) for s in ("etf_allocation", "overall_strategy"))
    assert etf[-1]["etf_value"] > 0
    for a, b in zip(etf, overall, strict=True):
        assert a["etf_value"] == pytest.approx(b["etf_value"], rel=1e-12)


def test_the_tournament_refuses_a_mix_the_slots_cannot_hold(config, monkeypatch):
    from tuning import etf_tune

    w = dict(config["default_weights"])
    w["SPY"], w["VOO"] = w["SPY"] + w["VOO"], 0.0  # unequal inside core_market
    config["default_weights"] = w
    monkeypatch.setattr("backtesting.data_loader.load_and_precompute",
                        lambda *a, **k: pytest.fail("the tournament started"))
    with pytest.raises(ValueError, match="cannot express the configured allocation"):
        etf_tune.run_etf_allocation_tune()


# ── what must not change ────────────────────────────────────────────────────────────────


def test_only_the_etf_weight_slots_move():
    before, after = tc._current_params(etf_seed_from_config=False), tc._current_params()
    moved = np.flatnonzero(before != after)
    assert set(moved) <= set(SLOTS) and len(moved)
    default = [tc._ETF_BUCKET_DEFAULT[b] for _ in REGIMES for b in tc._ETF_BUCKETS]
    assert before[SLOTS].tolist() == default


@pytest.mark.parametrize("scope", ["overall_strategy", "active_sleeve_compounding"])
def test_other_scopes_are_byte_identical(scope):
    a, b = (_digest(*_simulate(scope, tc._current_params(etf_seed_from_config=on)))
            for on in (False, True))
    assert a == b


@pytest.mark.parametrize("scope", ["overall_strategy", "etf_allocation"])
def test_seed_lies_inside_the_bounds(scope):
    params = tc._current_params()
    for i in SLOTS:
        lo, hi = tc._effective_bounds(scope)[i]
        assert lo <= params[i] <= hi


def test_a_disabled_allocation_keeps_a_valid_starting_mix(config):
    config.update(enabled=False, mode="equal_weight")
    params = tc._current_params()
    assert params[tc._ETF_ENABLED_SLOT] == 0.0
    assert _scope_weights("bullish", params) == ea.equal_weights(UNIVERSE)
    assert params[SLOTS].tolist() == tc._current_params(etf_seed_from_config=False)[SLOTS].tolist()
