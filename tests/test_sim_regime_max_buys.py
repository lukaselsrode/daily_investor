"""D10 — buys per rebalance follow the live regime cap.

Live `PortfolioManager._resolve_regime_params` replaces `risk.max_buys_per_rebalance`
with `regime.<label>.max_buys_override` in a neutral or defensive regime. The simulator
applied the base cap in every regime. Ten equal names, a 2% position cap and no
allocation floor, so one pass can fill more names than either cap.
"""

import numpy as np
import pytest

import backtesting.simulator as sim
import util
from portfolio.manager import PortfolioManager
from tests.test_backtest_fixes import _make_precomp, _permissive_cs
from tests.test_regime_derisk_overlay import _no_exit_params

N_DAYS, N_STOCKS, FREQ = 12, 10, 5
REBALANCES = (0, 5, 10)


@pytest.fixture
def market(monkeypatch):
    monkeypatch.setattr(sim, "CANDIDATE_SELECTION_PARAMS", _permissive_cs())
    monkeypatch.setattr(sim, "RISK_LIMITS", {
        **sim.RISK_LIMITS, "min_order_amount": 10, "max_single_position_pct": 0.02,
        "max_sector_pct": 1.0, "min_candidate_allocation_pct": 0.0})
    monkeypatch.setattr(
        util, "CONCENTRATION_LIMIT_PARAMS", {**util.CONCENTRATION_LIMIT_PARAMS, "enabled": False})

    def run(label, scope="overall_strategy", **kw):
        pc = _make_precomp(
            N_DAYS, N_STOCKS, sector_labels=[f"S{i}" for i in range(N_STOCKS)],
            etf_symbols=["ETF"], etf_prices=np.full((N_DAYS, 1), 50.0))
        pc = pc._replace(regime_labels_daily=np.array([label] * N_DAYS, dtype=object))
        result = sim.run_simulation(
            pc, _no_exit_params(index_pct=0.5), starting_capital=10_000.0,
            weekly_contribution=500.0, rebalance_frequency_days=FREQ,
            cs_params=_permissive_cs(), archetype_aware=False, scope=scope, **kw)
        fills = dict.fromkeys(REBALANCES, 0)
        for t in result.trade_log:
            if t.side == "buy":
                fills[int(t.date)] += 1
        return fills, result

    return run


def _live_cap(label):
    return PortfolioManager._resolve_regime_params(label)[1]


def test_premise_live_caps_differ_by_regime():
    base = sim.RISK_LIMITS["max_buys_per_rebalance"]
    assert _live_cap("bullish") == base
    assert _live_cap("neutral") < base < N_STOCKS


@pytest.mark.parametrize("scope", ["overall_strategy", "active_sleeve_compounding"])
@pytest.mark.parametrize("label", ["bullish", "neutral"])
def test_fills_per_rebalance_equal_the_live_cap_of_the_regime(market, label, scope):
    fills, _ = market(label, scope)
    assert fills == dict.fromkeys(REBALANCES, _live_cap(label))


def test_defensive_cap_applies_when_the_buy_gate_is_off(market):
    fills, _ = market("defensive", defensive_buy_gate=False)
    assert fills == dict.fromkeys(REBALANCES, _live_cap("defensive"))
    assert market("defensive")[0] == dict.fromkeys(REBALANCES, 0)  # gated (D08)


def test_switch_off_reproduces_one_cap_in_every_regime(market):
    base = sim.RISK_LIMITS["max_buys_per_rebalance"]
    for label in ("bullish", "neutral"):
        fills, _ = market(label, regime_max_buys=False)
        assert fills == dict.fromkeys(REBALANCES, base)
    on, r_on = market("bullish")
    off, r_off = market("bullish", regime_max_buys=False)
    np.testing.assert_array_equal(r_on.equity_curve, r_off.equity_curve)


def test_override_replaces_a_tuned_base_cap(market, monkeypatch):
    """Live replaces the cap, it does not take the minimum: a regime override above the
    base cap raises it."""
    monkeypatch.setattr(sim, "REGIME_PARAMS", {
        **sim.REGIME_PARAMS, "neutral": {**sim.REGIME_PARAMS.get("neutral", {}),
                                         "max_buys_override": N_STOCKS}})
    fills, _ = market("neutral")
    assert fills[0] == N_STOCKS


@pytest.mark.parametrize("label", ["bullish", "neutral"])
def test_positive_control_moves_both_caps(market, monkeypatch, label):
    """AGENTS rule 8: base cap alone leaves a neutral span unchanged; both caps at 1 do not."""
    monkeypatch.setattr(sim, "RISK_LIMITS", {**sim.RISK_LIMITS, "max_buys_per_rebalance": 1})
    base_only, _ = market(label)
    assert base_only[0] == (1 if label == "bullish" else _live_cap("neutral"))
    monkeypatch.setattr(sim, "REGIME_PARAMS", {
        **sim.REGIME_PARAMS, "neutral": {**sim.REGIME_PARAMS["neutral"], "max_buys_override": 1}})
    assert market(label)[0] == dict.fromkeys(REBALANCES, 1)


def test_no_override_configured_means_the_base_cap(market, monkeypatch):
    neutral = {k: v for k, v in sim.REGIME_PARAMS.get("neutral", {}).items()
               if k != "max_buys_override"}
    monkeypatch.setattr(sim, "REGIME_PARAMS", {**sim.REGIME_PARAMS, "neutral": neutral})
    fills, _ = market("neutral")
    assert fills == dict.fromkeys(REBALANCES, sim.RISK_LIMITS["max_buys_per_rebalance"])
