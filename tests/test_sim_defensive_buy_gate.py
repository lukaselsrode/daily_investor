"""D08 — the simulator makes no stock buy in a defensive regime, like the live run.

Live `PortfolioManager.buy_cycle` returns before any candidate work when the regime is
"defensive" (hard-coded, no config key; the ETF leg of the first pass has already run).
The simulator had no such test: on the corrected training run 10 of 195 buy fills (8.4%
of buy dollars) landed on defensive sessions.

Scenario (execution, `C02/execution/defensive_gate.md`): flat market, 4 stocks, 2 ETFs,
26 sessions, a contribution every 5; labels bullish on days 0-9, defensive on 10-19,
bullish from day 20; concentration caps off so the stock pass always has room.
"""

import inspect

import numpy as np
import pytest

import util
from backtesting.simulator import run_simulation
from portfolio.manager import PortfolioManager
from tests.test_active_sleeve_accounting import _OPEN_CS, _make_precomp, _no_exit_params
from util import RISK_LIMITS

N_DAYS, FREQ, CONTRIBUTION, INDEX = 26, 5, 400.0, 0.90
MIN_ORDER = float(RISK_LIMITS["min_order_amount"])
DEFENSIVE_DAYS = range(10, 20)
SCOPES = ["overall_strategy", "active_sleeve_compounding"]


def _labels(defensive=DEFENSIVE_DAYS):
    labels = np.array(["bullish"] * N_DAYS, dtype=object)
    labels[list(defensive)] = "defensive"
    return labels


def _run(scope, monkeypatch, *, labels=None, prices=None, trail=-0.99, **kw):
    # Concentration caps off (read from util at run time) so the stock pass has room.
    monkeypatch.setattr(
        util, "CONCENTRATION_LIMIT_PARAMS", {**util.CONCENTRATION_LIMIT_PARAMS, "enabled": False})
    pc = _make_precomp(n_days=N_DAYS, stock_prices=prices)
    pc = pc._replace(regime_labels_daily=_labels() if labels is None else labels)
    params = _no_exit_params(index_pct=INDEX).copy()
    params[8] = trail
    trace: list = []
    result = run_simulation(
        pc, params, starting_capital=5000.0, slippage_bps=0.0, commission_per_trade=0.0,
        weekly_contribution=CONTRIBUTION, rebalance_frequency_days=FREQ,
        exit_check_frequency_days=FREQ, cs_params=_OPEN_CS, scope=scope,
        accounting_trace=trace, archetype_aware=False, **kw)
    return result, trace


def _buy_days(result):
    return sorted({int(t.date) for t in result.trade_log if t.side == "buy"})


def _bought(result, day):
    return sum(float(t.amount) for t in result.trade_log if t.side == "buy" and int(t.date) == day)


# ── the live rule this mirrors ──────────────────────────────────────────────────


def test_live_gate_is_unconditional_in_buy_cycle():
    """The reference: live returns no purchases in a defensive regime and no config key
    guards the branch. If live ever makes this configurable the simulator must follow."""
    source = inspect.getsource(PortfolioManager.buy_cycle)
    gate = source.rindex('if regime == "defensive":')  # the last one: after the ETF leg
    body = source[gate:gate + 400]
    assert source.index("_etf_weighted_split") < gate  # ETF buys of pass 1 come first
    assert "return [], [], []" in body
    assert "skipping individual stock buys" in body


# ── the gate on the real buy step ───────────────────────────────────────────────


@pytest.mark.parametrize("scope", SCOPES)
def test_no_stock_fill_on_a_defensive_rebalance(scope, monkeypatch):
    result, trace = _run(scope, monkeypatch)
    days = _buy_days(result)
    assert 10 not in days and 15 not in days
    assert {0, 5, 20, 25} <= set(days)
    assert [r["d"] for r in trace if r["stock_buys_gated"]] == [10, 15]


@pytest.mark.parametrize("scope", SCOPES)
def test_gate_off_reproduces_the_ungated_buys(scope, monkeypatch):
    gated, _ = _run(scope, monkeypatch)
    ungated, trace = _run(scope, monkeypatch, defensive_buy_gate=False)
    bullish, _ = _run(scope, monkeypatch, labels=_labels(()))
    assert {10, 15} <= set(_buy_days(ungated))
    assert not any(r["stock_buys_gated"] for r in trace)
    # Without the gate the label does not reach the buy step at all (the defect).
    assert [(t.date, t.symbol, t.amount) for t in ungated.trade_log] == [
        (t.date, t.symbol, t.amount) for t in bullish.trade_log]
    assert _bought(gated, 10) == _bought(gated, 15) == 0.0


@pytest.mark.parametrize("scope", SCOPES)
def test_etf_buys_of_the_contribution_continue_while_gated(scope, monkeypatch):
    _, trace = _run(scope, monkeypatch)
    for d in (10, 15):
        assert trace[d]["etf_value"] - trace[d - 1]["etf_value"] >= INDEX * CONTRIBUTION - 1e-6
        assert trace[d]["contribution"] == CONTRIBUTION


@pytest.mark.parametrize("scope", SCOPES)
def test_exits_still_run_while_gated_and_proceeds_are_not_redeployed(scope, monkeypatch):
    path = np.concatenate([np.full(5, 100.0), np.full(5, 150.0), np.full(N_DAYS - 10, 127.5)])
    result, trace = _run(scope, monkeypatch, prices=np.column_stack([path] * 4), trail=-0.10)
    sells = [t for t in result.trade_log if t.side == "sell"]
    assert sells and {int(t.date) for t in sells} == {10}
    assert _bought(result, 10) == _bought(result, 15) == 0.0
    assert trace[10]["stock_value"] == 0.0
    assert trace[10]["cash"] > MIN_ORDER  # the proceeds are held, as live holds them


def test_day_zero_is_gated_too(monkeypatch):
    result, trace = _run("overall_strategy", monkeypatch, labels=_labels(range(0, 5)))
    assert _buy_days(result)[0] == 5
    assert trace[0]["stock_buys_gated"] and trace[0]["stock_value"] == 0.0
    assert trace[0]["etf_value"] == pytest.approx(INDEX * 5000.0)


# ── cash left by the gate follows the scope's routing (D02) ─────────────────────


def test_overall_scope_resplits_the_unspent_budget_like_any_carried_cash(monkeypatch):
    """Nothing special happens to gated cash: after day 10 the ETF sleeve is at target
    or no cash is left (the D02 end-of-run state), and what remains is new money on
    day 15 and day 20."""
    _, trace = _run("overall_strategy", monkeypatch)
    for d in (10, 15):
        row = trace[d]
        shortfall = INDEX * row["port_val"] - row["etf_value"]
        assert min(shortfall, row["cash"]) < 2 * MIN_ORDER
    for d in (15, 20):
        assert trace[d]["route"]["new_cash"] == pytest.approx(trace[d - 1]["cash"] + CONTRIBUTION)
        assert trace[d]["route"]["recycled"] == 0.0


def test_active_scope_keeps_the_unspent_budget_in_the_sleeve(monkeypatch):
    """The isolated book never routes sleeve cash to ETFs: each gated rebalance adds
    exactly the sleeve share of the contribution to cash, and it is spent after."""
    _, trace = _run("active_sleeve_compounding", monkeypatch)
    for d in (10, 15):
        assert trace[d]["cash"] - trace[d - 1]["cash"] == pytest.approx(
            (1.0 - INDEX) * CONTRIBUTION)
        assert trace[d]["route"] is None
    assert trace[20]["cash"] < trace[19]["cash"] + (1.0 - INDEX) * CONTRIBUTION


@pytest.mark.parametrize("scope", SCOPES)
def test_equity_is_conserved_through_the_gate(scope, monkeypatch):
    _, trace = _run(scope, monkeypatch)
    for d in range(1, N_DAYS):  # flat prices, no costs: equity moves by contributions only
        assert trace[d]["port_val"] - trace[d - 1]["port_val"] == pytest.approx(
            CONTRIBUTION if d % FREQ == 0 else 0.0, abs=1e-6)


@pytest.mark.parametrize("scope", SCOPES)
def test_no_defensive_label_no_change(scope, monkeypatch):
    on, t_on = _run(scope, monkeypatch, labels=_labels(()))
    off, t_off = _run(scope, monkeypatch, labels=_labels(()), defensive_buy_gate=False)
    np.testing.assert_array_equal(on.equity_curve, off.equity_curve)
    assert [(r["cash"], r["stock_value"], r["etf_value"]) for r in t_on] == [
        (r["cash"], r["stock_value"], r["etf_value"]) for r in t_off]
    assert [(t.date, t.symbol, t.amount) for t in on.trade_log] == [
        (t.date, t.symbol, t.amount) for t in off.trade_log]


def test_neutral_regime_is_not_gated(monkeypatch):
    labels = _labels(())
    labels[10:20] = "neutral"
    result, trace = _run("overall_strategy", monkeypatch, labels=labels)
    assert {10, 15} <= set(_buy_days(result))
    assert not any(r["stock_buys_gated"] for r in trace)
