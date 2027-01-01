"""D02 / D12 — cash accounting of the `overall_strategy` and `etf_allocation` simulations.

Defect: the simulator gave ETFs `index_pct` of each contribution and nothing else, kept
every unspent dollar in one cash pot at zero return, and offered 100% of that pot to
stocks at every later rebalance. The live run has no tagged sleeve cash: carried cash is
split at the next run together with the new money by the deficit-aware rule, only the
proceeds of a same-run full exit are recycled whole, and an end-of-run sweep fills the
ETF shortfall (`portfolio/manager.py`).

The scenario is execution's deterministic ledger (`C01/execution/D02_ledger_spec.md`):
4 stocks, 2 ETFs, 26 sessions, rebalance every 5; stocks 100 → 150 → 127.5, which arms
and fires the trailing stop on day 10. Every expectation is computed from the live
config (index share, tolerance band, minimum order) by an auditor written from the live
rule, taking the simulator's own stock fills as given.

`etf_allocation` (D12) is the same whole portfolio, scored for its ETF leg: the only
difference is that the ETF weights come from the vector's slots. It had the same defect
and follows the same rule. `active_sleeve_compounding` keeps its own cash on purpose and
must not move.
"""

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from backtesting import cash_routing as cr
from backtesting.simulator import run_simulation
from portfolio import manager as live
from tests.test_active_sleeve_accounting import _OPEN_CS, _make_precomp, _no_exit_params
from util import ETFS, REBALANCE_PARAMS, RISK_LIMITS

N_DAYS, FREQ = 26, 5
CAPITAL, CONTRIBUTION, INDEX = 5000.0, 400.0, 0.90
MIN_ORDER = float(RISK_LIMITS["min_order_amount"])
TOL = float(REBALANCE_PARAMS["drift_tolerance_pct"])
DEFICIT = bool(REBALANCE_PARAMS["proportional_deficit_routing"])
CENT = 0.005
REBALANCES = range(FREQ, N_DAYS, FREQ)
PEAK = 150.0
WHOLE_PORTFOLIO = ["overall_strategy", "etf_allocation"]


def _path(peak=PEAK):
    """100 → peak (arms the trail) → 15% off the peak from day 10 (fires it)."""
    return np.concatenate([np.full(5, 100.0), np.full(5, peak), np.full(N_DAYS - 10, 0.85 * peak)])


def _market(etf_growth=0.0, peak=PEAK):
    pc = _make_precomp(n_days=N_DAYS, stock_prices=np.column_stack([_path(peak)] * 4))
    if etf_growth:
        steps = (1.0 + etf_growth) ** (np.arange(N_DAYS) // FREQ)
        pc = pc._replace(etf_prices=pc.etf_prices * steps[:, None])
    return pc


def _run(scope="overall_strategy", *, contribution=CONTRIBUTION, slippage_bps=0.0,
         commission=0.0, etf_growth=0.0, peak=PEAK, **kw):
    params = _no_exit_params(index_pct=INDEX).copy()
    params[8] = -0.10  # trailing stop; take-profit stays at +500%
    trace: list = []
    pc = _market(etf_growth, peak)
    result = run_simulation(
        pc, params, starting_capital=CAPITAL, slippage_bps=slippage_bps,
        commission_per_trade=commission, weekly_contribution=contribution,
        rebalance_frequency_days=FREQ, exit_check_frequency_days=FREQ, cs_params=_OPEN_CS,
        scope=scope, accounting_trace=trace, archetype_aware=False, **kw)
    return result, trace, pc


def _fills(result, side, commission=0.0):
    """{day: [(fill amount, commission)]} of the stock fills on one side. A buy debits
    amount + commission; a sell credits amount − commission (amount is net of slippage)."""
    out: dict[int, list] = {}
    for t in result.trade_log:
        if t.side == side:
            out.setdefault(int(t.date), []).append((float(t.amount), commission))
    return out


def _etf_bought(trace, d):
    """Dollars moved into ETFs on day d, read off values (the ETFs are flat here)."""
    return trace[d]["etf_value"] - trace[d - 1]["etf_value"]


def _digest(result, trace):
    h = hashlib.sha256()
    for name in ("daily_values", "ca_daily_values"):
        h.update(np.ascontiguousarray(getattr(result, name, np.zeros(0))).tobytes())
    h.update(np.array([[r["cash"], r["stock_value"], r["etf_value"]] for r in trace]).tobytes())
    h.update(repr([(t.date, t.symbol, t.side, float(t.amount)) for t in result.trade_log]).encode())
    return h.hexdigest()


# ── the live rule, restated on plain numbers, equals the live methods ───────────


class _Broker:
    def __init__(self, etf, other, cash):
        self._holdings = {ETFS[0]: {"equity": str(etf)}, "STOCK": {"equity": str(other)}}
        self._value = etf + other + cash

    def get_holdings(self):
        return self._holdings

    def get_portfolio_value(self):
        return self._value


_STATES = [(etf, other, cash)
           for etf in (0.0, 4300.0, 4350.0, 4500.0, 4650.0, 4700.0, 9000.0)
           for other in (0.0, 300.0, 500.0, 900.0)
           for cash in (0.0, 25.0, 400.0, 1200.0)]


@pytest.mark.parametrize("deficit_routing", [True, False])
def test_split_equals_the_live_contribution_split(monkeypatch, deficit_routing):
    monkeypatch.setitem(live.REBALANCE_PARAMS, "proportional_deficit_routing", deficit_routing)
    for etf, other, cash in _STATES:
        for held_back in (0.0, cash / 3):
            me = SimpleNamespace(_broker=_Broker(etf, other, cash))
            want = live.PortfolioManager._compute_contribution_split(me, cash - held_back, INDEX)
            got = cr.split_new_cash(cash - held_back, etf + other + cash, etf, INDEX,
                                    deficit_routing=deficit_routing, drift_tolerance=TOL)
            assert got == pytest.approx(want, abs=1e-9), (etf, other, cash, held_back)


def test_sweep_equals_the_live_end_of_run_sweep():
    for etf, other, cash in _STATES:
        me = SimpleNamespace(_broker=_Broker(etf, other, cash))
        want = live.PortfolioManager._compute_etf_sweep_amount(me, cash, INDEX)
        got = cr.sweep_amount(cash, etf + other + cash, etf, INDEX)
        assert got == pytest.approx(want, abs=1e-9), (etf, other, cash)


# ── scope guard: cash claims are not comparable across scopes ───────────────────


def test_default_policy_per_scope():
    assert cr.resolve_cash_routing("overall_strategy") == cr.ROUTING_RESPLIT
    assert cr.resolve_cash_routing("active_sleeve_compounding") == cr.ROUTING_SLEEVE
    assert cr.resolve_cash_routing("etf_allocation") == cr.ROUTING_RESPLIT
    for scope in WHOLE_PORTFOLIO:  # the "before" arm
        assert cr.resolve_cash_routing(scope, cr.ROUTING_SLEEVE) == cr.ROUTING_SLEEVE


def test_the_isolated_book_refuses_the_resplit():
    scope = "active_sleeve_compounding"
    with pytest.raises(ValueError, match="not comparable"):
        cr.resolve_cash_routing(scope, cr.ROUTING_RESPLIT)
    with pytest.raises(ValueError, match="not comparable"):
        _run(scope, carried_cash_routing=cr.ROUTING_RESPLIT)


def test_unknown_policy_is_refused():
    with pytest.raises(ValueError, match="unknown carried_cash_routing"):
        _run(carried_cash_routing="sweep_everything")


def test_trace_names_the_policy_so_runs_cannot_be_mixed_silently():
    for scope in WHOLE_PORTFOLIO:
        assert {r["cash_routing"] for r in _run(scope)[1]} == {cr.ROUTING_RESPLIT}
    assert {r["cash_routing"] for r in _run("active_sleeve_compounding")[1]} == {cr.ROUTING_SLEEVE}


# ── the defect (these fail on the pre-D02 simulator) ────────────────────────────


@pytest.mark.parametrize("scope", WHOLE_PORTFOLIO)
def test_carried_cash_is_new_money_at_the_next_rebalance(scope):
    """Day 5: $200 carried in, nothing sold, ETFs far below target. Live splits
    carried + new cash; the old simulator sent ETFs index_pct × contribution only.
    (The single buy pass leaves cash on day 0; live's later passes would spend it.)"""
    _, trace, _ = _run(scope, live_buy_passes=False)
    carried = trace[FREQ - 1]["cash"]
    assert carried > MIN_ORDER
    assert _etf_bought(trace, FREQ) > INDEX * CONTRIBUTION + CENT


@pytest.mark.parametrize("scope", WHOLE_PORTFOLIO)
def test_etf_shortfall_never_coexists_with_idle_cash_after_a_rebalance(scope):
    """Live end state of a run: either the ETF sleeve is at its target share or there
    is no cash left to move (up to one minimum order per ETF slice)."""
    _, trace, pc = _run(scope)
    slack = MIN_ORDER * pc.etf_prices.shape[1]
    for d in REBALANCES:
        row = trace[d]
        shortfall = INDEX * row["port_val"] - row["etf_value"]
        assert min(shortfall, row["cash"]) < slack + CENT, (d, shortfall, row["cash"])


def test_idle_cash_is_lower_than_under_the_old_accounting():
    _, new, _ = _run()
    _, old, _ = _run(carried_cash_routing=cr.ROUTING_SLEEVE)
    assert sum(new[d]["cash"] for d in REBALANCES) < sum(old[d]["cash"] for d in REBALANCES)
    # ...and the ETF core holds more, so a rising core is worth more at the end.
    assert _run(etf_growth=0.02)[1][-1]["port_val"] > _run(
        etf_growth=0.02, carried_cash_routing=cr.ROUTING_SLEEVE)[1][-1]["port_val"]


# ── the ledger, audited from the live rule ──────────────────────────────────────


def _audit(result, trace, pc, contribution):
    """Replay every rebalance from the previous close with the live rule, taking the
    simulator's stock fills as given. Returns the expected (etf_bought, cash) per day."""
    buys, sells = _fills(result, "buy"), _fills(result, "sell")
    n_etf = pc.etf_prices.shape[1]
    expected = {}
    for d in REBALANCES:
        prev = trace[d - 1]
        stock_ret = pc.prices[d, 0] / pc.prices[d - 1, 0]
        etf_ret = pc.etf_prices[d, 0] / pc.etf_prices[d - 1, 0]
        etf = prev["etf_value"] * etf_ret
        stock = prev["stock_value"] * stock_ret
        sold = sum(a - c for a, c in sells.get(d, []))
        stock -= sum(a for a, _ in sells.get(d, []))  # zero slippage: proceeds = marks
        cash = prev["cash"] + sold + contribution
        recycled = min(sold, cash)
        value = cash + stock + etf
        new_cash = cash - recycled
        share = etf / value
        if DEFICIT and share - INDEX > TOL:
            to_etf = 0.0
        elif DEFICIT and share - INDEX < -TOL:
            to_etf = min(new_cash, max(0.0, value * INDEX - etf))
        else:
            to_etf = new_cash * INDEX
        stock_budget = new_cash - to_etf + recycled
        if to_etf / n_etf < MIN_ORDER:
            to_etf = 0.0  # a sub-minimum ETF slice is not ordered; the cash stays
        cash -= to_etf
        etf += to_etf
        bought = sum(a + c for a, c in buys.get(d, []))
        assert bought <= stock_budget + CENT, (d, bought, stock_budget)
        cash -= bought
        sweep = min(cash, max(0.0, value * INDEX - etf))
        if sweep < MIN_ORDER or sweep / n_etf < MIN_ORDER:
            sweep = 0.0
        expected[d] = (to_etf + sweep, cash - sweep, sweep)
    return expected


@pytest.mark.parametrize("scope", WHOLE_PORTFOLIO)
@pytest.mark.parametrize("contribution", [CONTRIBUTION, 50.0, 0.0])
def test_every_rebalance_matches_the_live_rule_to_the_cent(contribution, scope):
    result, trace, pc = _run(scope, contribution=contribution)
    expected = _audit(result, trace, pc, contribution)
    for d, (etf_bought, cash, sweep) in expected.items():
        assert _etf_bought(trace, d) == pytest.approx(etf_bought, abs=CENT), d
        assert trace[d]["cash"] == pytest.approx(cash, abs=CENT), d
        assert trace[d]["etf_bought"] == pytest.approx(etf_bought, abs=CENT), d
        assert trace[d]["route"]["swept"] == pytest.approx(sweep, abs=CENT), d


def test_exit_proceeds_are_recycled_whole_and_never_resplit():
    result, trace, _ = _run()
    sold = sum(a for a, _ in _fills(result, "sell")[10])
    route = trace[10]["route"]
    assert sold > 300.0
    assert route["recycled"] == pytest.approx(sold, abs=CENT)
    assert route["new_cash"] == pytest.approx(trace[9]["cash"] + CONTRIBUTION, abs=CENT)
    assert route["stock_budget"] == pytest.approx(
        route["new_cash"] - route["etf_budget"] + sold, abs=CENT)
    # The night of the exit nothing is swept if ETFs are at target; the unspent
    # proceeds are new money at the NEXT rebalance.
    assert trace[15]["route"]["recycled"] == 0.0
    assert trace[15]["route"]["new_cash"] == pytest.approx(
        trace[14]["cash"] + CONTRIBUTION, abs=CENT)


def test_end_of_run_sweep_fills_the_etf_shortfall_from_unspent_proceeds():
    """With a small contribution the split cannot close the ETF gap on the exit day;
    the proceeds the stock pass could not deploy do, up to the shortfall."""
    result, trace, pc = _run(contribution=0.0, peak=300.0)
    expected = _audit(result, trace, pc, 0.0)
    swept = {d: trace[d]["route"]["swept"] for d in REBALANCES}
    assert swept[10] > MIN_ORDER * pc.etf_prices.shape[1]
    assert swept[10] == pytest.approx(expected[10][2], abs=CENT)
    assert trace[10]["route"]["etf_budget"] == pytest.approx(0.0, abs=CENT)  # no new cash
    row = trace[10]
    assert row["etf_value"] == pytest.approx(INDEX * row["port_val"], abs=CENT)
    assert row["cash"] > MIN_ORDER  # the rest is retained, not force-swept


# ── conservation ────────────────────────────────────────────────────────────────


def _assert_conserved(result, trace, pc, contribution, *, equity_tol, commission=0.0):
    buys, sells = _fills(result, "buy", commission), _fills(result, "sell", commission)
    for d in range(1, len(trace)):
        prev, row = trace[d - 1], trace[d]
        deposit = contribution if d % FREQ == 0 else 0.0
        assert row["contribution"] == deposit
        bought = sum(a + c for a, c in buys.get(d, []))
        sold = sum(a - c for a, c in sells.get(d, []))
        # cash: fills, contributions, ETF transfers, commissions; nothing else
        assert row["cash"] == pytest.approx(
            prev["cash"] + deposit + sold - bought - row["etf_bought"], abs=1e-6), d
        # equity: contributions + price P&L − costs; fills and transfers net to zero
        pnl = (prev["stock_value"] * (pc.prices[d, 0] / pc.prices[d - 1, 0] - 1.0)
               + prev["etf_value"] * (pc.etf_prices[d, 0] / pc.etf_prices[d - 1, 0] - 1.0))
        costs = row["friction_total"] - prev["friction_total"]
        assert row["port_val"] - prev["port_val"] == pytest.approx(
            deposit + pnl - costs, abs=equity_tol), d
        assert row["port_val"] == pytest.approx(
            row["cash"] + row["stock_value"] + row["etf_value"], abs=1e-9)


@pytest.mark.parametrize("scope,policy", [
    ("overall_strategy", None), ("overall_strategy", cr.ROUTING_SLEEVE),
    ("etf_allocation", None), ("etf_allocation", cr.ROUTING_SLEEVE),
    ("active_sleeve_compounding", None)])
@pytest.mark.parametrize("etf_growth", [0.0, 0.02])
def test_conservation_without_costs_is_exact(scope, policy, etf_growth):
    result, trace, pc = _run(scope, etf_growth=etf_growth, carried_cash_routing=policy)
    _assert_conserved(result, trace, pc, CONTRIBUTION, equity_tol=1e-6)
    contributed = CAPITAL + CONTRIBUTION * len(REBALANCES)
    assert result.net_contributions == contributed
    if not etf_growth:
        # whole run: ending equity − contributions = price P&L of the stock book
        book = sum(a for a, _ in _fills(result, "buy")[0])
        assert trace[-1]["port_val"] - contributed == pytest.approx(
            book * (_path()[10] / _path()[0] - 1.0), abs=1e-6)


def test_conservation_with_costs_and_free_etf_transfers():
    """Stock fills pay slippage and commission. ETF transfers (contribution split,
    re-split of carried cash, sweep) book no cost, as every ETF buy in the simulator
    always has: all friction is explained by the stock fills."""
    slippage_bps, commission = 10.0, 0.25
    result, trace, pc = _run(slippage_bps=slippage_bps, commission=commission)
    _assert_conserved(result, trace, pc, CONTRIBUTION, equity_tol=CENT, commission=commission)
    slip = slippage_bps / 10_000.0
    buys, sells = _fills(result, "buy"), _fills(result, "sell")
    stock_costs = (sum(a * slip + commission for day in buys.values() for a, _ in day)
                   + sum(a / (1.0 - slip) * slip + commission
                         for day in sells.values() for a, _ in day))
    assert result.friction_cost == pytest.approx(stock_costs, abs=1e-6)
    assert sum(r["etf_bought"] for r in trace) > INDEX * CAPITAL + 4 * INDEX * CONTRIBUTION


# ── the ETF-allocation scope (D12) ──────────────────────────────────────────────


def _slot_run(policy, *, enabled):
    """`etf_allocation` with the ETF weights read from the vector's slots, on ETFs whose
    prices drift apart so that the rebalance band can bind."""
    from tuning.constants import (
        _ETF_BUCKETS,
        _ETF_ENABLED_SLOT,
        _ETF_REGIMES,
        _ETF_WEIGHT_SLOT_OFFSET,
        _current_params,
    )

    params = _current_params().copy()
    head = _no_exit_params(index_pct=INDEX)
    params[: len(head)] = head
    params[8] = -0.10
    params[40:44] = [1.0, -999.0, -999.0, float(RISK_LIMITS["max_single_position_pct"])]
    params[_ETF_ENABLED_SLOT] = float(enabled)
    for k in range(len(_ETF_REGIMES) * len(_ETF_BUCKETS)):
        params[_ETF_WEIGHT_SLOT_OFFSET + k] = 0.4 if k % len(_ETF_BUCKETS) == 0 else 0.1
    n = len(ETFS)
    drift = 1.0 + np.linspace(-0.25, 0.35, n)
    etf_prices = 200.0 * drift[None, :] ** (np.arange(N_DAYS) // FREQ)[:, None]
    pc = _market()._replace(etf_symbols=list(ETFS), etf_prices=etf_prices)
    trace: list = []
    # A large book: every ETF slice clears the minimum order under any weights.
    result = run_simulation(
        pc, params, starting_capital=100 * CAPITAL, weekly_contribution=100 * CONTRIBUTION,
        exit_check_frequency_days=FREQ, cs_params=_OPEN_CS, scope="etf_allocation",
        accounting_trace=trace, archetype_aware=False, carried_cash_routing=policy)
    return result, trace


@pytest.mark.parametrize("policy", [None, cr.ROUTING_SLEEVE])
@pytest.mark.parametrize("enabled", [True, False])
def test_cash_is_conserved_when_the_etf_weights_come_from_the_vector(monkeypatch, policy, enabled):
    """Band-breach trades between ETFs are cash-neutral on top of either routing. The
    shipped band (1.0) never binds, so the test narrows it."""
    import util

    monkeypatch.setitem(util.ETF_ALLOCATION_PARAMS, "constraints", {
        **util.ETF_ALLOCATION_PARAMS["constraints"], "rebalance_band": 0.02})
    result, trace = _slot_run(policy, enabled=enabled)
    assert (result.etf_turnover > 0) == enabled, "the band must bind iff weights are set"
    buys, sells = _fills(result, "buy"), _fills(result, "sell")
    for d in range(1, N_DAYS):
        prev, row = trace[d - 1], trace[d]
        flow = sum(a for a, _ in sells.get(d, [])) - sum(a for a, _ in buys.get(d, []))
        assert row["cash"] == pytest.approx(
            prev["cash"] + row["contribution"] + flow - row["etf_bought"], abs=1e-6), d
        assert row["cash"] >= -1e-6


def test_with_equal_weights_the_etf_scope_is_the_overall_run():
    """Same portfolio, same rule: without weight slots the two scopes are one simulation,
    under the default and under the before arm."""
    for policy in (None, cr.ROUTING_SLEEVE):
        assert _digest(*_run("etf_allocation", carried_cash_routing=policy)[:2]) == _digest(
            *_run("overall_strategy", carried_cash_routing=policy)[:2])


def test_the_etf_scope_before_arm_is_the_old_accounting():
    _, trace, _ = _run("etf_allocation", carried_cash_routing=cr.ROUTING_SLEEVE)
    for d in REBALANCES:
        assert _etf_bought(trace, d) == pytest.approx(INDEX * CONTRIBUTION, abs=1e-9)
        assert trace[d]["route"] is None


# ── what must not move ──────────────────────────────────────────────────────────


def test_same_inputs_same_bytes():
    assert _digest(*_run()[:2]) == _digest(*_run()[:2])
    assert _digest(*_run("active_sleeve_compounding")[:2]) == _digest(
        *_run("active_sleeve_compounding")[:2])


def test_active_scope_is_the_untouched_hold_in_sleeve_path():
    """The isolated book never routes carried cash: ETFs get index_pct × contribution
    and nothing else, and the explicit policy is the default."""
    result, trace, _ = _run("active_sleeve_compounding")
    explicit = _run("active_sleeve_compounding", carried_cash_routing=cr.ROUTING_SLEEVE)
    assert _digest(result, trace) == _digest(*explicit[:2])
    for d in REBALANCES:
        assert _etf_bought(trace, d) == pytest.approx(INDEX * CONTRIBUTION, abs=1e-9)
        assert trace[d]["route"] is None
    # Without harvest or trim routing the two scopes differed only in reporting before
    # D02; the legacy policy keeps that true for overall_strategy.
    legacy = _run(carried_cash_routing=cr.ROUTING_SLEEVE)
    assert _digest(result, trace) == _digest(*legacy[:2])


def test_no_etf_sleeve_means_no_routing():
    """index_pct = 0: there is no ETF leg to route to; the policy is inert."""
    params = _no_exit_params(index_pct=0.0)
    runs = []
    for policy in (None, cr.ROUTING_SLEEVE):
        trace: list = []
        run_simulation(_market(), params, starting_capital=CAPITAL, weekly_contribution=CONTRIBUTION,
                       rebalance_frequency_days=FREQ, cs_params=_OPEN_CS, accounting_trace=trace,
                       archetype_aware=False, carried_cash_routing=policy)
        runs.append([(r["cash"], r["stock_value"], r["etf_value"]) for r in trace])
    assert runs[0] == runs[1]
