"""D31: what live derives from its gain or stored peak is read on quoted prices.

The closes the simulator trades on are lowered by every dividend paid later; the broker's are
not. Each case is invented twice: as quoted, with cash dividends, and as the cache keeps it.
The simulator gets the second with the factor between them. The real weekly `rebalance()` and
the real `evaluate_sell_candidate` get the first: quoted prices, and a cost of dollars paid
over quoted shares bought.
"""

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

import portfolio.harvest as harvest
import tuning.constants as tc
from backtesting import data_loader
from backtesting import simulator as sim
from backtesting.regime_scope import slice_precomp
from portfolio.exit_analysis import _thesis_intact_score
from portfolio.sell_engine import evaluate_sell_candidate
from tests import test_dollar_volume_level as volume_level
from tests.test_active_sleeve_accounting import _make_precomp
from tests.test_sim_live_buy_passes import ETFS, live_run, same, simulate
from tests.test_sim_live_buy_passes import world as world
from tests.test_sim_live_run_peak import _one, _sales, _trailing
from tests.test_sim_live_run_peak import armed as armed

filings, local_history, payer = (
    volume_level.filings, volume_level.local_history, volume_level.payer)  # shared fixtures


def paying(case, dividends):
    """`case` with its prices taken as quoted and {(day, name): cash} paid on them."""
    quoted = case["prices"]
    step = np.ones_like(quoted)
    for (day, i), cash in dividends.items():
        step[day, i] = 1.0 - cash / quoted[day - 1, i]
    after = np.cumprod(step[::-1], axis=0)[::-1]  # dividends on or after each day
    later = np.vstack([after[1:], np.ones((1, quoted.shape[1]))])
    return {**case, "quoted": quoted, "prices": quoted * later, "level": 1.0 / later}


@dataclasses.dataclass
class Account:
    """What the broker would hold: the simulator's dollars at quoted prices."""

    bought: float = 0.0
    paid: float = 0.0
    shares: float = 0.0  # the simulator's own count

    @property
    def cost(self):
        return self.paid / self.bought


def quoted_trades(case, result, day):
    """The trade log as live's stores would have it on the morning of `day`."""
    out, held = [], {}
    for t in result.trade_log:
        d, i = int(t.date), int(t.symbol[1:])
        if d >= day:
            break
        price = case["quoted"][d, i]
        if t.side == "buy":
            a = held.setdefault(t.symbol, Account())
            a.bought += t.amount / price
            a.paid += t.amount
            a.shares = t.shares_after
            out.append(dataclasses.replace(
                t, shares_after=t.shares_after / case["level"][day, i], avg_cost_after=a.cost))
        else:
            loss = price / held[t.symbol].cost - 1
            if t.is_partial:
                a = held[t.symbol]
                kept = 1 - t.quantity / a.shares
                a.bought, a.paid, a.shares = a.bought * kept, a.paid * kept, a.shares * kept
            else:
                del held[t.symbol]
            out.append(dataclasses.replace(
                t, quantity=t.quantity / case["level"][day, i], pnl=loss))
    return dataclasses.replace(result, trade_log=out)


@pytest.fixture
def paid_out(armed, monkeypatch):
    """`armed`, with harvest proceeds going to funds this invented market has."""
    for module in (sim, harvest):
        monkeypatch.setitem(module.HARVEST_PARAMS, "harvest_etfs", list(ETFS))
        monkeypatch.setitem(module.HARVEST_PARAMS, "harvest_to_etfs_pct", 1.0)
    return armed


def weeks(case, armed, monkeypatch, **kw):
    """Every weekly run: (day, live sales, simulator sales, live buys, simulator buys)."""
    armed(case)
    pre, result, trace = simulate(case, **kw)
    broker_view, rows = pre._replace(prices=case["quoted"]), []
    for day in range(0, len(case["prices"]), 5):
        broker, _ = live_run(case, broker_view, quoted_trades(case, result, day), trace, day,
                             monkeypatch, keep_peaks=True)
        today = [t for t in result.trade_log if int(t.date) == day]
        rows.append((day, set(broker.stock_sales), {t.symbol for t in today if t.side == "sell"},
                     broker.stock_buys,
                     {t.symbol: float(t.amount) for t in today if t.side == "buy"}))
    return rows, result


def holding(path, dividends, policies=None, **given):
    case = _one(path, **given)
    for policy in case["policies"].values():
        policy.update({"trailing_stop_pct": -0.99, "minimum_hold_days": 0, **(policies or {})})
    return paying(case, {(day, 0): cash for day, cash in dividends.items()})


# ── the three cases of the ticket, and every other rule live derives from the two numbers ──────

CASES = {
    # quoted path, dividends, type's levels, live's exit, what the adjusted close does instead
    "a stop live takes": ([100] * 5 + [70], {5: 20}, {}, [(5, "stop_loss")], []),
    "a take-profit live leaves": (
        [100] * 5 + [120], {5: 20}, {"harvest_profit_threshold": 0.35}, [], [(5, "take_profit")]),
    "a trail live takes": (
        [100] * 5 + [140] * 5 + [110], {10: 30}, {"trailing_stop_pct": -0.15},
        [(10, "trailing_stop")], []),
    "a trail live has not armed": (
        [100] * 5 + [105] * 5 + [85], {5: 15}, {"trailing_stop_pct": -0.15}, [],
        [(10, "trailing_stop")]),
}


def _gate_case(name):
    path, dividends, policies, live_sale, adjusted = CASES[name]
    case = holding(path, dividends, policies)
    if "harvest_profit_threshold" in policies:  # both sides keep a winner that is still cheap
        case["scores"][:, 0] = 0.1
        case["scores"][:, 1] = 0.05
    return case, live_sale, adjusted


@pytest.mark.parametrize("name", CASES)
def test_a_payer_is_sold_when_live_sells_it(armed, monkeypatch, name):
    case, expected, adjusted = _gate_case(name)
    rows, result = weeks(case, armed, monkeypatch)
    assert all(a == b and same(c, d) for _, a, b, c, d in rows), rows
    first = [s for s in _sales(result)][:1]
    assert first == expected
    armed(case)
    assert _sales(simulate(case, live_exit_basis=False)[1])[:1] == adjusted


@pytest.mark.parametrize("name", CASES)
def test_the_real_sell_function_decides_by_the_basis_alone(armed, name):
    """Given the quoted numbers it does what live does, given the adjusted ones the opposite."""
    case, expected, adjusted = _gate_case(name)
    armed(case)
    day = (expected or adjusted)[0][0]
    for closes, sale in ((case["quoted"], expected), (case["prices"], adjusted)):
        decision = evaluate_sell_candidate(
            "S0",
            {"price": closes[day, 0], "percent_change": 100 * (closes[day, 0] / closes[0, 0] - 1)},
            pd.Series({"value_metric": case["scores"][day, 0], "quality_score": 0.9,
                       "momentum_score": 0.5, "yield_trap_flag": False}),
            peak_price=float(closes[: day + 1 : 5, 0].max()), archetype_policy=live_policy(case))
        assert decision["should_sell"] == bool(sale), decision["reason"]


def live_policy(case):
    import portfolio.manager as live
    from portfolio.position_archetypes import get_archetype_policy

    return get_archetype_policy(case["labels"][0], live.ARCHETYPE_PARAMS)


def test_the_loss_flag_follows_the_quoted_price(armed, monkeypatch):
    """Sold by the trail at 95 after paying 100 for it and taking 20 in dividends: a loss to
    live, which then waits longer; on the adjusted close it is a gain."""
    case = holding([100] * 5 + [140] * 5 + [95], {5: 20}, {"trailing_stop_pct": -0.20},
                   contribution=300.0, waits=(3, 15))
    rows, result = weeks(case, armed, monkeypatch)
    assert all(a == b and same(c, d) for _, a, b, c, d in rows), rows
    armed(case)
    old = simulate(case, live_exit_basis=False)[1]
    again = [[int(t.date) for t in r.trade_log
              if t.side == "buy" and t.symbol == "S0" and int(t.date) > 10] for r in (result, old)]
    assert _sales(result) == _sales(old) == [(10, "trailing_stop")]
    assert not again[0] and again[1] == [15, 20][:len(again[1])] and again[1]


def test_the_wash_sale_block_reads_the_same_flag(armed, monkeypatch):
    case = holding([100] * 5 + [140] * 5 + [95], {5: 20}, {"trailing_stop_pct": -0.20},
                   contribution=300.0, waits=(3, 3))
    for key in ("wash_sale_warning", "block_rebuy_on_wash_sale_risk"):
        monkeypatch.setitem(sim.DIVIDEND_PARAMS, key, True)
    bought = {}
    for on in (True, False):
        armed(case)
        for key in ("wash_sale_warning", "block_rebuy_on_wash_sale_risk"):
            monkeypatch.setitem(sim.DIVIDEND_PARAMS, key, True)
        bought[on] = [int(t.date) for t in simulate(case, live_exit_basis=on)[1].trade_log
                      if t.side == "buy" and t.symbol == "S0" and int(t.date) > 10]
    assert bought[True] == [] and bought[False]


def test_progress_behind_the_stall_clock(armed, monkeypatch):
    """Back at 99 of 100 in adjusted terms is no progress at a quoted 89."""
    seen = {}
    for on in (True, False):
        case = holding([100] * 5 + [89], {5: 10})
        armed(case)
        monkeypatch.setitem(sim.EXIT_DECISION_PARAMS, "opportunity_cost", {
            "enabled": True, "stall_max_days": 9, "reclaim_band": 0.05,
            "progress_momentum_floor": 9.0})
        seen[on] = _sales(simulate(case, oc=True, live_exit_basis=on)[1])
    assert seen[True] == [(10, "opportunity_cost")] and seen[False] == []


def test_trim_and_weak_score_review(armed, monkeypatch):
    case = holding([100] * 5 + [120], {5: 20}, {"trim_profit_threshold": 0.35})
    seen = {}
    for on in (True, False):
        armed(case)
        monkeypatch.setitem(sim.EXIT_DECISION_PARAMS, "trim_enabled", True)
        monkeypatch.setitem(sim.EXIT_DECISION_PARAMS, "trim_score_below", 9.0)
        monkeypatch.setitem(sim.EXIT_DECISION_PARAMS, "trim_requires_positive_momentum", False)
        seen[on] = _sales(simulate(case, live_exit_basis=on)[1])[:1]
    assert seen == {True: [], False: [(5, "trim_exit")]}

    gains, intact = {}, {}
    original = sim._dae_soft_exit_full_exit

    def spy(mask, **kw):
        gains[on], intact[on] = float(kw["pnl"][0]), float(kw["tis"][0])
        return original(mask, **kw)

    seen_by_score, vector = {}, sim._thesis_intact_vec

    def score(quality, momentum, gain, rank):
        seen_by_score.update(momentum=float(momentum[0]), rank=float(rank[0]))
        return vector(quality, momentum, gain, rank)

    monkeypatch.setattr(sim, "_thesis_intact_vec", score)
    monkeypatch.setattr(sim, "_dae_soft_exit_full_exit", spy)
    case = holding([100] * 5 + [90], {5: 20})
    monkeypatch.setattr(sim, "_MIN_DAYS_HELD_BEFORE_VALUE_EXIT", 0)
    for on in (True, False):
        armed(case)
        pre = simulate(case)[0]
        sim.run_simulation(
            pre, volume_params(), starting_capital=1000.0, weekly_contribution=0.0,
            cs_params=sim_loose(), rebalance_frequency_days=5, archetype_aware=False,
            live_exit_basis=on)
    assert gains[True] == pytest.approx(-0.10) and gains[False] == pytest.approx(0.125)
    # The same gain sits inside the thesis score: one of its four parts, by live's formula.
    quality, momentum = float(case["quality"][0]), seen_by_score["momentum"]
    for on, gain in gains.items():
        assert intact[on] == pytest.approx(
            _thesis_intact_score(quality, momentum, gain, seen_by_score["rank"]), abs=0.0011)
    assert intact[True] < intact[False]


def volume_params():
    from tests.test_sim_live_parity_exits import _params

    return _params(index_pct=0.0, sell_weak=5.0, take_profit=99.0, trail=-0.99)


def sim_loose():
    from tests.test_sim_live_parity_exits import LOOSE

    return LOOSE


# ── whole paths: adds, partial sales, rebuys ──────────────────────────────────────────────────


def payers(seed):
    rng = np.random.default_rng([seed, 31])
    case = _trailing(seed)
    for policy in case["policies"].values():
        policy["harvest_profit_threshold"] = float(rng.choice([0.12, 0.25, 99.0]))
    days, n = case["prices"].shape
    paid = {(int(d), i): case["prices"][d - 1, i] * rng.uniform(0.005, 0.15)
            for i in range(n) for d in rng.choice(np.arange(1, days), rng.integers(0, 4), False)}
    return paying(case, paid)


@pytest.mark.parametrize("seed", range(50))
def test_weekly_runs_of_payers_do_what_the_real_live_runs_do(paid_out, monkeypatch, seed):
    """`just_bought`: live can sell on a later pass what an add has just armed (rule 16)."""
    rows, result = weeks(payers(seed), paid_out, monkeypatch)
    compared = 0
    for day, sold_live, sold, theirs, ours in rows:
        just_bought = (sold_live - sold) & theirs.keys()
        assert sold_live - just_bought == sold, day
        if not just_bought:
            assert same(theirs, ours), (day, theirs, ours)
            compared += 1
    assert compared >= len(rows) - 2 and result.cached_basis_holdings == 0


def test_the_adjusted_close_differs_from_live_on_such_paths(paid_out, monkeypatch):
    differs = 0
    for seed in range(25):
        rows, _ = weeks(payers(seed), paid_out, monkeypatch, live_exit_basis=False)
        differs += any(a != b or not same(c, d) for _, a, b, c, d in rows)
    assert differs >= 3


def test_an_add_after_a_dividend_averages_quoted_shares(armed, monkeypatch):
    """300 at 100, 20 paid, 300 more at 80: live's cost is 600 / 6.75 = 88.9. Its stop at -25%
    is 66.7. On adjusted shares the cost would read 80 and the stop 60."""
    case = holding([100] * 5 + [80] * 5 + [65], {5: 20}, capital=330.0, contribution=300.0)
    rows, result = weeks(case, armed, monkeypatch)
    assert all(a == b for _, a, b, *_ in rows), rows
    buys = [int(t.date) for t in result.trade_log if t.side == "buy" and t.symbol == "S0"]
    assert buys[:2] == [0, 5] and _sales(result)[:1] == [(10, "stop_loss")]
    armed(case)
    assert not [s for s in _sales(simulate(case, live_exit_basis=False)[1]) if s[0] == 10]


def test_a_partial_sale_keeps_cost_and_peak(armed, monkeypatch):
    case = holding([100] * 5 + [140] * 5 + [130] * 5 + [111], {10: 5},
                   {"trim_profit_threshold": 0.35, "trailing_stop_pct": -0.20})
    armed(case)
    monkeypatch.setitem(sim.EXIT_DECISION_PARAMS, "trim_enabled", True)
    monkeypatch.setitem(sim.EXIT_DECISION_PARAMS, "trim_score_below", 9.0)
    monkeypatch.setitem(sim.EXIT_DECISION_PARAMS, "trim_requires_positive_momentum", False)
    rows, result = weeks(case, armed, monkeypatch)
    assert all(a == b for _, a, b, *_ in rows), rows
    assert _sales(result) == [(5, "trim_exit"), (15, "trailing_stop")]


# ── rows without a level, non-payers, the switch, later rows ──────────────────────────────────


def outcome(result):
    return ([dataclasses.astuple(t) for t in result.trade_log], result.equity_curve.tolist())


def test_from_an_ungrounded_run_day_on_a_holding_is_judged_on_the_cached_close(armed):
    """Quoted, the trail breaks on day 15. The level is missing on day 10 only, and the basis
    never returns: the peak, the cost and the price of day 15 are all the cached ones."""
    path, dividends = [100] * 5 + [140] * 10 + [110], {15: 30}
    case = holding(path, dividends, {"trailing_stop_pct": -0.15})
    armed(case)
    assert _sales(simulate(case)[1]) == [(15, "trailing_stop")]
    gap = {**case, "level": case["level"].copy()}
    gap["level"][10, 0] = np.nan
    _, result, _ = simulate(gap)
    assert outcome(result) == outcome(simulate(case, live_exit_basis=False)[1])
    assert _sales(result) == [] and result.cached_basis_holdings == 1
    between = {**case, "level": case["level"].copy()}
    between["level"][11:15, 0] = np.nan  # no run day among them
    _, result, _ = simulate(between)
    assert _sales(result) == [(15, "trailing_stop")] and result.cached_basis_holdings == 0


def test_the_cost_changes_basis_with_the_price(armed):
    """Day 15: 65 against an adjusted cost of 80 holds; against the quoted 100 it would sell."""
    case = holding([100] * 15 + [65], {15: 20})
    armed(case)
    assert _sales(simulate(case)[1]) == [(15, "stop_loss")]
    case["level"][10, 0] = np.nan
    assert _sales(simulate(case)[1]) == []


def test_a_sale_before_the_gap_used_quoted_prices_and_a_rebuy_starts_afresh(armed):
    case = holding([100] * 5 + [70] * 11, {5: 20}, contribution=300.0)
    armed(case)
    case["level"][10, :] = np.nan
    _, result, _ = simulate(case)
    assert _sales(result)[:1] == [(5, "stop_loss")]


@pytest.mark.parametrize("seed", range(8))
def test_without_any_level_everything_is_as_before(armed, seed):
    case = payers(seed)
    armed(case)
    old = simulate(case, live_exit_basis=False)[1]
    none = {k: v for k, v in case.items() if k != "level"}
    for blind in (none, {**case, "level": np.full_like(case["level"], np.nan)}):
        result = simulate(blind)[1]
        assert outcome(result) == outcome(old)
        assert result.cached_basis_holdings >= len({t.symbol for t in old.trade_log})
    assert old.cached_basis_holdings == 0


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("old_rules", [{}, {"live_run_peak": False, "live_exit_days": False}])
def test_a_name_without_dividends_is_untouched(armed, seed, old_rules):
    case = paying(_trailing(seed), {})
    armed(case)
    assert outcome(simulate(case, **old_rules)[1]) == outcome(
        simulate(case, live_exit_basis=False, **old_rules)[1])


@pytest.mark.parametrize("seed", range(10))
def test_later_rows_change_no_earlier_exit(armed, seed):
    """Given the levels: prices, dividends and levels after day 20 do not reach back."""
    case = payers(seed)
    armed(case)
    first = simulate(case)[1]
    later = {**case, "prices": case["prices"].copy(), "level": case["level"].copy()}
    later["prices"][21:] *= 0.5
    later["level"][21:] = np.nan
    second = simulate(later)[1]
    early = [[dataclasses.astuple(t) for t in r.trade_log if int(t.date) <= 20]
             for r in (first, second)]
    assert early[0] == early[1]


# ── the panel: loader, slicer, stored vectors ─────────────────────────────────────────────────


def test_every_load_carries_the_level_and_a_slice_cuts_it(payer):
    load, dates, _ = payer
    for kw in ({}, {"level_dollar_volume": False}):
        pc = load("2024-06-03", **kw)
        assert pc.level_multiplier_daily.shape == pc.prices.shape
        assert pc.level_multiplier_daily == pytest.approx(volume_level.LIFT)
    cut = slice_precomp(pc, slice(5, 20))
    assert np.array_equal(cut.level_multiplier_daily, pc.level_multiplier_daily[5:20])
    assert (load().level_multiplier_daily == 1.0).all()  # no dividends on record


def test_a_carried_forward_price_keeps_the_level_of_its_last_session():
    level = np.array([[1.3, 1.0], [1.2, 1.0], [1.1, 1.0], [1.0, np.nan]])
    native = np.array([[0, 1], [1, 1], [0, 1], [0, 1]], dtype=bool)
    got = data_loader._exit_level(level, native)
    assert got[:, 0] == pytest.approx([1.3, 1.2, 1.2, 1.2])
    assert got[:3, 1].tolist() == [1, 1, 1] and np.isnan(got[3, 1])


@pytest.mark.parametrize("path", [
    "sell_rules.take_profit_pct", "sell_rules.trailing_stop_pct",
    "archetype_management.core_default.trailing_stop_pct",
    "archetype_management.core_default.harvest_profit_threshold",
    "exit_decision.opportunity_cost.reclaim_band",
])
def test_a_stored_vector_that_moves_an_exit_level_needs_the_basis(tmp_path, path):
    from tuning import tuner

    incumbent, file = tc._current_params(), tmp_path / "lead.npy"
    lead = incumbent.copy()
    lead[tc._CONFIG_PATH_TO_PARAM_IDX[path]] += 0.01
    np.save(file, lead)
    with pytest.raises(ValueError, match=r"exit_basis.*Before D31"):
        tuner._load_lead_vectors([str(file)], incumbent)
    file.with_suffix(".json").write_text(json.dumps({"exit_basis": "quoted_price"}))
    assert tuner._load_lead_vectors([str(file)], incumbent)


def test_a_saved_panel_without_levels_is_refused(tmp_path, payer):
    from tuning.genetic import snapshot

    pc = payer[0]("2024-06-03")
    digest = snapshot.save(pc, tmp_path / "new")
    assert np.array_equal(
        snapshot.load(tmp_path / "new", digest).level_multiplier_daily, pc.level_multiplier_daily)
    manifest = json.loads((tmp_path / "new" / "panel.json").read_text())
    del manifest["fields"]["level_multiplier_daily"]
    (tmp_path / "new" / "panel.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=r"level_multiplier_daily.*--rebuild"):
        snapshot.load(tmp_path / "new")


def test_windows_and_reports_carry_the_count(caplog):
    from backtesting.random_walk import random_window_backtest

    precomp = _make_precomp(n_days=300)  # hand-built: no levels
    out = random_window_backtest(precomp, tc._current_params(), n_windows=2, window_days=40, seed=1)
    counts = [w.cached_basis_holdings for w in out.window_results]
    assert min(counts) > 0 and sum(counts) == out.cached_basis_holdings
    assert out.summary_dict()["cached_basis_holdings"] == sum(counts)
    with caplog.at_level("INFO", logger=sim.logger.name):
        report = sim.run_backtest_report(precomp, None, slice(0, 40), None)
    n = report.train_result.cached_basis_holdings
    assert n and any(f"{n} holding(s) in the train window" in note for note in report.notes)
    assert f"Exit basis: {n} holding(s) in the train window" in caplog.text
    grounded = precomp._replace(level_multiplier_daily=np.ones_like(precomp.prices))
    report = sim.run_backtest_report(grounded, None, slice(0, 40), None)
    assert report.train_result.cached_basis_holdings == 0
    assert "price level" not in " ".join(report.notes)
