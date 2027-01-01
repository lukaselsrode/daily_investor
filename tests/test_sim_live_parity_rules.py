"""D23: five small live rules in the simulator, each against the live code or its formula."""

import datetime

import numpy as np
import pandas as pd
import pytest

import portfolio.harvest as live_harvest
from backtesting import simulator as sim
from portfolio.manager import PortfolioManager
from portfolio.position_archetypes import ARCHETYPE_LABELS, get_archetype_policy
from portfolio.sell_engine import SellDecisionEngine
from tests.test_sim_live_parity_exits import LOOSE, _mk_precomp, _params

OFF = dict.fromkeys(
    ("below_200dma_penalty", "harvest_etfs_only", "wash_sale_block", "calendar_hold_days",
     "any_weak_score_counts"), False)
MONDAY = np.datetime64("2024-01-01")
WEAK = 0.2  # this file's weak line; scores are the quality panel (_params)


@pytest.fixture(autouse=True)
def plain_limits(monkeypatch):
    import util

    monkeypatch.setattr(util, "CONCENTRATION_LIMIT_PARAMS", {})
    for key, value in {
        "max_single_position_pct": 1.0, "max_sector_pct": 1.0, "max_order_pct_of_cash": 1.0,
        "min_order_amount": 30.0, "min_candidate_allocation_pct": 0.0, "min_dollar_volume": 0.0,
    }.items():
        monkeypatch.setitem(sim.RISK_LIMITS, key, value)
    monkeypatch.setitem(sim.CONTRARIAN_PENALTY_PARAMS, "enabled", True)
    monkeypatch.setitem(sim.CONTRARIAN_PENALTY_PARAMS, "score_multiplier", 0.9)
    monkeypatch.setitem(sim.CONTRARIAN_PENALTY_PARAMS, "max_position_multiplier", 0.6)


def _pre(quality, below=(), **extra):
    """Names in `below` are under their 200-day mean all along."""
    quality = np.asarray(quality, dtype=float)
    above = np.ones(quality.shape, dtype=bool)
    above[:, list(below)] = False
    daily = dict(
        above_200dma_daily=above, rs_6m_daily=np.zeros(quality.shape),
        dates=tuple(str(d) for d in np.busday_offset(MONDAY, np.arange(len(quality)))),
    )
    return _mk_precomp(
        n_days=len(quality), n_stocks=quality.shape[1], quality_daily=quality, **{**daily, **extra}
    )


def _dates(days):
    return tuple(str(MONDAY + np.timedelta64(int(d), "D")) for d in days)


def _run(pre, capital=400.0, cs=LOOSE, params=None, **kw):
    args = dict(
        starting_capital=capital, cs_params=cs, archetype_aware=False, oc_enabled_override=False,
        rebalance_frequency_days=5, exit_check_frequency_days=5,
    )
    return sim.run_simulation(pre, _params() if params is None else params, **{**args, **kw})


def _buys(result, day=0):
    return {t.symbol: round(t.amount, 2) for t in result.trade_log
            if t.side == "buy" and int(t.date) == day}


def _sells(result):
    return [(int(t.date), t.exit_type) for t in result.trade_log if t.side == "sell"]


# ── below the name's own 200-day mean ─────────────────────────────────────────────────────


def test_a_name_below_gets_at_most_its_part_of_an_equal_share():
    # S4 is above its mean and scores low: it holds the entry line down.
    pre = _pre(np.array([[0.5, 0.5, 0.5, 0.5, 0.3]]), below=range(4))
    bought = _buys(_run(pre))
    assert {k: bought[k] for k in ("S0", "S1", "S2", "S3")} == dict.fromkeys(
        ("S0", "S1", "S2", "S3"), 48.0)  # 400 / 5 x 0.6
    # An order that the part pushes under the minimum is not placed: 160 / 5 x 0.6 = 19.
    assert not {"S0", "S1", "S2", "S3"} & set(_buys(_run(pre, capital=160.0)))
    assert "S0" in _buys(_run(pre, capital=160.0, below_200dma_penalty=False))


def test_the_penalty_reorders_the_candidates_but_not_the_sell_checks(monkeypatch):
    quality = np.tile([0.60, 0.58, 0.30], (6, 1))  # S2 keeps the entry line low
    pre = _pre(quality, below=[0])
    with monkeypatch.context() as patch:
        patch.setitem(sim.RISK_LIMITS, "max_sentiment_candidates", 1)
        patch.setattr(sim, "MAX_ITERATIONS", 1)
        assert set(_buys(_run(pre))) == {"S1"}
        assert set(_buys(_run(pre, below_200dma_penalty=False))) == {"S0"}
    # 0.60 x 0.9 = 0.54 is under this weak line and would sell a trap; live sells on 0.60.
    traps = np.tile([True, False, False], (6, 1))
    held = _run(pre._replace(yield_trap_mask_daily=traps), params=_params(sell_weak=0.57),
                exit_check_frequency_days=1)
    assert "S0" in _buys(held)
    assert not [t for t in held.trade_log if t.side == "sell" and t.symbol == "S0"]


def test_the_entry_line_stays_where_the_plain_scores_put_it():
    """Live's line is a number: a penalty drops a name and lets no other one in."""
    scores = np.arange(1.0, 11.0) / 10
    pre = _pre(scores[None, :])
    cs = dict(LOOSE, top_percentile=0.3)
    penalised = np.where(np.arange(10) >= 8, scores * 0.5, scores)
    mask, _ = sim.select_candidates(0, scores, pre, _params(), cs, entry_scores=penalised)
    assert np.flatnonzero(mask).tolist() == [7]


def test_only_a_name_with_a_long_enough_history_counts_as_below():
    pre = _pre(np.full((2, 3), 0.5), below=[0, 1])
    pre.rs_6m_daily[:, 1] = np.nan  # listed lately: live has no 200-day mean for it
    assert sim._below_200dma(pre, 0).tolist() == [True, False, False]
    pre.above_200dma_daily[0] = False  # the load's first 200 rows have no mean at all
    assert sim._below_200dma(pre, 0) is None
    assert sim._below_200dma(pre._replace(rs_6m_daily=None), 1) is None


def test_the_type_s_minimum_score_sees_the_penalised_score(monkeypatch):
    monkeypatch.setattr(
        sim, "ARCHETYPE_PARAMS",
        {"enabled": True, **{label: {"min_score_to_buy": 0.5} for label in ARCHETYPE_LABELS}},
    )
    pre = _pre(np.array([[0.52, 0.52, 0.30]]), below=[0])  # S2 keeps the entry line low
    assert set(_buys(_run(pre, archetype_aware=True))) == {"S1"}
    assert "S0" in _buys(_run(pre, archetype_aware=True, below_200dma_penalty=False))


# ── where profit goes ─────────────────────────────────────────────────────────────────────


class _Broker:
    def __init__(self):
        self.orders = {}

    def buy_fractional(self, symbol, amount):
        self.orders[symbol] = self.orders.get(symbol, 0.0) + amount


def _profit(monkeypatch, capital, harvest=("SPY", "VTI"), etfs=("QQQ", "SPY", "VTI"), **kw):
    """Sell one doubled holding; return (proceeds, dollars per ETF bought with them)."""
    for params in (sim.HARVEST_PARAMS, live_harvest.HARVEST_PARAMS):
        monkeypatch.setitem(params, "harvest_etfs", list(harvest))
    pre = _pre(np.full((4, 1), 0.5), etf_symbols=etfs)
    pre.prices[1:] = 200.0
    trace, bought = [], {}
    for j, etf in enumerate(etfs):
        marked = pre._replace(etf_prices=pre.etf_prices.copy())
        marked.etf_prices[2:, j] *= 2  # the rise shows what this ETF's holding was worth
        trace = []
        result = _run(marked, capital, accounting_trace=trace, exit_check_frequency_days=1, **kw)
        bought[etf] = round(trace[2]["etf_value"] - trace[1]["etf_value"], 2)
    sale = next(t for t in result.trade_log if t.side == "sell")
    assert sale.exit_type == "take_profit"
    return sale.amount, {k: v for k, v in bought.items() if v}


@pytest.mark.parametrize("capital", [400.0, 30.0, 12.0])
def test_profit_goes_where_the_live_harvest_sends_it(monkeypatch, capital):
    monkeypatch.setitem(sim.RISK_LIMITS, "min_order_amount", 10.0)
    monkeypatch.setitem(live_harvest.RISK_LIMITS, "min_order_amount", 10.0)
    proceeds, bought = _profit(monkeypatch, capital)
    broker = _Broker()
    if proceeds >= live_harvest.HARVEST_PARAMS["min_harvest_amount"]:  # as in the sell cycle
        live_harvest.HarvestManager().route_proceeds(proceeds, broker)
    assert bought == {k: round(v, 2) for k, v in broker.orders.items()}
    if capital == 400.0:
        assert set(bought) == {"SPY", "VTI"}
        assert set(_profit(monkeypatch, capital, harvest_etfs_only=False)[1]) == {"QQQ", "SPY", "VTI"}


def test_profit_keeps_the_basket_when_the_panel_has_no_harvest_etf(monkeypatch):
    assert set(_profit(monkeypatch, 400.0, etfs=("QQQ", "SMH"))[1]) == {"QQQ", "SMH"}


def test_profit_uses_live_s_default_regime_for_its_weights(monkeypatch):
    seen = []
    import portfolio.etf_allocation as allocation

    original = allocation.etf_target_weights

    def record(regime, symbols, **kw):
        seen.append((regime, tuple(symbols)))
        return original(regime, symbols, **kw)

    monkeypatch.setattr(allocation, "etf_target_weights", record)
    monkeypatch.setattr(sim, "ETF_ALLOCATION_PARAMS",
                        {**sim.ETF_ALLOCATION_PARAMS, "enabled": True, "mode": "target_weight"})
    monkeypatch.setitem(sim.HARVEST_PARAMS, "harvest_etfs", ["SPY", "VTI"])
    pre = _pre(np.full((4, 1), 0.5), etf_symbols=("QQQ", "SPY", "VTI"),
               regime_labels_daily=np.array(["neutral"] * 4, dtype=object))
    pre.prices[1:] = 200.0
    _run(pre, exit_check_frequency_days=1)
    assert seen == [("bullish", ("SPY", "VTI"))]


# ── the 30 days after a loss ──────────────────────────────────────────────────────────────


def _sold_then_wanted(gap, sold_at, **kw):
    """Stopped out on the first Monday after the start, and wanted again `gap` days later."""
    days = np.array([0, 7, 7 + gap])
    quality = np.full((3, 1), 0.5)
    pre = _pre(quality, dates=_dates(days))
    pre.prices[1:] = sold_at
    return _run(pre, rebalance_frequency_days=1, exit_check_frequency_days=1, **kw)


@pytest.mark.parametrize("gap", [29, 30, 31])
def test_a_loss_blocks_the_rebuy_as_long_as_live_does(monkeypatch, tmp_path, gap):
    for key in ("cooldown_days_after_sell", "cooldown_days_after_stopout"):
        monkeypatch.setitem(sim.BACKTEST_PARAMS, key, 1)
    history = tmp_path / "sells.csv"
    sold = datetime.date.today() - datetime.timedelta(days=gap)
    pd.DataFrame({"symbol": ["S0"], "sell_date": [sold], "was_loss": [True]}).to_csv(history)
    live = PortfolioManager.__new__(PortfolioManager)
    live._SELL_HISTORY_CSV = str(history)
    blocked = live._check_wash_sale_risk("S0") is not None
    assert blocked is (gap <= 30)
    result = _sold_then_wanted(gap, 40.0)
    assert _sells(result) == [(1, "stop_loss")]
    assert (2 not in {int(t.date) for t in result.trade_log if t.side == "buy"}) is blocked
    assert _buys(_sold_then_wanted(gap, 40.0, wash_sale_block=False), 2)


def test_a_gain_or_a_switched_off_block_does_not(monkeypatch):
    for key in ("cooldown_days_after_sell", "cooldown_days_after_stopout"):
        monkeypatch.setitem(sim.BACKTEST_PARAMS, key, 1)
    gain = _sold_then_wanted(10, 200.0)
    assert _sells(gain)[0] == (1, "take_profit") and _buys(gain, 2)
    monkeypatch.setitem(sim.DIVIDEND_PARAMS, "block_rebuy_on_wash_sale_risk", False)
    assert _buys(_sold_then_wanted(10, 40.0), 2)


# ── the hold clock ────────────────────────────────────────────────────────────────────────


def test_calendar_without_dates_counts_seven_days_a_week(caplog):
    pre = _pre(np.full((12, 1), 0.5))
    dated = sim._calendar_days(pre)
    np.testing.assert_array_equal(dated - dated[0], [0, 1, 2, 3, 4, 7, 8, 9, 10, 11, 14, 15])
    np.testing.assert_array_equal(sim._calendar_days(pre._replace(dates=None)), dated - dated[0])
    labels = tuple(f"Day {d}" for d in range(12))
    np.testing.assert_array_equal(sim._calendar_days(pre._replace(dates=labels)), dated - dated[0])
    assert "not dates" in caplog.text


def _live_allows(days_since_buy, reopened):
    """Live's weak-score sale, in a run that starts ten minutes before the buy's time of day."""
    now = datetime.datetime.now(datetime.timezone.utc)
    opened = now - datetime.timedelta(days=days_since_buy)
    # The broker's timestamp, or for a name bought back live's own record: a date, so midnight.
    opened = opened.replace(hour=0, minute=0, second=0) if reopened else opened + datetime.timedelta(minutes=10)
    return SellDecisionEngine().evaluate(
        "S0", {"quantity": 1, "price": 90.0, "average_buy_price": 100.0, "percent_change": "-10",
               "created_at": opened.isoformat()},
        pd.Series({"value_metric": -0.9, "quality_score": 0.9, "yield_trap_flag": False}),
        archetype_policy=get_archetype_policy("core_default", {"enabled": True}),
    ).should_sell


@pytest.mark.parametrize("reopened", [False, True])
def test_the_minimum_hold_ends_on_live_s_day(monkeypatch, reopened):
    minimum = sim._MIN_DAYS_HELD_BEFORE_VALUE_EXIT
    for key in ("cooldown_days_after_sell", "cooldown_days_after_stopout"):
        monkeypatch.setitem(sim.BACKTEST_PARAMS, key, 1)
    for gap in (minimum - 1, minimum, minimum + 1):
        # Bought on day 0; with `reopened`, sold at a profit the next day and bought back later.
        start = [0, 1, 40] if reopened else [0]
        days = np.array([*start, start[-1] + gap])
        quality = np.full((len(days), 1), 0.5)
        quality[-1] = -0.25
        pre = _pre(quality, dates=_dates(days))
        if reopened:
            pre.prices[1] = 200.0
        pre.prices[-1] = 90.0
        args = dict(params=_params(sell_weak=WEAK), rebalance_frequency_days=1, exit_check_frequency_days=1)
        sold = (len(days) - 1, "weak_value") in _sells(_run(pre, **args))
        assert sold is _live_allows(gap, reopened), gap
        # Three or four sessions were never enough before.
        assert (len(days) - 1, "weak_value") not in _sells(_run(pre, calendar_hold_days=False, **args))


def test_the_trade_log_keeps_sessions():
    quality = np.full((31, 1), 0.5)
    quality[25:] = -0.25
    pre = _pre(quality)
    pre.prices[3:] = 90.0
    sale = next(t for t in _run(pre, params=_params(sell_weak=WEAK)).trade_log if t.side == "sell")
    assert (int(sale.date), sale.hold_days) == (25, 25)


def test_the_opportunity_cost_exit_uses_the_same_clock(monkeypatch):
    """Day 10 is two weeks after the buy: 13 whole days at the hour of the run, but 10 sessions."""
    monkeypatch.setattr(sim, "_MIN_HOLD_DAYS", 13)
    monkeypatch.setitem(sim.EXIT_DECISION_PARAMS, "opportunity_cost", {
        "enabled": True, "stall_max_days": 4, "reclaim_band": 0.03, "progress_momentum_floor": 9.0})
    pre = _pre(np.full((21, 1), 0.5))
    pre.prices[1:] = 90.0  # no new high after the buy
    args = dict(oc_enabled_override=True)
    assert _sells(_run(pre, **args))[0] == (10, "opportunity_cost")
    assert _sells(_run(pre, calendar_hold_days=False, **args))[0] == (15, "opportunity_cost")


# ── the first weak check ──────────────────────────────────────────────────────────────────


def test_the_second_weak_check_counts_from_the_first_weak_score(monkeypatch):
    """Week 1 is weak but the adjustment floors hold the name; week 2 would sell. Live's streak is
    two by then (`weak_streak_next`), the old simulator's one."""
    policy = {"thesis_exit_requires_confirmation": True, "minimum_hold_days": 0}
    monkeypatch.setattr(sim, "ARCHETYPE_PARAMS",
                        {"enabled": True, **dict.fromkeys(ARCHETYPE_LABELS, policy)})
    monkeypatch.setattr(sim, "_MIN_DAYS_HELD_BEFORE_VALUE_EXIT", 0)
    hard = float(sim.EXIT_DECISION_PARAMS["hard_exit_score_below"])
    weak_line = hard + 0.2
    quality = np.full((21, 1), 0.9)
    quality[5:10], quality[10:] = hard + 0.1, hard - 0.01
    pre = _pre(quality)
    pre.prices[3:5], pre.prices[5:10], pre.prices[10:] = 100.0, 120.0, 90.0
    args = dict(params=_params(sell_weak=weak_line), archetype_aware=True)
    first = SellDecisionEngine().evaluate(
        "S0", {"quantity": 1, "price": 120.0, "average_buy_price": 100.0, "percent_change": "20"},
        pd.Series({"value_metric": sim.SELL_RULES["sell_weak_value_below"] - 0.01,
                   "quality_score": 0.5, "yield_trap_flag": False}),
        archetype_policy=get_archetype_policy("quality_compounder", {"enabled": True, "quality_compounder": policy}),
    )
    assert not first.should_sell and first.weak_streak_next == 1
    assert _sells(_run(pre, **args))[0] == (10, "weak_value")
    assert _sells(_run(pre, any_weak_score_counts=False, **args))[0] == (15, "weak_value")


def test_all_five_off_trades_as_before():
    """The switches are the only way in: with all off, none of the five inputs is read."""
    quality = np.full((21, 3), [0.5, 0.45, 0.4])
    pre = _pre(quality, below=[1], etf_symbols=("QQQ", "SPY", "VTI"))
    pre.prices[3:, 0], pre.prices[6:, 2] = 200.0, 40.0
    plain = pre._replace(above_200dma_daily=None, rs_6m_daily=None, dates=None)
    assert _run(pre, **OFF).trade_log == _run(plain, **OFF).trade_log
    assert _run(pre).trade_log != _run(pre, **OFF).trade_log


# ── stored vectors: the same number meant sessions before ─────────────────────────────────


def test_a_stored_vector_that_moves_a_minimum_hold_needs_the_unit(tmp_path):
    import json

    from tuning import tuner
    from tuning.constants import _CONFIG_PATH_TO_PARAM_IDX, _current_params

    incumbent = _current_params()
    slot = _CONFIG_PATH_TO_PARAM_IDX["archetype_management.core_default.minimum_hold_days"]
    lead = incumbent.copy()
    lead[0] += 0.1
    path = tmp_path / "lead.npy"
    np.save(path, lead)
    assert "lead:lead" in tuner._load_lead_vectors([str(path)], incumbent)  # no hold moved
    lead[slot] += 3
    np.save(path, lead)
    with pytest.raises(ValueError, match=r"core_default\.minimum_hold_days.*calendar days"):
        tuner._load_lead_vectors([str(path)], incumbent)
    for bad in ("{", "[]", json.dumps({"hold_unit": "sessions"})):
        path.with_suffix(".json").write_text(bad)
        with pytest.raises(ValueError, match="calendar days"):
            tuner._load_lead_vectors([str(path)], incumbent)
    path.with_suffix(".json").write_text(json.dumps({"hold_unit": "calendar_days"}))
    assert tuner._load_lead_vectors([str(path)], incumbent)["lead:lead"][slot] == lead[slot]
    # An unreadable file is still skipped.
    assert tuner._load_lead_vectors([str(tmp_path / "none.npy")], incumbent) == {}


def test_a_refused_lead_stops_the_tune_before_any_search(tmp_path, monkeypatch):
    from tuning import tuner
    from tuning.constants import _CONFIG_PATH_TO_PARAM_IDX, _current_params

    lead = _current_params()
    lead[_CONFIG_PATH_TO_PARAM_IDX["archetype_management.core_default.minimum_hold_days"]] += 3
    path = tmp_path / "lead.npy"
    np.save(path, lead)
    monkeypatch.setattr(tuner, "load_and_precompute", lambda *a, **k: _pre(np.full((400, 2), 0.5)))
    monkeypatch.setattr(tuner, "_run_single", lambda *a, **k: pytest.fail("searched first"))
    with pytest.raises(ValueError, match="calendar days"):
        tuner.run_auto_tune(n_days=400, lead_vector_paths=[str(path)])


def test_a_selected_lead_says_its_unit(tmp_path):
    import json

    from tuning import tuner
    from tuning.constants import _current_params

    path = tmp_path / "leads_selected_9d.npy"
    original, tuner._selected_lead_path = tuner._selected_lead_path, lambda n_days: path
    try:
        tuner._save_selected_lead(_current_params(), 9, _pre(np.full((9, 1), 0.5)))
    finally:
        tuner._selected_lead_path = original
    assert json.loads(path.with_suffix(".json").read_text())["hold_unit"] == "calendar_days"


def test_the_evolution_archive_cannot_bring_a_minimum_hold_back():
    from research.evolution.seed_domain import Space

    with pytest.raises(ValueError, match="Unknown or operator-frozen gene"):
        Space({}).effective({"archetype_management.core_default.minimum_hold_days": 30}, original=True)
