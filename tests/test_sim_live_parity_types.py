"""D22: the simulator types a holding as live does, at every rebalance, and sells on that run's scores."""

import numpy as np
import pytest

import portfolio.position_archetypes as types_mod
from backtesting import simulator as sim
from backtesting.search_workspace import reuse_ranks
from portfolio.position_archetypes import ARCHETYPE_LABELS, classify_archetype
from portfolio.sell_engine import SellDecisionEngine
from tests.test_sim_live_parity_exits import LOOSE, _mk_precomp, _params

BEFORE = dict(type_value_score=False, type_every_rebalance=False, same_run_exit_scores=False)
DAYS = 21
GOOD, WEAK = 0.9, 0.12  # quality: a compounder's, and a name without one


@pytest.fixture(autouse=True)
def types_on(monkeypatch):
    """One easily recognised trail per type; no minimum hold, no second check."""
    policies = {
        label: {
            "trailing_stop_pct": -0.10 - 0.01 * i,
            "harvest_profit_threshold": 9.0,
            "minimum_hold_days": 0,
            "thesis_exit_requires_confirmation": False,
            "allow_deeper_drawdown": False,
        }
        for i, label in enumerate(ARCHETYPE_LABELS)
    }
    monkeypatch.setattr(sim, "ARCHETYPE_PARAMS", {"enabled": True, **policies})
    return policies


def _pre(quality, *, value=0.0, caps=None, **extra):
    quality = np.asarray(quality, dtype=float)
    shape = quality.shape
    daily = dict(
        pe_comp_daily=np.broadcast_to(value, shape).astype(float),
        pb_comp_daily=np.broadcast_to(value, shape).astype(float),
        income_scores_daily=np.zeros(shape),
        market_caps_daily=np.broadcast_to(5e11 if caps is None else caps, shape).astype(float),
    )
    return _mk_precomp(n_days=shape[0], n_stocks=shape[1], quality_daily=quality, **{**daily, **extra})


def _run(pre, params=None, **kw):
    args = dict(
        cs_params=LOOSE, archetype_aware=True, rebalance_frequency_days=5,
        exit_check_frequency_days=5, oc_enabled_override=False,
    )
    return sim.run_simulation(pre, _params() if params is None else params, **{**args, **kw})


def _types_read(monkeypatch, pre, **kw):
    """Arguments of every classification, in order."""
    seen, original = [], types_mod.classify_archetype_full_from_scores

    def record(**signals):
        seen.append(signals)
        return original(**signals)

    monkeypatch.setattr(types_mod, "classify_archetype_full_from_scores", record)
    result = _run(pre, **kw)
    return seen, result


def _live_type(pre, day, momentum, **missing):
    signals = {
        "quality_score": float(pre.quality_scores_daily[day, 0]),
        "income_score": float(pre.income_scores_daily[day, 0]),
        "value_score": float(pre.pe_comp_daily[day, 0]),
        "momentum_score": momentum,
        "market_cap": float(pre.market_caps_daily[day, 0]),
        "yield_trap_flag": False,
        "sector": pre.sector_labels[0],
    }
    # Live leaves a missing score out of the signals (portfolio.manager._archetype_signals).
    return classify_archetype({k: v for k, v in signals.items() if v == v}).archetype


def _buys(result):
    return [(int(t.date), t.archetype) for t in result.trade_log if t.side == "buy"]


def _sells(result):
    return [(int(t.date), t.exit_type) for t in result.trade_log if t.side == "sell"]


@pytest.mark.parametrize("quality", [0.4, np.nan])
def test_type_matches_live_with_the_value_score(quality):
    """Cheap name, mid cap: live calls it value_recovery, also when the quality is missing."""
    pre = _pre(np.full((DAYS, 1), quality), value=1.0, caps=5e9)
    arrays = sim._build_archetype_thresholds(
        pre, 1.0, -0.5, 0, params=_params(), lazy=True, with_value_score=True,
    )
    arrays["refresh"](0, np.array([0.2]))
    arrays["ensure"](np.array([True]))
    assert arrays["labels"][0] == _live_type(pre, 0, 0.2) == "value_recovery"


def test_a_missing_quality_is_live_s_zero():
    """Same name without a value: only the quality decides, and live reads a missing one as 0."""
    for cap in (1e9, 5e9, 5e10, 5e11):
        pre = _pre(np.full((DAYS, 1), np.nan), caps=cap)
        arrays = sim._build_archetype_thresholds(
            pre, 1.0, -0.5, 0, params=_params(), lazy=True, with_value_score=True,
        )
        arrays["refresh"](0, np.array([0.5]))
        arrays["ensure"](np.array([True]))
        assert arrays["labels"][0] == _live_type(pre, 0, 0.5)


def test_value_score_reaches_the_classifier_in_a_run(monkeypatch):
    pre = _pre(np.full((DAYS, 1), 0.4), value=0.8)
    after, _ = _types_read(monkeypatch, pre)
    assert {s["value_score"] for s in after} == {0.8}
    before, _ = _types_read(monkeypatch, pre, type_value_score=False)
    assert {s["value_score"] for s in before} == {None}


def test_value_score_is_the_one_the_composite_uses():
    pre = _pre(np.full((DAYS, 1), 0.4), value=0.9, value_penalty_daily=np.full((DAYS, 1), 0.3))
    params = _params(sw=(1.0, 0.0, 0.0, 0.0))
    value = sim._value_score_at_day(pre, params, 3)
    np.testing.assert_allclose(value, [0.6])
    np.testing.assert_array_equal(sim.score_stocks_at_day(pre, params, 3), value)


def _falls_after_it_changed(types_on):
    """Quality and size drop on day 7. The price first doubles (the trail is armed), then falls on
    day 10 by more than the new type's trail and less than the old one's."""
    quality = np.full((DAYS, 1), GOOD)
    quality[7:] = WEAK
    caps = np.where(quality == GOOD, 5e11, 5e8)
    pre = _pre(quality, caps=caps)
    momentum = float(sim._momentum_score_at_day(pre, _params(), 0)[0])
    old, new = _live_type(pre, 0, momentum), _live_type(pre, 10, momentum)
    assert old == "quality_compounder" != new
    types_on[old]["trailing_stop_pct"], types_on[new]["trailing_stop_pct"] = -0.5, -0.1
    pre.prices[3:10] = 200.0
    pre.prices[10:] = 160.0
    return pre, old, new


def test_type_is_read_anew_before_the_sell_checks(types_on, monkeypatch):
    pre, old, new = _falls_after_it_changed(types_on)
    monkeypatch.setitem(sim.ARCHETYPE_PARAMS, old, types_on[old])
    monkeypatch.setitem(sim.ARCHETYPE_PARAMS, new, types_on[new])
    params = _params(sell_weak=-9.0)
    after = _run(pre, params)
    sale = next(t for t in after.trade_log if t.side == "sell")
    assert (int(sale.date), sale.exit_type) == (10, "trailing_stop")
    assert (sale.archetype_at_entry, sale.archetype_at_exit) == (old, new)
    assert _sells(_run(pre, params, type_every_rebalance=False)) == []


def test_types_follow_the_rebalances_not_the_days(monkeypatch):
    """A quality that changes every day is read on rebalance days only, held names included."""
    quality = (0.60 + 0.01 * np.arange(DAYS))[:, None]
    seen, result = _types_read(monkeypatch, _pre(quality), exit_check_frequency_days=1)
    assert [s["quality_score"] for s in seen] == [pytest.approx(quality[d, 0]) for d in (0, 5, 10, 15, 20)]
    assert _buys(result)
    seen, _ = _types_read(monkeypatch, _pre(quality), type_every_rebalance=False)
    assert [s["quality_score"] for s in seen] == [pytest.approx(0.60)]


def test_a_name_that_cannot_be_typed_any_more_gets_the_general_levels(monkeypatch):
    original = types_mod.classify_archetype_full_from_scores

    def fails_later(**signals):
        if signals["quality_score"] < GOOD:
            raise ValueError("no type")
        return original(**signals)

    monkeypatch.setattr(types_mod, "classify_archetype_full_from_scores", fails_later)
    quality = np.full((DAYS, 1), GOOD)
    quality[5:] = 0.7
    pre = _pre(quality)
    pre.prices[3:10] = 200.0
    pre.prices[10:] = 170.0  # 15% off the peak: inside the general trail, beyond the type's 10%
    result = _run(pre, _params(trail=-0.9, take_profit=9.0, sell_weak=-9.0))
    assert _sells(result) == []
    assert result.archetype_classification_failures == 1  # one name, failing four times


def _trap_day(day=10):
    quality = np.full((DAYS, 1), 0.5)
    quality[day:] = 0.0
    traps = np.zeros(quality.shape, dtype=bool)
    traps[day:] = True
    return _pre(quality, yield_trap_mask_daily=traps)


def test_a_sale_uses_the_scores_of_its_own_run():
    """Live sells on the run that sees the weak score; the old simulator one rebalance later."""
    pre, params = _trap_day(), _params(sell_weak=0.2)
    live = SellDecisionEngine().evaluate(
        "S0", {"quantity": 1, "price": 100.0, "average_buy_price": 100.0, "percent_change": "0"},
        {"value_metric": -9.0, "quality_score": 0.0, "yield_trap_flag": True},
    )
    assert live.should_sell and "yield trap" in live.reason
    assert _sells(_run(pre, params))[0] == (10, "yield_trap")
    assert _sells(_run(pre, params, same_run_exit_scores=False))[0] == (15, "yield_trap")


def test_the_weak_score_check_reads_the_same_run_too(monkeypatch):
    monkeypatch.setattr(sim, "_MIN_DAYS_HELD_BEFORE_VALUE_EXIT", 1)
    quality = np.full((DAYS, 1), 0.5)
    quality[10:] = -0.25
    pre = _pre(quality)
    pre.prices[3:] = 90.0
    assert _sells(_run(pre, _params(sell_weak=0.2)))[0] == (10, "weak_value")
    late = _run(pre, _params(sell_weak=0.2), same_run_exit_scores=False)
    assert _sells(late)[0] == (15, "weak_value")


@pytest.mark.parametrize("day", [5, 10, 15])
def test_a_rebalance_sees_no_later_row_and_no_snapshot(day):
    """A run that ends on `day`, with today's snapshot scrambled, trades as the full run did."""
    rng = np.random.default_rng(3)
    n = 12
    quality = np.clip(0.4 + np.cumsum(rng.normal(0, 0.15, (DAYS, n)), axis=0), -0.5, 1.0)
    prices = 100 * np.exp(np.cumsum(rng.normal(0, 0.08, (DAYS, n)), axis=0))
    traps = rng.random((DAYS, n)) < 0.3
    pre = _pre(quality, value=rng.uniform(-1, 1, (DAYS, n)), prices=prices, yield_trap_mask_daily=traps)

    def cut(panel):
        return panel[: day + 1]

    daily = [f for f in pre._fields if f.endswith("_daily") and getattr(pre, f) is not None]
    shorter = pre._replace(
        **{f: cut(getattr(pre, f)) for f in (*daily, "prices", "etf_prices", "benchmark_prices")},
        pe_comp=rng.normal(size=n), pb_comp=rng.normal(size=n), quality_scores=rng.normal(size=n),
        income_scores=rng.normal(size=n), yield_trap_mask=rng.random(n) < 0.5,
        market_caps=rng.random(n) * 1e12, momentum_scores=rng.normal(size=n),
    )
    params = _params(sw=(0.3, 0.5, 0.0, 0.2), sell_weak=0.2)
    full = [t for t in _run(pre, params).trade_log if int(t.date) <= day]
    assert _run(shorter, params).trade_log == full
    assert any(t.side == "sell" for t in full) or day == 5


def test_reuse_in_a_search_keeps_each_vector_s_own_levels(types_on, monkeypatch):
    """The pool remembers types, not levels: the same name under another trail sells another way."""
    pre, old, new = _falls_after_it_changed(types_on)
    monkeypatch.setitem(sim.ARCHETYPE_PARAMS, old, types_on[old])
    params = _params(sell_weak=-9.0)
    with reuse_ranks():
        monkeypatch.setitem(sim.ARCHETYPE_PARAMS, new, {**types_on[new], "trailing_stop_pct": -0.5})
        assert _sells(_run(pre, params)) == []
        monkeypatch.setitem(sim.ARCHETYPE_PARAMS, new, types_on[new])
        seen, again = _types_read(monkeypatch, pre, params=params)
        assert seen == []  # every type came from the pool
        assert _sells(again)[0] == (10, "trailing_stop")


def test_the_three_switches_are_independent(monkeypatch):
    """Each one alone moves only its own part, and all three off is the old simulator."""
    pre = _trap_day()
    for name, n_types, with_value, sale in (
        (None, 1, False, 15),
        ("type_value_score", 1, True, 15),
        ("type_every_rebalance", 5, False, 15),
        ("same_run_exit_scores", 1, False, 10),
    ):
        switches = BEFORE if name is None else {**BEFORE, name: True}
        seen, result = _types_read(monkeypatch, pre, params=_params(sell_weak=0.2), **switches)
        assert len(seen) == n_types, name
        assert all((s["value_score"] is not None) is with_value for s in seen), name
        assert _sells(result)[0][0] == sale, name


def test_reuse_in_a_search_tells_two_value_scores_apart(monkeypatch):
    """Two vectors that differ only in the PE weight: same quality, income and momentum, another type."""
    pre = _pre(np.full((DAYS, 1), 0.4), caps=5e9)
    pre.pe_comp_daily[:] = 1.0  # cheap on earnings, not on book value
    on_earnings, on_book = _params(), _params()
    on_earnings[9], on_book[9] = 1.0, 0.0
    alone = [{t for _, t in _buys(_run(pre, p))} for p in (on_earnings, on_book)]
    assert alone[0] == {"value_recovery"} and alone[1] and alone[0] != alone[1]
    with reuse_ranks():
        assert [{t for _, t in _buys(_run(pre, p))} for p in (on_earnings, on_book)] == alone


def test_each_rebalance_reads_that_day_s_value_score(monkeypatch):
    daily = np.linspace(0.1, 0.9, DAYS)[:, None]
    seen, _ = _types_read(monkeypatch, _pre(np.full((DAYS, 1), 0.4), value=daily))
    assert [s["value_score"] for s in seen] == pytest.approx(daily[[0, 5, 10, 15, 20], 0])
