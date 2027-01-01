"""D18 — the dashboard and the watch alerts must say what the live sell path will do.

With archetype_management on, a stock sells on its type's levels, so every message about an
exit must quote those levels, and the dashboard's EXIT must be the sell cycle's own decision."""

import itertools
import logging
import random
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import core.utils
import portfolio.manager as mg
import portfolio.sell_engine as se
from portfolio.position_archetypes import _DEFAULT_POLICIES, get_archetype_policy
from portfolio.position_rationale import build_position_rationale
from portfolio.sell_engine import evaluate_sell_candidate
from reporting import position_watch as pw
from tests.test_live_path_audit_fixes import quiet_manager  # noqa: F401 - shared fixture
from util import EXIT_DECISION_PARAMS, SELL_RULES

ARCHETYPE_PARAMS = mg.ARCHETYPE_PARAMS


@pytest.fixture
def typed(monkeypatch):
    monkeypatch.setitem(ARCHETYPE_PARAMS, "enabled", True)


# ── messages ────────────────────────────────────────────────────────────────────────────

TYPES = [None, *_DEFAULT_POLICIES]


def _holding(gain, *, price=100.0, **extra):
    return {"price": price, "current_price": price, "quantity": 1.0, "percent_change": 100 * gain,
            "average_buy_price": price / (1 + gain), **extra}


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("name", TYPES)
@pytest.mark.parametrize("regime", [None, "defensive"])
def test_quoted_levels_are_the_engines_own(monkeypatch, enabled, name, regime):
    """Every decision a price level takes alone must be the one the quoted level predicts."""
    from portfolio.exit_levels import exit_levels, kept_as_cheap

    monkeypatch.setitem(ARCHETYPE_PARAMS, "enabled", enabled)
    policy = get_archetype_policy(name, ARCHETYPE_PARAMS) if name else None
    levels = exit_levels(policy, regime)
    # Off the round values: a gain exactly on a level is a float-rounding coin toss.
    edges = sorted({*(np.linspace(-0.6, 1.2, 37) + 3e-4), *(x + e for x in (
        levels.stop_loss, levels.take_profit) for e in (-1e-3, 1e-3))})
    falls = sorted({0.0, *np.linspace(-0.5, -0.05, 10),
                    levels.trailing_stop - 1e-3, levels.trailing_stop + 1e-3})
    seen = set()
    for gain, fall, score in itertools.product(edges, falls, (0.3, 5.0)):
        holding, peak = _holding(gain), 100.0 / (1 + fall)
        metrics = pd.Series({"value_metric": score, "quality_score": 0.5})
        got = evaluate_sell_candidate("X", holding, metrics, peak, policy, regime=regime)
        kind = got["reason"].split(":")[0].split(" (")[0]
        if gain <= levels.stop_loss:
            want = "stop loss breached"
        elif levels.trail_hit(100.0, peak, holding["average_buy_price"], gain) is not None:
            want = "trailing stop"
        elif gain >= levels.take_profit and not kept_as_cheap(score):
            want = "take profit triggered"
        else:
            want = None
        if want:
            assert kind == want, (gain, fall, score)
            seen.add(want)
        else:
            assert kind not in ("stop loss breached", "trailing stop", "take profit triggered")
    assert len(seen) == 3


def _dashboard(monkeypatch, name, holding, peak, **scores):
    """Dashboard state for a holding the classifier gives type `name`."""
    import portfolio.exit_levels as el

    monkeypatch.setattr(el, "holding_policy",
                        lambda *a: get_archetype_policy(name, ARCHETYPE_PARAMS))
    metrics = pd.Series({"value_metric": 0.9, "quality_score": 0.5, "momentum_score": 0.1,
                         "reliability_score": 1.0, **scores})
    return build_position_rationale("X", "active", holding, metrics, None, peak, 0.9)


@pytest.mark.parametrize("name", _DEFAULT_POLICIES)
def test_dashboard_exits_on_the_types_trail(typed, monkeypatch, name):
    trail = get_archetype_policy(name, ARCHETYPE_PARAMS).trailing_stop_pct
    armed = float(SELL_RULES["trailing_stop_arm_gain"])
    gain = (1 + armed + 0.3) * (1 + trail - 0.01) - 1
    out = _dashboard(monkeypatch, name, _holding(gain), 100.0 / (1 + trail - 0.01))
    assert out.state == "EXIT" and out.state_reason.startswith("Trailing stop")
    assert f"{trail:+.1%}" in out.state_reason and name.replace("_", " ") in out.state_reason
    out = _dashboard(monkeypatch, name, _holding(gain), 100.0 / (1 + trail + 0.01))
    assert not out.state_reason.startswith("Trailing stop")


def test_dashboard_reads_the_broker_price(typed, monkeypatch):
    """The score file's price is missing or days old; the bot sells on the broker's."""
    policy = get_archetype_policy("core_default", ARCHETYPE_PARAMS)
    peak = 100.0 / (1 + policy.trailing_stop_pct - 0.01)
    for stale in ({}, {"current_price": peak}):
        holding = {k: v for k, v in _holding(0.45).items() if k != "current_price"} | stale
        out = _dashboard(monkeypatch, "core_default", holding, peak)
        assert out.state_reason.startswith("Trailing stop"), stale


def test_dashboard_respects_the_arm_level_and_the_wider_stop(typed, monkeypatch):
    stop = SELL_RULES["stop_loss_pct"]
    out = _dashboard(monkeypatch, "quality_compounder", _holding(stop - 0.03), 110.0)
    assert out.state != "EXIT", "this type holds through the general stop"
    out = _dashboard(monkeypatch, "core_default", _holding(stop - 0.03), 110.0)
    assert out.state == "EXIT" and out.state_reason.startswith("Stop loss")
    out = _dashboard(monkeypatch, "core_default", _holding(-0.1), 100.0 / 0.5)
    unarmed = 0.9 / 0.5 < 1 + float(SELL_RULES["trailing_stop_arm_gain"])
    assert out.state_reason.startswith("Trailing stop") is not unarmed


def test_dashboard_shows_the_take_profit_the_bot_will_take(typed, monkeypatch):
    level = get_archetype_policy("fund", ARCHETYPE_PARAMS).harvest_profit_threshold
    holding = _holding(level + 0.01)
    out = _dashboard(monkeypatch, "fund", holding, 100.0, value_metric=0.3)
    assert out.state == "EXIT" and out.state_reason.startswith("Take profit")
    assert f"fund level {level:+.1%}" in out.state_reason
    out = _dashboard(monkeypatch, "fund", holding, 100.0, value_metric=9.0)
    assert out.state != "EXIT", "still cheap: the bot holds"


def _watch(name, holding, **kw):
    from portfolio.exit_levels import exit_levels

    levels = {"X": exit_levels(get_archetype_policy(name, ARCHETYPE_PARAMS))}
    return {e["type"]: e["detail"] for e in pw.build_watch_events(
        {"X": holding}, None, None, levels=levels, **kw)}


def test_watch_quotes_the_types_levels(typed):
    fund = get_archetype_policy("fund", ARCHETYPE_PARAMS)
    gain = fund.harvest_profit_threshold + 0.01
    events = _watch("fund", _holding(gain))
    assert f"+{fund.harvest_profit_threshold:.0%} fund full-exit" in events["take_profit_reached"]
    cheap = _watch("fund", _holding(gain), scores={"X": 9.0})["take_profit_reached"]
    assert "the take-profit rule does not sell" in cheap
    deep = _watch("fund", _holding(SELL_RULES["stop_loss_pct"] - 0.03))
    assert "stop_breach" not in deep


def test_watch_reports_the_trailing_stop(typed):
    policy = get_archetype_policy("core_default", ARCHETYPE_PARAMS)
    peak = 100.0 / (1 + policy.trailing_stop_pct - 0.01)
    events = _watch("core_default", _holding(0.45), peaks={"X": peak})
    assert f"{policy.trailing_stop_pct:.0%} core default trailing stop" in (
        events["trailing_stop_breach"])
    assert "trailing_stop_breach" not in _watch("core_default", _holding(0.45), peaks={"X": 101.0})


def test_daily_watch_reads_what_the_sell_cycle_reads(typed, monkeypatch, tmp_path):
    import data.cache as dc

    monkeypatch.setattr("strategy.regimes.detector.get_current_regime", lambda: "bullish")
    monkeypatch.setattr(dc, "DATA_DIRECTORY", str(tmp_path))
    frame = pd.DataFrame({"symbol": ["X"], "value_metric": [0.3], "instrument_type": ["etp"]})
    monkeypatch.setattr(mg, "_read_data_or_none", lambda name: frame)
    peaks = tmp_path / "peaks.csv"
    pd.DataFrame({"symbol": ["X"], "peak_price": [150.0]}).to_csv(peaks, index=False)
    monkeypatch.setattr(mg.PortfolioManager, "_PEAK_PRICES_CSV", str(peaks))
    etf = sorted(mg.ETFS)[0]
    held = {"X": _holding(0.47), etf: _holding(0.47)}
    assert set(pw._deciding_inputs(held, None)[0]) == {"X"}
    events = pw.run_position_watch(held)
    details = {(e["symbol"], e["type"]): e["detail"] for e in events}
    assert "fund trailing stop" in details["X", "trailing_stop_breach"]
    assert "fund full-exit" in details["X", "take_profit_reached"]
    assert set(details) == {("X", "trailing_stop_breach"), ("X", "take_profit_reached")}, (
        "a core ETF never gets a stock type's levels")


def test_unclassifiable_holding_shows_the_general_levels(typed, monkeypatch, caplog):
    """The live engine gets no policy for it, so the general levels are the deciding ones."""
    from portfolio import exit_levels as el

    def boom(*a, **k):
        raise ValueError("forced")

    monkeypatch.setattr(el, "classify_archetype", boom)
    with caplog.at_level(logging.WARNING):
        levels = el.exit_levels(el.holding_policy("X", None))
    assert "Archetype classification failed for X" in caplog.text
    assert (levels.trailing_stop, levels.source) == (SELL_RULES["trailing_stop_pct"], "general")


# ── holdings and signals the bot does not act on ────────────────────────────────────────


@pytest.fixture
def pinned(typed, monkeypatch):
    """PINNED is on the list the live engine reads; X is not."""
    monkeypatch.setattr(se, "CONVICTION_HOLDS", frozenset({"PINNED"}))


CASES = {  # gain, fall from the peak
    "stop_breach": (-0.60, -0.60), "trailing_stop_breach": (0.20, -0.45),
    "take_profit_reached": (2.0, 0.0), "stop_near": (-0.16, -0.20),
}


def _stop_gain(kind, gain):
    return SELL_RULES["stop_loss_pct"] + 0.01 if kind == "stop_near" else gain


@pytest.mark.parametrize("kind", CASES)
@pytest.mark.parametrize("symbol", ["PINNED", "pinned", "ETF", "X"])
def test_watch_says_what_the_bot_will_do(pinned, monkeypatch, symbol, kind):
    import portfolio.exit_levels as el

    monkeypatch.setattr(el, "ETFS", ["ETF"])
    policy = get_archetype_policy("core_default", ARCHETYPE_PARAMS)
    gain, fall = _stop_gain(kind, CASES[kind][0]), CASES[kind][1]
    events = pw.build_watch_events({symbol: _holding(gain)}, None, None,
                                   levels={symbol: el.exit_levels(policy)},
                                   peaks={symbol: 100.0 / (1 + fall)}, scores={symbol: 0.3})
    detail = {e["type"]: e["detail"] for e in events}[kind]
    assert ("the bot will not sell it" in detail) == (symbol.upper() == "PINNED")
    assert ("stock sell rules do not apply" in detail) == (symbol == "ETF")
    if symbol != "X":
        assert "would sell" not in detail and "until Wednesday" not in detail
    engine = evaluate_sell_candidate(symbol, _holding(gain), None, 100.0 / (1 + fall), policy)
    if symbol != "ETF" and kind != "stop_near":  # the sell cycle skips ETFs before the engine
        assert engine["should_sell"] == (symbol == "X")


@pytest.mark.parametrize("kind", ["stop_breach", "trailing_stop_breach", "take_profit_reached"])
def test_dashboard_never_says_exit_for_a_pinned_holding(pinned, monkeypatch, kind):
    import portfolio.exit_levels as el

    monkeypatch.setattr(el, "holding_policy",
                        lambda *a: get_archetype_policy("core_default", ARCHETYPE_PARAMS))
    gain, fall = CASES[kind]
    metrics = pd.Series({"value_metric": 0.3, "quality_score": 0.5, "momentum_score": 0.1,
                         "reliability_score": 1.0})
    out = {s: build_position_rationale(s, "active", _holding(gain), metrics, None,
                                       100.0 / (1 + fall), 0.9) for s in ("PINNED", "X")}
    assert out["X"].state == "EXIT"
    assert out["PINNED"].state == "WATCH" and not out["PINNED"].exit_reason
    assert "the bot will not sell it" in out["PINNED"].state_reason
    assert out["X"].state_reason in out["PINNED"].state_reason, "the signal itself stays visible"


# ── the announcement against the real sell cycle ────────────────────────────────────────

NOT_SELLING, CANNOT_TELL = "The bot is not selling", "Cannot tell if the bot will sell"
# days ago: broker date, recorded buys, recorded sale; can the saved data settle the date?
DATES = {
    "old": (200, [200], None, True),
    "add-on": (200, [200, 5], None, True),
    "re-buy": (400, [400, 5], 100, True),
    "old re-buy": (400, [400, 90], 100, True),
    "part sold, then added": (400, [400, 50, 5], 50, True),
    "new": (5, [5], None, False),
    "bought elsewhere": (200, [], None, False),
    "bought elsewhere, new": (3, [], None, False),
}
KINDS = {
    "tech": {"sector": "Technology", "industry": "Software"},
    "fund": {"instrument_type": "etp"},
    "utility": {"sector": "Utilities", "industry": "Electric Utilities", "income_score": 0.5},
    "compounder": {"sector": "Technology", "industry": "Software", "quality_score": 0.8,
                   "market_cap": 3e11},
}


def _day(ago):
    return str((pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=ago)).date())


class _Desk:
    """One set of holdings, seen by the real sell cycle and by the dashboard."""

    def __init__(self, monkeypatch, make_manager, cases, regime="bullish", pins=()):
        import portfolio.buy_context as bc
        import portfolio.thesis_confirm_tracker as tracker
        from portfolio.decision_logger import _universe_rank_pct

        self.cases, self.regime = cases, regime
        self.holdings, self.peaks, rows, buys, sells, context, streaks = {}, {}, [], [], [], [], {}
        for symbol, c in cases.items():
            broker, bought, sale, _ = DATES[c["dates"]]
            self.holdings[symbol] = {
                "price": "100.0", "quantity": "1.0", "equity": "100.00",
                "percent_change": f"{100 * c['gain']:.2f}",
                "average_buy_price": f"{100 / (1 + c['gain']):.4f}",
                "created_at": f"{_day(broker)}T00:00:00+00:00"}
            self.peaks[symbol] = 100 / (1 + c["fall"])
            rows.append({"symbol": symbol, "value_metric": c["score"], "income_score": 0.0,
                         "quality_score": c["quality"], "momentum_score": c["momentum"],
                         "reliability_score": c["reliability"], "yield_trap_flag": False,
                         **KINDS[c["kind"]]})
            buys += [{"symbol": symbol, "bought_date": _day(d)} for d in bought]
            if sale:
                sells.append({"symbol": symbol, "sell_date": _day(sale), "was_loss": False})
            if bought:  # the page's context file can carry the date of the add-on
                context.append({"symbol": symbol, "buy_date": _day(bought[-1]),
                                "composite_score_at_buy": 0.5, "universe_rank_pct_at_buy": 0.8})
            if c["streak"]:
                streaks[symbol] = c["streak"]
        filler = pd.DataFrame({"symbol": [f"F{i}" for i in range(200)],
                               "value_metric": np.linspace(-0.6, 1.4, 200)})
        self.agg = pd.concat([pd.DataFrame(rows), filler], ignore_index=True)
        self.context = {r["symbol"]: r for r in context}
        self.rank = {s: _universe_rank_pct(s, self.agg) for s in cases}
        pm_cls = mg.PortfolioManager
        pd.DataFrame(buys, columns=["symbol", "bought_date"]).to_csv(
            pm_cls._BUY_HISTORY_CSV, index=False)
        pd.DataFrame(sells, columns=["symbol", "sell_date", "was_loss"]).to_csv(
            pm_cls._SELL_HISTORY_CSV, index=False)
        monkeypatch.setattr(se, "CONVICTION_HOLDS", frozenset(pins))
        monkeypatch.setattr(mg, "_read_data_or_none", lambda name: self.agg)
        monkeypatch.setattr(bc, "load_buy_context", lambda: pd.DataFrame(context))
        raw = core.utils.load_config_raw()  # parsed again for every review otherwise: slow
        monkeypatch.setattr(core.utils, "load_config_raw", lambda *a, **k: raw)
        pm, broker = make_manager({s: dict(h) for s, h in self.holdings.items()})
        pm._harvest = SimpleNamespace(route_proceeds=lambda *a, **k: None)
        monkeypatch.setattr(mg, "get_current_regime", lambda: regime)
        pd.DataFrame(self.peaks.items(), columns=["symbol", "peak_price"]).to_csv(
            pm_cls._PEAK_PRICES_CSV, index=False)
        tracker.save_weak_streak(streaks)
        self.pages = {"broker date": self._page(saved=False), "saved file": self._page(saved=True)}
        pm.sell_cycle()
        self.sold = set(broker.sold)

    def _page(self, saved):
        by_symbol, out = self.agg.set_index("symbol", drop=False), {}
        for symbol, held in self.holdings.items():
            if saved:  # what the saved holdings file keeps: no price, no purchase date
                held = {k: float(held[k]) if k in held else float("nan")
                        for k in mg._HOLDINGS_SCHEMA[2:9]}
            out[symbol] = build_position_rationale(
                symbol, "active", held, by_symbol.loc[symbol], self.context.get(symbol),
                self.peaks[symbol], self.rank[symbol], None, self.regime)
        return out


def _case(**kw):
    return {"gain": -0.10, "fall": 0.0, "score": -0.30, "quality": -0.22, "momentum": -0.25,
            "reliability": 1.0, "kind": "tech", "dates": "old", "streak": 0, **kw}


@pytest.fixture
def desk(typed, monkeypatch, quiet_manager):  # noqa: F811
    return lambda cases, **kw: _Desk(monkeypatch, quiet_manager, cases, **kw)


@pytest.mark.parametrize("regime", ["bullish", "defensive"])
def test_the_page_says_what_the_sell_cycle_does(desk, regime):
    """Both directions: no EXIT for a holding the bot keeps, no silence about one it sells."""
    grid = itertools.product(
        (-0.5, -0.33, -0.27, -0.1, -0.02, 0.15, 0.5, 1.2), (0.0, -0.17, -0.3), (-0.3, -0.1, 0.2, 0.9),
        (-0.3, -0.22, 0.42), (-0.25, 0.25), (0.3, 1.0), KINDS, DATES, (0, 2))
    names = ("gain", "fall", "score", "quality", "momentum", "reliability", "kind", "dates", "streak")
    picked = random.Random(18).sample(list(grid), 600)
    cases = {f"Q{i}": dict(zip(names, values, strict=True)) for i, values in enumerate(picked)}
    pins = {s for i, s in enumerate(cases) if i % 11 == 0}
    d = desk(cases, regime=regime, pins=pins)
    seen = set()
    for page, rationale in d.pages.items():
        for symbol, r in rationale.items():
            case, sold = cases[symbol], symbol in d.sold
            where = (page, r.state, r.state_reason, case)
            if r.state_reason.startswith(CANNOT_TELL):
                assert page == "saved file" and not DATES[case["dates"]][3], where
                assert r.state == "WATCH", where
                seen.add(("cannot tell", sold))
                continue
            assert (r.state == "EXIT") == sold, where
            assert not (sold and NOT_SELLING in r.state_reason), where
            seen.add((page, r.state == "EXIT", case["reliability"] < 0.6, case["dates"]))
    assert not d.sold & pins
    assert {("cannot tell", True), ("cannot tell", False)} <= seen, "only said when it can go either way"
    for page, low, dates in itertools.product(d.pages, (True, False), DATES):
        assert (page, True, low, dates) in seen and (page, False, low, dates) in seen


def _wait():
    """The minimum hold of the type _case() gets."""
    from portfolio.exit_levels import exit_levels, holding_policy

    return exit_levels(holding_policy("X", pd.Series({
        "value_metric": -0.3, "quality_score": -0.22, "momentum_score": -0.25,
        **KINDS["tech"]}))).min_days_held


def test_a_weak_score_counts_days_as_the_bot_does(desk):
    """An add-on buy does not restart the minimum hold; a re-buy does."""
    d = desk({n.upper().replace(" ", "_"): _case(dates=n) for n in DATES})
    assert d.sold == {"OLD", "ADD-ON", "OLD_RE-BUY", "BOUGHT_ELSEWHERE"}
    for page in d.pages.values():
        assert page["ADD-ON"].state == "EXIT"
        assert page["RE-BUY"].state_reason.startswith(NOT_SELLING)
        assert f"held 5 of {_wait()} days" in page["RE-BUY"].state_reason
    saved = {s: r for s, r in d.pages["saved file"].items() if CANNOT_TELL in r.state_reason}
    assert set(saved) == {"NEW", "BOUGHT_ELSEWHERE", "BOUGHT_ELSEWHERE,_NEW"}
    assert "first recorded purchase is 5 days old" in saved["NEW"].state_reason
    assert saved["NEW"].decision_output is None, "no card may say EXIT where nobody can tell"
    assert "no purchase is recorded" in saved["BOUGHT_ELSEWHERE"].state_reason
    assert not any(CANNOT_TELL in r.state_reason for r in d.pages["broker date"].values())


def test_the_minimum_hold_ends_on_the_same_day(desk):
    wait = _wait()
    edges = {f"D{n}": n for n in (wait - 1, wait, wait + 1)}
    for name, days in edges.items():
        DATES[name] = (400, [400, days], 100, True)
    try:
        d = desk({n: _case(dates=n) for n in edges})
    finally:
        for name in edges:
            del DATES[name]
    assert d.sold == {f"D{wait}", f"D{wait + 1}"}
    assert {s for s, r in d.pages["broker date"].items() if r.state == "EXIT"} == d.sold
    saved = d.pages["saved file"]
    assert saved[f"D{wait - 1}"].state_reason.startswith(NOT_SELLING)
    assert saved[f"D{wait}"].state_reason.startswith(CANNOT_TELL), "the order can fill later that day"
    assert saved[f"D{wait + 1}"].state == "EXIT"


def test_low_reliability_is_a_note_not_a_reason_to_hide_a_sale(desk):
    steady = {"gain": -0.05, "quality": 0.12, "momentum": 0.0}
    d = desk({"LOW": _case(reliability=0.3, **steady), "FINE": _case(**steady)})
    for page in d.pages.values():
        assert d.sold == {s for s, r in page.items() if r.state == "EXIT"} == {"LOW", "FINE"}
        assert "Data reliability is low (0.30)" in page["LOW"].state_reason
        assert "reliability" not in page["FINE"].state_reason


def test_a_second_weak_check_still_due(desk):
    d = desk({"FIRST": _case(kind="compounder"), "SECOND": _case(kind="compounder", streak=1)})
    page = d.pages["saved file"]
    assert "FIRST" not in d.sold
    assert "weak weekly checks in a row (0 so far)" in page["FIRST"].state_reason
    assert NOT_SELLING not in page["SECOND"].state_reason


@pytest.mark.parametrize("name, case, pins", [
    ("waits", {"dates": "re-buy"}, ()),
    ("pinned", {}, ("X",)),
    ("check due", {"kind": "compounder"}, ()),
])
def test_the_review_is_not_asked_about_a_signal_the_bot_ignores(desk, name, case, pins):
    """Live never asks it there. Its answer would replace the reason the bot is not selling."""
    d = desk({"X": _case(gain=0.10, momentum=0.25, **case)}, pins=pins)
    for r in d.pages.values():
        assert r["X"].state == "WATCH" and r["X"].state_reason.startswith(NOT_SELLING)
        assert r["X"].decision_output is None
    d = desk({"X": _case(gain=0.10, momentum=0.25)})
    assert d.pages["saved file"]["X"].decision_output.action not in ("EXIT", "WATCH")


def test_a_trim_is_announced_as_a_trim(desk, monkeypatch):
    monkeypatch.setitem(EXIT_DECISION_PARAMS, "trim_enabled", True)
    low = float(EXIT_DECISION_PARAMS["trim_score_below"])
    assert low > SELL_RULES["sell_weak_value_below"]
    decision = evaluate_sell_candidate("X", _holding(0.7), pd.Series({"value_metric": low - 1e-3}))
    assert decision["exit_type"] == "trim_exit"
    out = build_position_rationale("X", "active", _holding(0.7),
                                   pd.Series({"value_metric": low - 1e-3}), None, 100.0, 0.5)
    assert out.state == "TRIM" and "partial exit" in out.state_reason


@pytest.mark.parametrize("broken", [
    "portfolio.decision_adjustment_engine.DecisionAdjustmentEngine.adjust",
    "portfolio.exit_analysis.compute_exit_analysis",
])
def test_a_failing_review_sells_as_in_live(desk, monkeypatch, broken):

    def boom(*a, **k):
        raise ValueError("forced")

    monkeypatch.setattr(broken, boom)
    d = desk({"X": _case(gain=0.10, momentum=0.25)})
    assert d.sold == {"X"} and all(p["X"].state == "EXIT" for p in d.pages.values())


def test_the_review_level_and_a_low_rank_are_not_sales(typed, monkeypatch):
    from portfolio import position_rationale as pr

    sell = SELL_RULES["sell_weak_value_below"]
    monkeypatch.setattr(pr, "_pi_config", lambda: {"exit_score_below": sell + 0.5})
    for score, rank, said in ((sell + 0.01, 0.9, "review level"), (sell + 0.49, 0.9, "review level"),
                              (9.0, 0.05, "no rank rule")):
        metrics = pd.Series({"value_metric": score, "quality_score": 0.5, "momentum_score": 0.0})
        assert not evaluate_sell_candidate("X", _holding(0.0), metrics, 100.0)["should_sell"]
        out = build_position_rationale("X", "active", _holding(0.0), metrics, None, 100.0, rank)
        assert out.state == "WATCH" and said in out.state_reason
        assert out.state_reason.startswith(NOT_SELLING)


def test_the_portfolio_page_after_an_add_on(desk, monkeypatch):
    """Through the page's own table, from the columns the saved holdings file has."""
    from ui.components.portfolio import _enrich_holdings

    monkeypatch.setattr("strategy.regimes.detector.get_current_regime", lambda: "bullish")
    d = desk({"ADDED": _case(dates="add-on"), "BACK": _case(dates="re-buy")})
    saved = pd.DataFrame([{"symbol": s, **{k: h.get(k) for k in mg._HOLDINGS_SCHEMA[2:9]}}
                          for s, h in d.holdings.items()])
    for col in saved.columns[1:]:
        saved[col] = pd.to_numeric(saved[col], errors="coerce")
    page = _enrich_holdings(saved, d.agg, pd.DataFrame(d.context.values()), d.peaks, []
                            ).set_index("symbol")
    assert dict(page["state"]) == {"ADDED": "EXIT", "BACK": "WATCH"} and d.sold == {"ADDED"}
    assert dict(page["holding_days"]) == {"ADDED": 200, "BACK": 5}


def test_the_watch_uses_the_peak_the_sell_cycle_will_use(typed, monkeypatch):
    """No stored peak yet: the sell cycle starts from the cost, which matters once the trail
    is armed from the first day."""
    monkeypatch.setattr(se, "_TRAIL_ARM_GAIN", 0.0)
    monkeypatch.setattr(mg, "_read_data_or_none", lambda name: None)
    _, peaks, *_ = pw._deciding_inputs({"X": _holding(-0.25)}, None)
    assert peaks["X"] == pytest.approx(100 / 0.75)
