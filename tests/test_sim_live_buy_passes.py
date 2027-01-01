"""D24: a simulator rebalance buys what the real live run buys, pass by pass.

`replay` runs the simulator on invented prices and scores, rebuilds the account as it stood
before each rebalance, and puts it to the real `PortfolioManager.rebalance()` with a paper
broker. Nothing of the live sizing, risk check, ladder or pass loop is re-stated here.
"""

import datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import portfolio.manager as live
import portfolio.sell_engine as sell_engine
from backtesting import simulator as sim
from execution.paper import PaperBroker
from portfolio.harvest import HarvestManager
from portfolio.position_archetypes import ARCHETYPE_LABELS, get_archetype_policy
from portfolio.risk import RiskManager
from tests.test_sim_live_parity_exits import LOOSE, _mk_precomp, _params

ETFS = ("E0", "E1", "E2")
MONDAY = np.datetime64("2024-01-01")
MIN_ORDER = 30.0


@pytest.fixture
def world(monkeypatch, tmp_path):
    """Live and simulator on the same invented settings; every live store in tmp_path."""
    import portfolio.etf_allocation as etf_allocation
    import portfolio.exposure.cluster_concentration as concentration
    import portfolio.thesis_confirm_tracker as streaks
    import util

    for name in ("_PEAK_PRICES_CSV", "_BUY_HISTORY_CSV", "_SELL_HISTORY_CSV"):
        monkeypatch.setattr(live.PortfolioManager, name, str(tmp_path / name))
    monkeypatch.setattr(streaks, "_WEAK_STREAK_CSV", str(tmp_path / "streak"))
    for name in ("log_exit_proceeds", "log_harvest_proceeds", "log_trim_proceeds", "log_cash_sweep"):
        monkeypatch.setattr(live, name, lambda *a, **k: None)
    for name in ("_save_holdings_csv", "_log_candidate", "_log_all_holding_decisions",
                 "_etf_ma_sell_check"):  # the last: live's ETF sale, not in the simulator
        monkeypatch.setattr(live.PortfolioManager, name, lambda *a, **k: None)
    monkeypatch.setattr(live.time, "sleep", lambda *_: None)
    monkeypatch.setattr(live, "read_data_as_pd", lambda name: pd.DataFrame())
    monkeypatch.setattr(live, "ETFS", list(ETFS))
    monkeypatch.setattr(sell_engine, "CONVICTION_HOLDS", frozenset(), raising=False)
    monkeypatch.setattr(live, "CONVICTION_HOLDS", frozenset(), raising=False)
    for module in (sim, etf_allocation):
        monkeypatch.setitem(module.ETF_ALLOCATION_PARAMS, "enabled", False)
    for key, value in {
        "min_order_amount": MIN_ORDER, "size_by_dollar_volume": False, "min_dollar_volume": 0.0,
        "min_liquidity_volume": 0,
    }.items():
        monkeypatch.setitem(util.RISK_LIMITS, key, value)
    for key, value in {
        "entry_threshold_override": 0.0, "fallback_thresholds": [], "min_quality_score": 0.0,
        "min_momentum_score": 0.0,
    }.items():
        monkeypatch.setitem(live.CANDIDATE_SELECTION_PARAMS, key, value)
    # Live-only: the 21-day cooldown after a BUY, and the noise in the ranking.
    monkeypatch.setitem(live.CANDIDATE_ROTATION_PARAMS, "buy_cooldown_days", 0)
    monkeypatch.setitem(live.CANDIDATE_ROTATION_PARAMS, "score_jitter_pct", 0.0)
    for regime in ("neutral", "defensive"):
        monkeypatch.setitem(util.REGIME_PARAMS[regime], "index_pct_override", None)
    # Three sessions or three calendar days end before the next weekly run in either count.
    monkeypatch.setitem(util.BACKTEST_PARAMS, "cooldown_days_after_sell", 3)
    monkeypatch.setitem(util.BACKTEST_PARAMS, "cooldown_days_after_stopout", 3)
    monkeypatch.setitem(util.BACKTEST_PARAMS, "max_trades_per_week", 999)
    monkeypatch.setitem(util.SELL_RULES, "sell_weak_value_below", -9.0)
    monkeypatch.setitem(util.SELL_RULES, "sell_low_quality_below", -9.0)

    def types(names):
        by_quality = {round(q, 9): label for q, label in names.values()}

        def classify(signals, cfg):
            label = by_quality[round(float(signals["quality_score"]), 9)]
            return SimpleNamespace(
                archetype=label, policy=get_archetype_policy(label, cfg), confidence=1.0,
                drivers=[], confidence_bucket="high",
            )

        monkeypatch.setattr(live, "classify_archetype", classify)
        monkeypatch.setattr(
            sim, "classify_archetype_full_from_scores",
            lambda quality_score, archetype_cfg, **_: classify(
                {"quality_score": quality_score}, archetype_cfg),
            raising=False,
        )
        import portfolio.position_archetypes as module

        monkeypatch.setattr(
            module, "classify_archetype_full_from_scores",
            lambda quality_score, archetype_cfg, **_: classify(
                {"quality_score": quality_score}, archetype_cfg),
        )

    def set_case(case):
        cfg = {"enabled": True, **case["policies"]}
        for module in (sim, live):
            monkeypatch.setattr(module, "ARCHETYPE_PARAMS", cfg)
        types(dict(enumerate(zip(case["quality"], case["labels"], strict=True))))
        clusters = {f"S{i}": c for i, c in enumerate(case["clusters"])}
        monkeypatch.setattr(
            concentration, "run_concentration_check",
            lambda **_: SimpleNamespace(
                universe_cluster_lookup=clusters, sector_weights={}, cluster_weights={},
                has_violations=False),
        )
        import backtesting.cluster_tracker as tracker

        monkeypatch.setattr(
            tracker, "precompute_cluster_labels",
            lambda pc, days, **_: np.tile(np.array(case["clusters"], dtype=object), (len(days), 1)),
        )
        monkeypatch.setattr(
            sim, "score_stocks_at_day",
            lambda pc, params, day, momentum_score=None: case["scores"][day].copy())
        monkeypatch.setattr(live, "get_current_regime", lambda *a, **k: case["now"])
        for key in ("max_single_position_pct", "max_sector_pct", "max_order_pct_of_cash",
                    "min_candidate_allocation_pct", "max_buys_per_rebalance"):
            monkeypatch.setitem(util.RISK_LIMITS, key, case[key])
        for key in ("max_cluster_weight", "max_sector_weight"):
            monkeypatch.setitem(util.CONCENTRATION_LIMIT_PARAMS, key, case[key])
        monkeypatch.setitem(util.RISK_LIMITS, "max_sentiment_candidates", case.get("pool", 20))
        for key in ("cooldown_days_after_sell", "cooldown_days_after_stopout"):
            monkeypatch.setitem(util.BACKTEST_PARAMS, key, case.get("cooldown", 3))
        monkeypatch.setattr(live, "MAX_ITERATIONS", case.get("max_iterations", 10))
        monkeypatch.setattr(sim, "MAX_ITERATIONS", case.get("max_iterations", 10))

    return set_case


def make_case(rng, weeks=4, **given):
    """One invented account: names, scores, caps, sales and regimes over the weekly runs."""
    n, days = int(rng.integers(4, 18)), 5 * weeks - 4
    n = given.pop("names", n)
    spread = rng.choice([0.05, 0.4, 1.0])
    scores = np.repeat(0.5 + spread * rng.random((weeks, n)), 5, axis=0)[:days]
    scores[:, -1] = 0.01  # keeps the percentile entry line under every other name
    path = np.exp(np.cumsum(rng.normal(0, 0.03, (days, n)), axis=0))
    for week in range(5, days, 5):  # losses past the stop
        path[week:, rng.random(n) < rng.choice([0.0, 0.1, 0.3])] *= 0.5
    below = np.repeat(rng.random((weeks, n)) < rng.choice([0.0, 0.3, 0.9]), 5, axis=0)[:days]
    below[:, -1] = False
    policies = {
        label: {
            "trailing_stop_pct": -0.99, "harvest_profit_threshold": 99.0, "minimum_hold_days": 0,
            "allow_deeper_drawdown": False, "trim_profit_threshold": 99.0,
            "thesis_exit_requires_confirmation": False,
            "score_multiplier": float(rng.choice([1.0, 1.0, 0.7, 1.3])),
            "max_position_multiplier": float(rng.choice([1.0, 1.0, 0.5])),
            "min_score_to_buy": [None, None, 0.6][rng.integers(3)],
            "enabled": bool(rng.random() < 0.9),
        }
        for label in sorted(ARCHETYPE_LABELS)
    }
    return {
        "scores": scores, "prices": 100 * path, "below": below, "policies": policies,
        "quality": 0.5 + 0.01 * np.arange(n), "labels": rng.choice(sorted(ARCHETYPE_LABELS), n).tolist(),
        "sectors": [f"SEC{k}" for k in rng.integers(0, rng.integers(1, 9), n)],
        "clusters": [f"C{k}" for k in rng.integers(0, rng.integers(1, 9), n)],
        "regimes": np.repeat(rng.choice(["bullish", "neutral", "defensive"], weeks, p=[0.6, 0.3, 0.1]), 5)[:days],
        "capital": float(rng.choice([1, 1, 3, 10, 60])) * float(rng.uniform(300, 900)),
        "contribution": float(rng.choice([0, 100, 400])),
        "index_pct": float(rng.choice([0.0, 0.5, 0.9])),
        "max_single_position_pct": float(rng.choice([0.03, 0.09, 1.0])),
        "max_sector_pct": float(rng.choice([0.05, 0.25, 1.0])),
        "max_order_pct_of_cash": float(rng.choice([0.5, 1.0])),
        "min_candidate_allocation_pct": float(rng.choice([0.0, 0.25])),
        "max_buys_per_rebalance": int(rng.choice([2, 8])),
        "max_cluster_weight": float(rng.choice([0.6, 1.0])),
        "max_sector_weight": float(rng.choice([0.4, 1.0])),
        **given,
    }


def simulate(case, oc=False, **kw):
    days, n = case["prices"].shape
    pre = _mk_precomp(
        n_days=days, n_stocks=n, prices=case["prices"], quality_daily=np.tile(case["quality"], (days, 1)),
        etf_symbols=ETFS, sector_labels=case["sectors"], above_200dma_daily=~case["below"],
        rs_6m_daily=np.zeros((days, n)), regime_labels_daily=case["regimes"].astype(object),
        dates=tuple(str(d) for d in np.busday_offset(MONDAY, np.arange(days))),
        **({"level_multiplier_daily": case["level"]} if "level" in case else {}),
    )
    trace = []
    result = sim.run_simulation(
        pre, _params(index_pct=case["index_pct"], sell_weak=-9.0, take_profit=99.0, trail=-0.99),
        starting_capital=case["capital"], weekly_contribution=case["contribution"], cs_params=LOOSE,
        rebalance_frequency_days=5, exit_check_frequency_days=5, archetype_aware=True,
        oc_enabled_override=oc, accounting_trace=trace, **kw)
    return pre, result, trace


class _Broker(PaperBroker):
    def __init__(self, cash, price):
        super().__init__(cash, price)
        self.stock_buys, self.stock_sales = {}, []

    def buy_fractional(self, symbol, amount):
        amount = min(amount, self._cash) if amount - self._cash < 1e-6 else amount
        result = super().buy_fractional(symbol, amount)
        if result.success and symbol not in ETFS:
            self.stock_buys[symbol] = self.stock_buys.get(symbol, 0.0) + amount
        return result

    def sell(self, symbol, quantity):
        self.stock_sales.append(symbol)
        return super().sell(symbol, quantity)

    def get_holdings(self):
        held = super().get_holdings()
        opened = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=300)
        for symbol, row in held.items():
            price = self._price_lookup(symbol)
            row.update(price=price, created_at=opened.isoformat(),
                       percent_change=100 * (price / row["average_buy_price"] - 1))
        return held


def live_run(case, pre, result, trace, day, monkeypatch, keep_peaks=False):
    """The real live run on the simulator's account as of the morning of `day`."""
    n = len(pre.symbols)
    prices = dict(zip(pre.symbols, pre.prices[day], strict=True)) | dict.fromkeys(ETFS, 100.0)
    cash = case["capital"] if day == 0 else trace[day - 1]["cash"] + case["contribution"]
    broker = _Broker(cash, lambda symbol: float(prices[symbol]))
    sold = {}
    for trade in result.trade_log:
        if int(trade.date) >= day:
            break
        if trade.side == "sell":
            sold[trade.symbol] = (int(trade.date), trade.pnl < 0 and not trade.is_partial)
            if trade.is_partial:
                broker._holdings[trade.symbol]["quantity"] -= trade.quantity
            else:
                del broker._holdings[trade.symbol]
        else:
            broker._holdings[trade.symbol] = {
                "quantity": trade.shares_after, "average_buy_price": trade.avg_cost_after}
    if day:
        for etf in ETFS:
            broker._holdings[etf] = {
                "quantity": trace[day - 1]["etf_value"] / 300.0, "average_buy_price": 100.0}
    for symbol, row in broker._holdings.items():
        row["equity"] = row["quantity"] * prices[symbol]
    manager = live.PortfolioManager
    for path in (manager._BUY_HISTORY_CSV, *([] if keep_peaks else [manager._PEAK_PRICES_CSV])):
        open(path, "w").close()
    today, now = datetime.date.today(), np.datetime64(pre.dates[day])
    pd.DataFrame(
        [(s, today - (now - np.datetime64(pre.dates[d])).astype(object), loss)
         for s, (d, loss) in sold.items()], columns=["symbol", "sell_date", "was_loss"],
    ).to_csv(live.PortfolioManager._SELL_HISTORY_CSV, index=False)
    frame = pd.DataFrame({
        "symbol": pre.symbols, "value_metric": case["scores"][day], "quality_score": case["quality"],
        "momentum_score": 0.5, "income_score": 0.5, "value_score": 0.5, "volume": 1e9,
        "sector": case["sectors"], "industry": "x", "yield_trap_flag": False, "price": pre.prices[day],
        "strategy_bucket": np.where(case["below"][day], "contrarian_watchlist", "core_candidate"),
    })
    assert len(frame) == n
    monkeypatch.setattr(live, "_read_data_or_none", lambda name: frame.copy() if name == "agg_data" else None)
    monkeypatch.setattr(live, "INDEX_PCT", case["index_pct"])
    case["now"] = str(case["regimes"][day])
    passes, original = [], live.PortfolioManager.buy_cycle

    def counted(self, *args, **kwargs):
        before = set(broker.stock_buys)
        out = original(self, *args, **kwargs)
        passes.append(sorted(set(broker.stock_buys) - before))
        return out

    monkeypatch.setattr(live.PortfolioManager, "buy_cycle", counted)
    manager = live.PortfolioManager(
        broker, RiskManager(), HarvestManager(), auto_approve=True, use_sentiment=False)
    manager.rebalance(frame.copy(), regime=case["now"])
    monkeypatch.setattr(live.PortfolioManager, "buy_cycle", original)
    return broker, passes


def replay(case, world, monkeypatch, **kw):
    """[(day, live buys, simulator buys, live ETF value, simulator's, live buys per pass)]"""
    world(case)
    pre, result, trace = simulate(case, **kw)
    rows = []
    for day in (0, 5, 10, 15):
        broker, passes = live_run(case, pre, result, trace, day, monkeypatch)
        ours = {t.symbol: float(t.amount) for t in result.trade_log
                if t.side == "buy" and int(t.date) == day}
        rows.append((day, broker.stock_buys, ours,
                     sum(broker._holdings.get(e, {"equity": 0})["equity"] for e in ETFS),
                     trace[day]["etf_value"], passes))
    return rows


def same(a, b, tolerance=0.02):
    return a.keys() == b.keys() and all(abs(a[k] - b[k]) < tolerance for k in a)


# 73, 364, 484 and 2641 tell rare paths apart: cash only a later pass offers, a stock budget under
# one order after a sale, names not reached for lack of budget, shares counted on the bench.
@pytest.mark.parametrize("seed", [*range(60), 73, 364, 484, 2641])
def test_every_rebalance_buys_what_the_real_live_run_buys(world, monkeypatch, seed):
    for day, theirs, ours, their_etf, our_etf, passes in replay(
        make_case(np.random.default_rng(seed)), world, monkeypatch
    ):
        assert same(theirs, ours), (day, theirs, ours, passes)
        if day:  # the simulator has no end-of-run sweep on its first day
            assert our_etf == pytest.approx(their_etf, abs=0.05), (day, passes)


def _plain(scores, capital, **given):
    """One run on day 0: equal prices, no caps, nothing below its mean unless given."""
    n = len(scores) + 1
    rng = np.random.default_rng(0)
    plain = {label: {"trailing_stop_pct": -0.99, "harvest_profit_threshold": 99.0}
             for label in ARCHETYPE_LABELS}
    case = make_case(
        rng, scores=np.tile([*scores, 0.01], (16, 1)), prices=np.full((16, n), 100.0),
        below=np.zeros((16, n), dtype=bool), policies=plain, quality=0.5 + 0.01 * np.arange(n),
        labels=["core_default"] * n, sectors=[f"SEC{i}" for i in range(n)],
        clusters=[f"C{i}" for i in range(n)], regimes=np.array(["bullish"] * 16),
        capital=capital, contribution=0.0, index_pct=0.0, max_single_position_pct=1.0,
        max_sector_pct=1.0, max_order_pct_of_cash=1.0, min_candidate_allocation_pct=0.0,
        max_buys_per_rebalance=8, max_cluster_weight=1.0, max_sector_weight=1.0)
    return {**case, **given}


def _first(rows):
    _, theirs, ours, *_, passes = rows[0]
    assert same(theirs, ours), (theirs, ours)
    return set(ours), passes


def test_a_blocked_bench_buys_nothing(world, monkeypatch):
    """40 dollars, one order: three names sit on the bench and all three are capped below 30."""
    case = _plain([1.3, 1.25, 1.2, 1.1, 1.0], 40.0)
    case["below"][:, :3] = True
    assert _first(replay(case, world, monkeypatch)) == (set(), [[]])
    _, result, _ = simulate(case, live_buy_passes=False)
    assert [t.symbol for t in result.trade_log if t.date == "0"] == ["S3"]
    case["below"][:, 2] = False  # the last seat is free
    assert _first(replay(case, world, monkeypatch)) == ({"S2"}, [["S2"]])


def test_a_later_pass_reaches_the_names_below_the_bench(world, monkeypatch):
    """95 dollars, three orders, six seats, all in one sector with room for one order. The next
    pass offers what is left to the names the first one never looked at."""
    case = _plain([1.0 - 0.01 * i for i in range(9)], 95.0,
                  sectors=["A"] * 6 + ["B", "C", "D", "X"], max_sector_pct=0.45)
    bought, passes = _first(replay(case, world, monkeypatch))
    assert passes[0] == ["S0"] and passes[1] and bought == {"S0", *passes[1]}


def test_the_second_pass_gets_the_etf_slices_that_were_too_small(world, monkeypatch):
    """150 dollars, half for three ETFs: 25 each is no order. Stocks get 75, then the other 75."""
    case = _plain([1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3], 150.0, index_pct=0.5)
    _, passes = _first(replay(case, world, monkeypatch))
    assert len(passes) == 2 and all(passes)


def test_the_switch_reaches_every_rebalance(world, monkeypatch):
    differs = {
        day
        for seed in range(40)
        for day, theirs, ours, *_ in replay(
            make_case(np.random.default_rng(seed)), world, monkeypatch, live_buy_passes=False)
        if not same(theirs, ours)
    }
    assert differs == {0, 5, 10, 15}


def test_the_type_multiplier_sizes_but_does_not_rank(world, monkeypatch):
    case = _plain([1.3, 1.2, 1.1, 1.0], 40.0)
    case["labels"][0] = "speculative_momentum"
    case["policies"]["speculative_momentum"] = {
        **case["policies"]["core_default"], "score_multiplier": 0.5}
    assert _first(replay(case, world, monkeypatch))[0] == {"S0"}
    _, result, _ = simulate(case, live_buy_passes=False)
    assert [t.symbol for t in result.trade_log if t.date == "0"] == ["S1"]


def test_the_pass_limit_is_live_s(world, monkeypatch):
    import util

    assert sim.MAX_ITERATIONS == live.MAX_ITERATIONS == util.MAX_ITERATIONS
    assert sim._CONCENTRATE_MIN_BENCH == live._CONCENTRATE_MIN_BENCH
    hits = 0
    for seed in range(60):
        case = make_case(np.random.default_rng(seed), max_iterations=1)
        for _, theirs, ours, *_ in replay(case, world, monkeypatch):
            assert same(theirs, ours)
            hits += bool(ours)
    assert hits
