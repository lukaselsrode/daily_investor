"""Stock fills are events, not new positions or exits. Exercise the real simulator."""

from functools import partial
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

import backtesting.simulator as sim
from backtesting.artifacts import save_backtest_result
from backtesting.reports import print_backtest_report
from backtesting.results import BacktestResult
from core.types import TradeRecord
from tests.test_backtest_fixes import _make_precomp, _permissive_cs
from tests.test_regime_derisk_overlay import _no_exit_params
from tuning.objective import make_objective

_COSTS = dict(
    starting_capital=1000.0,
    weekly_contribution=300.0,
    slippage_bps=25.0,
    commission_per_trade=1.25,
    rebalance_frequency_days=2,
)


@pytest.fixture
def market(monkeypatch):
    # Two capped positions, one ETF, a stop on day 5 and a fresh entry on day 6.
    prices = np.array([[100, 60], [101, 59], [104, 58], [102, 59], [99, 61], [40, 60], [42, 62]])
    pc = _make_precomp(
        len(prices),
        2,
        prices,
        quality_scores=np.array([0.8, 0.9]),
        sector_labels=["A", "B"],
        etf_symbols=["ETF"],
        etf_prices=np.full((7, 1), 50.0),
    )
    params = _no_exit_params(index_pct=0.25)
    params[:4] = [0, 1, 0, 0]
    monkeypatch.setattr(sim, "CANDIDATE_SELECTION_PARAMS", _permissive_cs())
    monkeypatch.setattr(sim, "ARCHETYPE_PARAMS", {"enabled": False})
    monkeypatch.setattr(sim, "CONTRIBUTION_TIMING_PARAMS", {"enabled": False})
    monkeypatch.setattr(sim, "ETF_ALLOCATION_PARAMS", {"enabled": False})
    # The name stopped out on day 5 is bought back on day 6, which the wash-sale rule blocks.
    monkeypatch.setitem(sim.DIVIDEND_PARAMS, "block_rebuy_on_wash_sale_risk", False)
    monkeypatch.setattr(
        sim,
        "BACKTEST_PARAMS",
        {
            **_COSTS,
            "cooldown_days_after_stopout": 1,
            "max_trades_per_week": 2,
        },
    )
    monkeypatch.setattr(
        sim,
        "RISK_LIMITS",
        {
            **sim.RISK_LIMITS,
            "min_order_amount": 10,
            "max_single_position_pct": 0.20,
            "max_sector_pct": 0.5,
            "max_order_pct_of_cash": 0.6,
            "max_buys_per_rebalance": 2,
            "size_by_dollar_volume": False,
        },
    )
    # The fixture sells on day 5, between two rebalances: ask for daily exit checks.
    daily = partial(sim.run_simulation, exit_check_frequency_days=1)
    monkeypatch.setattr(sim, "run_simulation", daily)
    monkeypatch.setattr("tuning.objective.run_simulation", daily)
    return pc, params


def test_pre_reporting_baseline(market, monkeypatch):
    pc, params = market
    trace, scores = [], []
    score = sim.score_stocks_at_day

    def observe(precomp, params, day, **kwargs):
        actual = score(precomp, params, day, **kwargs)
        scores.append((day, actual.tolist()))
        return actual

    monkeypatch.setattr(sim, "score_stocks_at_day", observe)
    result = sim.run_simulation(
        *market, **_COSTS, scope="active_sleeve_compounding", accounting_trace=trace
    )
    # Recorded before instrumenting _do_buy, not calculated from the new log.
    assert scores == [(day, [0.8, 0.9]) for day in (0, 2, 4, 6)]
    assert (result.trades_made, result.sells_made, result.stopout_count) == (3, 1, 1)
    assert (result.skipped_buys, result.cap_reductions, result.max_positions) == (0, 8, 2)
    assert (result.trim_count, result.harvest_count, result.cooldown_skips) == (0, 0, 0)
    daily = pd.DataFrame(trace)
    daily["total"] = result.equity_curve
    daily["active_ca"] = result.active_equity_curve
    np.testing.assert_allclose(
        daily[["cash", "stock_value", "etf_value", "total", "active_ca"]],
        [
            [347.5, 399.002493765586, 250, 996.502493765586, 746.502493765586],
            [347.5, 397.672485453034, 250, 995.172485453034, 745.172485453034],
            [451.199501246883, 518.836740235861, 325, 1295.036241482744, 745.036241482744],
            [451.199501246883, 518.319990619904, 325, 1294.519491866786, 744.639351990170],
            [555.088345266272, 638.096441758610, 400, 1593.184787024883, 743.614232065392],
            [682.411454119645, 313.849630215324, 400, 1396.261084334969, 620.887836670795],
            [546.533643205288, 681.795385218535, 475, 1703.329028423823, 625.292706623101],
        ],
        rtol=1e-12,
    )
    assert result.turnover_estimate == pytest.approx(0.848909739670742, rel=1e-12)
    assert result.friction_cost == pytest.approx(14.061712032173782, rel=1e-12)
    assert result.total_return == pytest.approx(-0.12172093288991637, rel=1e-12)
    assert result.sharpe == pytest.approx(-6.943412425335222, rel=1e-12)
    assert result.max_drawdown == pytest.approx(-0.126144433875795, rel=1e-12)
    assert result.calmar == pytest.approx(-0.964933046588214, rel=1e-12)
    assert result.average_positions == pytest.approx(13 / 7)
    assert result.average_cash_pct == pytest.approx(0.3646966406475255)
    # Lower only the objective's sample floors to exercise the soft trade penalty.
    monkeypatch.setattr("tuning.objective._MIN_TRADES_HARD", 3)
    monkeypatch.setattr("tuning.objective._MIN_TRADES_SOFT", 5)
    assert make_objective(pc, **_COSTS)(params) == pytest.approx(9.000555282478079, rel=1e-12)


@pytest.mark.parametrize("routing", [None, "hold_in_sleeve"])
def test_fills_include_capped_adds_costs_and_weighted_basis(market, routing):
    # routing=None is the overall_strategy default since D02 (carried cash re-split like
    # live); "hold_in_sleeve" is the accounting this test was written against.
    pc, _ = market
    trace = []
    result = sim.run_simulation(
        *market, **_COSTS, accounting_trace=trace, carried_cash_routing=routing
    )
    buys = [t for t in result.trade_log if t.side == "buy"]
    assert len(buys) == 8
    assert all(isinstance(t, TradeRecord) for t in buys)
    assert [t.buy_type for t in buys] == ["open", "open", "add", "add", "add", "add", "add", "open"]
    assert [t.symbol for t in buys] == ["S1", "S0"] * 4
    assert result.buy_count == len(buys)
    assert result.repeat_buy_count == 5
    assert result.buy_amount == pytest.approx(sum(t.amount for t in buys))
    assert result.repeat_buy_amount == pytest.approx(
        sum(t.amount for t in buys if t.buy_type == "add")
    )
    shares, basis = {}, {}
    for t in result.trade_log:
        symbol = t.symbol
        if t.side == "sell":
            assert (t.date, t.symbol, t.exit_type, t.hold_days) == ("5", "S0", "stop_loss", 5)
            assert t.quantity == pytest.approx(shares.pop(symbol))
            assert t.pnl == pytest.approx(t.amount - basis.pop(symbol))
            continue
        assert not t.exit_type and not t.is_partial
        assert t.price == pytest.approx(pc.prices[int(t.date), pc.symbols.index(symbol)] * 1.0025)
        assert t.amount == pytest.approx(t.price * t.quantity)
        assert t.commission == _COSTS["commission_per_trade"]
        qty = shares.get(symbol, 0.0)
        assert t.shares_before == pytest.approx(qty)
        assert t.avg_cost_before == pytest.approx(basis[symbol] / qty if qty else 0.0)
        shares[symbol] = qty + t.quantity
        basis[symbol] = basis.get(symbol, 0.0) + t.amount
        assert t.shares_after == pytest.approx(shares[symbol])
        assert t.avg_cost_after == pytest.approx(basis[symbol] / shares[symbol])
    for day in (0, 2, 4, 6):
        budget = 750 if day == 0 else trace[day - 1]["cash"] + 225
        if routing is None and day:
            # D02: the ETF leg is the routed amount, no longer 25% of the contribution.
            budget = trace[day - 1]["cash"] + 300 - trace[day]["etf_bought"]
        debit = sum(t.amount + t.commission for t in buys if int(t.date) == day)
        assert trace[day]["cash"] == pytest.approx(budget - debit)
        # Both names hit the position cap. Check each allocation against the pre-buy mark.
        value = budget + trace[day]["etf_value"]
        fills = [t for t in buys if int(t.date) == day]
        value += sum(t.shares_before * pc.prices[day, pc.symbols.index(t.symbol)] for t in fills)
        for t in fills:
            prior_value = t.shares_before * pc.prices[day, pc.symbols.index(t.symbol)]
            assert t.amount == pytest.approx(0.20 * value - prior_value)


def test_weekly_open_limit_is_not_a_fill_limit(market, monkeypatch):
    monkeypatch.setitem(sim.BACKTEST_PARAMS, "max_trades_per_week", 1)
    result = sim.run_simulation(*market, **_COSTS)
    assert result.skipped_buys > 0
    assert [(t.symbol, t.buy_type) for t in result.trade_log if t.date == "2"] == [
        ("S1", "add"),
        ("S0", "open"),
    ]


def test_partial_sale_leaves_an_add_not_a_new_position(market, monkeypatch):
    pc, params = market
    pc.prices[:, 1] = 60  # only S0 crosses the harvest threshold
    monkeypatch.setattr(sim, "_MIN_HOLD_DAYS", 1)
    monkeypatch.setattr(sim, "_HARVEST_PROFIT_THRESHOLD", 0.03)
    # Parity fix 7: harvest now mirrors live — a name that is still fundamentally
    # cheap (score >= metric_threshold × take_profit_value_floor_multiplier) is
    # HELD, never partial-harvested. _no_exit_params sets metric_threshold to 0,
    # which made every name "cheap"; raise it so S0 qualifies for the harvest.
    params = params.copy()
    params[5] = 1.0
    # Keep the position alive past day 5 (no stop) so the post-harvest buy is an ADD.
    monkeypatch.setattr(sim, "_STOP_LOSS_PCT", -0.99)
    result = sim.run_simulation(pc, params, **_COSTS, scope="active_sleeve_compounding")
    opening, partial, add = [t for t in result.trade_log if t.symbol == "S0"]
    assert partial.is_partial and partial.exit_type == "harvest_exit"
    # Parity fix 3: a partial harvest records a sell event, so the same-day rebuy
    # that used to churn the cost basis is blocked by the post-sell cooldown; the
    # add arrives only after cooldown_days_after_sell.
    assert add.buy_type == "add"
    assert int(add.date) - int(partial.date) >= sim.BACKTEST_PARAMS.get(
        "cooldown_days_after_sell", 3
    )
    assert result.cooldown_skips > 0
    assert add.shares_before == pytest.approx(opening.quantity - partial.quantity)
    assert add.avg_cost_before == opening.price
    assert (result.sells_made, result.harvest_count, result.stopout_count) == (1, 1, 0)


def test_no_fills_when_all_candidates_blocked(market):
    pc, params = market
    blocked = pc._replace(tradeable_mask_daily=np.zeros_like(pc.prices, dtype=bool))
    result = sim.run_simulation(blocked, params, **_COSTS)
    assert not result.trade_log
    assert result.buy_count == result.repeat_buy_count == result.trades_made == 0
    assert result.buy_amount == result.repeat_buy_amount == 0.0


@pytest.fixture
def report(market):
    pc, params = market
    windows = _make_precomp(
        12,
        2,
        np.vstack([pc.prices, pc.prices[:5]]),
        quality_scores=pc.quality_scores,
        sector_labels=pc.sector_labels,
        etf_symbols=pc.etf_symbols,
        etf_prices=np.full((12, 1), 50.0),
    )
    return sim.run_backtest_report(windows, params, slice(0, 7), slice(7, 12))


def test_report_and_csv_keep_entry_metric_separate(report, capsys, tmp_path):
    print_backtest_report(report)
    output = capsys.readouterr().out
    assert "Stock buys: 8  opens=3  repeat adds=5" in output
    assert "Stock buys: 6  opens=2  repeat adds=4" in output
    summary = BacktestResult(report, 7, report.mode).summary_dict()
    assert (summary["trades"], summary["buy_count"], summary["repeat_buy_count"]) == (3, 8, 5)
    paths = save_backtest_result(report, output_dir=str(tmp_path))
    metrics = pd.read_csv(paths["metrics"]).iloc[0]
    assert metrics.train_trades == 3
    assert (metrics.train_buy_count, metrics.train_repeat_buy_count) == (8, 5)
    assert (metrics.val_buy_count, metrics.val_repeat_buy_count) == (6, 4)
    trades = pd.read_csv(paths["trades"])
    assert trades.buy_type.value_counts().to_dict() == {"add": 5, "open": 3}
    assert trades.exit_type.dropna().tolist() == ["stop_loss"]
    adds = trades[trades.buy_type == "add"]
    assert adds.amount.sum() == pytest.approx(metrics.train_repeat_buy_amount)
    assert (adds.avg_cost_after > 0).all()


def test_ui_does_not_show_buys_as_exits(report, monkeypatch):
    pytest.importorskip("streamlit")
    from ui.components import backtests

    st = MagicMock()
    st.columns.side_effect = lambda n: [MagicMock() for _ in range(n)]
    monkeypatch.setattr(backtests, "st", st)
    train = report.train_result
    train.cluster_result = None
    train.cluster_pnl = train.cluster_sleeve_weight = {}
    backtests._detail_expander(report, train)
    assert "repeat adds=5" in st.text.call_args_list[0].args[0]
    assert "repeat adds=4" in st.text.call_args_list[1].args[0]
    table = st.dataframe.call_args.args[0]
    assert (table.buy_type == "add").sum() == 5
    assert (table.loc[table.side == "buy", ["pnl", "hold_d", "exit"]] == "").all().all()
    assert table.loc[table.side == "sell", "exit"].tolist() == ["stop_loss"]
