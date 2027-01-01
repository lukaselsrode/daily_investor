"""D11 — a held name whose price series ends is liquidated, and padded rows are not bought.

Defect (execution I09, desk #58): the simulator had no step that closes a position whose
series ends. The price was carried at the last cached close for the rest of the run, no
cash came back, and no price rule can fire on a price that does not move. Vendor rows
after the real last trade (zero volume, or an exact repeat of the row before) counted as
tradeable.

Rule under test (`backtesting.simulator`): a session is a REAL PRINT for a name when it
has a native positive close, positive volume, and is not an exact (close, volume) repeat
of the previous row. A held name with no real print for MORE than
`TERMINAL_GRACE_SESSIONS` consecutive sessions is sold on that session at its last real
close, exit type `delisted_or_acquired`. The proceeds are carried cash of the scope
(D02): the isolated book keeps them, `overall_strategy` re-splits them at the next
rebalance as new money (they are not same-run exit proceeds: live did not sell).
No deal terms, no recovery value: last real traded price only.

Scenario = execution's deterministic one (`C02/execution/I09/result.md`, section 6):
60 sessions, rebalance and exit check every 5, DEAD prints 100.00 on days 0-19 and
110.00 on day 20, then nothing.
"""

import hashlib
import inspect
import pathlib

import numpy as np
import pandas as pd
import pytest

from backtesting import simulator as sim
from backtesting.simulator import run_simulation, select_candidates
from tests.test_active_sleeve_accounting import _OPEN_CS, _make_precomp, _no_exit_params
from tests.test_strict_tuning_survivorship import _DATES, _load
from tests.test_strict_tuning_survivorship import cache as cache  # fixture

N_DAYS, FREQ, LAST = 60, 5, 20
K = int(getattr(sim, "TERMINAL_GRACE_SESSIONS", 10))
LIQ_DAY = LAST + K + 1  # first session with MORE than K sessions since the last real print
DEAD, DEAD_SYM = 1, "STK1"
CAPITAL, CONTRIBUTION, INDEX = 5000.0, 400.0, 0.90
SCOPES = ["active_sleeve_compounding", "overall_strategy"]
CENT = 0.005


def _volume(n_days):
    """Traded shares, different every session: a constant (close, volume) pair IS the
    vendor's padding signature, so a flat fixture must not repeat its volume."""
    return np.repeat(1_000_000.0 + 1_000.0 * np.arange(n_days), 4).reshape(n_days, 4)


def _panel(*, last_close=110.0, path="ffill", n_days=N_DAYS, halt=None, pad=0, resume=None,
           pad_volume=0.0, pad_close=None):
    """4 flat stocks; DEAD's series ends on day LAST.

    path="ffill": the strict loader's shape (price forward-filled, tradeable False).
    path="nan":   the live-universe shape (price NaN after the end, no tradeable mask).
    halt=g:       instead of ending, DEAD has g sessions without a print, then resumes.
    pad=p:        p vendor-padded rows after day LAST (tradeable True; close `pad_close`,
                  default flat; volume `pad_volume`, "repeat" = day LAST's), then the end.
    resume=(day, price): the series prints again from `day` at `price`.
    """
    prices = np.full((n_days, 4), 100.0)
    prices[LAST:, DEAD] = last_close
    tradeable = np.ones((n_days, 4), dtype=bool)
    traded = _volume(n_days)
    volume = traded.copy()
    end = LAST + 1 + pad
    volume[LAST + 1 :, DEAD] = 0.0
    tradeable[end:, DEAD] = False
    volume[LAST + 1 : end, DEAD] = traded[LAST, DEAD] if pad_volume == "repeat" else pad_volume
    if pad_close is not None:
        prices[LAST + 1 :, DEAD] = pad_close
    if halt is not None:
        back = LAST + 1 + halt
        tradeable[back:, DEAD] = True
        volume[back:, DEAD] = traded[back:, DEAD]
    if resume is not None:
        day, price = resume
        prices[day:, DEAD] = price
        tradeable[day:, DEAD] = True
        volume[day:, DEAD] = traded[day:, DEAD]
    dollar_volume = np.where(tradeable, prices * volume, np.nan)
    if path == "nan":
        prices = np.where(tradeable, prices, np.nan)
        return _make_precomp(n_days=n_days, stock_prices=prices)
    return _make_precomp(n_days=n_days, stock_prices=prices)._replace(
        tradeable_mask_daily=tradeable, dollar_volume_daily=dollar_volume
    )


def _run(pc, scope="active_sleeve_compounding", *, slippage_bps=0.0, commission=0.0, **kw):
    trace: list = []
    result = run_simulation(
        pc, _no_exit_params(index_pct=INDEX), starting_capital=CAPITAL,
        slippage_bps=slippage_bps, commission_per_trade=commission,
        weekly_contribution=CONTRIBUTION, rebalance_frequency_days=FREQ,
        exit_check_frequency_days=FREQ, cs_params=_OPEN_CS, scope=scope,
        accounting_trace=trace, archetype_aware=False, **kw)
    return result, trace


def _dead_trades(result, side):
    return [t for t in result.trade_log if t.symbol == DEAD_SYM and t.side == side]


def _dead_shares(result, upto=None):
    """Shares of DEAD held after day `upto` (default: end of run), from the fills."""
    total = 0.0
    for t in result.trade_log:
        if t.symbol == DEAD_SYM and (upto is None or int(t.date) <= upto):
            total += t.quantity if t.side == "buy" else -t.quantity
    return total


def _decisions(result, trace, before_day):
    h = hashlib.sha256()
    h.update(repr([(t.date, t.symbol, t.side, round(float(t.quantity), 9),
                    round(float(t.price), 9), getattr(t, "exit_type", ""))
                   for t in result.trade_log if int(t.date) < before_day]).encode())
    h.update(np.array([[r["cash"], r["stock_value"], r["etf_value"]]
                       for r in trace[:before_day]]).round(9).tobytes())
    return h.hexdigest()


# ── 1. the liquidation: right day, right price, explicit exit kind ──────────────


@pytest.mark.parametrize("scope", SCOPES)
@pytest.mark.parametrize("path", ["ffill", "nan"])
@pytest.mark.parametrize("last_close", [110.0, 90.0])  # winner / execution's variant A
def test_ended_holding_is_sold_at_its_last_real_close_after_the_grace(scope, path, last_close):
    result, trace = _run(_panel(last_close=last_close, path=path), scope)
    assert _dead_trades(result, "buy"), "scenario must hold DEAD"
    held_before = _dead_shares(result, upto=LIQ_DAY - 1)
    assert held_before > 0
    sells = _dead_trades(result, "sell")
    assert len(sells) == 1, f"expected one terminal sale of DEAD, got {len(sells)}"
    sale = sells[0]
    assert int(sale.date) == LIQ_DAY
    assert sale.exit_type == "delisted_or_acquired"
    assert sale.price == pytest.approx(last_close, abs=1e-12)
    assert sale.quantity == pytest.approx(held_before, rel=1e-12)
    assert not sale.is_partial
    assert abs(_dead_shares(result)) < 1e-12, "DEAD must be absent from the book afterwards"
    assert not [t for t in _dead_trades(result, "buy") if int(t.date) > LAST]


@pytest.mark.parametrize("scope", SCOPES)
@pytest.mark.parametrize("slippage_bps, commission", [(0.0, 0.0), (25.0, 1.0)])
def test_cash_is_conserved_to_the_cent(scope, slippage_bps, commission):
    result, trace = _run(_panel(), scope, slippage_bps=slippage_bps, commission=commission)
    assert LIQ_DAY % FREQ != 0, "liquidation day must carry no other flow in this scenario"
    qty = _dead_shares(result, upto=LIQ_DAY - 1)
    assert qty > 0
    expected = qty * 110.0 * (1.0 - slippage_bps / 10_000.0) - commission
    cash_delta = trace[LIQ_DAY]["cash"] - trace[LIQ_DAY - 1]["cash"]
    assert cash_delta == pytest.approx(expected, abs=CENT)
    # Equity identity on the day: the mark leaves the stock book, cash arrives, the
    # only leak is the configured cost.
    stock_delta = trace[LIQ_DAY]["stock_value"] - trace[LIQ_DAY - 1]["stock_value"]
    assert stock_delta == pytest.approx(-qty * 110.0, abs=CENT)
    cost = qty * 110.0 * slippage_bps / 10_000.0 + commission
    assert trace[LIQ_DAY]["port_val"] - trace[LIQ_DAY - 1]["port_val"] == pytest.approx(
        -cost, abs=CENT)
    for row in trace:
        assert row["port_val"] == pytest.approx(
            row["cash"] + row["stock_value"] + row["etf_value"] + row["overlay_value"], abs=1e-6)


def test_active_scope_keeps_the_proceeds_in_the_sleeve():
    result, trace = _run(_panel(), "active_sleeve_compounding")
    proceeds = _dead_trades(result, "sell")[0].amount
    nxt = (LIQ_DAY // FREQ + 1) * FREQ
    for d in range(LIQ_DAY, nxt):
        assert trace[d]["cash"] >= proceeds - CENT
        assert trace[d]["etf_value"] == pytest.approx(trace[LIQ_DAY - 1]["etf_value"], abs=CENT)
        assert trace[d]["cash_routing"] == "hold_in_sleeve"


def test_overall_scope_resplits_the_proceeds_as_carried_cash_not_as_exit_proceeds():
    """Live did not sell: the broker's cash is in the next run's pool and goes through the
    ETF/stock split (execution I09 section 1). It is not `_exit_proceeds`."""
    result, trace = _run(_panel(), "overall_strategy")
    proceeds = _dead_trades(result, "sell")[0].amount
    nxt = (LIQ_DAY // FREQ + 1) * FREQ
    route = trace[nxt]["route"]
    assert route is not None and trace[nxt]["cash_routing"] == "live_resplit"
    assert route["recycled"] == pytest.approx(0.0, abs=1e-12)
    assert route["new_cash"] == pytest.approx(trace[nxt - 1]["cash"] + CONTRIBUTION, abs=CENT)
    assert route["new_cash"] >= proceeds
    assert route["etf_budget"] + route["stock_budget"] == pytest.approx(route["new_cash"], abs=CENT)


# ── 2. a halt is not an ending ──────────────────────────────────────────────────


@pytest.mark.parametrize("scope", SCOPES)
@pytest.mark.parametrize("halt", [1, 3, K])
def test_a_halt_no_longer_than_the_grace_is_not_liquidated(scope, halt):
    result, _ = _run(_panel(halt=halt), scope)
    assert not _dead_trades(result, "sell")
    assert _dead_shares(result) > 0


def test_a_gap_one_session_longer_than_the_grace_is_liquidated():
    result, _ = _run(_panel(halt=K + 1))
    sells = _dead_trades(result, "sell")
    assert [int(t.date) for t in sells] == [LIQ_DAY]
    assert sells[0].exit_type == "delisted_or_acquired"


@pytest.mark.parametrize("scope", SCOPES)
def test_a_forced_sale_starts_the_ordinary_rebuy_cooldown(monkeypatch, scope):
    """DEAD prints again right after the sale. It can be bought back at the next
    rebalance iff the AFTER-SELL cooldown (not the stop-out one) has run out by then."""
    first = next(d for d in range(LIQ_DAY + 1, N_DAYS) if d % FREQ == 0)

    def bought_back(after_sell):
        monkeypatch.setattr(sim, "BACKTEST_PARAMS", {
            **sim.BACKTEST_PARAMS, "cooldown_days_after_sell": after_sell,
            "cooldown_days_after_stopout": N_DAYS})
        result, _ = _run(_panel(halt=K + 1), scope)
        assert [int(t.date) for t in _dead_trades(result, "sell")] == [LIQ_DAY]
        return first in {int(t.date) for t in _dead_trades(result, "buy")}

    days = sim._calendar_days(_panel(halt=K + 1))
    wait = int(days[first] - days[LIQ_DAY])
    assert bought_back(wait)
    assert not bought_back(wait + 1)


# ── 3. no lookahead ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("scope", SCOPES)
def test_prefix_invariance_under_truncation(scope):
    """Every decision before day T is the same whether or not rows from T on exist."""
    full, full_trace = _run(_panel(), scope)
    for cut in (LAST + 2, LIQ_DAY - 1, LIQ_DAY, LIQ_DAY + 1, LIQ_DAY + 2, 41, 52):
        part, part_trace = _run(_panel(n_days=cut), scope)
        assert _decisions(part, part_trace, cut - 1) == _decisions(full, full_trace, cut - 1), cut
        sold = [int(t.date) for t in _dead_trades(part, "sell")]
        assert sold == ([LIQ_DAY] if cut > LIQ_DAY else []), (cut, sold)


@pytest.mark.parametrize("scope", SCOPES)
def test_the_decision_does_not_depend_on_what_the_series_does_later(scope):
    """Three futures a live observer cannot tell apart on the liquidation day: the series
    never prints again, resumes far lower, or resumes far higher. Same sale, same day,
    same price; identical decisions until the futures diverge."""
    resume_day = LIQ_DAY + 9
    runs = [_run(_panel(resume=r), scope)
            for r in (None, (resume_day, 5.0), (resume_day, 900.0))]
    digests = {_decisions(r, t, resume_day) for r, t in runs}
    assert len(digests) == 1
    for r, _ in runs:
        sale = [t for t in _dead_trades(r, "sell") if int(t.date) < resume_day]
        assert [(int(t.date), t.price, t.exit_type) for t in sale] == [
            (LIQ_DAY, 110.0, "delisted_or_acquired")]


def test_nothing_is_sold_while_a_live_observer_could_still_be_looking_at_a_halt():
    """On every session up to LAST + K the ended series and a halt that resumes at
    LAST + K + 1 are the same data: no sale may happen there."""
    ended, t_end = _run(_panel())
    halted, t_halt = _run(_panel(halt=K))
    assert _decisions(ended, t_end, LIQ_DAY) == _decisions(halted, t_halt, LIQ_DAY)
    assert not [t for t in _dead_trades(ended, "sell") if int(t.date) < LIQ_DAY]


# ── 4. padded vendor rows are not tradeable for buys ────────────────────────────


def _padded_entry_panel():
    """STK2 lists on day 11, trades two sessions, then carries padded rows (flat close,
    zero volume, native close present) from day 13. Never held before the padding."""
    prices = np.full((N_DAYS, 4), 100.0)
    tradeable = np.ones((N_DAYS, 4), dtype=bool)
    volume = _volume(N_DAYS)
    tradeable[:11, 2] = False
    volume[:11, 2] = 0.0
    volume[13:, 2] = 0.0
    return _make_precomp(n_days=N_DAYS, stock_prices=prices)._replace(
        tradeable_mask_daily=tradeable, dollar_volume_daily=np.where(tradeable, prices * volume, np.nan))


@pytest.mark.parametrize("scope", SCOPES)
def test_no_buy_on_a_padded_zero_volume_row(scope):
    result, _ = _run(_padded_entry_panel(), scope)
    assert [t for t in result.trade_log if t.side == "buy" and t.symbol != "STK2"]
    assert not [t for t in result.trade_log if t.symbol == "STK2"], "bought on a padded row"
    stats = result.terminal_liquidation
    assert stats["padded_row_universe_blocks"] > 0
    assert stats["padded_row_buys"] == 0


def test_padded_rows_leave_the_entry_universe():
    """Execution's variant B: with the padded rows still `tradeable` in the mask, the
    name must not be a candidate on them."""
    pc = _panel(pad=10)
    assert pc.tradeable_mask_daily[LAST + 1 : LAST + 11, DEAD].all()
    real = sim.real_print_panel(pc.prices, pc.dollar_volume_daily, pc.tradeable_mask_daily)
    assert real[: LAST + 1, DEAD].all() and not real[LAST + 1 :, DEAD].any()
    scores = np.array([0.5, 0.9, 0.5, 0.5])
    params = _no_exit_params(index_pct=INDEX)
    for day in range(LAST + 1, LAST + 11):
        gated, _ = select_candidates(day, scores, pc, params, _OPEN_CS, real_print_row=real[day])
        ungated, _ = select_candidates(day, scores, pc, params, _OPEN_CS)
        assert ungated[DEAD] and not gated[DEAD]
        assert gated[[0, 2, 3]].all()
    result, _ = _run(pc)
    assert not [t for t in _dead_trades(result, "buy") if int(t.date) > LAST]
    assert [int(t.date) for t in _dead_trades(result, "sell")] == [LIQ_DAY]


@pytest.mark.parametrize("scope", SCOPES)
def test_exact_repeat_rows_with_volume_are_padding_too(scope):
    """The vendor's other padding shape: the last real row copied, volume included."""
    result, _ = _run(_panel(pad=10, pad_volume="repeat"), scope)
    assert [(int(t.date), t.price) for t in _dead_trades(result, "sell")] == [(LIQ_DAY, 110.0)]
    assert not [t for t in _dead_trades(result, "buy") if int(t.date) > LAST]


@pytest.mark.parametrize("scope", SCOPES)
def test_the_price_is_the_last_real_close_not_a_padded_quote(scope):
    """A zero-volume row may carry another close. Nobody traded there: the sale is priced
    on the last real print, and the mark-to-sale difference is the only equity move."""
    result, trace = _run(_panel(pad=10, pad_close=104.0), scope)
    sale = _dead_trades(result, "sell")
    assert [(int(t.date), t.price) for t in sale] == [(LIQ_DAY, 110.0)]
    move = trace[LIQ_DAY]["port_val"] - trace[LIQ_DAY - 1]["port_val"]
    assert move == pytest.approx(sale[0].quantity * (110.0 - 104.0), abs=CENT)


def test_real_print_panel_is_causal():
    """Row d is the same whether the load stops at d or runs on, on data full of gaps,
    zero volumes and repeats."""
    rng = np.random.default_rng(5)
    prices = rng.choice([10.0, 11.0, 12.0, np.nan], size=(80, 6), p=[0.4, 0.3, 0.2, 0.1])
    dv = prices * rng.choice([0.0, 1e5, 2e5], size=(80, 6), p=[0.2, 0.4, 0.4])
    mask = rng.random((80, 6)) > 0.1
    full = sim.real_print_panel(prices, dv, mask)
    assert 0 < full.sum() < full.size
    for cut in range(1, 80):
        np.testing.assert_array_equal(
            sim.real_print_panel(prices[:cut], dv[:cut], mask[:cut]), full[:cut])


def test_real_print_panel_rules():
    prices = np.array([[10.0, 5.0, 7.0], [10.0, 5.0, np.nan], [10.0, 6.0, 7.0], [10.0, 6.0, 7.0]])
    dv = np.array([[1e6, 5e5, 7e5], [1e6, 0.0, np.nan], [1.2e6, np.nan, 7e5], [1.2e6, 6e5, 7e5]])
    real = sim.real_print_panel(prices, dv, None)
    # col 0: row 1 and row 3 are exact (close, volume) repeats of the row before.
    # col 1: zero volume, missing volume, then a real print.
    # col 2: no close; a repeat is judged against the PREVIOUS ROW only (causal).
    assert real.tolist() == [
        [True, True, True], [False, False, False], [True, False, True], [False, True, False]]
    # Without volume data only the native close can be judged.
    assert sim.real_print_panel(prices, None, None).tolist() == np.isfinite(prices).tolist()
    mask = np.ones_like(prices, dtype=bool)
    mask[0, 0] = False
    assert not sim.real_print_panel(prices, None, mask)[0, 0]


# ── 5. switch, "before" arm, counters ───────────────────────────────────────────


def test_default_is_on_and_the_switch_reproduces_the_old_simulator():
    signature = inspect.signature(run_simulation)
    assert signature.parameters["terminal_liquidation"].default is True
    assert signature.parameters["terminal_grace_sessions"].default == sim.TERMINAL_GRACE_SESSIONS
    before, trace = _run(_panel(), terminal_liquidation=False)
    assert not _dead_trades(before, "sell"), "before arm must keep the frozen holding"
    qty = _dead_shares(before)
    assert qty > 0
    # The defect, pinned: carried at the last cached close to the end, never paid out.
    assert before.terminal_liquidation["enabled"] is False
    assert [r["frozen_value"] for r in trace[LIQ_DAY:]] == pytest.approx(
        [qty * 110.0] * (N_DAYS - LIQ_DAY), abs=CENT)
    after, after_trace = _run(_panel())
    assert [r["frozen_value"] for r in after_trace] == [0.0] * N_DAYS
    assert _decisions(before, trace, LIQ_DAY) == _decisions(after, after_trace, LIQ_DAY)


@pytest.mark.parametrize("scope", SCOPES)
def test_switch_is_a_no_op_when_no_series_ends(scope):
    pc = _make_precomp(n_days=N_DAYS)
    on, on_trace = _run(pc, scope)
    off, off_trace = _run(pc, scope, terminal_liquidation=False)
    assert _decisions(on, on_trace, N_DAYS) == _decisions(off, off_trace, N_DAYS)
    np.testing.assert_array_equal(on.equity_curve, off.equity_curve)
    assert on.terminal_liquidation["forced_liquidations"] == 0
    assert on.terminal_liquidation["no_print_position_days"] == 0


@pytest.mark.parametrize("scope", SCOPES)
def test_per_run_counters(scope):
    after, _ = _run(_panel(), scope)
    before, before_trace = _run(_panel(), scope, terminal_liquidation=False)
    a, b = after.terminal_liquidation, before.terminal_liquidation
    qty = _dead_shares(after, upto=LIQ_DAY - 1)
    assert (a["enabled"], b["enabled"]) == (True, False)
    assert a["grace_sessions"] == K
    assert a["forced_liquidations"] == 1 and b["forced_liquidations"] == 0
    assert a["forced_liquidation_notional"] == pytest.approx(qty * 110.0, abs=CENT)
    # held without a real print: the K grace sessions (after) / every session to the end (before)
    assert a["no_print_position_days"] == K
    assert a["no_print_position_value_days"] == pytest.approx(K * qty * 110.0, abs=CENT)
    assert a["frozen_position_days"] == 0 and a["frozen_position_value_days"] == 0.0
    tail = N_DAYS - 1 - LAST
    assert b["no_print_position_days"] == tail
    assert b["frozen_position_days"] == tail - K
    assert b["frozen_position_value_days"] == pytest.approx((tail - K) * qty * 110.0, abs=CENT)
    assert b["position_value_days"] == pytest.approx(
        sum(r["stock_value"] for r in before_trace), abs=0.01)
    assert 0.0 < b["max_frozen_share_of_active_equity"] <= 1.0
    assert a["max_frozen_share_of_active_equity"] == 0.0
    # Counts what the entry filter removes, so the before arm reports 0, not "none padded".
    assert b["padded_row_universe_blocks"] == 0
    assert before_trace[LIQ_DAY]["frozen_value"] == pytest.approx(qty * 110.0, abs=CENT)


# ── 6. plumbing and scope fences ────────────────────────────────────────────────


def test_windows_keep_the_full_load_panel():
    """A repeat is judged against the previous row, which a sliced window does not have:
    the loader builds the panel once and `slice_precomp` carries it."""
    from backtesting.regime_scope import slice_precomp

    pc = _panel(pad=10)
    pc = pc._replace(real_print_mask_daily=sim.real_print_panel(
        pc.prices, pc.dollar_volume_daily, pc.tradeable_mask_daily))
    window = slice_precomp(pc, slice(LAST + 1, N_DAYS))
    np.testing.assert_array_equal(window.real_print_mask_daily, pc.real_print_mask_daily[LAST + 1 :])
    assert not window.real_print_mask_daily[:, DEAD].any()


def test_strict_loader_separates_padded_rows_from_the_tradeable_mask(cache):
    """The strict panel's delisted name keeps its native (scoring) rows; the padded tail
    before its roster delist date is not a real print."""
    roster, prices, frame = cache
    frame = frame.assign(volume=1e6 + 1e3 * np.arange(len(frame)))
    for sym in ("SPY", "LIVE"):
        frame.to_parquet(prices / f"{sym}.parquet")
    dead = frame.iloc[:-1].copy()
    dead.iloc[-2:, 1] = 0.0  # two zero-volume rows, then the roster's delist date
    dead.to_parquet(prices / "DEAD.parquet")
    pd.DataFrame({"symbol": ["DEAD"], "delist_date": [_DATES[-2]]}).to_parquet(roster)
    panel = _load()
    col, live = panel.symbols.index("DEAD"), panel.symbols.index("LIVE")
    assert panel.tradeable_mask_daily[-5:, col].tolist() == [True] * 4 + [False]
    assert panel.real_print_mask_daily[-5:, col].tolist() == [True] * 2 + [False] * 3
    assert panel.real_print_mask_daily[:, live].all()
    assert panel.prices[-1, col] == 40.0  # still marked


def test_random_window_results_carry_the_counters():
    from backtesting.random_walk import random_window_backtest

    summary = random_window_backtest(
        _panel(n_days=320), _no_exit_params(index_pct=INDEX), n_windows=2, window_days=60, seed=3,
        starting_capital=CAPITAL, weekly_contribution=CONTRIBUTION,
        rebalance_frequency_days=FREQ, scope="active_sleeve_compounding")
    assert summary.window_results
    for w in summary.window_results:
        assert w.terminal_liquidation["enabled"] is True
        assert w.terminal_liquidation["grace_sessions"] == K


@pytest.mark.parametrize("scope", SCOPES)
def test_archetype_ladder_books_the_terminal_exit(scope):
    trace: list = []
    result = run_simulation(
        _panel(), _no_exit_params(index_pct=INDEX), starting_capital=CAPITAL,
        weekly_contribution=CONTRIBUTION, rebalance_frequency_days=FREQ,
        exit_check_frequency_days=FREQ, cs_params=_OPEN_CS, scope=scope,
        accounting_trace=trace, archetype_aware=True)
    booked = sum(b.get("delisted_or_acquired", 0) for b in result.archetype_exit_breakdown.values())
    assert booked == result.terminal_liquidation["forced_liquidations"] == 1


def test_live_paths_do_not_know_the_research_exit():
    """Live reads holdings from the broker and has no corporate-action step; this ticket
    must not add one. Acquisition consideration and bankruptcy recovery are not modelled."""
    src = pathlib.Path(sim.__file__).resolve().parents[1]
    for package in ("portfolio", "execution"):
        for path in (src / package).rglob("*.py"):
            text = path.read_text()
            assert "delisted_or_acquired" not in text, path
            assert "terminal_liquidation" not in text, path
            assert "real_print" not in text, path
