"""D28: the stored trailing peak follows a stock split, and nothing else makes it move.

Every case goes through the real `sell_cycle`, run after run, with its own store on disk.
"""

import datetime
import itertools

import numpy as np
import pandas as pd
import pytest

import portfolio.manager as mgr
import portfolio.sell_engine as sell_engine
import util
from portfolio.manager import PortfolioManager
from tests.test_live_path_audit_fixes import quiet_manager as quiet_manager

STOP, TRAIL, ARM = -0.25, -0.20, 0.30


@pytest.fixture
def account(quiet_manager, monkeypatch):
    """week(quantity, cost, price) -> (reason of a sale or None, peak the trail was judged on)"""
    for key, value in {"stop_loss_pct": STOP, "trailing_stop_pct": TRAIL, "take_profit_pct": 9.0}.items():
        monkeypatch.setitem(util.SELL_RULES, key, value)
    monkeypatch.setitem(util.ARCHETYPE_PARAMS, "enabled", False)
    monkeypatch.setattr(sell_engine, "_TRAIL_ARM_GAIN", ARM)
    judged, real = {}, mgr.evaluate_sell_candidate

    def watched(symbol, data, metrics, **kw):
        out = real(symbol, data, metrics, **kw)
        judged[symbol] = (out["reason"] if out["should_sell"] else None, kw["peak_price"])
        return out

    monkeypatch.setattr(mgr, "evaluate_sell_candidate", watched)

    def week(quantity, cost, price):
        judged.clear()
        pm, broker = quiet_manager({"AAA": {  # strings, as the broker sends them
            "quantity": f"{quantity:.8f}", "average_buy_price": f"{cost:.4f}", "price": f"{price:.6f}",
            "equity": f"{quantity * price:.2f}", "percent_change": f"{100 * (price / cost - 1):.2f}",
            "created_at": "2020-01-01T00:00:00+00:00"}})
        pm.sell_cycle()
        assert bool(broker.sold) == (judged["AAA"][0] is not None)
        return judged["AAA"]

    return week


def _stored():
    return pd.read_csv(PortfolioManager._PEAK_PRICES_CSV).iloc[0]


def _days_later(days):
    """Move the date of the first unclear run back."""
    table = pd.read_csv(PortfolioManager._PEAK_PRICES_CSV)
    day = datetime.date.fromisoformat(table.at[0, "unclear_since"]) - datetime.timedelta(days=days)
    table.at[0, "unclear_since"] = day.isoformat()
    table.to_csv(PortfolioManager._PEAK_PRICES_CSV, index=False)


def _before(week, quantity=10.0):
    """Two runs: 10 shares at 100, a peak of 150, now 140."""
    assert week(quantity, 100, 150) == (None, 150)
    assert week(quantity, 100, 140) == (None, 150)


@pytest.mark.parametrize("quantity", [10.0, 0.214286])
@pytest.mark.parametrize("ratio", [4, 2, 3 / 2, 20, 1 / 4, 1 / 10, 2 / 3])
def test_a_split_rescales_the_peak(account, ratio, quantity):
    _before(account, quantity)
    after = (quantity * ratio, 100 / ratio)
    reason, peak = account(*after, 138 / ratio)
    assert reason is None and peak == pytest.approx(150 / ratio)
    # The same trail as without the split: -19% holds, -21% sells.
    assert account(*after, 0.81 * 150 / ratio)[0] is None
    reason, peak = account(*after, 0.79 * 150 / ratio)
    assert "trailing stop: -21.0%" in reason and peak == pytest.approx(150 / ratio)


@pytest.mark.parametrize("ratio", [4, 3 / 2, 1 / 4])
@pytest.mark.parametrize("first", [f for f in itertools.product((0, 1), repeat=3) if 0 < sum(f) < 3])
def test_a_broker_that_updates_some_fields_first(account, ratio, first):
    """Never a trailing sale on mixed units, in that run or later; the stop-loss stays as it is."""
    _before(account)
    old, new = (10.0, 100.0, 140.0), (10.0 * ratio, 100 / ratio, 140 / ratio)
    mixed = [n if moved else o for o, n, moved in zip(old, new, first, strict=True)]
    if first == (0, 0, 1) and ratio == 3 / 2:
        # Only the price moved, by a third: nothing tells it from a fall of a third. Sold, as ever.
        assert "trailing stop" in account(*mixed)[0]
        return
    stopped = mixed[2] / mixed[1] - 1 <= STOP
    for _ in range(2):  # a second run on the same day changes nothing
        reason, _ = account(*mixed)
        assert ("stop loss" in reason) if stopped else reason is None
    for _ in range(3):
        reason, peak = account(*new)
        assert reason is None and peak in (None, pytest.approx(150 / ratio), pytest.approx(140 / ratio))
        if not pd.isna(_stored()["unclear_since"]):
            _days_later(7)
    assert peak is not None, "the trail is on again"
    assert "trailing stop" in account(*new[:2], 0.75 * 140 / ratio)[0]


def test_a_price_that_lags_is_not_stored_as_the_new_peak(account):
    _before(account)
    assert account(40, 25, 140) == (None, 140)  # count and cost first
    assert _stored()["peak_price"] == 150
    assert account(40, 25, 35) == (None, pytest.approx(37.5))


@pytest.mark.parametrize("bought", ["before", "after"])
@pytest.mark.parametrize("size", [0.004, 0.1, 1.0])
@pytest.mark.parametrize("ratio", [4, 2, 3 / 2, 4 / 3, 5 / 4, 6 / 5])
def test_a_split_and_an_add_between_two_runs(account, caplog, ratio, bought, size):
    """Judged on a floor that is never above the true peak; the old peak is kept for 5 days."""
    _before(account)
    paid = 138 if bought == "before" else 138 / ratio
    added = 10 * size * (1 if bought == "before" else ratio)
    quantity = 10 * ratio + (added * ratio if bought == "before" else added)
    now = (quantity, (1000 + added * paid) / quantity, 138 / ratio)
    reason, floor = account(*now)
    assert reason is None and 138 / ratio - 1e-5 <= floor <= 150 / ratio + 1e-9
    assert "Possible stock split, unclear since" in caplog.text
    assert _stored()["peak_price"] == 150, "kept as it was"
    _days_later(4)
    assert account(*now) == (None, floor) and _stored()["peak_price"] == 150
    _days_later(1)
    assert account(*now) == (None, floor) and "this is the stored peak" in caplog.text
    assert pd.isna(_stored()["unclear_since"]) and _stored()["peak_price"] == pytest.approx(floor)
    if size < 1:  # a large add after a rise lifts the average cost: the trail is not armed
        assert "trailing stop" in account(*now[:2], 0.79 * floor)[0]


@pytest.mark.parametrize("ratio, whole", [(6 / 5, 8), (5 / 4, 9), (4 / 3, 10), (3 / 2, 11)])
def test_cash_for_part_of_a_share(account, ratio, whole):
    _before(account, whole)
    assert account(int(whole * ratio + 1e-9), 100 / ratio, 138 / ratio) == (None, pytest.approx(150 / ratio, rel=1e-4))


def test_the_old_peak_returns_when_there_was_no_split(account):
    _before(account)
    assert account(12.5, 80, 138) == (None, 138), "count and cost of a split, price of none"
    assert _stored()["peak_price"] == 150
    assert account(10, 100, 121) == (None, 150), "the broker corrected count and cost"
    assert "trailing stop" in account(10, 100, 119)[0]


def test_a_date_in_the_future_counts_as_today(account):
    _before(account)
    now = (11, 80, 110)
    account(*now)
    _days_later(-400)
    account(*now)
    assert _stored()["unclear_since"] == datetime.date.today().isoformat()
    _days_later(5)
    account(*now)
    assert pd.isna(_stored()["unclear_since"])


def test_a_real_fall_in_an_unclear_week_still_sells(account):
    """No split: most sold, then 1000 dollars of it bought at 90."""
    _before(account)
    quantity = 3 + 1000 / 90
    reason, floor = account(quantity, 1300 / quantity, 90)
    assert floor == 125 and "trailing stop" in reason


def test_an_add_that_raises_the_cost_hides_no_split(account):
    """2:1 and ten more shares far above the old cost: 10 at 100 become 30 at 83.33, or 110."""
    for price in (150, 230):
        account(10, 100, 2 * price * 1.05)
        quantity, cost = 30, (1000 + 10 * price) / 30
        assert account(quantity, cost, price) == (None, pytest.approx(1.05 * price))
        open(PortfolioManager._PEAK_PRICES_CSV, "w").close()


def test_a_split_and_a_partial_sale_between_two_runs(account):
    _before(account)
    assert account(12, 25, 35) == (None, 37.5)  # 40 shares, 28 sold
    open(PortfolioManager._PEAK_PRICES_CSV, "w").close()
    _before(account)
    assert account(8, 25, 35) == (None, 37.5)  # 32 sold: fewer shares than before


def test_a_reverse_split_and_a_partial_sale_raise_the_peak_to_the_price(account):
    """No ratio is guessed here either; the old peak is too low, so the trail stays on."""
    _before(account)
    assert account(2, 400, 560) == (None, 560)


def test_the_other_rules_run_while_a_split_is_unclear(account):
    _before(account)
    assert "stop loss" in account(10, 25, 0.7 * 25)[0]


@pytest.mark.parametrize("name, quantity, cost, price", [
    ("an add that lowers the cost", 20, 95, 90),
    ("an add that lowers the cost by exactly 5 to 4", 20, 80, 60),
    ("twice the shares at the same cost", 20, 100, 118),
    ("half sold", 5, 100, 118),
    ("sold and bought back", 12, 96, 106),
    ("half sold, then an add", 12, 97, 92),
    ("a cost lowered by a spin-off or a return of capital", 10, 93, 118),
    ("cost halved, paid for", 30, 50, 25),
    ("a price that halved", 10, 100, 75.1),
    ("nothing", 10, 100, 118),
])
def test_trades_and_price_moves_are_not_splits(account, name, quantity, cost, price):
    _before(account)
    assert account(quantity, cost, price)[1] == 150, name


def _history(seed):
    """Weekly (quantity, cost, price) without a split: holds, adds at some price of the week, or sales.
    Not both in one week: in a large fall that can be unclear (rule 17)."""
    rng = np.random.default_rng([seed, 28])
    price = float(rng.choice([0.8, 12, 140, 900]))
    quantity, cost = float(rng.uniform(20, 2000)) / price, price * float(rng.uniform(0.6, 1.6))
    weeks = []
    for _ in range(12):
        weeks.append((round(quantity, 6), round(cost, 4), round(price, 4)))
        kinds = set()
        days = price * np.exp(np.cumsum(rng.normal(rng.normal(0, 0.02), rng.choice([0.01, 0.03, 0.07]), 5)))
        for _ in range(int(rng.choice([0, 1, 1, 2]))):
            paid, money = float(rng.choice(days)), float(rng.choice([5, 40, 400, 4000]))
            kind = "sale" if rng.random() < 0.3 else "add"
            if kinds - {kind}:
                continue
            kinds.add(kind)
            if kind == "sale":  # sold at any price, the average cost stays
                quantity *= float(rng.choice([0.5, 0.25, 0.67, 0.8]))
            else:
                cost = (quantity * cost + money) / (quantity + money / paid)
                quantity += money / paid
        price = float(days[-1])
    return weeks


@pytest.mark.parametrize("seed", range(300))
def test_without_a_split_the_peak_is_the_highest_price_seen(account, seed):
    weeks, peak = _history(seed), 0.0
    for quantity, cost, price in weeks:
        peak = max(peak, price) if peak else max(cost, price)
        assert account(quantity, cost, price)[1] == pytest.approx(peak, rel=1e-12)


@pytest.mark.parametrize("quantity, cost, price, expected", [
    (7, 71.4286, 90, (1, False)),  # average cost under 0.9 of the lower price: no sale and purchase
    (7, 71.4286, 75, (1, True)),  # and above it: 8 sold, 5 bought at 60
    (18.6667, 64.2857, 90, (1, False)),  # bought under 0.7 of any price of a 3:2 split
    (18.5034, 97.2794, 117.6, (5 / 4, False)),  # the price did not fall enough for a 4:3 split
])
def test_where_the_limits_are(quantity, cost, price, expected):
    from portfolio.peak_store import PeakRow, _split

    assert _split(PeakRow(150.0, 10.0, 100.0, 140.0), quantity, cost, price) == expected


def test_a_file_without_the_new_columns_loads_as_it_is(account):
    """And a split from before the first run with them stays unseen."""
    pd.DataFrame([("AAA", 150.0)], columns=["symbol", "peak_price"]).to_csv(
        PortfolioManager._PEAK_PRICES_CSV, index=False)
    assert account(10, 100, 140) == (None, 150)
    assert dict(_stored().dropna()) == {
        "symbol": "AAA", "peak_price": 150, "quantity": 10, "average_buy_price": 100, "price": 140}
    pd.DataFrame([("AAA", 150.0)], columns=["symbol", "peak_price"]).to_csv(
        PortfolioManager._PEAK_PRICES_CSV, index=False)
    assert "trailing stop" in account(40, 25, 35)[0]


def test_a_run_without_an_average_cost_does_not_lose_the_split(account):
    from portfolio.peak_store import PeakRow, settle

    row, day = PeakRow(150.0, 10.0, 100.0, 140.0), datetime.date.today()
    kept, peak = settle("AAA", row, {"quantity": "10", "average_buy_price": "0.0000"}, 155.0, day)
    assert peak == 155 and (kept.quantity, kept.cost, kept.price) == (10, 100, 140)
    assert settle("AAA", kept, {"quantity": 40, "average_buy_price": 25}, 35.0, day)[1] == 155 / 4


def test_a_damaged_row_does_not_stop_the_sell_cycle(account):
    pd.DataFrame([("AAA", 150.0, "x", -1, None, "soon")], columns=[
        "symbol", "peak_price", "quantity", "average_buy_price", "price", "unclear_since"]).to_csv(
        PortfolioManager._PEAK_PRICES_CSV, index=False)
    assert account(10, 100, 140) == (None, 150)


def test_the_dashboard_and_the_watch_read_the_peak_the_sell_cycle_will_use(account, monkeypatch, tmp_path):
    from reporting import position_watch
    from ui.components import portfolio as page

    monkeypatch.setattr(mgr, "_read_data_or_none", lambda name: None)
    monkeypatch.setattr("strategy.regimes.detector.get_current_regime", lambda: "bullish")
    monkeypatch.setattr("data.cache.DATA_DIRECTORY", str(tmp_path))
    monkeypatch.setattr(page, "DATA_DIR", __import__("pathlib").Path(PortfolioManager._PEAK_PRICES_CSV).parent)
    _before(account)
    for quantity, cost, price, peak in (
        (10, 100, 145, 150), (40, 25, 35, 37.5), (44, 1138 / 44, 34.5, 37.5), (9, 30, 110, 110),
    ):
        held = {"quantity": quantity, "average_buy_price": cost,
                "percent_change": 100 * (price / cost - 1)}  # the saved file has no price
        assert position_watch._deciding_inputs({"AAA": held}, None)[1]["AAA"] == pytest.approx(peak)
        shown, notes = page._load_peak_prices(pd.DataFrame([{"symbol": "AAA", **held}]))
        from portfolio.exit_levels import live_peak

        assert live_peak(held, shown.get("AAA")) == pytest.approx(peak)
        says = {44: "judged on a peak of $37.50 instead of $150.00", 9: "trailing stop paused"}.get(quantity)
        events = position_watch.run_position_watch({"AAA": held})
        told = [e["detail"] for e in events if e["type"] == "split_unclear"]
        flags = page._enrich_holdings(
            pd.DataFrame([{"symbol": "AAA", "sleeve": "active", **held}]), None, pd.DataFrame(),
            shown, [], notes)["risk_flags"][0]
        for texts in (told, [f for f in flags if "split" in f]):
            assert len(texts) == (says is not None)
            assert not says or (says in texts[0] and f"since {datetime.date.today()}" in texts[0])
    assert _stored()["peak_price"] == 150, "reading writes nothing"


def test_the_page_passes_the_note_on(monkeypatch):
    from ui.components import portfolio as page

    class Stop(Exception):
        pass

    def table(*args):
        assert args[3] == {"AAA": 1.0} and args[5] == {"AAA": "note"}
        raise Stop

    monkeypatch.setattr(page, "_load_holdings", lambda: pd.DataFrame({"symbol": ["AAA"]}))
    monkeypatch.setattr(page, "_load_agg", lambda: None)
    monkeypatch.setattr(page, "_load_buy_context", lambda: pd.DataFrame())
    monkeypatch.setattr(page, "_load_peak_prices", lambda held: ({"AAA": 1.0}, {"AAA": "note"}))
    monkeypatch.setattr(page, "_enrich_holdings", table)
    with pytest.raises(Stop):
        page.render()
