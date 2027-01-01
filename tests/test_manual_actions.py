"""
tests/test_manual_actions.py — Manual-action attribution + backfill.

All stores live in a per-test tmp dir (the `stores` fixture repoints every
path function); no network. Thresholds/memberships come from live config
constants (util.ETFS, util.DIVIDEND_PARAMS), never hardcoded copies.
"""

from __future__ import annotations

import datetime
import json

import pandas as pd
import pytest

import execution.order_registry as oreg
import portfolio.manual_actions as ma
import portfolio.position_journal as pj
import portfolio.sleeve_tracker as st
from execution.fills import BrokerFill
from execution.robinhood import normalize_robinhood_order
from portfolio.manual_actions import (
    backfill_manual_actions,
    load_bot_registry,
    load_manual_actions,
    record_bot_order,
    scan_manual_actions,
)
from util import ETFS

NON_ETF = "ZZTQ"  # synthetic active-sleeve ticker


@pytest.fixture
def stores(tmp_path, monkeypatch):
    """Point every store this feature touches at one per-test tmp dir."""
    from portfolio.manager import PortfolioManager

    monkeypatch.setattr(oreg, "_data_dir", lambda: tmp_path)
    monkeypatch.setattr(ma, "_data_dir", lambda: tmp_path)
    monkeypatch.setattr(ma, "_run_reports_dir", lambda: tmp_path / "run_reports")
    monkeypatch.setattr(st, "_data_dir", lambda: tmp_path)
    monkeypatch.setattr(pj, "_journal_path", lambda: tmp_path / "position_journal.csv")
    monkeypatch.setattr(PortfolioManager, "_SELL_HISTORY_CSV", str(tmp_path / "sell_history.csv"))
    monkeypatch.setattr(PortfolioManager, "_BUY_HISTORY_CSV", str(tmp_path / "buy_history.csv"))
    assert NON_ETF not in ETFS  # membership from live config
    return tmp_path


def _fill(
    order_id: str = "man-1",
    symbol: str = NON_ETF,
    side: str = "sell",
    quantity: float = 2.0,
    price: float = 10.0,
    executed_at: str = "2026-12-20T15:30:00+00:00",
    source: str = "robinhood",
) -> BrokerFill:
    return BrokerFill(
        order_id=order_id,
        symbol=symbol,
        side=side,
        quantity=quantity,
        price=price,
        amount=quantity * price,
        executed_at=executed_at,
        source=source,
    )


def _classification(scan: pd.DataFrame, order_id: str) -> str:
    return scan.loc[scan["order_id"] == order_id, "classification"].iloc[0]


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


def test_scan_classifies_all_four_buckets(stores):
    # bot: registered at submit time (registry starts 2026-12-01)
    record_bot_order("bot-1", "AAA", "buy", placed_at="2026-12-01T00:00:00+00:00")
    # backfilled: already in the processed ledger
    ma._append_ledger_row(
        {
            "order_id": "done-1",
            "symbol": "BBB",
            "side": "sell",
            "quantity": 1.0,
            "price": 5.0,
            "amount": 5.0,
            "executed_at": "2026-12-10T00:00:00+00:00",
            "source": "robinhood",
            "classification": "manual",
            "backfilled_at": "2026-12-11T00:00:00+00:00",
            "was_loss_estimate": False,
        }
    )
    # probable_bot: pre-registry fill matching a sell_history row within ±1d
    pd.DataFrame([{"symbol": "OLD", "sell_date": "2026-11-15", "was_loss": False}]).to_csv(
        stores / "sell_history.csv", index=False
    )

    fills = [
        _fill("bot-1", "AAA", "buy", executed_at="2026-12-01T15:00:00+00:00"),
        _fill("done-1", "BBB", "sell", executed_at="2026-12-10T00:00:00+00:00"),
        _fill("pre-1", "OLD", "sell", executed_at="2026-11-16T15:00:00+00:00"),
        _fill("man-1", NON_ETF, "sell", executed_at="2026-12-20T15:00:00+00:00"),
    ]
    scan = scan_manual_actions(fills)

    assert _classification(scan, "bot-1") == "bot"
    assert _classification(scan, "done-1") == "backfilled"
    assert _classification(scan, "pre-1") == "probable_bot"
    assert _classification(scan, "man-1") == "manual"
    assert scan["match_reason"].notna().all()


def test_scan_bootstraps_registry_from_run_reports(stores):
    reports = stores / "run_reports"
    reports.mkdir()
    (reports / "20261210T000000.000000Z-abc.json").write_text(
        json.dumps(
            {
                "started": "2026-12-10T00:00:00+00:00",
                "orders": [{"symbol": "AAA", "side": "buy", "order_id": "rr-1", "state": "filled"}],
            }
        )
    )
    scan = scan_manual_actions([_fill("rr-1", "AAA", "buy")])
    assert _classification(scan, "rr-1") == "bot"
    assert load_bot_registry().empty  # preview is read-only, even with archived orders
    from portfolio.manual_actions import bootstrap_bot_registry_from_run_reports

    assert bootstrap_bot_registry_from_run_reports() == 1
    assert bootstrap_bot_registry_from_run_reports() == 0
    assert "rr-1" in set(load_bot_registry()["order_id"])


def test_scan_heuristic_applies_even_after_registry_start(stores):
    """Probe: /tmp/ma_probe/probe_registry_miss.py (finding 3 / finding 8).

    record_bot_order never raises into the order path, so a bot order CAN be
    missing from the registry. A post-registry fill matching bot-written
    history must therefore classify probable_bot (withheld, reported) — the
    old registry_start gating classified it plain `manual` and auto-backfilled
    a duplicate sell row that shadowed the manager's was_loss.
    """
    record_bot_order("bot-1", "AAA", "buy", placed_at="2026-12-01T00:00:00+00:00")
    # The bot's own stores for its (unregistered) Dec-20 sell.
    pd.DataFrame([{"symbol": NON_ETF, "sell_date": "2026-12-20", "was_loss": True}]).to_csv(
        stores / "sell_history.csv", index=False
    )
    st.log_exit_proceeds(NON_ETF, 20.0, etf_pct=0.0, notes="bot exit")

    scan = scan_manual_actions(
        [_fill("bot-sell-123", NON_ETF, "sell", executed_at="2026-12-20T15:30:00+00:00")]
    )
    assert _classification(scan, "bot-sell-123") == "probable_bot"
    # Never auto-backfilled: the bot's stores stay untouched.
    report = backfill_manual_actions(scan, apply=True)
    assert report["n_manual"] == 0
    assert all(s["written"] == 0 for s in report["stores"].values())
    assert len(pd.read_csv(stores / "sell_history.csv")) == 1
    assert len(st.load_sleeve_events()) == 1


def test_include_probable_apply_skips_same_day_bot_rows(stores):
    """Probe: /tmp/ma_probe/probe_registry_miss.py, forced through apply.

    Even when a probable_bot fill is force-included (CLI --include-probable),
    the same-(symbol, date) sell row and the same-day unattributed sleeve
    event are skipped — the bot's was_loss=True is never shadowed by a second
    tied-date row (manager.py groupby .last would read the later row) and the
    sleeve never double-counts the proceeds (finding 3's worst effect).
    """
    from portfolio.manager import PortfolioManager

    record_bot_order("bot-1", "AAA", "buy", placed_at="2026-12-01T00:00:00+00:00")
    pd.DataFrame([{"symbol": NON_ETF, "sell_date": "2026-12-20", "was_loss": True}]).to_csv(
        stores / "sell_history.csv", index=False
    )
    st.record_event(
        "exit_proceeds",
        20.0,
        source_symbol=NON_ETF,
        destination="cash",
        notes="bot exit",
        occurred_at=datetime.datetime(2026, 12, 20, 15, 30, tzinfo=datetime.timezone.utc),
    )

    fill = _fill("bot-sell-123", NON_ETF, "sell", executed_at="2026-12-20T15:30:00+00:00")
    scan = scan_manual_actions([fill])
    assert _classification(scan, "bot-sell-123") == "probable_bot"
    scan.loc[:, "classification"] = "manual"  # what --include-probable does

    # The fill alone would estimate was_loss=False (price 10 > avg 5) — the
    # skip must keep the bot's True row instead of appending a shadowing row.
    report = backfill_manual_actions(
        scan, apply=True, holdings={NON_ETF: {"average_buy_price": 5.0}}
    )
    assert report["processed"] == ["bot-sell-123"]
    assert any("probable bot order" in s for s in report["skips"])

    sells = pd.read_csv(stores / "sell_history.csv")
    assert len(sells) == 1 and bool(sells.iloc[0]["was_loss"]) is True
    events = st.load_sleeve_events()
    assert len(events) == 1 and events["amount"].sum() == pytest.approx(20.0)
    pm = object.__new__(PortfolioManager)
    assert pm._load_sell_history()[NON_ETF][1] is True  # cooldown still sees the loss


def test_scan_since_filter_drops_older_fills_and_reports_count(stores):
    scan = scan_manual_actions(
        [
            _fill("old-1", executed_at="2026-11-01T00:00:00+00:00"),
            _fill("new-1", executed_at="2026-12-20T00:00:00+00:00"),
        ],
        since="2026-12-01",
    )
    assert set(scan["order_id"]) == {"new-1"}
    # Finding 6: dropped rows are counted, never silently swallowed.
    assert scan.attrs["n_dropped_since"] == 1
    assert scan_manual_actions([_fill("new-1")], since=None).attrs["n_dropped_since"] == 0


# ---------------------------------------------------------------------------
# Backfill — dry-run, apply, idempotency
# ---------------------------------------------------------------------------


def test_backfill_dry_run_writes_nothing(stores):
    scan = scan_manual_actions([_fill("man-1", NON_ETF, "sell")])
    report = backfill_manual_actions(scan)  # apply defaults to False

    assert report["apply"] is False
    assert report["n_manual"] == 1
    assert report["stores"]["sell_history"]["planned"] == 1
    assert report["stores"]["buy_history"]["planned"] == 0  # a sell plans no buy row
    assert report["stores"]["sleeve_events"]["planned"] == 1
    assert report["stores"]["manual_actions"]["planned"] == 1
    assert report["stores"]["position_journal"]["planned"] == 1
    assert all(s["written"] == 0 for s in report["stores"].values())
    assert not (stores / "sell_history.csv").exists()
    assert not (stores / "manual_actions.csv").exists()
    assert not (stores / "sleeve_events.parquet").exists()
    assert load_manual_actions().empty


def test_backfill_apply_writes_every_store_and_is_idempotent(stores):
    fill = _fill("man-1", NON_ETF, "sell", quantity=3.0, price=12.0)
    scan = scan_manual_actions([fill])
    report = backfill_manual_actions(scan, apply=True)

    assert report["processed"] == ["man-1"]
    for name in ("sell_history", "sleeve_events", "manual_actions", "position_journal"):
        assert report["stores"][name]["written"] == report["stores"][name]["planned"] == 1
    assert report["stores"]["buy_history"]["planned"] == 0

    sells = pd.read_csv(stores / "sell_history.csv")
    assert list(sells.columns) == ["symbol", "sell_date", "was_loss"]
    assert sells.iloc[0]["symbol"] == NON_ETF
    assert sells.iloc[0]["sell_date"] == "2026-12-20"  # executed date, not today

    events = st.load_sleeve_events()
    assert len(events) == 1
    assert events.iloc[0]["event_type"] == "exit_proceeds"
    assert events.iloc[0]["source_symbol"] == NON_ETF
    assert events.iloc[0]["amount"] == pytest.approx(36.0)
    assert events.iloc[0]["etf_pct_routed"] == pytest.approx(0.0)

    ledger = load_manual_actions()
    assert list(ledger["order_id"]) == ["man-1"]
    assert ledger.iloc[0]["status"] == "done"
    # Append-only pending→done trail on disk; the loader collapses to the last row.
    raw = pd.read_csv(stores / "manual_actions.csv")
    assert list(raw["status"]) == ["pending", "done"]
    journal = pj.load_journal()
    assert journal.iloc[0]["event_type"] == "MANUAL_SELL"

    # Second apply: already in the ledger → nothing written anywhere.
    rerun = backfill_manual_actions(scan_manual_actions([fill]), apply=True)
    assert rerun["n_manual"] == 0  # re-scan classifies it as backfilled
    assert all(s["written"] == 0 for s in rerun["stores"].values())
    assert len(pd.read_csv(stores / "sell_history.csv")) == 1
    assert len(load_manual_actions()) == 1
    assert len(st.load_sleeve_events()) == 1

    # Even a stale scan frame (still saying "manual") must not double-write.
    stale = backfill_manual_actions(scan, apply=True)
    assert stale["skipped_already_processed"] == ["man-1"]
    assert all(s["written"] == 0 for s in stale["stores"].values())
    assert len(load_manual_actions()) == 1


def test_probable_bot_is_never_backfilled(stores):
    pd.DataFrame([{"symbol": "OLD", "sell_date": "2026-11-15", "was_loss": False}]).to_csv(
        stores / "sell_history.csv", index=False
    )
    fill = _fill("pre-1", "OLD", "sell", executed_at="2026-11-15T16:00:00+00:00")

    scan = scan_manual_actions([fill])
    assert _classification(scan, "pre-1") == "probable_bot"
    report = backfill_manual_actions(scan, apply=True)
    assert report["n_manual"] == 0
    assert all(s["written"] == 0 for s in report["stores"].values())
    assert load_manual_actions().empty  # never marked processed
    assert _classification(scan_manual_actions([fill]), "pre-1") == "probable_bot"


# ---------------------------------------------------------------------------
# Sell-history shape — must feed the manager's wash-sale/cooldown readers
# ---------------------------------------------------------------------------


def test_backfilled_sell_row_feeds_wash_sale_check(stores):
    from portfolio.manager import PortfolioManager
    from util import DIVIDEND_PARAMS

    if not DIVIDEND_PARAMS.get("wash_sale_warning"):
        pytest.skip("wash_sale_warning disabled in live config")

    sell_day = datetime.date.today() - datetime.timedelta(days=5)
    fill = _fill(
        "man-loss",
        NON_ETF,
        "sell",
        price=90.0,
        executed_at=f"{sell_day.isoformat()}T15:30:00+00:00",
    )
    holdings = {NON_ETF: {"average_buy_price": "100.0"}}
    backfill_manual_actions(scan_manual_actions([fill]), apply=True, holdings=holdings)

    pm = object.__new__(PortfolioManager)  # only touches _SELL_HISTORY_CSV
    warning = pm._check_wash_sale_risk(NON_ETF)
    assert warning is not None and NON_ETF in warning

    history = pm._load_sell_history()
    assert history[NON_ETF] == (sell_day, True)


def _stored_run(days_before_sale, cost, price, sold, symbol=NON_ETF):
    """What `log_holding_decision` stores at a run: the broker's average cost and the price."""
    from portfolio.outcome_tracker import record_decision_holding

    record_decision_holding(
        symbol, "HOLD", "HOLD", "HOLD", False, entry_price=cost, price=price, equity=10 * price,
        timestamp=(sold - datetime.timedelta(days=days_before_sale)).isoformat(),
    )


def _import_sale(price, sold, holdings, *others, **kw):
    """Import one sale; (mark, rebuy blocked for 30 days, cooldown counts a loss, report)."""
    from portfolio.manager import PortfolioManager

    fills = [_fill("s1", price=price, executed_at=sold.isoformat(), **kw), *others]
    report = backfill_manual_actions(scan_manual_actions(fills), apply=True, holdings=holdings)
    assert not report["errors"]
    mark = load_manual_actions().set_index("order_id").loc["s1", "was_loss_estimate"]
    manager = object.__new__(PortfolioManager)
    return (
        None if mark is pd.NA else bool(mark),
        manager._check_wash_sale_risk(NON_ETF) is not None,
        manager._load_sell_history()[NON_ETF][1],
        report,
    )


@pytest.fixture
def sold():
    return datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=5)


@pytest.mark.parametrize("all_sold", [True, False])
@pytest.mark.parametrize("ratio", [1, 2, 1.5, 0.1])  # split after the sale; 0.1 = 1-for-10
@pytest.mark.parametrize("price, loss", [(120, False), (80, True), (100, False)])
def test_loss_mark_uses_the_cost_stored_before_the_sale(stores, sold, all_sold, ratio, price, loss):
    """Cost 100 at the run 4 days before the sale; after the sale a split, then a later run."""
    _stored_run(4, 100, 101, sold)
    _stored_run(11, 130 if price > 100 else 70, 101, sold)  # older run, other cost, stored later
    _stored_run(1, 500, 500, sold, symbol="QQQZ")
    _stored_run(-2, 100 / ratio, 101 / ratio, sold)  # after the sale and the split
    held = {} if all_sold else {NON_ETF: {"average_buy_price": 100 / ratio, "price": 101 / ratio}}
    mark, blocked, cooldown_loss, report = _import_sale(price, sold, held)
    assert (mark, blocked, cooldown_loss) == (loss, loss, loss)
    assert not report["approximations"] and not report["notes"]


@pytest.mark.parametrize("age, mark", [(34.9, False), (35.1, None), (-0.1, None)])
def test_a_stored_cost_must_be_recent_and_from_before_the_sale(stores, sold, age, mark):
    _stored_run(age, 100, 110, sold)
    got, blocked, _, report = _import_sale(120, sold, {})
    assert got is mark and blocked == (mark is None)
    assert mark is False or "35 days" in report["approximations"][0]


@pytest.mark.parametrize("price, bought_at, mark", [
    (120, 110, False),  # above the old cost and the price paid
    (95, 110, True),  # below both
    (105, 110, None),  # between them: depends on the number of shares
    (85, 80, None),
])
def test_a_purchase_between_the_run_and_the_sale(stores, sold, price, bought_at, mark):
    _stored_run(4, 100, 101, sold)
    day = datetime.timedelta(days=1)
    buys = [
        _fill("b1", side="buy", price=bought_at, executed_at=(sold - day).isoformat()),
        _fill("b0", side="buy", price=300, executed_at=(sold - 9 * day).isoformat()),  # in the cost
        _fill("b2", side="buy", price=10, executed_at=(sold + day).isoformat()),  # after the sale
    ]
    got, blocked, *_ = _import_sale(price, sold, {}, *buys)
    assert got is mark and blocked == (mark is not False)


def test_a_purchase_while_the_run_was_at_work_counts(stores, sold):
    """The run reads the cost first and stores it at its end."""
    sold = sold.replace(hour=20)
    run = sold.replace(hour=16)
    _stored_run(4 / 24, 100, 101, sold)
    buy = _fill("b1", side="buy", price=130, executed_at=run.replace(hour=15).isoformat())
    assert _import_sale(110, sold, {}, buy)[0] is None


def test_a_purchase_the_import_does_not_hold(stores, sold):
    """A CSV can lack the bot's own purchase, which buy_history knows without a price."""
    _stored_run(4, 100, 101, sold)
    bought = (sold - datetime.timedelta(days=2)).strftime("%Y-%m-%d")
    (stores / "buy_history.csv").write_text(f"symbol,bought_date\n{NON_ETF},{bought}\n")
    got, _, _, report = _import_sale(120, sold, None)
    assert got is None and "not in this import" in report["approximations"][0]


# Run on Mon 2 Nov 2026 at 15:00 UTC. Sale on Tue 10 Nov at 18:00. Cost 100, sale price 120.
# on_record: days in buy_history; fills: (day, hour, minute, price, source) in the import.
@pytest.mark.parametrize("on_record, fills, mark", [
    # a purchase on record is missing from the import
    ([4, 5], [(4, 15, 0, 90, "robinhood"), (4, 16, 0, 90, "robinhood")], None),
    ([4, 5], [(5, 15, 0, 90, "robinhood"), (5, 16, 0, 90, "robinhood")], None),
    ([4], [(4, 15, 0, 90, "example")], None),  # bought at another broker
    ([4, 4], [(4, 15, 0, 90, "robinhood"), (6, 15, 0, 90, "robinhood")], None),
    ([5], [(4, 15, 0, 90, "robinhood")], None),  # a fill is never before its order
    ([4], [(6, 15, 0, 90, "robinhood")], None),  # two days later is another order
    ([10, 11], [(11, 15, 0, 90, "robinhood")], None),  # the fill of the 11th is not the one of the 10th
    # complete
    ([4], [(4, 15, 0, 90, "robinhood"), (4, 15, 1, 91, "robinhood"), (4, 16, 0, 92, "robinhood")], False),
    ([4, 4], [(4, 15, 0, 90, "robinhood"), (4, 16, 0, 90, "robinhood")], False),
    ([4], [(5, 0, 5, 90, "robinhood")], False),  # filled after midnight UTC
    ([7], [(9, 14, 30, 90, "robinhood")], False),  # ordered on Saturday, filled on Monday
    ([6], [(9, 14, 30, 90, "robinhood")], False),  # ordered on Friday evening
    ([4, 5], [(4, 15, 0, 90, "robinhood"), (5, 15, 0, 90, "robinhood")], False),
    ([4], [(4, 15, 0, 90, "robinhood"), (5, 15, 0, 90, "robinhood")], False),  # one not on record
    ([10], [(10, 19, 0, 300, "robinhood")], False),  # bought an hour after the sale
    ([10], [(11, 15, 0, 300, "robinhood")], False),  # ordered on the day of the sale, filled later
    ([12], [], False),  # a later purchase is not this sale's business
])
def test_purchases_on_record_are_compared_by_day(stores, on_record, fills, mark):
    def at(day, hour=0, minute=0):
        return datetime.datetime(2026, 11, day, hour, minute, tzinfo=datetime.timezone.utc)

    sold = at(10, 18)
    _stored_run(8.125, 100, 101, sold)
    rows = "".join(f"{NON_ETF},{at(day):%Y-%m-%d}\n" for day in on_record)
    (stores / "buy_history.csv").write_text("symbol,bought_date\n" + rows)
    buys = [
        _fill(f"b{i}", side="buy", price=price, executed_at=at(*when).isoformat(), source=source)
        for i, (*when, price, source) in enumerate(fills)
    ]
    sale = _fill("s1", price=120, executed_at=sold.isoformat())
    backfill_manual_actions(scan_manual_actions([sale, *buys]), apply=True, holdings={})
    got = load_manual_actions().set_index("order_id").loc["s1", "was_loss_estimate"]
    assert (None if got is pd.NA else bool(got)) is mark


def test_a_sale_between_the_run_and_the_sale_changes_nothing(stores, sold):
    _stored_run(4, 100, 101, sold)
    earlier = (sold - datetime.timedelta(days=2)).isoformat()
    assert _import_sale(99, sold, {}, _fill("s0", price=130, executed_at=earlier))[0] is True


@pytest.mark.parametrize("run_price, ratio, price, part_left, all_gone", [
    (120, 2, 62, False, None),  # 2:1 before the sale: cost 50, a gain
    (120, 2, 45, True, None),
    (120, 1.5, 82, False, None),  # cost 66.67
    (50, 0.1, 510, True, None),  # 1-for-10: cost 1000, a loss that looks like a gain
    (120, 1, 169, False, None),  # no split, a rise by 41%
    (120, 1, 86, True, True),  # a fall by 28% is no split
])
def test_a_split_between_the_run_and_the_sale(
    stores, sold, run_price, ratio, price, part_left, all_gone
):
    """The price shows it. Today's cost is then in the units of the sale, if shares are left."""
    _stored_run(4, 100, run_price, sold)
    for order, held, mark in (
        ("s1", {}, all_gone),
        ("s2", {NON_ETF: {"average_buy_price": 100 / ratio, "price": price}}, part_left),
    ):
        fill = _fill(order, price=price, executed_at=sold.isoformat())
        scan = scan_manual_actions([fill]).assign(classification="manual")
        backfill_manual_actions(scan, apply=True, holdings=held)
        got = load_manual_actions().set_index("order_id").loc[order, "was_loss_estimate"]
        assert (None if got is pd.NA else bool(got)) is mark


@pytest.mark.parametrize("source, mark", [("robinhood", False), ("example", None), ("csv:x", None)])
def test_stored_costs_belong_to_the_robinhood_account(stores, sold, source, mark):
    _stored_run(4, 100, 101, sold)
    got, blocked, *_ = _import_sale(120, sold, None, source=source)
    assert got is mark and blocked == (mark is None)


@pytest.mark.parametrize("broken", ["absent", "damaged", "no cost", "raises"])
def test_import_without_a_readable_decision_ledger(stores, sold, broken, monkeypatch):
    import portfolio.outcome_tracker as ot

    path = ot._outcomes_path()
    if broken == "damaged":
        path.write_bytes(b"not a parquet file")
    elif broken == "no cost":
        _stored_run(4, None, 101, sold)
    elif broken == "raises":
        monkeypatch.setattr(ot, "load_outcomes", lambda: pd.DataFrame({"x": [1]}))
    before = path.read_bytes() if path.exists() else None
    mark, blocked, _, report = _import_sale(120, sold, {})
    assert mark is None and blocked
    assert len(report["notes"]) == 1 and "decision ledger" in report["notes"][0]
    assert (path.read_bytes() if path.exists() else None) == before


def test_the_import_never_writes_the_decision_ledger(stores, sold):
    import portfolio.outcome_tracker as ot

    _stored_run(4, 100, 101, sold)
    before = ot._outcomes_path().read_bytes()
    _import_sale(120, sold, {})
    assert ot._outcomes_path().read_bytes() == before


def test_the_cost_a_real_run_stores_is_the_one_used(stores, sold):
    """Through the live logger, so a renamed column or a changed unit shows here."""
    import portfolio.outcome_tracker as ot
    from portfolio.decision_logger import log_holding_decision

    held = {"price": "101.00", "average_buy_price": "100.0000", "equity": "505", "quantity": "5"}
    log_holding_decision(
        symbol=NON_ETF, holding=held, metrics_row=None, raw_decision={"should_sell": False},
        executed=False, order_id=None, regime="neutral", buy_context_row=None, agg_df=None,
    )
    rows = ot.load_outcomes()
    assert len(rows) == 1
    rows["timestamp"] = (sold - datetime.timedelta(days=2)).replace(microsecond=0).isoformat()
    ot._save_outcomes(rows)
    _stored_run(3, 200, 101, sold)  # older, and with another timestamp format
    assert _import_sale(99, sold, {})[0] is True
    assert ma._stored_costs()["when"].notna().all() and len(ma._stored_costs()) == 2


@pytest.mark.parametrize("sold_at, ratio, cost, now, mark", [
    (80, 1, 100, 85, True),
    (120, 1, 100, 118, False),
    (120, 1, 100, 110, False),  # fell by 8%
    (120, 1, 100, 100, None),  # a real fall, or 6:5
    (80, 2, 100, 41, None),
    (80, 1.5, 100, 55, None),
    (95, 1.2, 100, 80, None),
    (120, 2, 100, 60, None),
    (120, 0.1, 100, 1200, True),  # reverse split: looks like a loss, errs towards no buy-back
    (80, 1, None, 80, None),  # all sold
    (120, 1, 100, None, None),  # no price
])
def test_loss_mark_when_the_cost_may_have_changed(stores, sold_at, ratio, cost, now, mark):
    """Bought at 100, part sold by hand 5 days ago, a split of `ratio` after that, import today."""
    from portfolio.manager import PortfolioManager

    sold = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=5)
    held = {NON_ETF: {"average_buy_price": str(cost / ratio), "price": now}} if cost else {"OTHER": {}}
    fill = _fill("s1", price=sold_at, executed_at=sold.isoformat())
    report = backfill_manual_actions(scan_manual_actions([fill]), apply=True, holdings=held)
    stored = load_manual_actions().set_index("order_id").loc["s1", "was_loss_estimate"]
    assert (None if stored is pd.NA else bool(stored)) is mark
    assert len(report["approximations"]) == (mark is None) and not report["errors"]
    manager = object.__new__(PortfolioManager)
    assert manager._load_sell_history()[NON_ETF][1] is (mark is not False)
    assert (manager._check_wash_sale_risk(NON_ETF) is not None) == (mark is not False)


@pytest.mark.parametrize("days_ago, mark", [(8, False), (2, None)])
@pytest.mark.parametrize("registered", [True, False])
def test_a_purchase_after_the_sale_changes_the_cost(stores, days_ago, mark, registered):
    """Sold at 80 with cost 100, then bought lower by hand or by the bot: today's cost is 75."""
    now = datetime.datetime.now(datetime.timezone.utc)
    when = {d: (now - datetime.timedelta(days=d)).isoformat() for d in (5, days_ago, 9)}
    if registered:
        record_bot_order("b1", NON_ETF, "buy", placed_at=when[days_ago])
    fills = [_fill("s1", price=80, executed_at=when[5]),
             _fill("b1", side="buy", price=72, executed_at=when[days_ago]),
             _fill("b0", side="buy", price=100, executed_at=when[9])]
    backfill_manual_actions(scan_manual_actions(fills), apply=True,
                            holdings={NON_ETF: {"average_buy_price": 75, "price": 79}})
    stored = load_manual_actions().set_index("order_id").loc["s1", "was_loss_estimate"]
    assert (None if stored is pd.NA else bool(stored)) is mark


# ---------------------------------------------------------------------------
# ETF membership (live config list)
# ---------------------------------------------------------------------------


def test_etf_sell_skips_sleeve_event_but_keeps_sell_history(stores):
    etf = ETFS[0]
    report = backfill_manual_actions(
        scan_manual_actions([_fill("man-etf", etf, "sell")]), apply=True
    )
    assert etf in report["etf_sleeve_skips"]
    assert report["stores"]["sleeve_events"]["written"] == 0
    assert report["stores"]["sell_history"]["written"] == 1
    assert pd.read_csv(stores / "sell_history.csv").iloc[0]["symbol"] == etf
    assert st.load_sleeve_events().empty


def test_manual_buy_sleeve_events(stores):
    etf = ETFS[0]
    report = backfill_manual_actions(
        scan_manual_actions(
            [
                _fill("buy-stock", NON_ETF, "buy", quantity=4.0, price=5.0),
                _fill("buy-etf", etf, "buy"),
            ]
        ),
        apply=True,
    )
    assert report["stores"]["sell_history"]["written"] == 0
    assert report["stores"]["sleeve_events"]["written"] == 1
    # Finding 5: the stock buy feeds buy_history; ETF buys mirror the manager
    # (_record_buy only ever records candidate stock buys, never ETF sweeps).
    assert report["stores"]["buy_history"]["written"] == 1
    buys = pd.read_csv(stores / "buy_history.csv")
    assert list(buys["symbol"]) == [NON_ETF]
    events = st.load_sleeve_events()
    assert len(events) == 1
    assert events.iloc[0]["event_type"] == "stock_buy"
    assert events.iloc[0]["source_symbol"] == NON_ETF
    assert events.iloc[0]["amount"] == pytest.approx(20.0)
    assert len(load_manual_actions()) == 2  # both fills ledgered


def test_manual_buy_writes_buy_history_row(stores):
    """Finding 5: manual buys must feed the buy cooldown, created_at re-entry
    repair and buy_context — exact _record_buy schema, execution date not today."""
    from portfolio.manager import PortfolioManager

    fill = _fill("buy-1", NON_ETF, "buy", quantity=4.0, price=5.0)
    report = backfill_manual_actions(scan_manual_actions([fill]), apply=True)
    assert report["stores"]["buy_history"]["written"] == 1

    buys = pd.read_csv(stores / "buy_history.csv")
    assert list(buys.columns) == ["symbol", "bought_date"]
    assert buys.iloc[0]["symbol"] == NON_ETF
    assert buys.iloc[0]["bought_date"] == "2026-12-20"  # executed date, not today
    pm = object.__new__(PortfolioManager)  # only touches _BUY_HISTORY_CSV
    assert pm._load_buy_history()[NON_ETF] == datetime.date(2026, 12, 20)

    # A second same-day buy lands in the ledger but the (symbol, date) row is
    # deduped — and its scan must NOT be withheld by the first backfill's rows.
    twin = _fill("buy-2", NON_ETF, "buy", quantity=1.0, price=5.0)
    scan2 = scan_manual_actions([twin])
    assert _classification(scan2, "buy-2") == "manual"
    r2 = backfill_manual_actions(scan2, apply=True)
    assert r2["processed"] == ["buy-2"]
    assert len(pd.read_csv(stores / "buy_history.csv")) == 1
    assert any("buy_history" in s for s in r2["skips"])


# ---------------------------------------------------------------------------
# was_loss estimation
# ---------------------------------------------------------------------------


def test_was_loss_with_and_without_holdings(stores):
    fills = [
        _fill("s-loss", NON_ETF, "sell", price=90.0),
        _fill("s-gain", NON_ETF, "sell", price=110.0),
        _fill("s-unknown", "QQQZ", "sell", price=90.0),  # not in holdings
    ]
    holdings = {NON_ETF: {"average_buy_price": 100.0, "price": 120.0}}
    report = backfill_manual_actions(scan_manual_actions(fills), apply=True, holdings=holdings)

    ledger = load_manual_actions().set_index("order_id")
    assert bool(ledger.loc["s-loss", "was_loss_estimate"]) is True
    assert bool(ledger.loc["s-gain", "was_loss_estimate"]) is False
    assert ledger.loc["s-unknown", "was_loss_estimate"] is pd.NA
    sells = pd.read_csv(stores / "sell_history.csv").set_index("symbol")
    assert bool(sells.loc["QQQZ", "was_loss"]) is True, "unknown counts as a loss"
    assert len(report["approximations"]) == 1
    assert "QQQZ" in report["approximations"][0]


def test_ledger_was_loss_nullable_boolean_and_disk_format(stores):
    """Probes: /tmp/ma_probe/probe_ledger_dtype.py + probe_dtype2.py (finding 9).

    was_loss_estimate is "true"/"false"/"" on disk and a pandas nullable
    boolean in memory (NA for buys); a gain-sell must never read back truthy
    (the old mixed ledger stored the string 'False', and bool('False') is True).
    """
    fills = [
        _fill("b1", NON_ETF, "buy", price=5.0, executed_at="2026-12-19T15:30:00+00:00"),
        _fill("s-loss2", NON_ETF, "sell", price=9.0, executed_at="2026-12-20T15:30:00+00:00"),
        _fill("s-gain2", NON_ETF, "sell", price=20.0, executed_at="2026-12-21T15:30:00+00:00"),
    ]
    backfill_manual_actions(
        scan_manual_actions(fills), apply=True, holdings={NON_ETF: {"average_buy_price": 10.0, "price": 20.0}}
    )
    col = load_manual_actions().set_index("order_id")["was_loss_estimate"]
    assert str(col.dtype) == "boolean"
    assert col.loc["b1"] is pd.NA  # buys carry no loss flag
    assert bool(col.loc["s-loss2"]) is True
    assert bool(col.loc["s-gain2"]) is False

    raw = (stores / "manual_actions.csv").read_text().splitlines()
    done = [line for line in raw if ",done," in line]
    assert any(line.endswith("true") for line in done)
    assert any(line.endswith("false") for line in done)
    assert any(line.endswith(",") for line in done)  # the buy: empty, not "None"


# ---------------------------------------------------------------------------
# Store-level idempotency — pending/done ledger, verify-by-readback
# ---------------------------------------------------------------------------


def test_partial_failure_rerun_converges_to_one_row_per_store(stores, monkeypatch):
    """Probes: /tmp/ma_probe/probe_idem.py + probe_idem2.py (finding 1).

    The done-marker append fails AFTER the stores were written. The fill must
    stay pending (retried as `manual`, never flipped to probable_bot by its
    own sell row, never read as backfilled), and the rerun must converge to
    exactly one row per store — the old trailing-marker design double-wrote
    sell_history, the sleeve event and the journal row.
    """
    record_bot_order("bot-0", "AAA", "buy", placed_at="2026-12-01T00:00:00+00:00")
    fill = _fill("man-1", NON_ETF, "sell")
    orig_append = ma._append_ledger_row

    def fail_done_rows(row):
        if str(row.get("status")) == "done":
            raise OSError("disk full")
        orig_append(row)

    monkeypatch.setattr(ma, "_append_ledger_row", fail_done_rows)
    r1 = backfill_manual_actions(scan_manual_actions([fill]), apply=True)
    assert r1["errors"] and r1["processed"] == []
    assert len(pd.read_csv(stores / "sell_history.csv")) == 1
    assert load_manual_actions().iloc[0]["status"] == "pending"

    monkeypatch.setattr(ma, "_append_ledger_row", orig_append)
    rescan = scan_manual_actions([fill])
    assert _classification(rescan, "man-1") == "manual"  # retry, not probable_bot/backfilled
    r2 = backfill_manual_actions(rescan, apply=True)
    assert r2["processed"] == ["man-1"] and not r2["errors"]

    sells = pd.read_csv(stores / "sell_history.csv")
    events = st.load_sleeve_events()
    assert len(sells) == 1
    assert len(events) == 1 and events["amount"].sum() == pytest.approx(20.0)
    assert len(pj.load_journal()) == 1
    ledger = load_manual_actions()
    assert list(ledger["order_id"]) == ["man-1"] and ledger.iloc[0]["status"] == "done"
    # Third run is a complete no-op.
    r3 = backfill_manual_actions(scan_manual_actions([fill]), apply=True)
    assert r3["n_manual"] == 0


def test_pending_append_failure_writes_no_stores(stores, monkeypatch):
    """If even the pending marker cannot be recorded, NO store is touched —
    the retry marker must exist before any store write can fail."""

    def boom(row):
        raise OSError("disk full")

    monkeypatch.setattr(ma, "_append_ledger_row", boom)
    report = backfill_manual_actions(scan_manual_actions([_fill("man-1")]), apply=True)
    assert report["errors"]
    assert not (stores / "sell_history.csv").exists()
    assert st.load_sleeve_events().empty


def test_silent_sleeve_write_failure_leaves_fill_pending(stores, monkeypatch):
    """Probe: /tmp/ma_probe/probe_silent.py (finding 2).

    sleeve_tracker._save_events logs-and-swallows write failures; only the
    verify-by-readback can catch them. The fill must stay pending with the
    error reported (the old code marked it processed and lost the event
    forever), and the rerun after the writer heals must converge.
    """
    broken = {"on": True}
    orig_save = st._save_events

    def maybe_save(df):
        if broken["on"]:
            return  # swallowed, exactly like a failed parquet write
        orig_save(df)

    monkeypatch.setattr(st, "_save_events", maybe_save)
    fill = _fill("man-1", NON_ETF, "sell")
    r1 = backfill_manual_actions(scan_manual_actions([fill]), apply=True)
    assert any("sleeve_events" in e and "pending" in e for e in r1["errors"])
    assert r1["processed"] == []
    assert r1["stores"]["sleeve_events"]["written"] == 0
    assert r1["stores"]["manual_actions"]["written"] == 0  # no done row
    assert load_manual_actions().iloc[0]["status"] == "pending"
    rescan = scan_manual_actions([fill])
    assert _classification(rescan, "man-1") == "manual"  # retried, not backfilled

    broken["on"] = False
    r2 = backfill_manual_actions(rescan, apply=True)
    assert r2["processed"] == ["man-1"] and not r2["errors"]
    assert len(pd.read_csv(stores / "sell_history.csv")) == 1
    assert len(st.load_sleeve_events()) == 1
    assert load_manual_actions().iloc[0]["status"] == "done"


def test_silent_journal_write_failure_leaves_fill_pending(stores):
    """position_journal.log_portfolio_review also logs-and-swallows: a journal
    path that cannot be written (here: it is a directory) must leave the fill
    pending with the error reported, not mark it processed."""
    (stores / "position_journal.csv").mkdir()  # to_csv fails; the writer swallows it
    report = backfill_manual_actions(
        scan_manual_actions([_fill("man-1", NON_ETF, "sell")]), apply=True
    )
    assert any("position_journal" in e for e in report["errors"])
    assert report["processed"] == []
    assert load_manual_actions().iloc[0]["status"] == "pending"


# ---------------------------------------------------------------------------
# Heuristic exclusions + conflicts (sequential imports, reused ids)
# ---------------------------------------------------------------------------


def test_sequential_historical_imports_both_land(stores):
    """Probe: /tmp/ma_probe/probe_heuristic_selfmatch.py (finding 4).

    Rows written by PRIOR backfills are excluded from probable_bot evidence,
    so the next statement's fills on the same symbol land instead of being
    permanently withheld by rows this module itself wrote.
    """
    june = _fill(
        "csv:aaa1",
        NON_ETF,
        "sell",
        quantity=2.0,
        price=9.0,
        executed_at="2026-06-10T15:30:00+00:00",
        source="csv:june.csv",
    )
    r1 = backfill_manual_actions(scan_manual_actions([june]), apply=True)
    assert r1["processed"] == ["csv:aaa1"]

    lot2 = _fill(
        "csv:bbb2",
        NON_ETF,
        "sell",
        quantity=3.0,
        price=9.1,
        executed_at="2026-06-11T10:00:00+00:00",
        source="csv:july.csv",
    )
    scan2 = scan_manual_actions([lot2])
    assert _classification(scan2, "csv:bbb2") == "manual"  # not withheld by our own rows
    r2 = backfill_manual_actions(scan2, apply=True)
    assert r2["processed"] == ["csv:bbb2"]
    assert sorted(load_manual_actions()["order_id"]) == ["csv:aaa1", "csv:bbb2"]
    assert len(pd.read_csv(stores / "sell_history.csv")) == 2  # different dates: both rows
    assert len(st.load_sleeve_events()) == 2

    # Buy variant: a backfilled stock_buy sleeve event + buy_history row must
    # not withhold the next day's buy either.
    b1 = _fill(
        "csv:ccc3",
        "QQZZ",
        "buy",
        quantity=1.0,
        price=5.0,
        executed_at="2026-06-20T15:00:00+00:00",
        source="csv:june.csv",
    )
    backfill_manual_actions(scan_manual_actions([b1]), apply=True)
    b2 = _fill(
        "csv:ddd4",
        "QQZZ",
        "buy",
        quantity=2.0,
        price=5.1,
        executed_at="2026-06-21T15:00:00+00:00",
        source="csv:july.csv",
    )
    scan_b2 = scan_manual_actions([b2])
    assert _classification(scan_b2, "csv:ddd4") == "manual"


def test_cross_file_id_conflict_surfaces(stores):
    """Probe: /tmp/ma_probe/probe_dup_id.py (finding 7).

    A different trade reusing a bare numeric id must classify `conflict` with
    a reason naming the ledgered trade — the old code silently read it as
    `backfilled` and the new trade was never imported anywhere.
    """
    record_bot_order("bot-0", "AAA", "buy", placed_at="2020-01-01T00:00:00+00:00")
    f1 = _fill(
        "0012",
        NON_ETF,
        "sell",
        quantity=2.0,
        price=9.0,
        executed_at="2026-12-20T15:30:00+00:00",
        source="csv:stmt1.csv",
    )
    backfill_manual_actions(scan_manual_actions([f1]), apply=True)

    f2 = _fill(
        "0012",
        "QQZZ",
        "buy",
        quantity=5.0,
        price=3.0,
        executed_at="2026-12-28T15:30:00+00:00",
        source="csv:stmt2.csv",
    )
    scan = scan_manual_actions([f2])
    assert _classification(scan, "0012") == "conflict"
    reason = scan["match_reason"].iloc[0]
    assert NON_ETF in reason and "sell" in reason  # names the ledgered trade
    report = backfill_manual_actions(scan, apply=True)
    assert report["n_manual"] == 0 and report["processed"] == []
    assert all(s["written"] == 0 for s in report["stores"].values())
    assert list(load_manual_actions()["symbol"]) == [NON_ETF]  # ledger untouched


# ---------------------------------------------------------------------------
# Wave-2 review regressions (/tmp/wave2_probes/harness.py)
# ---------------------------------------------------------------------------


def test_na_symbol_backfill_converges_and_rerun_writes_nothing(stores):
    """Probe 1 (F1): pandas default parsing turned ticker "NA" into NaN, so the
    exists-check was always false and the read-back verification always failed
    — the fill never converged AND appended one duplicate row per retry. The
    module's own readers now use dtype=str + keep_default_na=False."""
    from portfolio.manager import PortfolioManager

    assert "NA" not in ETFS
    fill = _fill("na-1", "NA", "sell", price=9.0)
    holdings = {"NA": {"average_buy_price": 10.0}}

    r1 = backfill_manual_actions(scan_manual_actions([fill]), apply=True, holdings=holdings)
    assert r1["processed"] == ["na-1"] and not r1["errors"]
    assert load_manual_actions().iloc[0]["status"] == "done"
    assert len(pd.read_csv(stores / "sell_history.csv", dtype=str)) == 1
    assert len(pj.load_journal()) == 1

    # Rerun: classified backfilled, nothing written anywhere.
    rescan = scan_manual_actions([fill])
    assert _classification(rescan, "na-1") == "backfilled"
    r2 = backfill_manual_actions(rescan, apply=True, holdings=holdings)
    assert all(s["written"] == 0 for s in r2["stores"].values())
    assert len(pd.read_csv(stores / "sell_history.csv", dtype=str)) == 1
    assert len(pj.load_journal()) == 1

    # The MANAGER's own readers (not ours to fix here) must still parse the
    # backfilled "NA" row without crashing. NOTE: the manager's default
    # parsing reads "NA" as NaN and groupby drops the key, so cooldown and
    # wash-sale checks do NOT see ticker NA — a manager-side limitation.
    pm = object.__new__(PortfolioManager)
    history = pm._load_sell_history()
    assert isinstance(history, dict)
    assert pm._check_wash_sale_risk("NA") is None  # no crash; NaN key invisible


def test_empty_order_id_never_reaches_the_ledger(stores):
    """F2: an id-less ledger row makes load_manual_actions raise forever. The
    unusable-fill guard now rejects empty/whitespace order_ids up front."""
    fills = [
        _fill("", NON_ETF, "sell"),
        _fill("   ", NON_ETF, "buy", executed_at="2026-12-21T15:30:00+00:00"),
    ]
    report = backfill_manual_actions(scan_manual_actions(fills), apply=True)
    assert len(report["errors"]) == 2
    assert all("missing order_id" in e for e in report["errors"])
    assert not (stores / "manual_actions.csv").exists()  # ledger untouched
    assert not (stores / "sell_history.csv").exists()
    assert st.load_sleeve_events().empty

    # Subsequent scans + applies are not bricked.
    ok = _fill("ok-1", NON_ETF, "sell")
    r2 = backfill_manual_actions(scan_manual_actions([ok]), apply=True)
    assert r2["processed"] == ["ok-1"] and not r2["errors"]


def test_backfill_skip_preserves_bot_evidence_at_same_key(stores):
    """Probe 3 (F3): the old either-status (symbol, date) ledger exclusion
    dropped ALL history rows at the key. A backfilled manual fill whose own
    history write was SKIPPED (the bot's row was already there) must not erase
    the bot's evidence: an unregistered bot trade at the same (symbol, day)
    stays probable_bot instead of auto-backfilling as manual."""
    pd.DataFrame([{"symbol": NON_ETF, "bought_date": "2026-12-20"}]).to_csv(
        stores / "buy_history.csv", index=False
    )
    manual = _fill("man-b", NON_ETF, "buy", price=9.0, executed_at="2026-12-20T18:00:00+00:00")
    s1 = scan_manual_actions([manual])
    assert _classification(s1, "man-b") == "probable_bot"
    s1 = s1.copy()
    s1.loc[:, "classification"] = "manual"  # operator forces --include-probable
    r1 = backfill_manual_actions(s1, apply=True)
    assert r1["processed"] == ["man-b"]
    assert any("buy_history" in s for s in r1["skips"])  # its own write skipped
    ledger = load_manual_actions()
    assert bool(ledger.iloc[0]["history_row_appended"]) is False

    # The bot's own (unregistered) buy at the same key is still withheld.
    bot = _fill(
        "bot-unregistered", NON_ETF, "buy", price=9.5, executed_at="2026-12-20T16:00:00+00:00"
    )
    s2 = scan_manual_actions([bot])
    assert _classification(s2, "bot-unregistered") == "probable_bot"
    r2 = backfill_manual_actions(s2, apply=True)
    assert r2["n_manual"] == 0 and r2["processed"] == []
    assert len(st.load_sleeve_events()) == 1  # no second "capital deployed" event


def test_pending_fill_subtracts_no_heuristic_evidence(stores):
    """Probe 7 (F3): a fill that crashed right after its pending ledger row
    must not erode the bot's evidence for OTHER fills at the same key —
    pending rows subtract nothing from the probable_bot evidence."""
    pd.DataFrame([{"symbol": NON_ETF, "sell_date": "2026-12-20", "was_loss": True}]).to_csv(
        stores / "sell_history.csv", index=False
    )
    ma._append_ledger_row(
        {
            "order_id": "crashed-1",
            "symbol": NON_ETF,
            "side": "sell",
            "quantity": 1,
            "price": 5,
            "amount": 5,
            "executed_at": "2026-12-20T18:00:00+00:00",
            "source": "robinhood",
            "classification": "manual",
            "status": "pending",
            "backfilled_at": "x",
            "was_loss_estimate": False,
        }
    )
    scan = scan_manual_actions(
        [_fill("unknown-9", NON_ETF, "sell", executed_at="2026-12-20T15:31:00+00:00")]
    )
    assert _classification(scan, "unknown-9") == "probable_bot"


def test_second_same_day_sell_with_loss_appends_the_loss_flag(stores):
    """Probe 2 (F4): a second legitimate same-day sell carrying was_loss=True
    must append anyway (appended rows win the manager's groupby .last) — the
    old (symbol, date) skip silently dropped the flag the wash-sale check
    needs. The report carries a note naming the added flag."""
    from portfolio.manager import PortfolioManager
    from util import DIVIDEND_PARAMS

    sell_day = datetime.date.today() - datetime.timedelta(days=5)
    gain = _fill("s-gain", NON_ETF, "sell", price=120.0, executed_at=f"{sell_day}T15:00:00+00:00")
    loss = _fill("s-loss", NON_ETF, "sell", price=80.0, executed_at=f"{sell_day}T19:00:00+00:00")
    holdings = {NON_ETF: {"average_buy_price": 100.0, "price": 120.0}}
    r1 = backfill_manual_actions(scan_manual_actions([gain]), apply=True, holdings=holdings)
    assert r1["processed"] == ["s-gain"]
    r2 = backfill_manual_actions(scan_manual_actions([loss]), apply=True, holdings=holdings)
    assert r2["processed"] == ["s-loss"] and not r2["errors"]
    assert f"loss flag added for {NON_ETF} on {sell_day}" in r2["notes"]

    sells = pd.read_csv(stores / "sell_history.csv")
    assert list(sells["was_loss"]) == [False, True]  # both flags landed
    pm = object.__new__(PortfolioManager)
    assert pm._load_sell_history()[NON_ETF][1] is True  # cooldown sees the loss
    if DIVIDEND_PARAMS.get("wash_sale_warning"):
        warning = pm._check_wash_sale_risk(NON_ETF)
        assert warning is not None and NON_ETF in warning

    # Idempotent: a rerun of the loss fill appends no third row.
    r3 = backfill_manual_actions(scan_manual_actions([loss]), apply=True, holdings=holdings)
    assert r3["n_manual"] == 0
    assert len(pd.read_csv(stores / "sell_history.csv")) == 2


def test_loss_then_gain_same_day_never_downgrades_the_loss(stores):
    """F4: a False is never appended over an existing True at the same key."""
    from portfolio.manager import PortfolioManager

    holdings = {NON_ETF: {"average_buy_price": 100.0, "price": 120.0}}
    loss = _fill("s-loss", NON_ETF, "sell", price=80.0)
    gain = _fill("s-gain", NON_ETF, "sell", price=120.0, executed_at="2026-12-20T19:00:00+00:00")
    backfill_manual_actions(scan_manual_actions([loss]), apply=True, holdings=holdings)
    r2 = backfill_manual_actions(scan_manual_actions([gain]), apply=True, holdings=holdings)
    assert r2["processed"] == ["s-gain"]
    assert any("sell_history" in s for s in r2["skips"])  # no second row
    sells = pd.read_csv(stores / "sell_history.csv")
    assert len(sells) == 1 and bool(sells.iloc[0]["was_loss"]) is True
    pm = object.__new__(PortfolioManager)
    assert pm._load_sell_history()[NON_ETF][1] is True


def test_duplicate_order_id_within_one_batch_is_a_visible_error(stores):
    """Probe 4 (F5): the second occurrence of an order_id inside ONE batch used
    to land silently in skipped_already_processed; it is now a loud error and
    is never written."""
    f1 = _fill("0012", NON_ETF, "sell", executed_at="2026-12-20T15:00:00+00:00")
    f2 = _fill("0012", "QQZZ", "buy", executed_at="2026-12-21T15:00:00+00:00")
    report = backfill_manual_actions(scan_manual_actions([f1, f2]), apply=True)
    assert report["processed"] == ["0012"]
    assert report["skipped_already_processed"] == []
    assert report["errors"] == ["0012 (QQZZ): duplicate order_id within this batch — not processed"]
    ledger = load_manual_actions()
    assert list(ledger["symbol"]) == [NON_ETF]  # only the first trade ledgered
    assert not (stores / "buy_history.csv").exists()


def test_bracket_order_ids_are_rejected_before_any_write(stores):
    """Probe 6 (F6): "[" or "]" in an order_id breaks the [order:...] token
    grammar — order "12]"'s token contains order "12"'s token, silently
    swallowing the latter's writes. Such ids are now refused up front."""
    bad = _fill("12]", NON_ETF, "sell", executed_at="2026-12-20T15:00:00+00:00")
    r1 = backfill_manual_actions(scan_manual_actions([bad]), apply=True)
    assert r1["processed"] == []
    assert any("'[' or ']'" in e for e in r1["errors"])
    assert not (stores / "manual_actions.csv").exists()
    assert st.load_sleeve_events().empty

    ok = _fill("12", NON_ETF, "sell", price=9.0, executed_at="2026-12-22T15:00:00+00:00")
    r2 = backfill_manual_actions(scan_manual_actions([ok]), apply=True)
    assert r2["processed"] == ["12"] and not r2["errors"]
    events = st.load_sleeve_events()
    assert len(events) == 1 and "[order:12]" in events.iloc[0]["notes"]
    assert _classification(scan_manual_actions([ok]), "12") == "backfilled"


def test_legacy_marker_only_sleeve_rows_stay_bot_evidence(stores):
    """Probe 8 (F7): attribution is token-only. A marker-without-token sleeve
    row is something this tool can never produce (it always writes both), so
    it stays evidence — the retried fill is withheld as probable_bot, and a
    forced include same-day-skips instead of double-counting the capital."""
    st.record_event(
        "exit_proceeds",
        20.0,
        source_symbol=NON_ETF,
        destination="cash",
        notes="manual action backfill legacy row (no token)",
        occurred_at=datetime.datetime(2026, 12, 20, 15, 30, tzinfo=datetime.timezone.utc),
    )
    fill = _fill("legacy-1", NON_ETF, "sell", executed_at="2026-12-20T15:30:00+00:00")
    scan = scan_manual_actions([fill])
    assert _classification(scan, "legacy-1") == "probable_bot"

    forced = scan.copy()
    forced.loc[:, "classification"] = "manual"  # what --include-probable does
    report = backfill_manual_actions(forced, apply=True)
    assert report["processed"] == ["legacy-1"]
    assert any("probable bot order" in s for s in report["skips"])
    events = st.load_sleeve_events()
    assert len(events) == 1 and events["amount"].sum() == pytest.approx(20.0)


def test_ledger_header_migrates_from_the_pre_flag_schema(stores):
    """A ledger written before history_row_appended existed is upgraded in
    place on the next append instead of wedging every later load."""
    legacy_cols = [c for c in ma._LEDGER_COLS if c != "history_row_appended"]
    pd.DataFrame(
        [
            {
                "order_id": "old-1",
                "symbol": "BBB",
                "side": "sell",
                "quantity": 1.0,
                "price": 5.0,
                "amount": 5.0,
                "executed_at": "2026-12-10T00:00:00+00:00",
                "source": "robinhood",
                "classification": "manual",
                "status": "done",
                "backfilled_at": "x",
                "was_loss_estimate": "true",
            }
        ]
    )[legacy_cols].to_csv(stores / "manual_actions.csv", index=False)

    r = backfill_manual_actions(scan_manual_actions([_fill("new-1", NON_ETF, "sell")]), apply=True)
    assert r["processed"] == ["new-1"] and not r["errors"]
    ledger = load_manual_actions().set_index("order_id")
    assert set(ledger.index) == {"old-1", "new-1"}
    assert ledger.loc["old-1", "history_row_appended"] is pd.NA  # legacy: unknown
    assert bool(ledger.loc["old-1", "was_loss_estimate"]) is True
    assert bool(ledger.loc["new-1", "history_row_appended"]) is True


def test_ledger_header_upgrade_is_atomic(stores, monkeypatch):
    """Wave-3: the one-time schema rewrite goes through atomic_write_text, so a
    crash mid-rewrite leaves the OLD ledger intact instead of a truncated one."""
    legacy_cols = [c for c in ma._LEDGER_COLS if c != "history_row_appended"]
    path = stores / "manual_actions.csv"
    pd.DataFrame(
        [
            {
                c: ("old-1" if c == "order_id" else "done" if c == "status" else "x")
                for c in legacy_cols
            }
        ]
    )[legacy_cols].to_csv(path, index=False)
    before = path.read_bytes()

    def _boom(_path, _text):
        raise OSError("disk full mid-rewrite")

    monkeypatch.setattr(ma, "atomic_write_text", _boom)
    with pytest.raises(OSError):
        ma._upgrade_ledger_header(path)
    assert path.read_bytes() == before  # old file untouched by the failed rewrite


def test_truncated_ledger_row_raises_instead_of_reading_done(stores):
    """Wave-3: a structurally short line (write cut off mid-row) must RAISE,
    not read back with status defaulting to done — a truncated pending row
    read as done would never be retried."""
    path = stores / "manual_actions.csv"
    header = ",".join(ma._LEDGER_COLS)
    path.write_text(header + "\no-1,AAA,sell\n")  # row lost its trailing fields
    with pytest.raises(ValueError, match="repair it"):
        load_manual_actions()


# ---------------------------------------------------------------------------
# sleeve_tracker.record_event timestamp semantics
# ---------------------------------------------------------------------------


def test_record_event_naive_occurred_at_is_utc(stores):
    """Finding 11b: a naive occurred_at is UTC (manual imports stamp
    broker-local naive times as UTC), never machine-local; aware values convert."""
    st.record_event(
        "stock_buy",
        10.0,
        source_symbol=NON_ETF,
        occurred_at=datetime.datetime(2026, 12, 20, 15, 30),
    )
    st.record_event(
        "stock_buy",
        10.0,
        source_symbol=NON_ETF,
        occurred_at=datetime.datetime(
            2026, 12, 21, 1, 30, tzinfo=datetime.timezone(datetime.timedelta(hours=5))
        ),
    )
    events = st.load_sleeve_events()
    assert events.iloc[0]["timestamp"] == "2026-12-20T15:30:00+00:00"
    assert events.iloc[0]["event_date"] == "2026-12-20"
    assert events.iloc[1]["timestamp"] == "2026-12-20T20:30:00+00:00"  # 01:30+05:00
    assert events.iloc[1]["event_date"] == "2026-12-20"


# ---------------------------------------------------------------------------
# Bot-order registry
# ---------------------------------------------------------------------------


def test_registry_append_load_and_dedup(stores):
    record_bot_order("o-1", "AAA", "buy", placed_at="2026-12-01T00:00:00+00:00")
    record_bot_order("o-2", "BBB", "sell")  # placed_at auto-filled
    record_bot_order("o-1", "AAA", "buy")  # duplicate id → dropped on load

    registry = load_bot_registry()
    assert list(registry.columns) == oreg.REGISTRY_COLUMNS
    assert sorted(registry["order_id"]) == ["o-1", "o-2"]
    assert registry.set_index("order_id").loc["o-2", "placed_at"]  # non-empty


# ---------------------------------------------------------------------------
# Robinhood order → BrokerFill normalization
# ---------------------------------------------------------------------------

_RAW_ORDER = {
    # Realistic robin_stocks get_all_stock_orders() row (trimmed).
    "id": "6b2d380c-6dbd-4979-b603-9398896142f5",
    "state": "filled",
    "side": "buy",
    "instrument": "https://api.robinhood.com/instruments/abc-123/",
    "cumulative_quantity": "2.00000000",
    "average_price": "10.50000000",
    "executed_notional": {"amount": "21.00", "currency_code": "USD"},
    "last_transaction_at": "2026-12-20T15:30:05.000000Z",
    "created_at": "2026-12-20T15:29:00.000000Z",
    "updated_at": "2026-12-20T15:30:06.000000Z",
    "executions": [
        {
            "price": "10.40000000",
            "quantity": "1.00000000",
            "timestamp": "2026-12-20T15:30:01.000000Z",
        },
        {
            "price": "10.60000000",
            "quantity": "1.00000000",
            "timestamp": "2026-12-20T15:30:05.000000Z",
        },
    ],
}


def test_normalize_robinhood_order_filled():
    fill = normalize_robinhood_order(_RAW_ORDER, lambda url: "AAPL")
    assert fill is not None
    assert fill.order_id == _RAW_ORDER["id"]
    assert fill.symbol == "AAPL"
    assert fill.side == "buy"
    assert fill.quantity == pytest.approx(2.0)
    assert fill.amount == pytest.approx(21.0)  # from executions
    assert fill.price == pytest.approx(10.5)
    assert fill.executed_at == "2026-12-20T15:30:05.000000Z"  # last execution
    assert fill.source == "robinhood"


def test_normalize_robinhood_order_skips_unexecuted():
    assert normalize_robinhood_order({**_RAW_ORDER, "state": "queued"}, lambda u: "AAPL") is None
    assert (
        normalize_robinhood_order(
            {**_RAW_ORDER, "cumulative_quantity": "0.00000000", "executions": []},
            lambda u: "AAPL",
        )
        is None
    )
    cancelled_no_fill = {
        **_RAW_ORDER,
        "state": "cancelled",
        "cumulative_quantity": "0.00",
        "executions": [],
        "executed_notional": None,
    }
    assert normalize_robinhood_order(cancelled_no_fill, lambda u: "AAPL") is None
    # Unresolvable instrument → skipped, not mis-symbolled.
    assert normalize_robinhood_order(_RAW_ORDER, lambda u: None) is None


def test_normalize_robinhood_order_notional_fallback_and_partial():
    partial = {
        **_RAW_ORDER,
        "state": "partially_filled",
        "executions": [],
        "cumulative_quantity": "1.00000000",
        "executed_notional": {"amount": "10.40"},
    }
    fill = normalize_robinhood_order(partial, lambda url: "AAPL")
    assert fill is not None
    assert fill.amount == pytest.approx(10.40)
    assert fill.price == pytest.approx(10.40)
    assert fill.executed_at == "2026-12-20T15:30:05.000000Z"  # last_transaction_at


def test_normalize_robinhood_order_warns_when_dropping_bad_timestamps(caplog):
    """Finding 10: a fill dropped for a missing/naive timestamp must be logged
    (mirrors the unresolvable-symbol warning), never silently skipped."""
    import logging as _logging

    naive = {**_RAW_ORDER, "executions": [], "last_transaction_at": "2026-12-20T15:30:05"}
    with caplog.at_level(_logging.WARNING, logger="execution.robinhood"):
        assert normalize_robinhood_order(naive, lambda u: "AAPL") is None
    assert any("naive" in rec.message for rec in caplog.records)

    caplog.clear()
    missing = {**_RAW_ORDER, "executions": [], "last_transaction_at": None}
    with caplog.at_level(_logging.WARNING, logger="execution.robinhood"):
        assert normalize_robinhood_order(missing, lambda u: "AAPL") is None
    assert any("timestamp" in rec.message for rec in caplog.records)


def test_get_order_history_normalizes_and_filters(monkeypatch):
    from types import SimpleNamespace

    from execution.robinhood import RobinhoodBroker

    old = {
        **_RAW_ORDER,
        "id": "old-1",
        "executions": [
            {"price": "10.00", "quantity": "1.00", "timestamp": "2026-10-01T15:00:00.000000Z"}
        ],
        "cumulative_quantity": "1.00",
        "executed_notional": {"amount": "10.00"},
    }
    broker = object.__new__(RobinhoodBroker)  # no robin_stocks session needed
    broker._rb = SimpleNamespace(
        orders=SimpleNamespace(
            get_all_stock_orders=lambda **kw: [_RAW_ORDER, old, {"state": "queued"}]
        )
    )
    broker.resolve_instrument_symbol = lambda url: "AAPL"

    fills = broker.get_order_history(since="2026-12-01")
    assert [f.order_id for f in fills] == [_RAW_ORDER["id"]]

    all_fills = broker.get_order_history()
    assert [f.order_id for f in all_fills] == ["old-1", _RAW_ORDER["id"]]  # sorted by time


def test_paper_broker_order_history_defaults_empty():
    from execution.paper import PaperBroker

    assert PaperBroker().get_order_history() == []
    assert PaperBroker().get_order_history(since="2026-01-01") == []
