"""Contract for the file boundary, independent of brokers and live accounts."""

import csv
from pathlib import Path

import pytest

from execution.manual_imports import load_fills_from_csv

HEADER = "symbol,side,quantity,price,executed_at"
BUY = "BRK.B,Buy,0.25,400,2026-01-02T09:31:00-05:00"
SELL = "ABC,Sell,12,7.50,2026-01-05"


def _file(tmp_path, *rows, header=HEADER, name="activity.csv"):
    path = tmp_path / name
    path.write_text("\n".join((header, *rows)) + "\n", encoding="utf-8-sig")
    return path


def test_template_and_explicit_ids(tmp_path):
    path = Path(__file__).parents[1] / "docs" / "manual_fills_template.csv"
    with path.open(encoding="utf-8") as f:
        assert list(csv.reader(f)) == [(HEADER + ",amount,order_id").split(",")]
    file = _file(
        tmp_path, BUY + ",100,000120", SELL + ",,abc-2", header=path.read_text().strip().upper()
    )
    buy, sell = load_fills_from_csv(str(file))
    assert (buy.order_id, buy.symbol, buy.side) == ("000120", "BRK.B", "buy")
    assert (buy.quantity, buy.price, buy.amount) == (0.25, 400, 100)
    assert buy.executed_at == "2026-01-02T14:31:00+00:00"
    assert sell.executed_at == "2026-01-05T00:00:00+00:00"
    assert sell.side == "sell" and sell.amount == 90
    assert buy.source == "csv:activity.csv"


def test_reordered_renamed_and_overlapping_exports(tmp_path):
    first = _file(tmp_path, BUY, SELL)
    second = _file(tmp_path, SELL, "brk.b,buy,.2500,400.00,2026-01-02 14:31:00", name="again.csv")
    ids = [row.order_id for row in load_fills_from_csv(first)]
    assert ids == [row.order_id for row in reversed(load_fills_from_csv(second))]
    assert ids[0] != ids[1]
    subset = _file(tmp_path, SELL, name="subset.csv")
    assert load_fills_from_csv(subset)[0].order_id == ids[1]
    assert (
        load_fills_from_csv(first, broker="broker-one")[0].order_id
        != load_fills_from_csv(first, broker="broker-two")[0].order_id
    )


def test_identifier_scope_for_exports_with_short_broker_local_ids(tmp_path):
    path = _file(tmp_path, SELL + ",00123", header=HEADER + ",order_id")
    a = load_fills_from_csv(path, broker="Broker A")[0]
    b = load_fills_from_csv(path, broker="Broker B")[0]
    assert a.order_id != b.order_id
    assert a.order_id == load_fills_from_csv(path, broker="broker a")[0].order_id
    assert a.order_id.endswith("00123") and a.source != b.source
    assert load_fills_from_csv(path, broker="robinhood")[0].order_id == "00123"


def test_no_future_or_mixed_identity_rows(tmp_path):
    with pytest.raises(ValueError, match="future"):
        load_fills_from_csv(_file(tmp_path, SELL.replace("2026-01-05", "2999-01-05")))
    with pytest.raises(ValueError, match="ambiguous"):
        load_fills_from_csv(_file(tmp_path, BUY + ",one", BUY + ",", header=HEADER + ",order_id"))


def test_repeated_or_ambiguous_id_fails_but_distinct_executions_survive(tmp_path):
    for rows, header in [([BUY, BUY], HEADER), ([BUY + ",01", SELL + ",01"], HEADER + ",order_id")]:
        with pytest.raises(ValueError, match=r"(?i)duplicate"):
            load_fills_from_csv(_file(tmp_path, *rows, header=header))
    explicit = _file(tmp_path, BUY + ",one", BUY + ",two", header=HEADER + ",order_id")
    assert [row.order_id for row in load_fills_from_csv(explicit)] == ["one", "two"]


def test_collect_bad_rows_without_returning_partial_results(tmp_path):
    file = _file(
        tmp_path, BUY, SELL.replace("Sell", "Div"), "", BUY.replace("0.25", "-2"), SELL + ",oops"
    )
    with pytest.raises(ValueError) as err:
        load_fills_from_csv(file)
    message = str(err.value).lower()
    for number in (3, 5, 6):
        assert f"row {number}" in message
    assert "side" in message and "quantity" in message


@pytest.mark.parametrize(
    "old,new",
    [
        ("BRK.B", ""),
        ("BRK.B", "=1+1"),
        ("Buy", "withdrawal"),
        ("0.25", "0"),
        ("400", "NaN"),
        ("400", "Infinity"),
        ("400", "1e500"),
        ("400", "1e-500"),
        ("2026-01-02", "2026-02-30"),
        ("2026-01-02", "01/02/26"),
    ],
)
def test_invalid_fields(tmp_path, old, new):
    with pytest.raises(ValueError, match=r"(?i)row 2"):
        load_fills_from_csv(_file(tmp_path, BUY.replace(old, new)))


@pytest.mark.parametrize("amount", ["0", "-100", "inf", "NaN", "10000"])
def test_invalid_or_inconsistent_notional(tmp_path, amount):
    with pytest.raises(ValueError, match="amount"):
        load_fills_from_csv(_file(tmp_path, BUY + "," + amount, header=HEADER + ",amount"))


@pytest.mark.parametrize(
    "header", ["", HEADER.replace(",price", ""), HEADER + ",Price", HEADER + ",status"]
)
def test_no_silent_schema_guessing(tmp_path, header):
    with pytest.raises(ValueError):
        load_fills_from_csv(_file(tmp_path, BUY + ",pending", header=header))


def test_archived_order_preview_is_read_only(tmp_path, monkeypatch):
    import json

    from portfolio import manual_actions as actions

    reports = tmp_path / "reports"
    reports.mkdir()
    report = {
        "started": "2026-01-02T14:30:00Z",
        "command": "run",
        "schema": 1,
        "orders": [{"order_id": "order-from-run", "symbol": "BRK.B", "side": "buy"}],
    }
    (reports / "run.json").write_text(json.dumps(report))
    monkeypatch.setattr(actions, "_run_reports_dir", lambda: reports)
    path = _file(tmp_path, BUY + ",order-from-run", header=HEADER + ",order_id")
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    scan = actions.scan_manual_actions(load_fills_from_csv(path))
    assert scan["classification"].tolist() == ["bot"]
    actions.backfill_manual_actions(scan)
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


def test_numeric_ids_and_historical_event_dates_survive_roundtrip(tmp_path):
    from portfolio import manual_actions as actions
    from portfolio import sleeve_tracker

    path = _file(tmp_path, BUY + ",000120", SELL + ",000121", header=HEADER + ",order_id")
    fills = load_fills_from_csv(path)
    scan = actions.scan_manual_actions(fills)
    assert scan["classification"].tolist() == ["manual", "manual"]
    result = actions.backfill_manual_actions(scan, apply=True)
    assert not result["errors"]
    replay = actions.scan_manual_actions(fills)
    assert replay["classification"].tolist() == ["backfilled", "backfilled"]
    assert set(sleeve_tracker.load_sleeve_events()["event_date"]) == {"2026-01-02", "2026-01-05"}
    assert not any(
        "decision_outcomes" in p.name or "outcome_journal" in p.name for p in tmp_path.rglob("*")
    )


def test_csv_preview_preserves_spaces_and_source_when_replayed(tmp_path, capsys):
    import shlex

    from cli.backfill_manual import cmd_backfill_manual

    path = _file(tmp_path, BUY, name="my orders.csv")
    args = ["--since", "2026-01-01", "--from-csv", str(path), "--broker", "Broker A"]
    cmd_backfill_manual(args)
    rerun = capsys.readouterr().out.strip().splitlines()[-1]
    assert shlex.split(rerun) == ["daily-investor", "backfill-manual", *args, "--apply"]


def _broker_row(**kwargs):
    from execution.robinhood import normalize_robinhood_order

    row = dict(
        state="filled",
        symbol="ABC",
        side="buy",
        cumulative_quantity="1.5",
        average_price="4",
        executions=[],
        last_transaction_at="2026-01-01T12:01:01Z",
        id="order1",
    )
    row.update(kwargs)
    return normalize_robinhood_order(row, lambda inst: "ABC")


@pytest.mark.parametrize(
    "bad",
    [
        {"cumulative_quantity": "NaN"},
        {"average_price": "inf"},
        {"last_transaction_at": None},
        {"state": "cancelled", "cumulative_quantity": 0},
    ],
)
def test_unusable_broker_rows_are_not_imported(bad):
    assert _broker_row(**bad) is None


def test_cancelled_order_uses_total_filled_value_not_incomplete_subtotal():
    fill = _broker_row(
        state="cancelled",
        executed_notional={"amount": "6.00"},
        executions=[
            dict(quantity="0.5", price="4", timestamp="2026-01-01T12:01:01Z"),
            dict(quantity="1", price=None, timestamp="2026-01-01T12:01:02Z"),
        ],
    )
    assert (fill.quantity, fill.amount, fill.price) == (1.5, 6, 4)
