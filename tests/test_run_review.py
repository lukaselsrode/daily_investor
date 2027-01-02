"""Exercise the same progress events used by line mode and the dashboard, offline."""

import asyncio
import json
import logging
import threading
from types import SimpleNamespace

import pytest

from cli import run_dashboard as rd
from core import progress


def sample(state):
    for action in ("HOLD", "HOLD", "REVIEW"):
        state.decision(
            dict(
                symbol="XYZ",
                record_type="holding",
                final_action=action,
                primary_exit_driver="weak trend",
                current_value_metric=0.6,
            )
        )
    state.decision(
        dict(
            symbol="ABC",
            record_type="candidate",
            final_action="SKIP",
            skip_reason="sentiment_gate",
            candidate_rank=2,
            current_value_metric=0.8,
        )
    )
    state.observe(
        "allocation",
        phase="start",
        equity=1000,
        etf=600,
        active=300,
        cash=100,
        target_index_pct=0.7,
    )
    state.observe("health", source="Yahoo", status="degraded", detail="3 missing", mode="cold")
    state.observe("funnel", label="Eligible", count=12, total=31)
    state.observe(
        "sentiment_request",
        model="claude-opus-5-6",
        seconds=3.5,
        input_tokens=1000,
        output_tokens=100,
    )
    state.observe(
        "verdict",
        symbol="ABC",
        action="HOLD",
        unavailable=False,
        confidence=78,
        articles=4,
        reason="example",
    )
    state.observe("verdict", symbol="XYZ", action="HOLD", unavailable=True)


def test_reports_reconcile_without_inventing_fills(tmp_path, monkeypatch):
    monkeypatch.setenv("DAILY_INVESTOR_REPORT_DIR", str(tmp_path))
    monkeypatch.setattr(rd, "dashboard_enabled", lambda: False)

    def pipeline():
        progress.plan([("Sell phase", 10)])
        progress.stage("Sell phase", "test")
        progress.decision(
            dict(symbol="ABC", record_type="candidate", final_action="BUY", proposed_allocation=55)
        )
        for key, status in (("one", "pending"), ("one", "filled"), ("two", "pending")):
            progress.observe(
                "order",
                order_id=key,
                symbol="ABC",
                state=status,
                side="buy",
                requested_amount=55,
                filled_amount=54 if status == "filled" else None,
            )

    with rd.capture_run("run", "automated", False):
        rd.run_with_dashboard(pipeline, title="Test")
    report = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert report["outcome"] == "PARTIALLY EXECUTED"
    assert report["orders_by_state"] == {"filled": 1, "pending": 1}
    assert report["confirmed_buy_amount"] == 54
    assert report["stages"][0]["status"] == "done"
    assert "pending" in next(tmp_path.glob("*.md")).read_text()


def test_termination_and_decision_events():
    state = rd.RunState()
    sample(state)
    snap = state.snapshot()
    assert len(snap["decisions"]) == 2 and snap["evaluations"] == 4
    assert snap["sentiment"]["unavailable"] == 1 and snap["sentiment"]["actions"] == {"HOLD": 1}
    assert snap["sentiment"]["estimated_cost"] == pytest.approx(0.006)
    state.stage(1, "Account", "")
    state.observe("outcome", status="FAILED", reason="Setup failed")
    state.finish_stages()
    assert state.steps[0]["status"] == "failed" and state.snapshot()["outcome"] == "FAILED"


def test_terminal_review_pages_and_sort():
    state = rd.RunState()
    sample(state)
    state.observe("order", symbol="ABC", order_id="id", state="pending", side="buy")

    async def run():
        app = rd._build_app(state, lambda: None, "Daily Investor", "test")
        app.worker = threading.current_thread()
        async with app.run_test(size=(140, 40)) as pilot:
            for size, sort in [((140, 40), "Score"), ((80, 24), "Rank")]:
                await pilot.resize_terminal(*size)
                for key, count in [("d", 2), ("b", 1), ("s", 1), ("r", 1)]:
                    await pilot.press(key)
                    table = app.query_one("#decisions")
                    assert (
                        table.display
                        and table.row_count == count
                        and table.content_size.height >= 3
                    )
                await pilot.press("d", "o")
                assert sort in str(app.query_one("#decisions").border_title)
                for key, text in [
                    ("a", "ETF"),
                    ("g", "Eligible"),
                    ("h", "Yahoo"),
                    ("c", "ABC"),
                    ("e", "pending"),
                    ("t", "Runtime"),
                    ("question_mark", "Decisions"),
                ]:
                    await pilot.press(key)
                    assert text in str(app.query_one("#review-text").render()), key
                await pilot.press("l")
                assert app.query_one("#log").display

    asyncio.run(run())


@pytest.mark.parametrize(
    "status,flag", [("FAILED", 1), ("CANCELLED", 0), ("BLOCKED", 0), ("COMPLETED WITH WARNINGS", 0)]
)
def test_noninteractive_outcome_status(tmp_path, monkeypatch, status, flag):
    import contextlib

    monkeypatch.setenv("DAILY_INVESTOR_REPORT_DIR", str(tmp_path))
    with pytest.raises(SystemExit) if flag else contextlib.nullcontext():
        with rd.capture_run("run", "automated"):
            progress.stage("Account")
            progress.observe("outcome", status=status, reason="Stop")
    data = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert data["outcome"] == status
    assert data["stages"][0]["status"] == (
        "failed" if flag else "done" if "WARNINGS" in status else "skipped"
    )


def test_no_trade_vs_failed_login_and_setup(tmp_path, monkeypatch):
    import main
    from cli import commands

    monkeypatch.setenv("DAILY_INVESTOR_REPORT_DIR", str(tmp_path))
    monkeypatch.setattr(rd, "dashboard_enabled", lambda: False)

    def fail():
        raise RuntimeError("sensitive")

    monkeypatch.setattr(main, "login", fail)
    with pytest.raises(RuntimeError):
        commands.cmd_run()
    monkeypatch.setattr(main, "login", lambda: None)
    monkeypatch.setattr(main, "AUTO_APPROVE", True)
    monkeypatch.setattr(main, "_contribution_timing_recommendation", fail)
    ran = []  # the sell checks follow a failed setup
    monkeypatch.setattr(main, "_broker", SimpleNamespace(get_cash=lambda: 100.0))
    monkeypatch.setattr(main, "get_current_regime", lambda: "bullish")
    monkeypatch.setattr(main, "PortfolioManager", lambda *a, **k: SimpleNamespace(
        rebalance=lambda df, regime: ran.append(df)))
    monkeypatch.setattr(main, "_maybe_fill_outcomes", lambda: None)
    with pytest.raises(SystemExit):
        commands.cmd_run()
    assert ran == [None]
    with rd.capture_run("run", "automated"):
        progress.stage("Sell phase")
        progress.decision(dict(symbol="AAA", record_type="holding", final_action="HOLD"))
    entries = [json.loads(f.read_text()) for f in sorted(tmp_path.glob("*.json"))]
    assert [d["outcome"] for d in entries] == ["FAILED", "FAILED", "NO ELIGIBLE TRADES"]
    assert "RuntimeError" in entries[1]["reasons"][0]


def test_comparable_runs_exclude_failures_and_other_cache_modes(tmp_path, monkeypatch):
    monkeypatch.setenv("DAILY_INVESTOR_REPORT_DIR", str(tmp_path))
    for mode, err in [
        ("cold", False),
        ("incremental", False),
        ("incremental", True),
        ("incremental", False),
    ]:
        with rd.capture_run("fetch-data", "public") as state:
            progress.stage("Price history")
            progress.observe("health", source="Yahoo", status="healthy", mode=mode)
            if err:
                state.error = KeyboardInterrupt()
    report = json.loads(sorted(tmp_path.glob("*.json"))[-1].read_text())
    assert report["baseline"]["Total"]["n"] == 1 and report["baseline"]["Price history"]["n"] == 1
    assert report["baseline"]["Total"]["previous"] == report["baseline"]["Total"]["median"]


def test_capture_interactive_and_no_secret_leak(tmp_path, monkeypatch):
    monkeypatch.setenv("DAILY_INVESTOR_REPORT_DIR", str(tmp_path))
    monkeypatch.setattr(rd, "dashboard_enabled", lambda: True)

    def pipeline():
        progress.stage("Sell phase")
        logging.warning("https://provider.test/?apikey=PRIVATE")
        progress.observe("order", symbol="ABC", state="submitted", order_id="only", side="sell")
        progress.observe("order", symbol="ABC", state="filled", order_id="only", side="sell")

    with rd.capture_run("run", "safe"):
        rd.run_with_dashboard(pipeline, title="Offline", grace_s=3)
    report = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert report["orders_by_state"] == {"filled": 1} and report["warnings"] == 1
    assert all("PRIVATE" not in f.read_text() for f in tmp_path.iterdir() if f.is_file())


@pytest.mark.parametrize(
    "states,expected",
    [
        (["submitted"], "BLOCKED"),
        (["pending"], "BLOCKED"),
        (["unknown"], "BLOCKED"),
        (["partial"], "PARTIALLY EXECUTED"),
        (["filled", "failed"], "PARTIALLY EXECUTED"),
        (["failed"], "FAILED"),
        (["cancelled"], "CANCELLED"),
        (["filled"], "COMPLETED"),
    ],
)
def test_execution_states_and_confirmed_tiles(states, expected):
    state = rd.RunState()
    state.book.command = "run"
    state.bump("Buys", 10)
    for i, status in enumerate(states):
        state.observe(
            "order", order_id=str(i), side="buy", symbol="TEST", state=status, requested_amount=30
        )
    state.finish_stages()
    assert state.snapshot()["outcome"] == expected
    assert state.snapshot()["confirmed_buy_amount"] is None
    assert state.counters["Buy fills"] == states.count("filled")
    assert "Buys" not in state.counters


def test_replay_auto_view_and_explicit_override():
    state = rd.RunState()
    state.book.command = "run"
    state.plan([("Account", 10), ("Sell phase", 100), ("Wrap-up", 10)])
    state.stage(1, "Account", "")

    async def run():
        app = rd._build_app(state, lambda: None, "Run", "offline")
        app.worker = threading.current_thread()
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause(0.25)
            assert app.query_one("#log").display
            state.stage(2, "Sell phase · pass 1", "")
            sample(state)
            await pilot.pause(0.3)
            assert app.query_one("#decisions").display
            assert "ETF" in str(app.query_one("#allocation").render())
            await pilot.press("h")
            state.stage(3, "Wrap-up", "")
            await pilot.pause(0.25)
            assert "Yahoo" in str(app.query_one("#review-text").render())
            await pilot.press("escape")
            assert "Run review" in str(app.query_one("#review-text").render())

    asyncio.run(run())
