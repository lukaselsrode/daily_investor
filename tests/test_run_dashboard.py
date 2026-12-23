"""cli.run_dashboard — the dashboard must never change what a run does.

It is inert off a terminal, keeps the end-to-end plan honest (skipped steps, extra
passes), restores logging afterwards, and surfaces a pipeline failure unchanged.
"""
from __future__ import annotations

import asyncio
import logging

import pytest

from cli import run_dashboard as rd
from core import progress


@pytest.fixture(autouse=True)
def _no_sink():
    yield
    progress.set_sink(None)
    progress.reset_run_clock()


def _statuses(state: rd.RunState) -> list[tuple[str, str]]:
    return [(s["title"], s["status"]) for s in state.steps]


def test_not_enabled_outside_a_terminal():
    assert rd.dashboard_enabled() is False  # pytest's stdout is not a TTY


def test_falls_through_to_plain_call_when_disabled():
    called = []
    rd.run_with_dashboard(lambda: called.append(1), title="t")
    assert called == [1]
    assert progress._sink is None


def test_opt_out_env_vars(monkeypatch):
    monkeypatch.setattr("sys.stdout.isatty", lambda: True, raising=False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    monkeypatch.setenv("DAILY_INVESTOR_TUI", "0")
    assert rd.dashboard_enabled() is False
    monkeypatch.delenv("DAILY_INVESTOR_TUI")
    monkeypatch.setenv("DAILY_INVESTOR_PLAIN", "1")
    assert rd.dashboard_enabled() is False


def test_plan_marks_skipped_steps_and_inserts_extra_passes():
    state = rd.RunState()
    state.plan([("Account", 10), ("News", 100), ("Sell phase", 10), ("Buy phase", 10), ("Wrap-up", 5)])
    state.stage(1, "Account", "")
    state.stage(2, "Sell phase · pass 1", "")          # News never ran (cached)
    state.stage(3, "Buy phase · pass 1", "$400.00 cash")
    state.stage(4, "Sell phase · pass 2", "")          # not in the plan
    state.stage(5, "Wrap-up", "")
    state.finish_stages()
    assert _statuses(state) == [
        ("Account", "done"), ("News", "skipped"), ("Sell phase · pass 1", "done"),
        ("Buy phase · pass 1", "done"), ("Sell phase · pass 2", "done"), ("Wrap-up", "done"),
    ]


def test_unfinished_plan_is_reported_skipped_and_failure_marked():
    state = rd.RunState()
    state.plan([("Account", 10), ("Universe", 10), ("News", 100)])
    state.stage(1, "Account", "")
    state.stage(2, "Universe", "")
    state.error = RuntimeError("boom")
    state.finish_stages()
    assert _statuses(state) == [("Account", "done"), ("Universe", "failed"), ("News", "skipped")]


def test_sink_receives_tracker_and_counts_problems():
    state = rd.RunState()
    progress.set_sink(state)
    with progress.track(10, "News", "tickers") as bar:
        bar.advance(4, note="AAPL")
        assert next(iter(state.trackers.values()))["completed"] == 4
    assert state.trackers == {}
    with pytest.raises(ValueError), progress.status("Instrument metadata"):
        raise ValueError("x")
    progress.metric("Cash", "$400.00")
    progress.bump("Buys", 2)
    progress.bump("Buys", 1)
    assert state.metrics == {"Cash": "$400.00"}
    assert state.counters == {"Buys": 3}
    state.add_record(logging.WARNING, "careful")
    assert (state.warnings, state.errors) == (1, 1)  # the failed status + the warning
    texts = [r[3] for r in state.records]
    assert any("News: 4/10 tickers" in t for t in texts)


def test_log_handler_routes_records():
    state = rd.RunState()
    handler = rd._StateLogHandler(state)
    handler.emit(logging.LogRecord("data.news", logging.ERROR, __file__, 1, "bad %s", ("thing",), None))
    assert state.records[-1][3] == "bad thing"
    assert state.records[-1][4] == "news"
    assert state.errors == 1


def test_app_runs_pipeline_shows_plan_and_exits():
    """Headless end-to-end: plan, tracker, a yes/no prompt answered by keypress."""
    state = rd.RunState()
    progress.set_sink(state)
    answers: list[str] = []

    def pipeline() -> None:
        progress.plan([("Account", 5), ("News", 50), ("Wrap-up", 5)])
        progress.stage("Account", "deposit")
        answers.append(progress.read_input("Deposit $342.83? [y/n] "))
        progress.stage("News", "10 tickers")
        with progress.track(10, "News", "tickers") as bar:
            for _ in range(10):
                bar.advance()
        progress.stage("Wrap-up")

    async def go() -> str:
        app = rd._build_app(state, pipeline, "Daily Investor", "live run · safe")
        async with app.run_test(size=(140, 40)) as pilot:
            for _ in range(40):
                await pilot.pause(0.1)
                if state.question is not None:
                    break
            await pilot.pause(0.3)
            await pilot.press("y")
            for _ in range(60):
                await pilot.pause(0.1)
                if state.finished:
                    break
            top = app.query_one("#overall-text").render()
            return getattr(top, "plain", str(top))

    overall = asyncio.run(go())
    assert answers == ["y"]
    assert state.finished and state.error is None
    assert _statuses(state) == [("Account", "done"), ("News", "done"), ("Wrap-up", "done")]
    assert "END TO END" in overall


def test_pipeline_exception_is_captured_not_swallowed():
    state = rd.RunState()
    progress.set_sink(state)

    def pipeline() -> None:
        progress.plan([("Account", 5)])
        progress.stage("Account")
        raise RuntimeError("broker down")

    async def go() -> None:
        app = rd._build_app(state, pipeline, "t", "")
        async with app.run_test(size=(120, 36)) as pilot:
            for _ in range(40):
                await pilot.pause(0.1)
                if state.finished:
                    break

    asyncio.run(go())
    assert isinstance(state.error, RuntimeError)
    assert _statuses(state) == [("Account", "failed")]


def test_quick_command_never_opens_the_screen_and_output_is_replayed(monkeypatch, capsys):
    """Inside the grace window the wrapper must behave like a plain command."""
    monkeypatch.setattr(rd, "dashboard_enabled", lambda: True)
    monkeypatch.setattr(rd, "_build_app", lambda *a, **k: pytest.fail("dashboard opened"))

    def quick() -> None:
        print("preset-a")
        logging.getLogger("tuning.presets").warning("careful")
        print("preset-b")

    handlers_before = list(logging.getLogger().handlers)
    rd.run_with_dashboard(quick, title="t", grace_s=5.0, replay_output=True)
    out = capsys.readouterr().out
    assert out.index("preset-a") < out.index("careful") < out.index("preset-b")
    # same handlers back on the root logger (their order is not significant)
    assert set(logging.getLogger().handlers) == set(handlers_before)
    assert progress._sink is None


def test_quick_command_error_propagates(monkeypatch):
    monkeypatch.setattr(rd, "dashboard_enabled", lambda: True)

    def boom() -> None:
        raise SystemExit(2)

    with pytest.raises(SystemExit) as exc:
        rd.run_with_dashboard(boom, title="t", grace_s=5.0)
    assert exc.value.code == 2
    assert progress._sink is None


def test_std_capture_splits_lines_and_flushes_tail():
    state = rd.RunState()
    cap = rd._StdCapture(state)
    cap.write("one\ntw")
    cap.write("o\n\nthree")
    assert list(state.stdout_lines) == ["one", "two"]
    cap.close_out()
    assert list(state.stdout_lines) == ["one", "two", "three"]
