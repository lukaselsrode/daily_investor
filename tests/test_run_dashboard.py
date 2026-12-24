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


def _fetch_state():
    state = rd.RunState()
    state.plan([("Fundamentals", 20), ("Data Freshness", 0), ("Price history", 780), ("Scoring", 80),
                ("News", 1100), ("Market structure", 180), ("Snapshot", 30)])
    state.stage(1, "Fundamentals", "")
    return state


def test_forecast_counts_overlap_once_and_uses_each_tasks_own_rate(monkeypatch):
    monkeypatch.setattr(rd.time, "monotonic", lambda: 100.0)
    state = _fetch_state()
    now = state.steps[0]["start"]
    assert rd._remaining(state.steps, {}, now) == 20 + 780 + 80 + 1100 + 180 + 30
    state.stage_begin("News", "")
    # News starts before fundamentals finish; structure starts only afterwards.
    assert rd._remaining(state.steps, {}, now) == 1100 + 30
    state.stage(2, "Price history", "")
    state.stage_begin("Market structure", "")
    for tid, label, total in [(1, "Price history", 100), (2, "News", 5000),
                              (3, "Analyst ratings", 50)]:
        state.track_start(tid, label, total, "symbols")
        state.track_update(tid, 10, None)
    now = state.trackers[3]["start"] + 10

    def eta():
        return rd._remaining(state.steps, state.trackers, now)

    assert eta() == pytest.approx(4990 + 30, abs=0.1)
    state.track_update(2, 2500, None)
    assert eta() == pytest.approx(90 + 80 + 30, abs=0.1)
    state.track_update(3, 1, None)
    assert eta() == pytest.approx(490 + 30, abs=0.1)
    state.track_update(1, 100, "retry 1: A … B")
    assert eta() is None  # a full first pass is not a finished stage


def test_scoring_stops_before_news_join_and_snapshot_follows_normally():
    state = _fetch_state()
    progress.set_sink(state)
    state.stage_begin("News", "")
    state.stage(2, "Scoring", "")
    progress.finish_stage("Scoring")
    assert dict(_statuses(state))["Scoring"] == "done"
    assert dict(_statuses(state))["News"] == "running"
    state.stage_end("News", False)
    state.stage(3, "Snapshot", "")
    assert _statuses(state)[-2:] == [("Market structure", "skipped"), ("Snapshot", "running")]


def test_cached_news_and_late_top_up_do_not_reopen_finished_stage():
    state = _fetch_state()
    state.stage_begin("News", "")
    state.add_record(logging.INFO, "Reusing recent news scrape (300 symbols).", "news")
    state.stage_end("News", False)
    state.stage(2, "Scoring", "")
    state.finish_stage("Scoring")
    state.track_start(1, "News", 5, "tickers")
    assert state.trackers[1]["label"] == "News top-up"
    news = next(s for s in state.steps if s["key"] == "News")
    assert news["status"] == "done"
    assert news["cached"]


def test_stale_caches_survive_log_rotation_and_appear_on_exit(capsys):
    state = rd.RunState()
    state.add_record(logging.ERROR, "price cache is STALE — newest bar is 173 days before asof")
    state.add_record(logging.ERROR, "dividend cache is STALE — newest ex-date (2031 payers) is 184 days before asof")
    state.add_record(logging.ERROR, "statement cache is STALE — median filing age 231 days (limit 135)")
    for _ in range(rd._MAX_RECORDS):
        state.add_record(logging.WARNING, "unrelated")
    rd._print_summary(state, "test")
    out = capsys.readouterr().out
    for issue in ("prices 173d", "dividends 184d", "filings 231d"):
        assert issue in out


def test_step_four_uses_data_freshness_in_both_pipeline_plans():
    from cli.commands import _FETCH_PLAN, _RUN_PLAN

    for plan in (_FETCH_PLAN, _RUN_PLAN):
        assert plan[3][0] == "Data Freshness"
        assert [title for title, _ in plan].count("Data Freshness") == 1


def test_parallel_dashboard_fits_compact_and_wide_terminals():
    import threading

    state = _fetch_state()
    state.stage_begin("News", "")
    state.stage_begin("Data Freshness", "checking")
    state.stage(2, "Price history", "")
    state.stage_begin("Market structure", "")
    for tid, label in enumerate(("News", "Price history", "Analyst ratings", "Data Freshness")):
        state.track_start(tid, label, 50, "symbols")
        state.track_update(tid, 3, "note" * 50)
    state.add_record(logging.ERROR, "price cache is STALE — newest bar is 173 days before asof")

    async def go():
        app = rd._build_app(state, lambda: None, "Daily Investor", "test")
        app.worker = threading.current_thread()
        async with app.run_test(size=(140, 40)) as pilot:
            for width, height in ((140, 40), (80, 24)):
                await pilot.resize_terminal(width, height)
                await pilot.pause(0.35)
                assert "4 active" in str(app.query_one("#overall-text").render())
                assert "Data Freshness" in str(app.query_one("#overall-text").render())
                if width >= 110:
                    assert "Data Freshness" in str(app.query_one("#pipeline-text").render())
                assert not app.query_one("#spark-box").display
                assert len(app.query(".tracker")) == 4
                assert app.query_one("#bars").max_scroll_y == 0
                assert app.query_one("#log").content_size.height >= 2
                assert "prices 173d" in str(app.query_one("#health").render())
            await pilot.press("w")
            assert app._warn_only
            state.track_end(1, "prices", False)
            state.track_end(2, "ratings", False)
            state.track_end(3, "Data Freshness", False)
            await pilot.resize_terminal(140, 40)
            await pilot.pause(0.35)
            assert app.query_one("#spark-box").display
            assert "News" in str(app.query_one("#spark-label").render())
        app._poll()  # a queued tick after shutdown must not query unmounted widgets

    asyncio.run(go())


def test_fmp_status_and_decision_view_are_visible(monkeypatch, capsys):
    import threading

    from portfolio import outcome_tracker as ot

    state = rd.RunState()
    progress.set_sink(state)
    monkeypatch.setattr(ot, "_append_row", lambda row: None)
    monkeypatch.setattr(ot, "_append_journal_row", lambda row: None)
    progress.stage("Data Freshness", "checking")
    progress.stage_result("Data Freshness", "2 updated · 3 deferred", warning=True)
    progress.stage("Price history", "prices")
    ot.record_decision_candidate(
        "AAA",
        "SKIP",
        False,
        True,
        skip_reason="risk limit",
        sentiment_result="HOLD",
        sentiment_confidence=78,
    )
    ot.record_decision_holding(
        "BBB", "REVIEW", "EXIT", "REVIEW", False, primary_exit_driver="weak trend"
    )

    async def go():
        app = rd._build_app(state, lambda: None, "Dashboard", "demo")
        app.worker = threading.current_thread()
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause(0.3)
            status = str(app.query_one("#freshness-status").render())
            assert "Data Freshness" in status and "3 deferred" in status
            await pilot.press("d")
            log = app.query_one("#log")
            text = " ".join(line.text for line in log.lines)
            assert "AAA" in text and "risk limit" in text and "78%" in text
            assert "EXIT → REVIEW" in text and "weak trend" in text and "Price history" not in text
            await pilot.press("d")
            assert "Price history" in " ".join(line.text for line in log.lines)

    asyncio.run(go())
    rd._print_summary(state, "Dashboard")
    assert "3 deferred" in capsys.readouterr().out





def test_fmp_overlaps_prices_but_must_finish_before_scoring(monkeypatch):
    monkeypatch.setattr(rd.time, "monotonic", lambda: 100.0)
    state = _fetch_state()
    state.stage_begin("News", "")
    state.stage_begin("Data Freshness", "")
    state.stage(2, "Price history", "")
    state.track_start(1, "Data Freshness", 2000, "checks")
    state.track_update(1, 10, None)
    assert rd._remaining(state.steps, state.trackers, 110) == 1990 + 80 + 30
