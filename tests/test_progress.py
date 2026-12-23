"""core.progress — terminal progress must be informative on a TTY and inert elsewhere."""
from __future__ import annotations

import io
import logging

import pytest

from core import progress


@pytest.fixture
def plain(monkeypatch):
    """Force the non-interactive path (what cron, pipes and pytest get)."""
    monkeypatch.setattr(progress, "_console", None)
    monkeypatch.setattr(progress, "_console_checked", True)
    progress.reset_run_clock()


@pytest.fixture
def rich_buf(monkeypatch):
    """Force the interactive path onto an in-memory terminal."""
    from rich.console import Console

    buf = io.StringIO()
    con = Console(file=buf, force_terminal=True, width=120, highlight=False)
    monkeypatch.setattr(progress, "_console", con)
    monkeypatch.setattr(progress, "_console_checked", True)
    progress.reset_run_clock()
    return buf


def test_plain_track_prints_summary_without_control_codes(plain, capsys):
    with progress.track(200, "Price history", "symbols") as bar:
        for _ in range(4):
            bar.advance(50)
    out = capsys.readouterr().out
    assert "Price history: 200/200 symbols in" in out
    assert "\x1b" not in out


def test_plain_track_is_throttled_not_one_line_per_unit(plain, capsys):
    with progress.track(1000, "News", "tickers") as bar:
        for _ in range(1000):
            bar.advance()
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    # one line per 10% step plus the summary — never 1,000 lines
    assert len(lines) <= 12


def test_plain_stage_numbers_and_clock(plain, capsys):
    progress.stage("Universe")
    progress.stage("Fundamentals", "6,388 symbols")
    out = capsys.readouterr().out
    assert "[1] Universe" in out
    assert "[2] Fundamentals — 6,388 symbols" in out
    assert "(+00:00)" in out


def test_track_reports_failure_and_reraises(plain, capsys):
    with pytest.raises(RuntimeError), progress.track(10, "Fundamentals") as bar:
        bar.advance(3)
        raise RuntimeError("boom")
    assert "FAILED  Fundamentals: 3/10" in capsys.readouterr().out


def test_track_unknown_total(plain, capsys):
    with progress.track(None, "Robinhood catalog", "pages") as bar:
        bar.advance()
        bar.advance()
    assert "Robinhood catalog: 2 pages in" in capsys.readouterr().out


def test_status_plain(plain, capsys):
    with progress.status("Instrument metadata"):
        pass
    out = capsys.readouterr().out
    assert "Instrument metadata ..." in out
    assert "ok  Instrument metadata" in out


def test_rich_track_leaves_one_summary_line(rich_buf):
    with progress.track(100, "Fundamentals", "symbols") as bar:
        bar.advance(100, note="AAPL … MSFT")
    assert "Fundamentals: 100/100 symbols in" in rich_buf.getvalue()


def test_rich_nested_displays_do_not_raise(rich_buf):
    # rich allows one live display at a time; the inner one must degrade, not crash a run.
    with progress.track(2, "Outer") as outer:
        with progress.status("inner wait"):
            pass
        with progress.track(1, "Inner") as inner:
            inner.advance()
        outer.advance(2)
    assert "Outer: 2/2" in rich_buf.getvalue()


def test_rich_stage_and_markup_is_escaped(rich_buf):
    progress.stage("Buy phase · pass 1", "[bold]$400[/bold] cash")
    progress.done("Universe: 6,390 [x] tickers")
    text = rich_buf.getvalue()
    assert "Buy phase" in text
    assert "[bold]$400[/bold] cash" in text  # printed literally, not interpreted
    assert "[x]" in text


def test_console_log_handler_none_when_not_interactive(plain):
    assert progress.make_console_log_handler() is None


def test_console_log_handler_formats_records(rich_buf):
    handler = progress.make_console_log_handler()
    assert handler is not None
    rec = logging.LogRecord("data.fundamentals", logging.WARNING, __file__, 1,
                            "Momentum batch %d failed: [%s]", (7, "timeout"), None)
    handler.emit(rec)
    text = rich_buf.getvalue()
    assert "Momentum batch 7 failed: [timeout]" in text
    assert "fundamentals" in text


def test_pagination_filter_drops_only_page_chatter():
    from execution.robinhood import _PaginationFilter

    buf = io.StringIO()
    f = _PaginationFilter(buf)
    print("Found Additional pages.", file=f)
    print("Loading page 2 ...", file=f)
    print('Warning: "AECOM" is not a valid stock ticker. It is being ignored', file=f)
    assert buf.getvalue() == 'Warning: "AECOM" is not a valid stock ticker. It is being ignored\n'


def test_tracked_iterable_yields_everything_and_summarises(plain, capsys):
    assert list(progress.tracked([1, 2, 3], "FMP price backfill", unit="symbols")) == [1, 2, 3]
    assert "FMP price backfill: 3/3 symbols in" in capsys.readouterr().out


def test_open_track_close_is_idempotent(plain, capsys):
    bar = progress.open_track(4, "Optimizer", "generations")
    bar.advance(2, note="best 0.2387")
    bar.close()
    bar.close()
    bar.advance()  # ignored after close
    out = capsys.readouterr().out
    assert out.count("ok  Optimizer: 2/4 generations in") == 1


def test_staged_decorator_announces_and_returns(plain, capsys):
    @progress.staged("Load data", "Loading prices")
    def load(x: int) -> int:
        return x * 2

    assert load(21) == 42
    out = capsys.readouterr().out
    assert "Load data" in out and "ok  Loading prices" in out


def test_plan_numbers_line_mode_headers(plain, capsys):
    progress.plan([("Account", 10), ("News", 100), ("Sell phase", 10)])
    progress.stage("Sell phase · pass 1")
    assert "[3/3] Sell phase · pass 1" in capsys.readouterr().out
