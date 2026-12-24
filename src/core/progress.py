"""core/progress.py — terminal progress for long-running pipeline steps. No project imports.

The pipeline has several steps that take minutes and used to print either nothing
(the price-history download: 13 silent minutes) or one line per batch (128 identical
"Batch n/128" lines). Both make a healthy run look hung.

Three primitives, all safe to call from anywhere:

    stage("Price history", "6,388 symbols")      # section header + run clock
    with track(128, "Fundamentals") as bar:      # live bar: count, %, elapsed, ETA
        bar.advance(note="batch 7")
    with status("Asking Claude about 20 names"): # spinner for an indeterminate wait
        ...

A fourth, optional layer sits on top: a *sink* (see `set_sink`). The full-screen
Textual dashboard in `cli/run_dashboard.py` installs one, and every primitive here
then reports to it instead of printing. This module never imports the dashboard.

On a real terminal these render with `rich`. Anywhere else — cron, a pipe, a log
file, pytest, or DAILY_INVESTOR_PLAIN=1 — they degrade to occasional plain lines, so
captured output stays greppable and never fills with control codes.
"""

from __future__ import annotations

import functools
import itertools
import os
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

# Shared by stage plans, emitters and ETA tracking: these match by exact title.
DATA_FRESHNESS = "Data Freshness"

_RUN_STARTED = time.monotonic()
_stage_no = 0
# Per-thread: the (title, detail) of the background_stage() this thread is inside.
_thread = threading.local()
_console = None
_console_checked = False
_tracker_ids = itertools.count(1)
_plan_titles: list[str] = []

# When set, every primitive reports here instead of printing. The object must be
# thread-safe: trackers advance from worker and event-loop threads. Methods:
#   stage(no, title, detail) · done(msg) · note(msg) · metric(key, value) · bump(key, n)
#   track_start(tid, label, total, unit) · track_update(tid, completed, note)
#   track_end(tid, summary, failed) · ask(prompt) -> str
_sink = None
_observer = None


@contextmanager
def reporting_to(observer):
    """Capture run events even with line output, without intercepting input or bars."""
    global _observer
    previous = _observer
    _observer = observer
    try:
        yield
    finally:
        _observer = previous


def set_sink(sink) -> None:
    """Install (or with None, remove) the object that receives all progress events."""
    global _sink
    _sink = sink


def observation_scope():
    """Identity of the current run, or None outside an observed command."""
    return _observer if _observer is not None else _sink


def observe(topic: str, **fields) -> None:
    """Publish a structured, non-authoritative event. Never affect a decision."""
    sink = _sink or _observer
    if sink is not None and hasattr(sink, "observe"):
        try:
            sink.observe(topic, **fields)
        except Exception:
            pass  # an observer must not break an order or retry a provider request


def plan(steps: list[tuple[str, float]]) -> None:
    """Declare the stages a command will go through, in order, as (title, typical
    seconds). A later `stage(title)` whose title starts with a planned title marks
    that step as running. The dashboard draws the whole plan up front with an
    end-to-end bar; line mode numbers its headers "3/9". The seconds are only
    weights for the overall bar and its estimate — never a deadline."""
    global _plan_titles
    _plan_titles = [t for t, _ in steps]
    sink = _sink or _observer
    if sink is not None:
        sink.plan([(t, float(s)) for t, s in steps])


def _plan_position(title: str) -> str:
    for i, planned in enumerate(_plan_titles, 1):
        if title.startswith(planned):
            return f"{i}/{len(_plan_titles)}"
    return str(_stage_no)


def metric(key: str, value: str) -> None:
    """Publish a headline value (cash, regime) to a dashboard. No-op in line mode."""
    sink = _sink or _observer
    if sink is not None:
        sink.metric(key, str(value))


def bump(key: str, n: int = 1) -> None:
    """Add to a dashboard counter (buys, sells). No-op in line mode."""
    sink = _sink or _observer
    if sink is not None:
        sink.bump(key, int(n))


def read_input(prompt: str) -> str:
    """input() that a dashboard can answer with a dialog instead of the raw terminal."""
    if _sink is not None:
        return _sink.ask(prompt)
    return input(prompt)


# Plain mode prints a progress line at most this often (and at each 10% step).
_PLAIN_MIN_INTERVAL_S = 30.0


def _emit(text: str) -> None:
    """Plain-mode write. A closed pipe must not take a trading run down with it."""
    try:
        print(text, flush=True)
    except (OSError, ValueError):
        pass


def _say(text: str) -> None:
    """A plain line that is safe to print while another thread's live bar is up.

    Only one rich live display can exist at a time, so a tracker started on a
    second thread falls back to plain lines. Sent through the shared console they
    are drawn above the live bar; printed raw they would be overwritten by it."""
    con = _console
    if con is None:
        _emit(text)
        return
    try:
        from rich.markup import escape

        con.print(escape(text))
    except Exception:
        _emit(text)


def _fmt_clock(seconds: float) -> str:
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def get_console():
    """The single shared rich Console, or None when output is not an interactive terminal.

    Everything that writes to the terminal while a bar is live (log lines included)
    must go through this one console, or the bar and the text overwrite each other.
    """
    global _console, _console_checked
    if _console_checked:
        return _console
    _console_checked = True
    if os.environ.get("DAILY_INVESTOR_PLAIN") or not sys.stdout.isatty():
        return None
    try:
        from rich.console import Console
    except Exception:  # rich missing: plain output is always available
        return None
    _console = Console(highlight=False, soft_wrap=True)
    return _console


def is_interactive() -> bool:
    return get_console() is not None


def reset_run_clock() -> None:
    """Restart the elapsed clock and stage counter (call once at the top of a command)."""
    global _RUN_STARTED, _stage_no, _plan_titles
    _RUN_STARTED = time.monotonic()
    _stage_no = 0
    _plan_titles = []


def stage(title: str, detail: str = "") -> None:
    """Announce a pipeline stage: numbered header plus time since the run started."""
    global _stage_no
    background = getattr(_thread, "background", None)
    if background is not None:
        # Inside background_stage(): the main sequence is somewhere else.
        if detail and (title, detail) != background:
            note(f"{title}: {detail}")
        return
    _stage_no += 1
    if _observer is not None and _sink is None:
        _observer.stage(_stage_no, title, detail)
    if _sink is not None:
        _sink.stage(_stage_no, title, detail)
        return
    elapsed = _fmt_clock(time.monotonic() - _RUN_STARTED)
    con = get_console()
    if con is None:
        _emit(
            f"== [{_plan_position(title)}] {title}{' — ' + detail if detail else ''}  (+{elapsed})"
        )
        return
    from rich.markup import escape
    from rich.rule import Rule

    text = f"[bold cyan]{_plan_position(title)} · {escape(title)}[/]"
    if detail:
        text += f"  [dim]{escape(detail)}[/]"
    text += f"  [dim]+{elapsed}[/]"
    con.print()
    con.print(Rule(text, style="cyan", align="left"))


@contextmanager
def background_stage(title: str, detail: str = "") -> Iterator[None]:
    """A stage that runs BESIDE the main sequence, on its own thread.

    `stage()` means "the previous stage is over, this one began" — right for a
    pipeline that does one thing at a time, wrong for work that overlaps it. This
    marks `title` as running without closing whatever the main sequence is on, and
    marks it done (or failed) when the block exits.

    A sink that implements `stage_begin(title, detail)` / `stage_end(title, failed)`
    shows it as a second running step; an older sink just receives notes. Line
    modes print one line when it starts and one when it ends.

    Code running inside the block may still call `stage()` itself (a fetcher that
    announces its own stage does not know it was moved to a side thread): on this
    thread such a call is folded into the background stage instead of advancing
    the main sequence. Trackers opened on this thread never take the terminal's
    single live bar away from the main sequence; they report as plain lines.
    """
    t0 = time.monotonic()
    sink = _sink
    observer = _observer if sink is None else None
    if observer is not None:
        observer.stage_begin(title, detail)
    label = f"{title}{' — ' + detail if detail else ''}"
    if sink is not None and hasattr(sink, "stage_begin"):
        sink.stage_begin(title, detail)
    else:
        note(f"[{_plan_position(title)}] {label} — started in parallel")
    failed = False
    outer = getattr(_thread, "background", None)
    _thread.background = (title, detail)
    try:
        yield
    except BaseException:
        failed = True
        raise
    finally:
        _thread.background = outer
        if observer is not None:
            observer.stage_end(title, failed)
        took = _fmt_clock(time.monotonic() - t0)
        if sink is not None and hasattr(sink, "stage_end"):
            sink.stage_end(title, failed)
        elif failed:
            note(f"{title} FAILED after {took} (ran in parallel)")
        else:
            done(f"{title} finished in {took} (ran in parallel)")


def stage_result(title: str, message: str, *, warning: bool = False) -> None:
    """Persist an outcome after its progress bar disappears."""
    sink = _sink or _observer
    if sink is not None and hasattr(sink, "stage_result"):
        sink.stage_result(title, message, warning)


def decision(row: dict) -> None:
    """Mirror a recorded decision; the dashboard never determines the action."""
    sink = _sink or _observer
    if sink is not None and hasattr(sink, "decision"):
        try:
            sink.decision(row)
        except Exception:
            pass  # an optional display must not interfere with the ledger


def finish_stage(title: str) -> None:
    """Stop the foreground timer before waiting for parallel work, if displayed."""
    sink = _sink or _observer
    if sink is not None and hasattr(sink, "finish_stage"):
        sink.finish_stage(title)


def done(message: str) -> None:
    """A one-line success marker for a finished step."""
    if _sink is not None:
        _sink.done(message)
        return
    con = get_console()
    if con is None:
        _emit(f"   ok  {message}")
        return
    from rich.markup import escape

    con.print(f"  [green]✔[/] {escape(message)}")


def note(message: str) -> None:
    """A dim informational line (counts, cache hits) — not a log record."""
    if _sink is not None:
        _sink.note(message)
        return
    con = get_console()
    if con is None:
        _emit(f"   ..  {message}")
        return
    from rich.markup import escape

    con.print(f"  [dim]·[/] [dim]{escape(message)}[/]")


class _Tracker:
    """Handle returned by track(): call advance() once per finished unit of work."""

    def __init__(self, total: int | None, label: str, unit: str) -> None:
        self.total = total
        self.label = label
        self.unit = unit
        self.completed = 0
        self._t0 = time.monotonic()
        self._progress = None
        self._task = None
        self._last_plain = self._t0
        self._last_decile = 0
        self._sink = None
        self._tid = 0

    # -- rich ---------------------------------------------------------------
    def _start_rich(self, con) -> None:
        from rich.progress import (
            BarColumn,
            MofNCompleteColumn,
            Progress,
            SpinnerColumn,
            TaskProgressColumn,
            TextColumn,
            TimeElapsedColumn,
            TimeRemainingColumn,
        )

        columns = [
            SpinnerColumn(style="cyan"),
            TextColumn("[bold]{task.description}"),
            BarColumn(bar_width=28, complete_style="cyan", finished_style="green"),
        ]
        if self.total is not None:
            columns += [MofNCompleteColumn(), TaskProgressColumn()]
        else:
            columns += [TextColumn("{task.completed:,}")]
        columns += [
            TimeElapsedColumn(),
            TextColumn("[dim]eta[/]"),
            TimeRemainingColumn(),
            TextColumn("[dim]{task.fields[note]}"),
        ]
        # transient: the live bar is replaced by a one-line summary when it finishes.
        self._progress = Progress(*columns, console=con, transient=True)
        self._progress.start()
        self._task = self._progress.add_task(self.label, total=self.total, note="")

    # -- shared -------------------------------------------------------------
    def advance(self, n: int = 1, note: str | None = None) -> None:
        self.completed += n
        if self._sink is not None:
            self._sink.track_update(self._tid, self.completed, note)
            return
        if self._progress is not None:
            kwargs = {"advance": n}
            if note is not None:
                kwargs["note"] = note
            self._progress.update(self._task, **kwargs)
            return
        self._plain_tick(note)

    def set_note(self, note: str) -> None:
        if self._sink is not None:
            self._sink.track_update(self._tid, self.completed, note)
        elif self._progress is not None:
            self._progress.update(self._task, note=note)

    def _plain_tick(self, note: str | None) -> None:
        now = time.monotonic()
        if self.total:
            decile = int(10 * self.completed / self.total)
            if decile == self._last_decile and now - self._last_plain < _PLAIN_MIN_INTERVAL_S:
                return
            self._last_decile = decile
            head = f"{self.completed:,}/{self.total:,} ({100 * self.completed / self.total:.0f}%)"
        else:
            if now - self._last_plain < _PLAIN_MIN_INTERVAL_S:
                return
            head = f"{self.completed:,}"
        self._last_plain = now
        tail = f" — {note}" if note else ""
        _say(f"   {self.label}: {head}  +{_fmt_clock(now - self._t0)}{tail}")

    def _finish(self, failed: bool) -> None:
        took = _fmt_clock(time.monotonic() - self._t0)
        count = f"{self.completed:,}"
        if self.total is not None:
            count += f"/{self.total:,}"
        summary = f"{self.label}: {count}{' ' + self.unit if self.unit else ''} in {took}"
        if self._sink is not None:
            self._sink.track_end(self._tid, summary, failed)
            return
        if self._progress is not None:
            self._progress.stop()
            from rich.markup import escape

            mark = "[red]✖[/]" if failed else "[green]✔[/]"
            self._progress.console.print(f"  {mark} {escape(summary)}")
        else:
            _say(f"   {'FAILED' if failed else 'ok'}  {summary}")


@contextmanager
def track(total: int | None, label: str, unit: str = "") -> Iterator[_Tracker]:
    """Progress for a loop of `total` units (None when the count is unknown up front)."""
    tracker = _Tracker(total, label, unit)
    sink = _sink
    if sink is not None:
        tracker._sink = sink
        tracker._tid = next(_tracker_ids)
        sink.track_start(tracker._tid, label, total, unit)
    con = get_console() if sink is None else None
    if con is not None and getattr(_thread, "background", None) is None:
        try:
            tracker._start_rich(con)
        except Exception:  # a second live display is already active, etc.
            tracker._progress = None
    failed = False
    try:
        yield tracker
    except BaseException:
        failed = True
        raise
    finally:
        tracker._finish(failed)


class _OpenTrack:
    """Handle from open_track(): for call sites where a `with` block would mean
    re-indenting a long function. close() is idempotent."""

    def __init__(self, total: int | None, label: str, unit: str) -> None:
        self._cm = track(total, label, unit)
        self._tracker = self._cm.__enter__()
        self._closed = False

    def advance(self, n: int = 1, note: str | None = None) -> None:
        if not self._closed:
            self._tracker.advance(n, note)

    def set_note(self, note: str) -> None:
        if not self._closed:
            self._tracker.set_note(note)

    def close(self, failed: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if failed:
                self._cm.__exit__(RuntimeError, RuntimeError("failed"), None)
            else:
                self._cm.__exit__(None, None, None)
        except RuntimeError:
            pass


def open_track(total: int | None, label: str, unit: str = "") -> _OpenTrack:
    """track() without the `with`: call .advance() and, when finished, .close()."""
    return _OpenTrack(total, label, unit)


def tracked(iterable, label: str, total: int | None = None, unit: str = ""):
    """Wrap an iterable so looping over it drives a progress bar (the tqdm pattern).

    Only for top-level loops. Never inside an optimizer objective or anything else
    called thousands of times: each call opens and closes a bar."""
    if total is None:
        try:
            total = len(iterable)
        except TypeError:
            total = None
    with track(total, label, unit) as bar:
        for item in iterable:
            yield item
            bar.advance()


def staged(title: str, waiting: str = ""):
    """Decorator: announce `title` as a stage and show a spinner while the function runs."""

    def decorate(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            stage(title)
            with status(waiting or title):
                return fn(*args, **kwargs)

        return wrapper

    return decorate


@contextmanager
def status(label: str) -> Iterator[None]:
    """Spinner with a running clock for a wait whose length is not known."""
    t0 = time.monotonic()
    sink = _sink
    if sink is not None:
        # An indeterminate bar on the dashboard, summarised when the wait ends.
        tid = next(_tracker_ids)
        sink.track_start(tid, label, None, "")
        failed = False
        try:
            yield
        except BaseException:
            failed = True
            raise
        finally:
            sink.track_end(tid, f"{label} ({_fmt_clock(time.monotonic() - t0)})", failed)
        return
    con = get_console()
    live = None
    if con is not None:
        try:
            live = con.status(f"[bold]{label}[/]", spinner="dots", spinner_style="cyan")
            live.start()
        except Exception:
            live = None
    if live is None:
        _emit(f"   {label} ...")
    failed = False
    try:
        yield
    except BaseException:
        failed = True
        raise
    finally:
        took = _fmt_clock(time.monotonic() - t0)
        if live is not None:
            live.stop()
            from rich.markup import escape

            mark = "[red]✖[/]" if failed else "[green]✔[/]"
            con.print(f"  {mark} {escape(label)} [dim]({took})[/]")
        else:
            _emit(f"   {'FAILED' if failed else 'ok'}  {label} ({took})")


_LEVEL_STYLE = {
    "DEBUG": ("·", "dim"),
    "INFO": ("•", "cyan"),
    "WARNING": ("▲", "yellow"),
    "ERROR": ("✖", "bold red"),
    "CRITICAL": ("✖", "bold white on red"),
}


def make_console_log_handler():
    """A logging.Handler that prints compact, coloured records through the shared
    console (so they scroll above a live bar instead of tearing it), or None when
    the terminal is not interactive and the plain stream handler should be used."""
    con = get_console()
    if con is None:
        return None
    import logging

    from rich.markup import escape

    class _ConsoleLogHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            try:
                glyph, style = _LEVEL_STYLE.get(record.levelname, ("•", "cyan"))
                clock = time.strftime("%H:%M:%S", time.localtime(record.created))
                message = record.getMessage()
                if record.exc_info:
                    message += "\n" + logging.Formatter().formatException(record.exc_info)
                short = record.name.rsplit(".", 1)[-1]
                body = escape(message)
                if record.levelno >= logging.WARNING:
                    body = f"[{style}]{body}[/]"
                con.print(f"[dim]{clock}[/] [{style}]{glyph}[/] {body} [dim]‹{escape(short)}›[/]")
            except Exception:
                self.handleError(record)

    return _ConsoleLogHandler()
