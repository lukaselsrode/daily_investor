"""cli/run_dashboard.py — full-screen Textual dashboard for long pipeline commands.

`run_with_dashboard(fn, ...)` runs `fn` on a worker thread and shows what it is doing:
the pipeline stages with their durations, a live bar per active step (count, rate,
ETA), a throughput sparkline, headline tiles (cash, regime, buys, sells, warnings,
errors), a heartbeat ("last activity 3s ago") and the coloured log.

It contains no business logic. The pipeline reports through `core.progress`; this
module installs a sink there, swaps the console log handler for one that feeds the
log pane, and restores both when the run ends. Rendering is decoupled from the
pipeline: worker threads only mutate `RunState` under a lock and the app polls it,
so a slow or stuck terminal can never block an order.

The dashboard is used only on an interactive terminal. Pipes, cron, pytest,
DAILY_INVESTOR_PLAIN=1 and DAILY_INVESTOR_TUI=0 all fall straight through to `fn()`.
"""

from __future__ import annotations

import collections
import contextlib
import ctypes
import logging
import os
import re
import sys
import threading
import time
from collections.abc import Callable
from typing import Any, ClassVar

from core import progress
from reporting import run_review as review

_POLL_S = 0.15
_MAX_RECORDS = 5000
_OK = 25  # pseudo log level for "step finished" lines (between INFO and WARNING)


def _clock(seconds: float) -> str:
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


# Only whole-stage counters can refine a stage budget. A shortlist, catalog
# page or news top-up has its own progress row, not the ETA of its parent.
_STAGE_COUNTERS = {
    "Fundamentals": "Fundamentals",
    progress.DATA_FRESHNESS: progress.DATA_FRESHNESS,
    "Price history": "Price history",
    "News": "News",
    "Analyst ratings": "Market structure",
}
_CACHE_NAMES = {"price": "prices", "dividend": "dividends", "statement": "filings"}


def _counter_eta(t: dict[str, Any], now: float) -> float | None:
    """Elapsed average from this counter only; do not project stalls or retries."""
    elapsed = now - t["start"]
    if (
        not t["total"]
        or not 0 < t["completed"] < t["total"]
        or elapsed < 2
        or now - t["advanced"] > 60
    ):
        return None
    return elapsed * (t["total"] - t["completed"]) / t["completed"]


def _remaining(
    stages: list[dict[str, Any]], trackers: dict[int, dict[str, Any]], now: float
) -> float | None:
    """Estimate wall time, not accumulated worker time. Mirror the two forks
    in data.market only when the run actually reported background stages."""
    counters = {
        _STAGE_COUNTERS[t["label"]]: t for t in trackers.values() if t["label"] in _STAGE_COUNTERS
    }
    parallel = any(s.get("background") and s["key"] == "News" for s in stages)
    left: dict[str, float] = {}
    for s in stages:
        if s["status"] not in ("pending", "running"):
            continue
        key, seconds = s["key"], s["est"]
        if s["status"] == "running":
            if key in counters:
                seconds = _counter_eta(counters[key], now)
                if seconds is None:
                    return None
            else:
                seconds -= max(0, now - s["start"])
                if seconds <= 0:
                    return None
        left[key] = left.get(key, 0) + seconds
    if not parallel:
        return sum(left.values())
    # News overlaps the whole fetch. Ratings start once fundamentals have
    # supplied symbols. All three paths join before Snapshot and trading.
    prices = max(left.pop("Price history", 0), left.pop(progress.DATA_FRESHNESS, 0))
    scoring = prices + left.pop("Scoring", 0)
    symbols = left.pop("Fundamentals", 0) + max(scoring, left.pop("Market structure", 0))
    top_up = next((t for t in trackers.values() if t["label"] == "News top-up"), None)
    if top_up:
        seconds = _counter_eta(top_up, now)
        if seconds is None:
            return None
        symbols = max(symbols, seconds)
    fetch = max(symbols, left.pop("News", 0))
    return fetch + sum(left.values())


# ---------------------------------------------------------------------------
# Shared state — written by pipeline threads, read by the app's poll timer
# ---------------------------------------------------------------------------


class RunState:
    """Everything the dashboard shows. Doubles as the `core.progress` sink."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.book = review.RunBook()
        self.baseline = {}
        self.last_comparison = None
        self.output_path = None
        self.stopped = None
        self.started = time.monotonic()
        self.last_activity = self.started
        # The end-to-end plan: one dict per step with title, est (typical seconds),
        # status (pending | running | done | skipped), start, end, detail.
        self.steps: list[dict[str, Any]] = []
        self.trackers: dict[int, dict[str, Any]] = {}
        self.records: collections.deque[tuple[int, int, float, str, str]] = collections.deque(
            maxlen=_MAX_RECORDS
        )
        self.seq = 0
        self.metrics: dict[str, str] = {}
        self.backtest = None
        self.study = None
        self.completed_at = None
        self.counters: dict[str, int] = {}
        self.warnings = 0
        self.errors = 0
        self.stale: dict[str, str] = {}
        self.problems: collections.deque[tuple[int, str]] = collections.deque(maxlen=40)
        # What the command print()ed — its result, for commands like `backtest`.
        self.stdout_lines: collections.deque[str] = collections.deque(maxlen=20000)
        self.question: tuple[str, threading.Event, list[str]] | None = None
        self.finished = False
        self.error: BaseException | None = None

    # -- log pane -----------------------------------------------------------
    def add_record(
        self, level: int, text: str, source: str = "", created: float | None = None
    ) -> None:
        with self.lock:
            self.seq += 1
            self.records.append((self.seq, level, created or time.time(), text, source))
            self.last_activity = time.monotonic()
            if source == "news" and text.startswith(
                ("Reusing recent news scrape", "--skip-fetch-news: reusing latest cached news")
            ):
                for step in self.steps:
                    if step["key"] == "News" and step["status"] == "running":
                        step["cached"] = True
            if level >= logging.WARNING:
                # Retain mixed-cache warnings as well as full-cache errors.
                match = re.search(r"\b(price|dividend|statement) cache is STALE\b", text)
                if match:
                    name = _CACHE_NAMES[match[1]]
                    age = re.search(r"\b(\d+) days\b", text[match.end() :])
                    self.stale[name] = f"{name} {age[1]}d" if age else name
            if level >= logging.ERROR:
                self.errors += 1
                self.problems.append((level, text))
            elif level >= logging.WARNING:
                self.warnings += 1
                self.problems.append((level, text))

    def add_stdout(self, line: str, stderr: bool = False) -> None:
        self.stdout_lines.append(line)
        self.add_record(
            logging.WARNING if stderr and "Traceback" in line else logging.INFO, line, "stdout"
        )

    # -- core.progress sink -------------------------------------------------
    def plan(self, steps: list[tuple[str, float]]) -> None:
        with self.lock:
            self.steps = [
                {
                    "title": t,
                    "key": t,
                    "est": float(e),
                    "status": "pending",
                    "start": None,
                    "end": None,
                    "detail": "",
                }
                for t, e in steps
            ]

    def stage(self, no: int, title: str, detail: str) -> None:
        """A stage began: close the running step and start the planned one it names.

        Planned steps that were passed over are marked skipped (cached news, a
        logged-out account step). A stage the plan does not list — a second
        sell/buy pass — is inserted where it happened."""
        now = time.monotonic()
        with self.lock:
            # Steps opened by stage_begin run beside the main sequence: they are
            # neither closed by the next stage nor a position in it.
            seq = [i for i, s in enumerate(self.steps) if not s.get("background")]
            cur = next((i for i in seq if self.steps[i]["status"] == "running"), -1)
            if cur < 0:
                done = [i for i in seq if self.steps[i]["status"] != "pending"]
                cur = done[-1] if done else -1
            else:
                self.steps[cur]["status"] = "done"
                self.steps[cur]["end"] = now
            match = next(
                (
                    i
                    for i in range(cur + 1, len(self.steps))
                    if self.steps[i]["status"] == "pending"
                    and title.startswith(self.steps[i]["key"])
                ),
                None,
            )
            if match is None:
                match = cur + 1
                self.steps.insert(
                    match,
                    {
                        "title": title,
                        "key": title,
                        "est": 0.0,
                        "status": "pending",
                        "start": None,
                        "end": None,
                        "detail": "",
                    },
                )
            else:
                for i in range(cur + 1, match):
                    if self.steps[i]["status"] == "pending":
                        self.steps[i]["status"] = "skipped"
            step = self.steps[match]
            step.update(title=title, status="running", start=now, detail=detail)
            position = f"{match + 1}/{len(self.steps)}"
            self.last_activity = now
        self.add_record(
            _OK, f"━━ {position} · {title}" + (f"  —  {detail}" if detail else ""), "stage"
        )

    def stage_result(self, title: str, message: str, warning: bool) -> None:
        with self.lock:
            for step in self.steps:
                if step["key"] == title and step["status"] == "running":
                    step.update(result=message, warning=warning, detail=message)
                    return

    def observe(self, topic, **fields):
        with self.lock:
            if topic == "backtest_result":
                self.backtest = fields["result"]
                return
            self.book.receive(topic, fields)
            if topic == "allocation" and fields.get("cash") is not None:
                self.metrics["Cash"] = review.money(fields["cash"])
            if topic == "order":
                for side, label in [("buy", "Buy fills"), ("sell", "Sell fills")]:
                    self.counters[label] = sum(
                        o.get("side") == side and o.get("state") == "filled"
                        for o in self.book.orders.values()
                    )
            self.last_activity = time.monotonic()
            if topic == "outcome" and fields.get("status") in ("BLOCKED", "CANCELLED", "FAILED"):
                for step in self.steps:
                    if step["status"] == "running" and not step.get("background"):
                        step.update(
                            status="failed" if fields["status"] == "FAILED" else "skipped",
                            end=self.last_activity,
                            detail=fields.get("reason", ""),
                        )

    def snapshot(self):
        with self.lock:
            data = self.book.snapshot(self.error, self.warnings, self.errors)
            data.update(review.timings(self.steps, self.started, self.stopped or time.monotonic()))
            data.update(
                stale=self.stale.copy(),
                metrics=self.metrics.copy(),
                problems=[review.clean(line) for _, line in self.problems],
            )
        key = review.comparable(data)
        if self.last_comparison != key:
            self.baseline = review.previous(data)
            self.last_comparison = key
        data["baseline"] = self.baseline
        if (
            self.stopped is None
            and self.error is None
            and data["outcome"] not in ("FAILED", "CANCELLED")
        ):
            data["outcome"] = "IN PROGRESS"
        return data

    def decision(self, row: dict) -> None:
        self.observe("decision", **row)
        action = row["final_action"]
        raw = row.get("raw_signal")
        label = f"{raw} → {action}" if raw and raw != action else action
        fields = [f"{row['symbol']:<6} {label}", row["record_type"]]
        if row.get("current_value_metric") is not None:
            fields.append(f"score {row['current_value_metric']:.3f}")
        if row["record_type"] == "candidate":
            fields.append(f"risk {review.risk_label(row)}")
        if row.get("sentiment_result"):
            conf = row.get("sentiment_confidence")
            pct = f" {conf:.0f}%" if conf is not None else ""
            fields.append(f"sentiment {row['sentiment_result']}{pct}")
        reason = (
            row.get("risk_check_fail_reason")
            or row.get("skip_reason")
            or row.get("primary_exit_driver")
        )
        if reason:
            fields.append(" ".join(str(reason).split()))
        self.add_record(logging.INFO, "  ·  ".join(fields), f"decision:{action}")

    def finish_stage(self, title: str) -> None:
        with self.lock:
            for step in self.steps:
                if (
                    step["key"] == title
                    and step["status"] == "running"
                    and not step.get("background")
                ):
                    step.update(status="done", end=time.monotonic())
                    break

    def stage_begin(self, title: str, detail: str) -> None:
        """A stage started BESIDE the main sequence (core.progress.background_stage):
        mark the planned step it names as running without closing the current one."""
        now = time.monotonic()
        with self.lock:
            step = next(
                (s for s in self.steps if s["status"] == "pending" and title.startswith(s["key"])),
                None,
            )
            if step is None:
                step = {"title": title, "key": title, "est": 0.0, "end": None}
                self.steps.append(step)
            step.update(title=title, status="running", start=now, detail=detail, background=True)
            self.last_activity = now
        self.add_record(
            _OK, f"━━ {title}" + (f"  —  {detail}" if detail else "") + "  (in parallel)", "stage"
        )

    def stage_end(self, title: str, failed: bool) -> None:
        """The background stage `title` finished: close that step and no other."""
        now = time.monotonic()
        with self.lock:
            for s in self.steps:
                if s.get("background") and s["status"] == "running" and s["title"] == title:
                    s["status"] = "failed" if failed else "done"
                    s["end"] = now
                    break
            self.last_activity = now

    def done(self, message: str) -> None:
        self.add_record(_OK, f"✔ {message}", "")

    def note(self, message: str) -> None:
        self.add_record(logging.DEBUG, message, "")

    def metric(self, key: str, value: str) -> None:
        with self.lock:
            self.metrics[key] = value
            self.last_activity = time.monotonic()

    def bump(self, key: str, n: int = 1) -> None:
        if self.book.command == "run" and key in ("Buys", "Sells"):
            return  # manager success lists are not broker confirmations
        with self.lock:
            self.counters[key] = self.counters.get(key, 0) + n
            self.last_activity = time.monotonic()

    def track_start(self, tid: int, label: str, total: int | None, unit: str) -> None:
        now = time.monotonic()
        with self.lock:
            if label == "News" and any(
                s["key"] == "News" and s["status"] == "done" for s in self.steps
            ):
                label = "News top-up"
            self.trackers[tid] = {
                "advanced": now,
                "label": label,
                "total": total,
                "unit": unit,
                "completed": 0,
                "note": "",
                "start": now,
            }
            self.last_activity = now

    def track_update(self, tid: int, completed: int, note: str | None) -> None:
        with self.lock:
            t = self.trackers.get(tid)
            if t is None:
                return
            if completed > t["completed"]:
                t["advanced"] = time.monotonic()
            t["completed"] = completed
            if note is not None:
                t["note"] = note
            self.last_activity = time.monotonic()

    def track_end(self, tid: int, summary: str, failed: bool) -> None:
        with self.lock:
            self.trackers.pop(tid, None)
        self.add_record(logging.ERROR if failed else _OK, ("✖ " if failed else "✔ ") + summary, "")

    def ask(self, prompt: str) -> str:
        """Block the calling pipeline thread until the user answers in the dialog."""
        event = threading.Event()
        answer: list[str] = []
        with self.lock:
            self.question = (prompt, event, answer)
        event.wait()
        with self.lock:
            self.question = None
        reply = answer[0] if answer else ""
        self.add_record(logging.INFO, f"{prompt.strip()} → {reply or '(enter)'}", "prompt")
        return reply

    def finish_stages(self) -> None:
        """The pipeline returned: close the running step; what never ran was skipped."""
        now = time.monotonic()
        with self.lock:
            self.stopped = self.stopped or now
            for s in self.steps:
                if s["status"] == "running":
                    s["status"] = "done" if self.error is None else "failed"
                    s["end"] = now
                elif s["status"] == "pending":
                    s["status"] = "skipped"


class _StateLogHandler(logging.Handler):
    """Routes log records into the dashboard's log pane instead of the terminal."""

    def __init__(self, state: RunState) -> None:
        super().__init__()
        self._state = state

    def emit(self, record: logging.LogRecord) -> None:
        try:
            message = record.getMessage()
            if record.exc_info:
                message += "\n" + logging.Formatter().formatException(record.exc_info)
            self._state.add_record(
                record.levelno,
                review.clean(message)
                if re.search(
                    r"(?i)api[_-]?key|secret|password|token=|sk-ant-|bearer |authorization:",
                    message,
                )
                else message,
                record.name.rsplit(".", 1)[-1],
                record.created,
            )
        except Exception:
            self.handleError(record)


class _StdCapture:
    """sys.stdout / sys.stderr stand-in that feeds whole lines to the dashboard."""

    encoding = "utf-8"

    def __init__(self, state: RunState, stderr: bool = False) -> None:
        self._state = state
        self._stderr = stderr
        self._buf = ""
        self._lock = threading.Lock()

    def write(self, text: str) -> int:
        with self._lock:
            self._buf += text
            *lines, self._buf = self._buf.split("\n")
        for line in lines:
            line = line.rstrip("\r")
            if line.strip():
                self._state.add_stdout(line, self._stderr)
        return len(text)

    def flush(self) -> None:
        pass

    def close_out(self) -> None:
        with self._lock:
            rest, self._buf = self._buf, ""
        if rest.strip():
            self._state.add_stdout(rest, self._stderr)

    def isatty(self) -> bool:
        return False


# ---------------------------------------------------------------------------
# Eligibility
# ---------------------------------------------------------------------------


def dashboard_enabled() -> bool:
    """True only on an interactive terminal with Textual installed and not opted out."""
    if os.environ.get("DAILY_INVESTOR_PLAIN"):
        return False
    if os.environ.get("DAILY_INVESTOR_TUI", "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    try:
        if not (sys.stdout.isatty() and sys.stdin.isatty()):
            return False
    except Exception:
        return False
    try:
        import textual  # noqa: F401
    except Exception:
        return False
    return True


# ---------------------------------------------------------------------------
# The app
# ---------------------------------------------------------------------------


def _build_app(state: RunState, fn: Callable[[], Any], title: str, subtitle: str):
    """Construct the Textual app. Imports live here so the module loads without Textual."""
    from rich.text import Text
    from textual import events
    from textual.app import App, ComposeResult
    from textual.binding import Binding
    from textual.color import Gradient
    from textual.containers import Horizontal, Vertical, VerticalScroll
    from textual.screen import ModalScreen
    from textual.widgets import (
        DataTable,
        Footer,
        Input,
        Label,
        ProgressBar,
        RichLog,
        Sparkline,
        Static,
    )

    from cli import run_views as views

    gradient = Gradient.from_colors("#7aa2f7", "#bb9af7", "#f7768e", "#ff9e64", "#9ece6a")
    spinner = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
    level_style = {
        logging.DEBUG: ("·", "dim"),
        logging.INFO: ("•", "#7aa2f7"),
        _OK: ("", "#9ece6a"),
        logging.WARNING: ("▲", "#e0af68"),
        logging.ERROR: ("✖", "bold #f7768e"),
        logging.CRITICAL: ("✖", "bold white on #f7768e"),
    }

    class TrackerRow(Vertical):
        """One active step: title, gradient bar, and a count / rate / ETA line."""

        def __init__(self, tid: int) -> None:
            super().__init__(classes="tracker")
            self.tid = tid
            self._samples: collections.deque[tuple[float, int]] = collections.deque(maxlen=200)
            self.rate = 0.0

        def compose(self) -> ComposeResult:
            yield Label("", classes="t-title")
            yield ProgressBar(show_percentage=False, show_eta=False, gradient=gradient)
            yield Label("", classes="t-detail")

        def refresh_from(self, t: dict[str, Any], now: float) -> None:
            completed, total = t["completed"], t["total"]
            self._samples.append((now, completed))
            while len(self._samples) > 2 and now - self._samples[0][0] > 30:
                self._samples.popleft()
            t0, c0 = self._samples[0]
            self.rate = (completed - c0) / (now - t0) if now - t0 > 1.0 else 0.0
            elapsed = now - t["start"]
            title = Text.assemble(
                (t["label"], "bold"), ("\u00a0\u00a0" + t["note"], "dim") if t["note"] else ""
            )
            self.query_one(".t-title", Label).update(title)
            bar = self.query_one(ProgressBar)
            if total:
                bar.update(total=total, progress=min(completed, total))
                pct = 100 * completed / total
                parts = [f"{completed:,} / {total:,} {t['unit']}".rstrip(), f"{pct:.0f}%"]
                eta = _counter_eta(t, now)
                if eta is not None:
                    parts.append(f"ETA {_clock(max(1, eta))}")
                elif completed >= total:
                    parts.append("retrying" if t["note"].startswith("retry") else "finishing")
                elif now - t["advanced"] > 60:
                    parts.append(f"no progress {_clock(now - t['advanced'])}")
                else:
                    parts.append("estimating")
                if self.rate > 0:
                    parts.append(f"{self.rate:,.1f}/s")
            else:
                bar.update(total=None)
                parts = [f"{completed:,} {t['unit']}".rstrip()] if completed else ["working"]
                if self.rate > 0:
                    parts.append(f"{self.rate:,.1f}/s")
            parts.append(f"elapsed {_clock(elapsed)}")
            self.query_one(".t-detail", Label).update("  ·  ".join(parts))

    class AskScreen(ModalScreen[str]):
        """A pipeline prompt: y/n for confirmations, Enter for acknowledgements,
        a text box for anything else (an MFA code)."""

        def __init__(self, prompt: str) -> None:
            super().__init__()
            self._prompt = prompt.strip()
            self._yes_no = "[y/n]" in prompt
            self._ack = prompt.lower().startswith("press enter")

        def compose(self) -> ComposeResult:
            with Vertical(id="ask-box"):
                yield Label(self._prompt.replace("[y/n]", "").strip(), id="ask-text")
                if self._yes_no:
                    yield Label("[b #9ece6a]y[/] yes     [b #f7768e]n[/] no", id="ask-keys")
                elif self._ack:
                    yield Label("[b]enter[/] to continue", id="ask-keys")
                else:
                    yield Input(id="ask-input")

        def on_mount(self) -> None:
            if not (self._yes_no or self._ack):
                self.query_one(Input).focus()

        def on_input_submitted(self, event: Input.Submitted) -> None:
            self.dismiss(event.value)

        def on_key(self, event: events.Key) -> None:
            if self._yes_no:
                event.stop()
                if event.key in ("y", "Y"):
                    self.dismiss("y")
                elif event.key in ("n", "N", "escape"):
                    self.dismiss("n")
            elif self._ack:
                event.stop()
                if event.key in ("enter", "escape", "space"):
                    self.dismiss("")

    class RunDashboard(App[None]):
        CSS = """
        Screen { layout: vertical; }
        #top { height: 3; padding: 0 2; content-align: left middle;
               background: $primary 18%; border-bottom: heavy $primary; }
        #overall { height: 4; padding: 0 2; border-bottom: solid $primary 40%; }
        #overall-text { height: 2; content-align: left bottom; }
        #overall-bar { width: 100%; }
        #overall-bar Bar { width: 1fr; }
        #body { height: 1fr; }
        #pipeline { width: 40; border: round $secondary; padding: 0 1; }
        #right { width: 1fr; }
        #now { height: 12; border: round $primary; padding: 0 1; }
        #idle { color: $text-muted; padding: 1 0; }
        .tracker { height: 3; }
        .dense .tracker { height: 2; }
        .dense .tracker ProgressBar { display: none; }
        .t-title, .t-detail, #spark-label { height: 1; width: 100%; text-overflow: ellipsis; }
        #freshness-status { height: 1; padding: 0 2; }
        #health { height: 1; background: #522536; color: #ffced6; padding: 0 2; text-style: bold; }
        .compact #tiles { height: 1; }
        .compact .tile { border: none; }
        .compact #top { height: 2; border: none; }
        .compact #overall { height: 3; border: none; }
        .tracker ProgressBar { width: 100%; }
        .tracker Bar { width: 1fr; }
        .t-detail { color: $text-muted; }
        #spark-box { height: 4; dock: bottom; }
        #spark-label { color: $text-muted; }
        Sparkline { height: 2; }
        #tiles { height: 3; }
        .tile { border: round $surface-lighten-2; padding: 0; width: 1fr;
                content-align: center middle; }
        #log { height: 1fr; border: round $accent; padding: 0 1; }
        #decisions, #review { display: none; height: 1fr; border: round $accent; }
        #review { padding: 0 1; }
        #allocation { display: none; height: 1; padding: 0 1; color: #9ece6a; text-overflow: ellipsis; }
        #decisions > .datatable--header { background: #283955; color: #c0caf5; text-style: bold; }
        AskScreen { align: center middle; background: $background 60%; }
        #ask-box { width: 70; height: auto; border: heavy $warning; padding: 1 2;
                   background: $surface; }
        #ask-text { text-style: bold; margin-bottom: 1; }
        """
        ENABLE_COMMAND_PALETTE = False
        BINDINGS: ClassVar[list[Any]] = [
            Binding("q", "abort", "Abort run"),
            Binding("ctrl+c", "abort", "Abort run", show=False, priority=True),
            Binding("w", "toggle_filter", "Warnings only"),
            Binding("d", "toggle_decisions", "Decisions"),
            Binding("question_mark", "view('?')", "Views"),
            Binding("l", "view('l')", "Log"),
            Binding("f", "toggle_follow", "Follow log"),
            Binding("escape", "view('auto')", "Auto", show=False),
            Binding("o", "cycle_sort", "Sort", show=False),
            *[
                Binding(k, f"view('{k}')", label, show=k == "k")
                for k, label in {**views.TABLES, **views.VIEWS}.items()
                if k not in ("d", "?")
            ],
        ]

        def __init__(self) -> None:
            super().__init__()
            self._rows: dict[int, TrackerRow] = {}
            self._last_seq = 0
            self._view = "auto"
            self._sort = 0
            self._render_key = None
            self._table_key = None
            self._warn_only = False
            self._decisions_only = False
            self._abort_presses = 0
            self._abort_at = 0.0
            self._tick = 0
            self._spark: collections.deque[float] = collections.deque([0.0] * 60, maxlen=60)
            self._spark_at = 0.0
            self._spark_tid: int | None = None
            self._asking = False
            self.worker: threading.Thread | None = None
            self.hard_exit = False

        def compose(self) -> ComposeResult:
            yield Static(id="top")
            with Vertical(id="overall"):
                yield Static(id="overall-text")
                yield ProgressBar(
                    id="overall-bar",
                    total=1000,
                    show_percentage=False,
                    show_eta=False,
                    gradient=gradient,
                )
            yield Static(id="health")
            yield Static(id="freshness-status")
            with Horizontal(id="body"):
                # The plan gets the full height so every step is always visible.
                yield VerticalScroll(Static(id="pipeline-text"), id="pipeline")
                with Vertical(id="right"):
                    with Vertical(id="now"):
                        yield VerticalScroll(
                            Static("waiting for the first step …", id="idle"), id="bars"
                        )
                        with Vertical(id="spark-box"):
                            yield Label("throughput (last 60s)", id="spark-label")
                            yield Sparkline(
                                list(self._spark), min_color="#7aa2f7", max_color="#9ece6a"
                            )
                    with Horizontal(id="tiles"):
                        for key in ("m0", "m1", "m2", "m3", "warnings", "errors"):
                            yield Static(id=f"tile-{key}", classes="tile")
                    yield Static(id="allocation")
                    yield DataTable(
                        id="decisions", cursor_type="row", zebra_stripes=True, fixed_columns=2
                    )
                    yield VerticalScroll(Static(id="review-text"), id="review")
                    yield RichLog(
                        id="log", max_lines=_MAX_RECORDS, wrap=True, markup=False, min_width=40
                    )
            yield Footer()

        def on_mount(self) -> None:
            with contextlib.suppress(Exception):
                self.theme = "tokyo-night"
            self.title = title
            self.query_one("#now", Vertical).border_title = "NOW"
            self.query_one("#log", RichLog).border_title = "LOG"
            self.query_one("#decisions", DataTable).add_columns(*views.COLUMNS)
            self.begin_capture_print(self)
            if self.worker is None:  # headless tests build the app without a thread
                self.worker = _start_worker(state, fn)
            self.set_interval(_POLL_S, self._poll)
            self._poll()

        # -- stray print() output from libraries ---------------------------
        def on_print(self, event: events.Print) -> None:
            for line in event.text.splitlines():
                if line.strip():
                    state.add_stdout(line.rstrip(), event.stderr)

        # -- render ----------------------------------------------------------
        def _poll(self) -> None:
            # A queued timer may fire after teardown starts or on the prompt
            # screen, where the dashboard widgets are not in the active DOM.
            if not self.is_running or self._asking:
                return
            now = time.monotonic()
            self._tick += 1
            with state.lock:
                stages = [dict(s) for s in state.steps]
                trackers = {k: dict(v) for k, v in state.trackers.items()}
                fresh = [r for r in state.records if r[0] > self._last_seq]
                metrics = dict(state.metrics)
                counters = dict(state.counters)
                warnings, errors = state.warnings, state.errors
                stale = "  ·  ".join(state.stale.values())
                idle = now - state.last_activity
                question = state.question
                finished = state.finished
            self.set_class(self.size.height < 30, "compact")
            self.query_one("#pipeline").display = self.size.width >= 110
            health = self.query_one("#health", Static)
            health.display = bool(stale)
            if stale:
                health.update(f"STALE INPUTS   {stale}")
            freshness = next(
                (s for s in stages if s["key"] == progress.DATA_FRESHNESS and s.get("result")), None
            )
            status = self.query_one("#freshness-status", Static)
            status.display = freshness is not None
            if freshness:
                style = "bold #e0af68" if freshness["warning"] else "#7aa2f7"
                status.update(
                    Text(f"{progress.DATA_FRESHNESS}   {freshness['result']}", style=style)
                )
            self._render_top(now, idle)
            self._render_trackers(trackers, now)
            self._render_pipeline(stages, now)
            self._render_overall(stages, trackers, now)
            self._render_tiles(metrics, counters, warnings, errors)
            self._render_log(fresh)
            try:
                self._render_review(stages, trackers)
            except Exception as exc:
                # An optional projection must never unwind the trading worker.
                self._view = "l"
                self._render_key = None
                self.query_one("#decisions").display = False
                self.query_one("#review").display = False
                self.query_one("#log").display = True
                self.notify(
                    f"View unavailable ({type(exc).__name__}); showing log", severity="warning"
                )
            if question is not None and not self._asking:
                self._ask(question)
            if finished and not self._asking:
                self.exit()

        def _render_review(self, stages, trackers):
            active = next(
                (s["key"] for s in stages if s["status"] == "running" and not s.get("background")),
                "",
            )
            view = self._view
            if view == "auto":
                view = "l"
                if state.book.command == "run":
                    if active.startswith(("Sell phase", "Buy phase")):
                        view = "d" if state.book.rows else "a"
                    elif active == "Wrap-up":
                        view = "z"
            now_panel = self.query_one("#now")
            now_panel.display = view == "l" or (bool(trackers) and self._view == "auto")
            key = (
                view,
                state.book.revision,
                self._sort,
                self.size,
                self._tick // 7 if view in ("t", "z", "h") else None,
            )
            if self._render_key == key:
                return
            changed = self._render_key is None or self._render_key[0] != view
            self._render_key = key
            table = self.query_one("#decisions", DataTable)
            info = self.query_one("#review", VerticalScroll)
            table.display = view in views.TABLES
            info.display = view in views.VIEWS
            log = self.query_one("#log", RichLog)
            log.display = view == "l"
            strip = self.query_one("#allocation", Static)
            if view == "l" and not state.book.allocation and not state.book.orders:
                strip.display = False
                return
            data = state.snapshot()
            headline = views.headline(data)
            strip.display = bool(headline)
            if headline:
                strip.update(Text(headline))
            if table.display:
                sort = views.SORTS[self._sort]
                new_key = (view, self._sort, data["evaluations"])
                if new_key != self._table_key:
                    self._table_key = new_key
                    old = table.cursor_row
                    table.clear()
                    for row_key, cells in views.table_rows(data, view, sort):
                        table.add_row(*cells, key=row_key)
                    if table.row_count:
                        table.move_cursor(
                            row=0 if changed else min(old, table.row_count - 1), animate=False
                        )
                    table.border_title = f"{views.TABLES[view]} · {table.row_count} rows · {sort} (o) · signals, not fills"
                if changed:
                    table.focus()
            elif info.display:
                self.query_one("#review-text", Static).update(views.panel(view, data))
                if changed:
                    info.scroll_home(animate=False)
                    info.focus()
            elif changed:
                log.focus()

        def action_view(self, view):
            if self._asking:
                return
            self._view = view
            reset_log = self._warn_only or self._decisions_only != (view == "d")
            self._warn_only = False
            self._decisions_only = view == "d"
            if reset_log:
                self._redraw_log()
            self._render_key = None
            self._poll()

        def action_cycle_sort(self):
            if self._asking:
                return
            self._sort = (self._sort + 1) % len(views.SORTS)
            if self._view not in views.TABLES:
                self._view = "d"
            self._poll()

        def _render_top(self, now: float, idle: float) -> None:
            alive = self.worker is not None and self.worker.is_alive()
            if self._abort_presses >= 2:
                dot, word, style = "■", "ABORTING", "bold #f7768e"
            elif not alive:
                dot, word, style = "■", "FINISHING", "bold #e0af68"
            elif idle > 300:
                dot, word, style = "●", "QUIET", "bold #f7768e"
            elif idle > 60:
                dot, word, style = "●", "QUIET", "bold #e0af68"
            else:
                dot, word, style = ("●" if self._tick % 6 < 4 else "○"), "LIVE", "bold #9ece6a"
            text = Text.assemble(
                (f"{dot} {word}", style),
                "   ",
                (title, "bold"),
                ("\u00a0\u00a0" + subtitle, "dim") if subtitle else "",
                "\n",
                ("run ", "dim"),
                (_clock(now - state.started), "bold #7aa2f7"),
                ("\u00a0\u00a0\u00a0last activity\u00a0", "dim"),
                (f"{_clock(idle)} ago", style),
                ("\u00a0\u00a0\u00a0" + time.strftime("%H:%M:%S"), "dim"),
            )
            self.query_one("#top", Static).update(text)

        def _render_pipeline(self, stages: list[dict[str, Any]], now: float) -> None:
            text = Text()
            if not stages:
                text.append("starting …", "dim")
            n = len(stages)
            for i, s in enumerate(stages, 1):
                status = s["status"]
                if status == "running":
                    marker = "∥" if s.get("background") else spinner[self._tick % len(spinner)]
                    text.append(f"{marker} ", "bold #7aa2f7")
                    text.append(f"{i:>2} {s['title']}", "bold #c0caf5")
                    text.append(f"\u00a0\u00a0{_clock(now - s['start'])}\n", "bold #7aa2f7")
                    if s["detail"]:
                        text.append(f"     {s['detail']}\n", "dim")
                elif status == "done":
                    style = "#e0af68" if s.get("warning") else "#9ece6a"
                    text.append("▲ " if s.get("warning") else "✔ ", style)
                    text.append(f"{i:>2} {s['title']}", style)
                    took = "cached" if s.get("cached") else _clock(s["end"] - s["start"])
                    text.append(f"  {took}\n", "dim")
                elif status == "failed":
                    text.append("✖ ", "bold #f7768e")
                    text.append(f"{i:>2} {s['title']}\n", "bold #f7768e")
                elif status == "skipped":
                    text.append("– ", "dim")
                    text.append(f"{i:>2} {s['title']}  skipped\n", "dim strike")
                else:
                    text.append("○ ", "dim")
                    text.append(f"{i:>2} {s['title']}", "dim")
                    text.append("\n")
            self.query_one("#pipeline-text", Static).update(text)
            panel = self.query_one("#pipeline", VerticalScroll)
            finished = sum(1 for s in stages if s["status"] in ("done", "skipped"))
            panel.border_title = f"PIPELINE  {finished}/{n}" if n else "PIPELINE"

        def _render_overall(
            self, stages: list[dict[str, Any]], trackers: dict[int, dict[str, Any]], now: float
        ) -> None:
            """Stage count measures progress; the separate ETA estimates wall time."""
            bar = self.query_one("#overall-bar", ProgressBar)
            if not stages:
                # No declared plan: fall back to the largest live bar, else just the clock.
                sized = [t for t in trackers.values() if t["total"]]
                head = Text.assemble(
                    ("RUNNING  ", "bold #bb9af7"),
                    (f"elapsed {_clock(now - state.started)}", "bold"),
                )
                if sized:
                    t = max(sized, key=lambda t: t["total"])
                    frac = min(t["completed"] / t["total"], 1.0)
                    head.append(f"\u00a0\u00a0\u00a0{t['label']}\u00a0{frac:.0%}", "#7aa2f7")
                    bar.update(total=1000, progress=int(frac * 1000))
                else:
                    bar.update(total=None)
                self.query_one("#overall-text", Static).update(head)
                return
            active = [s["key"] for s in stages if s["status"] == "running"]
            if any(t["label"] == "News top-up" for t in trackers.values()):
                active.append("News top-up")
            settled = sum(s["status"] in ("done", "skipped") for s in stages)
            # Before the data fork we cannot know whether a full scrape is needed.
            sizing = "News" in {s["key"] for s in stages} and any(
                k in active for k in ("Account", "Universe")
            )
            # Staged searches have unknown polish and conditional follow-up work.
            # Only the current DE budget has a measurable ETA.
            staged_tune = any(s["key"] == "Tune clusters" for s in stages)
            left = None if sizing or staged_tune else _remaining(stages, trackers, now)
            eta = f"≈ {_clock(max(1, left))} left" if left else "estimating"
            if any(s["status"] == "failed" for s in stages):
                eta = "stage failed"
            elif settled == len(stages):
                eta = "finished"
            text = Text.assemble(
                ("END TO END  ", "bold #bb9af7"),
                (f"{settled}/{len(stages)} stages", "bold"),
                (f"   {len(active)} active", "#7aa2f7"),
                (f"   {eta}\n", "bold"),
                ("  ·  ".join(active), "#c0caf5"),
            )
            self.query_one("#overall-text", Static).update(text)
            bar.update(total=len(stages), progress=settled)
            if not trackers:
                self.query_one("#idle", Static).update(
                    "Working without a counter" if active else "Waiting for the next stage …"
                )

        def _render_trackers(self, trackers: dict[int, dict[str, Any]], now: float) -> None:
            bars = self.query_one("#bars", VerticalScroll)
            for tid in [t for t in self._rows if t not in trackers]:
                self._rows.pop(tid).remove()
            for tid, t in trackers.items():
                row = self._rows.get(tid)
                if row is None:
                    row = self._rows[tid] = TrackerRow(tid)
                    bars.mount(row)
                    continue  # children exist from the next poll on
                if row.is_mounted and row.children:
                    row.refresh_from(t, now)
            self.query_one("#idle", Static).display = not trackers
            panel = self.query_one("#now", Vertical)
            panel.border_title = f"NOW  ·  {len(trackers)} tasks" if len(trackers) > 1 else "NOW"
            solo = next(iter(trackers)) if len(trackers) == 1 else None
            live = state.study.live() if state.study else None
            show_spark = bool(live) or (solo is not None and self.size.height >= 30)
            self.query_one("#spark-box").display = show_spark
            self.query_one("#spark-box").styles.height = 5 if live else 4
            # Keep the log readable on short terminals even with four concurrent counters.
            compact = len(trackers) >= 4 and self.size.height < 30
            panel.set_class(compact, "dense")
            row_height = 2 if compact else 3
            panel.styles.height = (
                min(14, 7 + row_height * max(1, len(trackers)))
                if live
                else 10
                if show_spark
                else min(14, 2 + row_height * max(1, len(trackers)))
            )
            if solo != self._spark_tid:
                self._spark_tid = solo
                self._spark = collections.deque([0.0] * 60, maxlen=60)
                self._spark_at = 0.0
            if live:
                label = self.query_one("#spark-label", Label)
                label.styles.height = 3

                def score(x):
                    return "—" if x is None else f"{x:+.4f}"

                title = live["name"]
                detail = _clock(live["elapsed"])
                if "budget" in live:
                    title += f"  Inc {score(live['incumbent'])}  Best {score(live['best'])}"
                    budget = f"/{live['budget']:,}" if live["phase"] == "DE" else ""
                    detail = f"{live['phase']} {live['calls']:,}{budget} calls · {detail}"
                    if live["eta"] is not None:
                        detail += f" · DE ETA {_clock(max(1, live['eta']))}"
                    detail += f" · {live['rate']:.2f} eval/s"
                counts = (
                    f"{live['sims']:,}/{live['requested']:,} sims run/requested · {live['hits']:,} hits"
                    if live["requested"]
                    else ""
                )
                label.update(Text(f"{title}\n{detail}\n{counts}"))
                self.query_one(Sparkline).data = live["values"] or []
                return
            if solo is not None and now - self._spark_at >= 1.0:
                self._spark_at = now
                t = trackers[solo]
                self.query_one("#spark-label", Label).styles.height = 1
                self.query_one("#spark-label", Label).update(
                    Text(f"{t['label']}  ·  {t['unit'] or 'items'}/s  ·  last 60s")
                )
                self._spark.append(self._rows[solo].rate)
                self.query_one(Sparkline).data = list(self._spark)

        def _render_tiles(
            self, metrics: dict[str, str], counters: dict[str, int], warnings: int, errors: int
        ) -> None:
            def tile(key: str, label: str, value: str, style: str) -> None:
                self.query_one(f"#tile-{key}", Static).update(
                    Text.assemble((label + "\u00a0", "dim"), (value, style))
                )

            # Up to four headline values in the order the command published them
            # (run: cash, regime, buys, sells), then the two problem counters.
            palette = ["bold #9ece6a", "bold #bb9af7", "bold #7aa2f7", "bold #ff9e64"]
            entries = [*metrics.items(), *((k, str(v)) for k, v in counters.items())][:4]
            for i in range(4):
                self.query_one(f"#tile-m{i}").display = i < len(entries)
                if i < len(entries):
                    tile(f"m{i}", entries[i][0].upper(), entries[i][1], palette[i])
            tile("warnings", "WARN", str(warnings), "bold #e0af68" if warnings else "dim")
            tile("errors", "ERR", str(errors), "bold #f7768e" if errors else "dim")

        def _format(self, rec: tuple[int, int, float, str, str]) -> Text:
            _seq, level, created, message, source = rec
            glyph, style = level_style.get(level, level_style[logging.INFO])
            if level > logging.ERROR:
                glyph, style = level_style[logging.CRITICAL]
            line = Text()
            line.append(time.strftime("%H:%M:%S", time.localtime(created)) + " ", "dim")
            if source.startswith("decision:"):
                action = source.partition(":")[2]
                color = {
                    "BUY": "#9ece6a",
                    "EXIT": "#f7768e",
                    "SKIP": "#e0af68",
                    "REVIEW": "#bb9af7",
                }.get(action, "#7aa2f7")
                heading, _, detail = message.partition("  ·  ")
                line.append(heading, f"bold {color}")
                line.append("  ·  " + detail)
                return line
            if glyph:
                line.append(glyph + " ", style)
            line.append(message, style if level >= _OK or level == logging.DEBUG else "")
            if source and source not in ("stage",):
                line.append(f"\u00a0\u00a0‹{source}›", "dim")
            return line

        def _render_log(self, fresh: list[tuple[int, int, float, str, str]]) -> None:
            if not fresh:
                return
            self._last_seq = fresh[-1][0]
            log = self.query_one("#log", RichLog)
            for rec in fresh:
                if self._decisions_only and not rec[4].startswith("decision:"):
                    continue
                if self._warn_only and rec[1] < logging.WARNING:
                    continue
                log.write(self._format(rec), expand=True)

        # -- prompts ---------------------------------------------------------
        def _ask(self, question: tuple[str, threading.Event, list[str]]) -> None:
            prompt, event, answer = question
            self._asking = True

            def _answered(reply: str | None) -> None:
                answer.append(reply or "")
                self._asking = False
                event.set()

            self.push_screen(AskScreen(prompt), _answered)

        # -- keys ------------------------------------------------------------
        def action_toggle_filter(self) -> None:
            self._view = "l"
            self._warn_only = not self._warn_only
            self._decisions_only = False
            self._redraw_log()

        def action_toggle_decisions(self) -> None:
            self.action_view("l" if self._view == "d" else "d")

        def _redraw_log(self) -> None:
            log = self.query_one("#log", RichLog)
            log.clear()
            with state.lock:
                records = list(state.records)
            self._render_log(records)
            log.border_title = (
                "DECISIONS · signals, not fills"
                if self._decisions_only
                else "LOG — warnings and errors only"
                if self._warn_only
                else "LOG"
            )

        def action_toggle_follow(self) -> None:
            log = self.query_one("#log", RichLog)
            log.auto_scroll = not log.auto_scroll
            if log.auto_scroll:
                log.scroll_end(animate=False)
            self.notify("Following the log" if log.auto_scroll else "Log scroll paused")

        def action_abort(self) -> None:
            now = time.monotonic()
            if now - self._abort_at > 6:
                self._abort_presses = 0
            self._abort_at = now
            self._abort_presses += 1
            if self._abort_presses == 1:
                self.notify(
                    "Press again within 6s to abort the run. Orders already sent are NOT cancelled.",
                    severity="warning",
                    timeout=6,
                )
            elif self._abort_presses == 2:
                # Same effect as Ctrl+C in line mode: KeyboardInterrupt unwinds the
                # pipeline thread through its finally blocks.
                if self.worker is not None and self.worker.ident is not None:
                    ctypes.pythonapi.PyThreadState_SetAsyncExc(
                        ctypes.c_ulong(self.worker.ident), ctypes.py_object(KeyboardInterrupt)
                    )
                with state.lock:
                    question = state.question
                if question is not None:  # unblock a thread waiting on a dialog
                    question[2].append("n")
                    question[1].set()
                self.notify(
                    "Aborting after the current network call returns. Press again to force quit.",
                    severity="error",
                    timeout=10,
                )
            else:
                self.hard_exit = True
                self.exit()

    return RunDashboard()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _print_summary(state: RunState, title: str) -> None:
    """The dashboard's screen disappears on exit — leave the outcome in the scrollback."""
    try:
        from rich.console import Console
        from rich.markup import escape
        from rich.table import Table
    except Exception:
        return
    con = Console(highlight=False)
    total = _clock((state.completed_at or time.monotonic()) - state.started)
    result = state.book.outcome(state.error, state.warnings, state.errors)
    color = (
        "green"
        if result in ("COMPLETED", "NO ELIGIBLE TRADES")
        else "yellow"
        if result == "COMPLETED WITH WARNINGS"
        else "red"
    )
    con.print()
    con.rule(
        f"[bold {color}]{escape(title)} — {result} in {total}[/]",
        align="left",
    )
    if state.stale:
        con.print("STALE INPUTS   " + "  ·  ".join(state.stale.values()), style="bold red")
    if state.steps:
        marks = {
            "done": "[green]✔[/]",
            "failed": "[bold red]✖[/]",
            "skipped": "[dim]–[/]",
            "running": "[yellow]…[/]",
            "pending": "[dim]○[/]",
        }
        table = Table(box=None, padding=(0, 2), show_header=False)
        for i, s in enumerate(state.steps, 1):
            if s["start"] is None:
                took = "skipped"
            else:
                took = _clock((s["end"] or time.monotonic()) - s["start"])
            table.add_row(
                "[yellow]▲[/]" if s.get("warning") else marks.get(s["status"], ""),
                str(i),
                escape(s["title"])
                + (
                    " (cached)" if s.get("cached") else " (parallel)" if s.get("background") else ""
                ),
                f"[dim]{took}[/]",
                f"[dim]{escape(s['detail'])}[/]",
            )
        con.print(table)
    facts = [f"{k} {v}" for k, v in state.metrics.items()]
    facts += [f"{k} {v}" for k, v in state.counters.items()]
    facts += [f"warnings {state.warnings}", f"errors {state.errors}"]
    con.print("  " + "   ·   ".join(escape(f) for f in facts))
    for level, text in list(state.problems)[-12:]:
        mark = "[bold red]✖[/]" if level >= logging.ERROR else "[yellow]▲[/]"
        con.print(f"  {mark} {escape(text.splitlines()[0][:200])}")
    con.print("  [dim]Full detail: investment_bot.log[/]")


def _start_worker(state: RunState, fn: Callable[[], Any]) -> threading.Thread:
    def _run() -> None:
        try:
            fn()
        except BaseException as exc:  # reported after the screen is restored
            state.error = exc
        finally:
            state.finish_stages()
            state.completed_at = time.monotonic()
            state.finished = True

    worker = threading.Thread(target=_run, name="pipeline", daemon=True)
    worker.start()
    return worker


def _replay(state: RunState, *, everything: bool) -> None:
    """Write captured output to the real terminal.

    everything=True  — the command finished before the dashboard opened: print the
                       whole record stream in order, as if it had never been captured.
    everything=False — after the dashboard: print only what the command print()ed
                       (its result). The log lines were already seen on screen and
                       are in investment_bot.log."""
    if not everything:
        for line in state.stdout_lines:
            print(line)
        return
    marks = {logging.WARNING: "▲ ", logging.ERROR: "✖ ", logging.CRITICAL: "✖ "}
    for _seq, level, created, text, source in list(state.records):
        if source == "stdout":
            print(text)
        elif source in ("", "stage"):
            print(text)
        else:
            clock = time.strftime("%H:%M:%S", time.localtime(created))
            print(f"{clock} {marks.get(level, '• ')}{text}  ‹{source}›")


_active_run = None


def _persist(state):
    try:
        report = state.snapshot()
        report["attention_required"] = report["outcome"] not in ("COMPLETED", "NO ELIGIBLE TRADES")
        for line in review.summary_lines(report):
            print(line)
        state.output_path = review.save(report)
        print(f"Run report: {state.output_path} (+ JSON)")
    except Exception as exc:
        print(f"Run report unavailable: {type(exc).__name__}", file=sys.stderr)


@contextlib.contextmanager
def capture_run(command, mode, cached=False):
    """Capture from login through reconciliation, including non-interactive runs."""
    global _active_run
    state = RunState()
    state.book.command = command
    state.book.mode = mode
    state.book.cached = cached
    previous = _active_run
    _active_run = state
    root = logging.getLogger()
    handler = _StateLogHandler(state)
    root.addHandler(handler)
    with progress.reporting_to(state):
        try:
            yield state
        except BaseException as exc:
            if state.error is None:
                state.error = exc
            raise
        finally:
            root.removeHandler(handler)
            _active_run = previous
            state.finish_stages()
            _persist(state)
    if state.book.outcome(state.error, state.warnings, state.errors) == "FAILED" or any(
        item["status"] == "FAILED" for item in state.book.outcomes
    ):
        # Never report setup/phase failures as success to make or schedulers.
        raise SystemExit(1)


def run_with_dashboard(
    fn: Callable[[], Any],
    *,
    title: str,
    subtitle: str = "",
    grace_s: float = 0.0,
    replay_output: bool = False,
) -> None:
    """Run `fn()` under the dashboard when the terminal allows it, else just call it.

    grace_s        — wait this long before opening the screen. A command that
                     finishes inside the window never shows a dashboard; its output
                     is printed normally. Keeps `list-presets` and `--help` instant.
    replay_output  — after the dashboard closes, print what the command print()ed.
                     For commands whose product IS their printed report (backtest,
                     tune): a full-screen app would otherwise take it away on exit.
    """
    if not dashboard_enabled():
        fn()
        return

    state = _active_run or RunState()
    command = title.removeprefix("daily-investor ")
    if (
        command
        in (
            "backtest",
            "tune",
            "auto-tune",
            "auto-tune-all",
            "stability-scan",
            "interaction-screen",
        )
        and os.name == "posix"
    ):
        # Start spawn's resource tracker while stderr is still a real descriptor.
        # Textual's capture returns -1 from fileno(), invalid for POSIX pass_fds.
        import multiprocessing as mp

        try:
            mp.get_context("spawn").Lock()
        except (OSError, ValueError, ImportError):
            pass  # The PIT loader can still use its serial fallback.
    if command in ("tune", "auto-tune", "auto-tune-all", "stability-scan"):
        from tuning.telemetry import Study

        state.study = Study(single=command == "tune")
    root = logging.getLogger()
    # Take every terminal-bound handler off the root logger for the duration; the
    # file handler stays, so investment_bot.log is written exactly as before.
    console_handlers = [h for h in root.handlers if not isinstance(h, logging.FileHandler)]
    state_handler = _StateLogHandler(state)
    for h in console_handlers:
        root.removeHandler(h)
    root.addHandler(state_handler)
    progress.set_sink(state)
    real_out, real_err = sys.stdout, sys.stderr
    cap_out, cap_err = _StdCapture(state), _StdCapture(state, stderr=True)
    sys.stdout, sys.stderr = cap_out, cap_err  # Textual layers its own capture on top

    def _restore() -> None:
        cap_out.close_out()
        cap_err.close_out()
        sys.stdout, sys.stderr = real_out, real_err
        progress.set_sink(None)
        root.removeHandler(state_handler)
        for h in console_handlers:
            root.addHandler(h)

    worker = _start_worker(state, fn)
    app = None
    try:
        deadline = time.monotonic() + max(grace_s, 0.0)
        # A prompt cannot be answered without the screen, so it ends the grace early.
        while time.monotonic() < deadline and worker.is_alive() and state.question is None:
            worker.join(0.05)
        if worker.is_alive():
            app = _build_app(state, fn, title, subtitle)
            app.worker = worker
            app.run()
    finally:
        _restore()

    if (
        (
            state.backtest is not None
            or (
                state.study is not None
                and (state.study.cases or state.study.searches or state.study.staged is not None)
            )
        )
        and not worker.is_alive()
        and state.error is None
        and dashboard_enabled()
    ):
        # We have the real TTY back. Exclude chart browsing time from the pipeline clock.
        try:
            if state.study is not None:
                from cli.tuning_chart import TuningChart

                TuningChart(state.study).run()
            else:
                from cli.backtest_chart import BacktestChart

                BacktestChart(state.backtest).run()
        except Exception as exc:
            print(f"Chart unavailable ({exc}); showing text report.", file=sys.stderr)

    if app is None:  # finished inside the grace window — behave like a plain command
        _replay(state, everything=True)
        if state.error is not None:
            raise state.error
        return

    if getattr(app, "hard_exit", False):
        state.error = KeyboardInterrupt()
        state.finish_stages()
        _print_summary(state, title)
        if _active_run is state:
            _persist(state)
        print("Force quit — the pipeline thread was abandoned mid-step.", flush=True)
        os._exit(130)
    if worker.is_alive():
        # The app closed (crash or terminal loss) while the pipeline is still going.
        # Never abandon a run: fall back to line output and let it finish.
        print("Dashboard closed — the run continues in line mode.", flush=True)
        worker.join()
    if replay_output:
        _replay(state, everything=False)
    _print_summary(state, title)
    if isinstance(state.error, KeyboardInterrupt):
        print("Run aborted by user.", flush=True)
        sys.exit(130)
    if state.error is not None:
        raise state.error
