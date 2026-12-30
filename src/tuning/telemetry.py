"""Optional in-memory views of CLI tuning. Never used for selection or apply."""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from backtesting.search_workspace import SimulationCounts, count_simulations
from core import progress

from .profiles import de_budget

if TYPE_CHECKING:
    from .staged_tune import StagedTuneResult

_recording: ContextVar[Study | None] = ContextVar("tune_study", default=None)


def current():
    return _recording.get() or getattr(progress.observation_scope(), "study", None)


@contextmanager
def diagnostic():
    """A missing display-only baseline should never invalidate the underlying run."""
    try:
        yield
    except Exception as exc:
        logging.getLogger(__name__).warning("Tuning comparison unavailable: %s", exc)


@dataclass
class Phase(SimulationCounts):
    name: str
    search: str = ""
    started: float = field(default_factory=lambda: time.monotonic())
    calls: int = 0
    elapsed: float = 0.0
    done: bool = False

    def finish(self):
        self.elapsed = time.monotonic() - self.started
        self.done = True


def measure(name, fn, *args, **kwargs):
    """Observe a non-optimizer scan/report, including partially failed work."""
    study = current()
    if study is None:
        return fn(*args, **kwargs)
    phase = Phase(name)
    study.phases.append(phase)
    try:
        with count_simulations(phase):
            return fn(*args, **kwargs)
    finally:
        phase.finish()


@dataclass
class Search:
    name: str
    incumbent: float | None
    budget: int
    de: Phase = field(default_factory=lambda: Phase("DE"))
    polish: Phase | None = None
    advanced: float = 0.0
    scores: list[float] = field(default_factory=list)
    done: bool = False
    elapsed: float = 0.0

    @property
    def started(self):
        return self.de.started

    @property
    def rate(self):
        seconds = self.elapsed if self.done else time.monotonic() - self.started
        return len(self.scores) / seconds if seconds > 0 else 0.0


@contextmanager
def track_search(fn, name, incumbent, bounds, maxiter, popsize):
    """Observe actual serial evaluations, including initialization and polishing."""
    study = current()
    if study is None:
        yield fn
        return
    free = sum(a != b for a, b in bounds)
    search = Search(name, incumbent, de_budget(maxiter, popsize, free))
    search.de.search = name
    study.searches.append(search)
    study.phases.append(search.de)

    def observe(x):
        # With zero generations SciPy goes straight from initialization to
        # polish and never invokes the generation callback.
        if search.polish is None and search.de.calls == search.budget:
            study.start_polish()
        phase = search.polish or search.de
        phase.calls += 1
        with count_simulations(phase):
            loss = fn(x)
        best = search.scores[-1] if search.scores else -np.inf
        search.scores.append(max(best, -float(loss)) if np.isfinite(loss) else best)
        search.advanced = time.monotonic()
        return loss

    try:
        yield observe
    finally:
        (search.polish or search.de).finish()
        search.elapsed = time.monotonic() - search.started
        search.done = True


def matched(new, old):
    """Compare portfolio excess on identical date spans only, not list position."""

    def index(rows):
        return {
            (w.start_day, w.end_day): w.excess_return for w in rows if np.isfinite(w.excess_return)
        }

    a, b = index(new), index(old)
    return {k: a[k] - b[k] for k in sorted(a.keys() & b.keys())}


@dataclass
class Case:
    name: str
    base: np.ndarray
    proposed: np.ndarray
    windows: dict
    verdict: str
    reasons: list[str]


@dataclass
class Study:
    single: bool = False
    searches: list[Search] = field(default_factory=list)
    phases: list[Phase] = field(default_factory=list)
    cases: list[Case] = field(default_factory=list)
    pairs: dict = field(default_factory=dict)
    pair_label: str = "Random windows"
    history: dict = field(default_factory=dict)
    source: str = ""
    anchor: float | None = None
    staged: StagedTuneResult | None = None

    def run(self, fn, *args, **kwargs):
        """Collect the same work in plain CLI mode, without installing a TUI sink."""
        token = _recording.set(self)
        try:
            return fn(*args, **kwargs)
        finally:
            _recording.reset(token)

    def start_polish(self):
        search = self.searches[-1]
        if search.polish is None:
            search.de.finish()
            search.polish = Phase("polish", search.name)
            self.phases.append(search.polish)

    def live(self):
        # Only the worker appends; copy the visible tail for one consistent frame.
        if not self.phases or (phase := self.phases[-1]).done:
            return None
        now = time.monotonic()
        work = dict(
            phase=phase.name,
            calls=phase.calls,
            elapsed=now - phase.started,
            sims=phase.sims,
            requested=phase.requested,
            hits=phase.hits,
        )
        if not self.searches or (s := self.searches[-1]).done:
            return dict(**work, name=phase.name, eta=None, values=[])
        n = len(s.scores)
        eta = None
        if phase is s.de and 0 < n < s.budget and now - s.advanced <= 60:
            eta = (s.advanced - s.started) * (s.budget - n) / n
        return dict(
            **work,
            name=s.name,
            incumbent=s.incumbent,
            best=s.scores[n - 1] if n else None,
            values=[v for v in s.scores[max(0, n - 120) : n] if np.isfinite(v)],
            count=n,
            rate=s.rate,
            budget=s.budget,
            eta=eta,
        )

    def compare(self, name, base, proposed, data, old, new, passed, reasons, *, note=""):
        from backtesting.regime_scope import regime_labels

        labels = getattr(data, "regime_labels_daily", None)
        if hasattr(data, "prices"):
            labels = regime_labels(data)
            # No valid lagged trend until the initial MA warmup has elapsed.
            labels = labels.copy()
            labels[:200] = "warmup"
        dates = getattr(data, "dates", None)
        windows = {}
        start = 0
        for title, a, b in [
            ("Train", old.train_result, new.train_result),
            ("Validation", old.validation_result, new.validation_result),
        ]:
            if a is None or b is None:
                continue
            span = slice(start, start + len(a.ca_equity_curve))
            windows[title] = (
                a,
                b,
                dates[span] if dates is not None else (),
                labels[span] if labels is not None else (),
            )
            start = span.stop
        why = list(reasons)
        if "Train" not in windows:
            return
        if "Validation" in windows:
            a, b, *_ = windows["Validation"]
            if not (
                len(a.ca_equity_curve) == len(b.ca_equity_curve) > 1
                and np.isfinite([a.total_return, b.total_return]).all()
                and np.isfinite(a.ca_equity_curve).all()
                and np.isfinite(b.ca_equity_curve).all()
            ):
                passed = None
                why.insert(0, "Missing or misaligned validation series.")
        if "Validation" not in windows or passed is None:
            verdict = "INCONCLUSIVE"
            if "Validation" not in windows:
                why.append("No held-out comparison. In-sample fit only.")
        elif not passed:
            verdict = "REJECT"
        elif np.array_equal(base, proposed):
            verdict = "INCONCLUSIVE"
            why.append("No change from incumbent.")
        else:
            verdict = "PASS"
            why.append("Configured checks passed.")
        if note:
            why.append(note)
        self.cases.append(Case(name, base.copy(), proposed.copy(), windows, verdict, why))

    def report(
        self, data, proposed, report, name, passed, reasons, *, oc_enabled_override=None, note=""
    ):
        """Match a scan's existing challenger to the same simulator and split."""
        from backtesting.simulator import run_backtest_report

        from .constants import _current_params

        base = _current_params()
        n = report.n_days
        val = slice(n, len(data.prices)) if report.validation_result is not None else None
        if oc_enabled_override is None:
            oc_enabled_override = getattr(report, "oc_enabled_override", None)
        old = measure(
            "display baseline",
            run_backtest_report,
            data,
            base,
            slice(0, n),
            val,
            scope=report.train_result.scope,
            oc_enabled_override=oc_enabled_override,
        )
        self.compare(name, base, proposed, data, old, report, passed, reasons, note=note)
