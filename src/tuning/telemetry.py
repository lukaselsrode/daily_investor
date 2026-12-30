"""Optional in-memory views of CLI tuning. Never used for selection or apply."""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from core import progress

if TYPE_CHECKING:
    from .staged_tune import StagedTuneResult


def current():
    return getattr(progress.observation_scope(), "study", None)


@contextmanager
def diagnostic():
    """A missing display-only baseline should never invalidate the underlying run."""
    try:
        yield
    except Exception as exc:
        logging.getLogger(__name__).warning("Tuning comparison unavailable: %s", exc)


@dataclass
class Search:
    name: str
    incumbent: float | None
    budget: int
    started: float = field(default_factory=time.monotonic)
    scores: list[float] = field(default_factory=list)
    done: bool = False
    elapsed: float = 0.0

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
    search = Search(name, incumbent, max(5, popsize * max(1, free)) * (maxiter + 1))
    study.searches.append(search)

    def observe(x):
        loss = fn(x)
        best = search.scores[-1] if search.scores else -np.inf
        search.scores.append(max(best, -float(loss)) if np.isfinite(loss) else best)
        return loss

    try:
        yield observe
    finally:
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
    cases: list[Case] = field(default_factory=list)
    pairs: dict = field(default_factory=dict)
    pair_label: str = "Random windows"
    history: dict = field(default_factory=dict)
    source: str = ""
    anchor: float | None = None
    staged: StagedTuneResult | None = None

    def live(self):
        # Only the worker appends; copy the visible tail for one consistent frame.
        if not self.searches or (s := self.searches[-1]).done:
            return None
        n = len(s.scores)
        eta = (time.monotonic() - s.started) * (s.budget - n) / n if 0 < n < s.budget else None
        return dict(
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
        old = run_backtest_report(
            data,
            base,
            slice(0, n),
            val,
            scope=report.train_result.scope,
            oc_enabled_override=oc_enabled_override,
        )
        self.compare(name, base, proposed, data, old, report, passed, reasons, note=note)
