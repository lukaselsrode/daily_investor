"""Read-only terminal inspection of a finished tuning run."""

from __future__ import annotations

import csv
import textwrap
from pathlib import Path

import numpy as np
from rich.text import Text
from textual.app import App
from textual.widgets import Static

from cli.backtest_chart import BLUE, DIM, GOLD, LEFT, MINT, Plot, _plot, curve
from tuning.reports import staged_lines

RED = "#ff989c"


def load_history(study):
    from util import STABILITY_PARAMS  # the config loader can rebind this after chart import

    if study.history:
        return
    roots = {Path("reports"), Path(STABILITY_PARAMS.get("output_dir") or "reports/stability")}
    try:
        files = [p for root in roots for p in root.glob("stability_summary_*.csv") if p.is_file()]
        if files:
            path = max(files, key=lambda p: p.stat().st_mtime)
            with path.open() as f:
                study.history = {row["param"]: row for row in csv.DictReader(f)}
            study.source = path.name
    except (OSError, KeyError, UnicodeError, csv.Error):
        pass  # Optional past scans never prevent viewing the current run.


def regime_rows(a, b, labels):
    """Mean next-session TWR in basis points, grouped by prior session label."""
    x, y = (np.asarray(s.ca_equity_curve, dtype=float) for s in (a, b))
    if not len(labels) or not len(x) == len(y) == len(labels):
        return
    with np.errstate(divide="ignore", invalid="ignore"):
        left, right = (np.diff(v) / v[:-1] * 10000 for v in (x, y))
    for label in ("bullish", "neutral", "defensive", "warmup"):
        mask = (np.asarray(labels[:-1]) == label) & np.isfinite(left) & np.isfinite(right)
        if mask.any():
            yield f" {label:<11} {mask.sum():>4}d   {left[mask].mean():+7.2f} → {right[mask].mean():+7.2f} bp"


def meter(x, width):
    n = round(np.clip(x, 0, 1) * width)
    return "━" * n + "│" + "·" * (width - n)


class TuningChart(App):
    CSS = "Screen {background:#0e1523; color:#e4ecff;} #plot {width:100%;height:100%;}"
    ENABLE_COMMAND_PALETTE = False

    def __init__(self, study):
        super().__init__()
        self.study = study
        load_history(study)
        self.tab = 2 if study.cases else 1
        if not study.cases and not study.searches and study.staged is not None:
            self.tab = 4
        self.index = len(study.cases) - 1
        self.search = len(study.searches) - 1
        self.drawdown = False
        self.active = bool(
            self.case and self.case.windows["Train"][0].scope == "active_sleeve_compounding"
        )
        self.window = -1
        self.reset()
        self.frame = Text()

    def reset(self):
        self.offset = 0
        self.cursor = -1
        self.span = None
        self.start = 0
        self.length = 0

    @property
    def case(self):
        return self.study.cases[self.index] if self.study.cases else None

    def compose(self):
        yield Plot(id="plot")

    def on_mount(self):
        self.redraw()

    def on_click(self, event):
        if self.tab <= 2 and self.length and self.chart_y <= event.y < self.size.height - 2:
            ratio = (event.x - LEFT) / max(1, self.size.width - LEFT - 2)
            self.cursor = self.start + round(min(1, max(0, ratio)) * (self.span - 1))
            self.redraw()

    def on_key(self, event):
        k = event.key
        if k in ("q", "escape", "enter"):
            self.exit()
            return
        if k in ("1", "2", "3", "4"):
            self.tab = int(k)
            self.reset()
        elif k == "tab":
            if self.tab == 1 and self.study.searches:
                self.search = (self.search + 1) % len(self.study.searches)
            elif self.case and self.tab == 2:
                self.window = (self.window + 1) % len(self.case.windows)
            self.reset()
        elif k in ("left_square_bracket", "right_square_bracket") and self.case:
            self.index = (self.index + (1 if k == "right_square_bracket" else -1)) % len(
                self.study.cases
            )
            self.window = -1
            self.reset()
        elif k == "d":
            self.drawdown = not self.drawdown
        elif k == "a":
            self.active = not self.active
        elif self.tab <= 2 and self.length and k in ("plus", "minus", "equals_sign", "0"):
            target = self.length if k == "0" else self.span * 2 if k == "minus" else self.span // 2
            self.span = min(self.length, max(5, target))
            self.start = max(0, min(self.cursor - self.span // 2, self.length - self.span))
        elif k in ("left", "right", "up", "down", "home", "end", "pageup", "pagedown"):
            jump = max(1, self.size.height - 10)
            delta = {
                "left": -1,
                "right": 1,
                "up": -1,
                "down": 1,
                "home": -(10**9),
                "end": 10**9,
                "pageup": -jump,
                "pagedown": jump,
            }[k]
            if self.tab <= 2 and self.length:
                self.cursor = max(0, min(self.length - 1, self.cursor + delta))
                self.start = max(self.cursor - self.span + 1, min(self.start, self.cursor))
            else:
                self.offset = max(0, self.offset + delta)
        else:
            return
        event.prevent_default()
        self.redraw()

    def graph(self, rows, x, y, dates=(), percent=True):
        self.length = 0
        if (
            x is None
            or not len(x)
            or not np.isfinite(x).all()
            or (y is not None and len(x) != len(y))
        ):
            rows.append(Text(" No aligned observations", GOLD))
            return
        self.length = len(x)
        self.span = min(self.span or len(x), len(x))
        self.cursor = len(x) - 1 if self.cursor < 0 else min(self.cursor, len(x) - 1)
        i = self.cursor
        label = (
            str(dates[i])[:10] if len(dates) > i else ("Day " if percent else "Eval ") + str(i + 1)
        )
        fmt = "+.2%" if percent else "+.5f"
        line = Text(" " + label + "    ")
        series = (
            "Retained " if percent and self.case.name == "Incumbent retained" else "Challenger "
        )
        line.append((series if percent else "Best ") + format(x[i], fmt), MINT)
        if y is not None:
            line.append("    Incumbent " + format(y[i], fmt), BLUE)
            line.append("    Δ " + format(x[i] - y[i], fmt), GOLD)
        rows.append(line)
        self.chart_y = len(rows)
        cols = self.size.width - LEFT - 1
        view = slice(self.start, self.start + self.span)
        cursor = round((i - self.start) * (cols - 1) / max(1, self.span - 1))
        rows.extend(
            _plot(
                x[view],
                None if y is None else y[view],
                cols,
                self.size.height - len(rows) - 2,
                cursor,
                percent=percent,
            )
        )
        rows.append(
            Text(
                f" {self.start + 1} – {self.start + self.span} of {len(x)}    ← → inspect   +/- zoom   0 reset",
                DIM,
            )
        )

    def optimization(self, rows):
        if not self.study.searches:
            rows.append(Text(" No optimizer evaluations recorded.", GOLD))
            return
        s = self.study.searches[self.search]
        rows.append(
            Text(
                f" {self.search + 1}/{len(self.study.searches)}  {s.name}   ·   Tab next search",
                GOLD,
            )
        )
        rows.append(
            Text(
                f" {len(s.scores):,} evaluations incl. polish  ·  {s.rate:.2f} eval/s  ·  {s.elapsed:.1f}s  ·  higher is better",
                DIM,
            )
        )
        if s.polish is not None and s.de.requested:
            for phase, budget in ((s.de, f"/{s.budget:,}"), (s.polish, "")):
                rows.append(
                    Text(
                        f" {phase.name} {phase.calls:,}{budget} · {phase.elapsed:.2f}s · "
                        f"{phase.sims:,}/{phase.requested:,} sims run/requested · {phase.hits:,} hits",
                        DIM,
                    )
                )
        x = np.asarray(s.scores)
        y = (
            np.full(len(x), s.incumbent)
            if s.incumbent is not None and np.isfinite(s.incumbent)
            else None
        )
        self.graph(rows, x, y, percent=False)

    def comparison(self, rows):
        title, (a, b, dates, _) = list(self.case.windows.items())[self.window]
        available = all(getattr(s, "active_equity_curve", None) is not None for s in (a, b))
        active = self.active and available
        scope = "Active" if active else "Portfolio"
        rows.append(
            Text(
                f" {title}   {scope}   "
                + ("Drawdown" if self.drawdown else "Return · TWR")
                + "   Tab window   d toggle"
                + ("   a scope" if available else ""),
                GOLD,
            )
        )
        rows.append(
            Text(
                "              Return   Sharpe   Calmar  "
                + ("Port.turn  Port.cost" if active else "Turnover  Friction"),
                DIM,
            )
        )

        def metric(s, key, fmt):
            v = getattr(s, ("active_" if active else "") + key, None)
            return format(v, fmt) if v is not None else "—"

        name = "Retained" if self.case.name == "Incumbent retained" else "Challenger"
        for label, s, color in [("Incumbent", a, BLUE), (name, b, MINT)]:
            rows.append(
                Text(
                    f" {label:<11}{metric(s, 'total_return', '+.2%'):>8}{metric(s, 'sharpe', '+.2f'):>9}{metric(s, 'calmar', '+.2f'):>9}{s.turnover_estimate:>9.2%}  ${s.friction_cost:>7.2f}",
                    color,
                )
            )
        x, y = (
            curve(s.active_equity_curve if active else s.ca_equity_curve, self.drawdown)
            for s in (b, a)
        )
        if y is None:
            x = None
        self.graph(rows, x, y, dates)

    def parameters(self, rows):
        from tuning.constants import BOUNDS, PARAM_NAMES

        c = self.case
        items = []
        for name, (low, high), a, b in zip(PARAM_NAMES, BOUNDS, c.base, c.proposed):
            size = max(high - low, 1e-9)
            if np.isfinite([a, b]).all():
                items.append((abs(b - a) / size, name, a, b, (a - low) / size, (b - low) / size))
        items.sort(key=lambda x: -x[0])
        if not items:
            return
        self.offset = min(self.offset, len(items) - 1)
        _, key, a, b, _, _ = items[self.offset]
        rows.append(Text(f" {key}   {a:.6g} → {b:.6g}", GOLD))
        hist = self.study.history.get(key)
        if hist:
            rows.append(
                Text(
                    f" Stability: {hist.get('stability')}  CV {hist.get('cv')}  mean {hist.get('mean')}  SD {hist.get('stddev')}"
                )
            )
            rows.append(Text(" " + self.study.source, DIM))
        else:
            rows.append(Text(" Stability: no saved scan for this parameter · make stability", DIM))
        rows.append(
            Text.assemble(
                (" Parameter                     ", DIM),
                ("Current", BLUE),
                (" → Proposed   ", MINT),
                ("◆ ≥10% of range", GOLD),
            )
        )
        h = self.size.height - len(rows) - 1
        start = max(0, min(len(items) - h, self.offset - h // 2))
        w = max(4, (self.size.width - 53) // 2)
        for i, (move, name, a, b, left, right) in enumerate(items[start : start + h], start):
            line = Text(
                ("›" if i == self.offset else " ")
                + ("◆ " if move >= 0.1 else "  ")
                + f"{name[:25]:25} ",
                GOLD if move >= 0.1 else DIM,
            )
            line.append(f"{a:7.3g} " + meter(left, w), BLUE)
            line.append(f" → {b:7.3g} " + meter(right, w), MINT)
            if i == self.offset:
                line.stylize("on #283955")
            rows.append(line)

    def _comparison_info(self, info):
        c = self.case
        for title, (a, b, _, labels) in reversed(c.windows.items()):
            info.append(
                Text(
                    f" {title} portfolio   {a.total_return:+.2%} → {b.total_return:+.2%}   Δ {(b.total_return - a.total_return) * 100:+.2f} pp",
                    BLUE,
                )
            )
            info.extend(Text(x) for x in regime_rows(a, b, labels))
        info.append(Text(" Prior regime → mean next-day return · warmup ≠ bullish evidence", DIM))
        d = np.array(list(self.study.pairs.values())) * 100
        if len(d):
            info.append(
                Text(
                    f" {self.study.pair_label} · {(d > 0).sum()}/{len(d)} wins · median {np.median(d):+.2f} pp",
                    GOLD,
                )
            )
            info.append(Text(" Portfolio Δ excess · unique spans may overlap", DIM))
            freq, bins = np.histogram(d, bins=min(7, len(d)))
            for n, lo, hi in zip(freq, bins, bins[1:]):
                info.append(
                    Text(
                        f" {lo:+7.2f}…{hi:+7.2f} pp  {n:3}  " + "━" * round(24 * n / max(freq)),
                        MINT if lo >= 0 else RED if hi <= 0 else GOLD,
                    )
                )
        else:
            info.append(Text(" No paired windows recorded · not a zero or a win.", DIM))
        for why in c.reasons:
            info.extend(Text(" " + s, GOLD) for s in textwrap.wrap(why, self.size.width - 3))
        if len(self.study.cases) > 1:
            info.extend(Text(f" {case.name}: {case.verdict}") for case in self.study.cases)
        if not c.reasons:
            info.append(Text(" No explanation returned by the gate.", DIM))

    def reliability(self, rows):
        info = []
        if self.study.staged is not None:
            for line in staged_lines(self.study.staged, compact=True):
                color = BLUE if line.startswith("  ") else GOLD
                info.extend(Text(" " + s, color) for s in textwrap.wrap(line, self.size.width - 1))
        if self.case:
            self._comparison_info(info)
        else:
            info.append(Text(" INCONCLUSIVE · no completed comparison", GOLD))
        height = self.size.height - len(rows) - 1
        if len(info) > height:
            height -= 1
            rows.append(
                Text(
                    f" ↑ ↓ scroll · {min(self.offset, len(info) - height) + 1}–{min(self.offset + height, len(info))} of {len(info)}",
                    DIM,
                )
            )
        self.offset = min(self.offset, max(0, len(info) - height))
        rows.extend(info[self.offset : self.offset + height])

    def redraw(self):
        if not self.is_running:
            return
        plot = self.query_one("#plot", Static)
        w, h = self.size
        if w < 64 or h < 15:
            plot.update("Resize to 64 × 15 or larger · q close")
            return
        tabs = Text()
        for i, name in enumerate(["Search", "Compare", "Parameters", "Reliability"], 1):
            tabs.append(f" {i} {name}  ", "bold " + MINT if self.tab == i else DIM)
        rows = [tabs]
        if self.case:
            c = self.case
            rows.append(
                Text.assemble(
                    (
                        f" {c.verdict}  ",
                        {"PASS": MINT, "REJECT": RED, "INCONCLUSIVE": GOLD}[c.verdict],
                    ),
                    (c.name, "bold"),
                    (" · research only", DIM),
                    ("   " + (c.reasons[0] if c.reasons else ""), DIM),
                )
            )
        if self.tab == 1:
            self.optimization(rows)
        elif self.tab == 4:
            self.reliability(rows)
        elif not self.case:
            rows.append(Text(" INCONCLUSIVE · no completed comparison", GOLD))
        elif self.tab == 2:
            self.comparison(rows)
        else:
            self.parameters(rows)
        rows.append(
            Text(
                " 1–4 views   ↑ ↓ navigate   "
                + ("[ ] horizon   " if len(self.study.cases) > 1 else "")
                + "q close",
                BLUE,
            )
        )
        for line in rows:
            line.truncate(w, overflow="ellipsis")
        self.frame = Text("\n").join(rows)
        plot.update(self.frame)
