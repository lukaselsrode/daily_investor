"""Terminal explorer for completed backtests. Only the interactive CLI imports it."""

from __future__ import annotations

import numpy as np
from rich.text import Text
from textual.app import App, ComposeResult
from textual.widgets import Static

MINT = "#61e6bf"
BLUE = "#91afff"
DIM = "#91a3ba"
GOLD = "#f3cd86"
LEFT = 10


def curve(values, drawdown):
    """Transform the full adjusted path *before* zooming, retaining prior peaks."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all() or x[0] <= 0:
        return None
    return x / (np.maximum.accumulate(x) if drawdown else x[0]) - 1


def _ink(values, cols, rows, lo, hi):
    # Braille cells: two columns and four rows per character. Join ALL observations,
    # even if several sessions share a pixel, so sharp troughs aren't sampled away.
    pixels = [[0] * cols for _ in range(rows)]
    dots = ((1, 2, 4, 64), (8, 16, 32, 128))
    if values is None:
        return pixels
    last_x, last_y = 0, None
    for i, v in enumerate(values):
        x = round(i * (cols * 2 - 1) / max(1, len(values) - 1))
        y = round((hi - v) / (hi - lo) * (rows * 4 - 1))
        if last_y is None:
            last_y = y
        steps = max(1, x - last_x, abs(y - last_y))
        for k in range(steps + 1):
            px = last_x + round((x - last_x) * k / steps)
            py = last_y + round((y - last_y) * k / steps)
            pixels[py // 4][px // 2] |= dots[px % 2][py % 4]
        last_x, last_y = x, y
    return pixels


def _plot(primary, reference, cols, rows, cursor, *, percent=True):
    series = [x for x in (primary, reference) if x is not None]
    lo = min(0.0, *(float(x.min()) for x in series))
    hi = max(0.0, *(float(x.max()) for x in series))
    if not percent:
        lo = min(float(x.min()) for x in series)
        hi = max(float(x.max()) for x in series)
    if lo == hi:
        lo, hi = lo - 0.01, hi + 0.01
    a, b = (_ink(s, cols, rows, lo, hi) for s in (primary, reference))
    zero = round(hi / (hi - lo) * (rows - 1))
    for y in range(rows):
        tick = y in (0, rows - 1, rows // 2)
        value = hi - (hi - lo) * y / (rows - 1)
        label = format(value, ".1%" if percent else ".4g") if tick else ""
        line = Text(f"{label:>8} │", style=DIM)
        for x, (left, right) in enumerate(zip(a[y], b[y])):
            color = "#e8edff" if left and right else MINT if left else BLUE if right else "#34455d"
            char = (
                chr(0x2800 | left | right)
                if left or right
                else "┄"
                if y == zero
                else "·"
                if tick and x % 4 == 0
                else " "
            )
            line.append(char, color + (" on #475476" if x == cursor else ""))
        yield line


class Plot(Static):
    def on_resize(self):
        self.app.redraw()


class BacktestChart(App):
    CSS = "Screen {background: #0e1523; color: #e4ecff;} #plot {width:100%; height:100%;}"
    ENABLE_COMMAND_PALETTE = False

    def __init__(self, result):
        super().__init__()
        self.result = result
        r = result.report
        self.windows = [("Train", r.train_result, 0)]
        if r.validation_result is not None:
            self.windows.append(("Validation", r.validation_result, r.n_days))
        self.which = len(self.windows) - 1
        self.active = r.train_result.scope == "active_sleeve_compounding" and all(
            s.active_equity_curve is not None for _, s, _ in self.windows
        )
        self.can_switch = self.active
        self.drawdown = False
        self.frame = Text()
        self.reset_window()

    def reset_window(self):
        self.count = len(self.windows[self.which][1].ca_equity_curve)
        self.span = self.count
        self.cursor = self.count - 1
        self.start = 0

    def compose(self) -> ComposeResult:
        yield Plot(id="plot")

    def on_mount(self):
        self.redraw()

    def on_key(self, event):
        key = event.key
        if key in ("q", "escape", "enter"):
            self.exit()
            return
        if key == "tab":
            self.which = (self.which + 1) % len(self.windows)
            self.reset_window()
        elif key == "a" and self.can_switch:
            self.active = not self.active
        elif key == "d":
            self.drawdown = not self.drawdown
        elif key in ("plus", "equals_sign", "minus", "0"):
            target = (
                self.count if key == "0" else self.span * 2 if key == "minus" else self.span // 2
            )
            self.span = min(self.count, max(5, target))
            self.start = max(0, min(self.cursor - self.span // 2, self.count - self.span))
        elif key in ("left", "right", "home", "end", "pageup", "pagedown"):
            jump = max(1, self.span // 10)
            move = {
                "left": -1,
                "right": 1,
                "home": -self.count,
                "end": self.count,
                "pageup": -jump,
                "pagedown": jump,
            }
            self.cursor = min(self.count - 1, max(0, self.cursor + move[key]))
            self.start = max(self.cursor - self.span + 1, min(self.start, self.cursor))
        else:
            return
        event.prevent_default()
        self.redraw()

    def on_click(self, event):
        if self.size.width >= 50 and 4 <= event.y < self.size.height - 3:
            fraction = (event.x - LEFT) / max(1, self.size.width - LEFT - 2)
            self.cursor = self.start + round(min(1, max(0, fraction)) * (self.span - 1))
            self.redraw()

    def redraw(self):
        w, h = self.size
        plot = self.query_one("#plot", Static)
        if w < 50 or h < 14:
            plot.update("Resize to 50 × 14 or larger · q close")
            return
        label, sim, offset = self.windows[self.which]
        path = curve(sim.active_equity_curve if self.active else sim.ca_equity_curve, self.drawdown)
        if path is None:
            plot.update("No valid adjusted series · Tab switch window · q close")
            return
        bench = curve(sim.benchmark_ca_equity, self.drawdown)
        if bench is not None and len(bench) != len(path):
            bench = None
        name = "Active sleeve" if self.active else "Portfolio"
        metric = "Drawdown" if self.drawdown else "Return · TWR"

        def date(i):
            dates = self.result.dates
            return str(dates[offset + i])[:10] if len(dates) > offset + i else f"Day {i + 1}"

        def summary(window):
            title, s, _ = window
            ret = s.active_total_return if self.active else s.total_return
            return f"{title} {ret:+.2%}" if ret is not None else f"{title} —"

        lines = [
            Text.assemble(
                (" BACKTEST   ", "bold " + BLUE),
                ("     ".join(map(summary, self.windows)), "bold"),
                (
                    f"   ·   {self.result.n_days} days   ·   {self.result.report.n_symbols:,} stocks",
                    DIM,
                ),
            )
        ]
        dd = sim.active_max_drawdown if self.active else sim.max_drawdown
        sharpe = sim.active_sharpe if self.active else sim.sharpe
        lines.append(
            Text.assemble(
                (f" {label}  /  {metric}", "bold " + GOLD),
                (
                    f"    Max DD {dd:.2%}   Sharpe {sharpe:.2f}   {sim.trades_made} opens · {sim.repeat_buy_count} adds",
                    DIM,
                ),
            )
        )
        lines.append(Text(" " + self.result.report.lookahead_bias_level, style=DIM))
        i = self.cursor
        info = Text.assemble((f" {date(i)}  ", "bold"), (f"● {name} {path[i]:+.2%}  ", MINT))
        if bench is not None:
            info.append(f"● {self.result.benchmark} {bench[i]:+.2%}", BLUE)
            info.append(f"   Δ {(path[i] - bench[i]) * 100:+.2f} pp", GOLD)
        else:
            info.append("Benchmark unavailable", DIM)
        lines.append(info)
        cols = w - LEFT - 1
        view = slice(self.start, self.start + self.span)
        x = round((i - self.start) * (cols - 1) / max(1, self.span - 1))
        lines.extend(_plot(path[view], None if bench is None else bench[view], cols, h - 7, x))
        a, b = date(self.start), date(self.start + self.span - 1)
        lines.append(
            Text(
                " " * LEFT + a + f"{self.span} sessions".center(cols - len(a) - len(b)) + b,
                style=DIM,
            )
        )
        lines.append(Text(" ← → scrub   +/- zoom   0 reset   Home/End   q close", style=BLUE))
        lines.append(
            Text(
                " d return/drawdown"
                + ("   Tab window" if len(self.windows) > 1 else "")
                + ("   a sleeve/portfolio" if self.can_switch else ""),
                style=DIM,
            )
        )
        for line in lines:
            line.truncate(w, overflow="ellipsis")
        self.frame = Text("\n").join(lines)
        plot.update(self.frame)
