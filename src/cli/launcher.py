"""make tui: configure a research command, preview it and launch via make."""

import os
import sys

from textual.app import App, ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import Button, Input, Select, Static

JOBS = {
    "backtest": "Backtest",
    "tune": "Tune · single objective",
    "workspace": "Auto-tune · Standard or Genetic",
    "auto-tune": "Legacy comparison · explicit window (no apply)",
    "auto-tune-all": "Staged tuning · long run",
    "stability": "Stability · scan multiple windows",
    "data-status": "Data freshness",
    "sentiment-shadow": "Sentiment comparisons",
    "fmp-plan": "FMP refresh plan",
}
SCOPES = {"overall_strategy": "Full portfolio", "active_sleeve_compounding": "Active sleeve"}
MODES = {
    "liquid_universe_full": "Liquid universe",
    "walk_forward_price_only_test": "Walk-forward · prices only",
    "current_universe_stress_test": "Stress · current universe",
}


def selector(options, name):
    return Select(
        [(label, key) for key, label in options.items()],
        value=next(iter(options)),
        allow_blank=False,
        id=name,
    )


class Launcher(App):
    ENABLE_COMMAND_PALETTE = False
    CSS = """
    Screen {align:center middle; background:#0e1523;}
    #box {width:76; max-width:100%; height:auto; max-height:100%; border: round #536786; padding:0 1; background:#121d2e;}
    #options {height:auto;}
    #heading {color:#61e6bf; text-style:bold;height:2;}
    #preview {color:#91afff; height:auto; min-height:2; margin:1 0;}
    #row, #actions {height:3;}
    #days {width: 1fr; margin-right:1;}
    #scope {width: 2fr;}
    #hint {width:1fr; content-align:left middle; height:3; color:#a2b4cd;}
    """

    def compose(self) -> ComposeResult:
        with VerticalScroll(id="box"):
            yield Static("DAILY INVESTOR   /   Research", id="heading")
            yield selector(JOBS, "job")
            with VerticalScroll(id="options"):
                yield Static("Trading days                      Scope")
                with Horizontal(id="row"):
                    yield Input("365", type="integer", id="days")
                    yield selector(SCOPES, "scope")
                yield selector(MODES, "mode")
            yield selector(
                {"sharpe": "Objective · Sharpe", "calmar": "Objective · Calmar"}, "objective"
            )
            yield selector(
                {"quick": "Quick profile", "standard": "Standard profile", "deep": "Deep profile"},
                "profile",
            )
            yield Static(id="preview", markup=False)
            with Horizontal(id="actions"):
                yield Static("Tab navigate   ·   Esc cancel", id="hint")
                yield Button("Start", variant="success", id="start")

    def command(self):
        job = self.query_one("#job", Select).value
        if job not in JOBS:
            return None
        if job == "workspace":
            return ["auto-tune"]
        if job == "auto-tune-all":
            return [job, "PROFILE=" + self.query_one("#profile", Select).value]
        if job not in ("backtest", "tune", "auto-tune"):
            return [job]
        days = self.query_one("#days", Input).value
        scope = self.query_one("#scope", Select).value
        mode = self.query_one("#mode", Select).value
        if not (
            days.isascii()
            and days.isdigit()
            and len(days) <= 5
            and int(days) > 0
            and scope in SCOPES
            and mode in MODES
        ):
            return None
        if job == "backtest":
            return [job, f"DAYS={int(days)}", f"SCOPE={scope}", f"BT_MODE={mode}"]
        flags = (
            ["TUNE_DAYS=" + str(int(days)), "OBJ=" + self.query_one("#objective", Select).value]
            if job == "tune"
            else [f"AUTO_DAYS={int(days)}", "RESEARCH_ONLY=1"]
        )
        return [job, *flags, f"SCOPE={scope}", f"MODE={mode}", "PRESET="]

    def preview(self):
        job = self.query_one("#job", Select).value
        self.query_one("#options").display = job in ("backtest", "tune", "auto-tune")
        self.query_one("#objective").display = job == "tune"
        self.query_one("#profile").display = job == "auto-tune-all"
        args = self.command()
        self.query_one("#start", Button).disabled = not args
        self.query_one("#preview", Static).update(
            "make " + " ".join(args)
            if args
            else "Enter a positive number of trading days (up to five digits)."
        )

    def on_mount(self):
        self.preview()
        self.query_one("#days").focus()

    def on_select_changed(self):
        self.preview()

    def on_input_changed(self):
        self.preview()

    def on_input_submitted(self):
        self.query_one("#start").focus()

    def on_button_pressed(self):
        if args := self.command():
            self.exit(args)

    def on_key(self, event):
        if event.key == "escape":
            self.exit()


if __name__ == "__main__":
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        sys.exit("Use make tui in a terminal, or make help for commands.")
    if args := Launcher().run():
        os.execvp("make", ["make", *args])
