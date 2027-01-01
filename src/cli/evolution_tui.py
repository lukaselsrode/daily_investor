"""Keyboard entry point for offline evolution research. All actions use the CLI service."""

from __future__ import annotations

import asyncio
import os
import sys
from functools import partial

from textual import work
from textual.app import App

from cli import evo_ui
from cli.evo_ui import Page, Row, defaults, pretty, show
from cli.evo_wizard import Wizard, preset_choices


def history_choices(history):
    return [(row["id"], f"{row['id']}  ·  {row['status']}", pretty(row)) for row in history]


class Home(Page):
    keys = "↑↓ Enter Select   Tab Panel   / Filter   R Refresh   ? Help   Q Exit"
    help_text = Page.help_text + (
        "\n\n1–9 jump directly to a menu action. Quick opens an editable preset. "
        "Training runs independently: attaching or closing this terminal does not stop it."
    )

    def __init__(self):
        super().__init__(
            "EVOLUTION     /     Training workspace",
            subtitle="Retrospective research  ·  No promotion or trading",
        )
        self.info = {}
        items = [
            (
                "New Training Campaign",
                self.new,
                "Choose a starting profile, then edit every supported setting.",
            ),
            (
                "Quick Genetic Search",
                self.quick,
                "Start with the Quick profile. Review cost before launch.",
            ),
            (
                "Load Training Preset",
                self.presets,
                "Restore saved settings or choose a built-in profile.",
            ),
            (
                "Population and Founder Management",
                self.founders,
                "Build generation zero with YAML, archived strategies, variants and exploration.",
            ),
            (
                "Genetic Archive",
                self.browse,
                "Inspect ancestry and add selected genomes to a new campaign.",
            ),
            (
                "Resume Campaign",
                partial(self.history, "resume"),
                "Resume a checkpoint in a detached worker. Requires confirmation.",
            ),
            (
                "Attach to Running Campaign",
                partial(self.history, "attach"),
                "Read-only dashboard. Never starts workers.",
            ),
            (
                "Historical Campaigns",
                partial(self.history, "history"),
                "Inspect, clone or replay a campaign.",
            ),
            (
                "Evolution Replay",
                partial(self.history, "replay"),
                "Create an offline replay and view its location.",
            ),
            (
                "Compare Configurations",
                self.compare,
                "Compare archived IDs, or choose records in the archive.",
            ),
            (
                "Parameter Interaction Analysis",
                self.interactions,
                "Plan at zero cost first. Bounded measurement is a separate action.",
            ),
            (
                "Validation and Robustness",
                partial(self.history, "validation"),
                "Review evidence limits. Training is not validation.",
            ),
            (
                "Legacy Optimization",
                self.legacy,
                "Show the separate research-only command. No shell execution.",
            ),
            ("Settings", self.settings, "Workspace, storage, import and display."),
            ("Exit", self.back, "Detached workers continue."),
        ]
        self.rows = [
            Row(f"{i:2}  {label}", action, hint) for i, (label, action, hint) in enumerate(items, 1)
        ]

    def on_screen_resume(self):
        if self.is_mounted and self.app.screen is self:
            self.refresh_home()

    @work(exclusive=True, group="home")
    async def refresh_home(self):
        # A refresh must never consume a key or race a modal's result callback.
        try:
            data = await asyncio.to_thread(evo_ui.api, "home")
        except (ValueError, ImportError, OSError, RuntimeError) as exc:
            self.overview = "Summary unavailable. R retries.\n" + str(exc)
            self.inspect_row()
        else:
            self.summary(data)

    def summary(self, data):
        self.info = data
        last = data.get("last")
        title = last.get("id") if isinstance(last, dict) else last
        running = data.get("running") or []
        if isinstance(running, list):
            running = ", ".join(str(r.get("id") if isinstance(r, dict) else r) for r in running)
        self.overview = "\n".join(
            [
                "RESEARCH  /  NOW",
                f"Genomes   {show(data.get('genomes'))}    CPUs   {show(data.get('cpu'))}",
                f"Running   {running or 'none'}",
                f"Last      {show(title)}",
                f"Surviving lineages   {show(data.get('lineages'))}",
                f"Dataset   {show(data.get('dataset'))}",
                f"Baseline  {show(data.get('incumbent'))}",
            ]
        )
        if isinstance(last, dict):
            if last.get("summary"):
                self.overview += "\n\nLAST TRAINING  /  feasible best bp"
                for row in last["summary"]:
                    bp = row.get("bestFeasibleBp")
                    value = "—" if bp is None else f"{bp:+.2f}"
                    self.overview += (
                        f"\n{row['arm']} · {row['seed']}   {value}   {row['survivors']} survivors"
                    )
            elif last.get("stats"):
                self.overview += "\nLast stats   " + show(last["stats"])
        self.inspect_row()

    def shortcut(self, key):
        if key == "r":
            self.refresh_home()
        elif key == "q":
            self.back()
        elif key in tuple("123456789") and not self.filter_text:
            self.rows[int(key) - 1].select()

    def back(self):
        self.app.exit()

    def new(self):
        self.choose(
            "New campaign  /  Profile", preset_choices(), lambda p: self.push(Wizard(defaults(p)))
        )

    def quick(self):
        self.push(Wizard(defaults()))

    def founders(self, ids=None):
        options = defaults()
        if ids:
            options["archive"] = ids
        self.push(Wizard(options, "Seeding"))

    def browse(self):
        options = defaults()
        self.archive(options["capacity"] * options["islands"], self.founders)

    def presets(self):
        def pick(data):
            saved = [
                (("saved", k), "Saved  /  " + k, "Restore saved options for editing.")
                for k in data["items"]
            ]
            profiles = [(("built-in", k), label, hint) for k, label, hint in preset_choices()]
            self.choose("Load training preset", saved + profiles, load)

        def load(pair):
            source, name = pair
            if source == "saved":
                self.request("load", self.edit_loaded, name=name)
            else:
                self.push(Wizard(defaults(name)))

        self.request("presets", pick)

    def edit_loaded(self, data):
        opts = data["options"]
        if not isinstance(opts, dict):
            raise ValueError("Expected a preset object.")
        self.push(Wizard({**defaults(opts.get("preset", "quick")), **opts, "id": ""}))

    def history(self, mode):
        def pick(data):
            items = data["items"]
            if mode == "attach":
                items = [r for r in items if r["status"].lower() == "running"]
            if mode == "resume":
                items = [
                    r
                    for r in items
                    if r["status"].lower() in {"interrupted", "failed", "prepared", "paused"}
                ]
            self.choose(
                "Campaigns  /  " + mode.title(),
                history_choices(items),
                lambda key: select(next(r for r in items if r["id"] == key)),
            )

        def select(row):
            key = row["id"]
            if mode == "attach":
                self.monitor(key)
            elif mode == "resume":
                opts = row.get("options", {})
                self.confirm(
                    "RESUME",
                    f"Resume {key} using its frozen budget (call cap {show(opts.get('limit'))}, wall seconds {show(opts.get('seconds'))}).",
                    lambda: self.request("resume", self.launched, id=key, detach=True),
                )
            elif mode == "history":
                self.choose(
                    key,
                    [
                        ("attach", "Inspect dashboard", pretty(row)),
                        (
                            "clone",
                            "Clone for editing",
                            "Start a new draft. Existing history is immutable.",
                        ),
                        (
                            "browser",
                            "Get browser dashboard URL",
                            "Serve the read-only campaign view locally.",
                        ),
                        ("replay", "Build offline replay", "Show replay file location."),
                        (
                            "compare",
                            "Compare trajectories",
                            "Review training summaries by arm and seed.",
                        ),
                        ("validation", "Validation status", "Review historical evidence only."),
                    ],
                    partial(self.history_action, key),
                )
            else:
                self.request(mode, id=key)

        self.request("history", pick)

    def history_action(self, key, action):
        if action == "attach":
            self.monitor(key)
        else:
            self.request(action, self.edit_loaded if action == "clone" else None, id=key)

    def compare(self):
        self.request(
            "basket",
            lambda data: self.ask(
                "Compare configurations",
                ",".join(data["items"]),
                "Archive UIDs or genome IDs, comma-separated. Prefilled from the basket.",
                lambda value: self.request(
                    "compare",
                    self.comparison,
                    ids=[v.strip() for v in value.split(",") if v.strip()],
                ),
            ),
        )

    def comparison(self, report):
        page = Page(
            "Configurations  /  Against incumbent", subtitle=report.get("notice", "Training only")
        )
        for item in report["items"]:
            uid = item["uid"]
            delta = item.get("versusIncumbent", {})
            details = [f"{key}\n  {show(a)} → {show(b)}" for key, (a, b) in delta.items()]
            detail = uid + "\n\n" + ("\n".join(details) or "No recorded parameter differences.")
            page.rows.append(
                Row(uid, partial(page.report, uid, pretty(item)), detail, " ".join(delta))
            )
        self.push(page)

    def interactions(self):
        def plan(uid):
            self.request("interactions", partial(review, uid), uid=uid, budget=0)

        def review(uid, data):
            self.choose(
                "Interactions  /  " + uid,
                [
                    ("plan", "View zero-call plan", pretty(data)),
                    (
                        "measure",
                        "Set separate call budget",
                        "Retrospective measurement only. No certification.",
                    ),
                ],
                lambda key: (
                    self.report("Interaction plan", pretty(data))
                    if key == "plan"
                    else self.ask(
                        "Maximum simulator calls", "0", "0 = plan only", partial(measure, uid), int
                    )
                ),
            )

        def measure(uid, n):
            if n < 0:
                raise ValueError("Budget must be nonnegative.")
            if n == 0:
                plan(uid)
            else:
                self.confirm(
                    "MEASURE",
                    f"{uid} · up to {n} simulator calls.",
                    lambda: self.request("interactions", uid=uid, budget=n),
                )

        self.ask(
            "Parameter interactions", "", "Enter one archived UID or genome ID. Plan only.", plan
        )

    def legacy(self):
        self.report(
            "Legacy optimization",
            "Separate legacy research path (run outside this application):\n\n"
            "PYTHONPATH=src .venv/bin/python -m cli auto-tune 180 --research-only\n\n"
            "Review costs before starting a tune. Nothing was executed.",
        )

    def settings(self):
        def select(action):
            if action == "mono":
                self.app.mono = not self.app.mono
                self.set_class(self.app.mono, "mono")
            elif action == "import":
                self.choose(
                    "Import evidence",
                    [
                        (v, v.upper(), "Import into the archive, preserving the original.")
                        for v in ("v4", "v3", "v2")
                    ],
                    lambda v: self.ask(
                        "Source path",
                        "",
                        "Campaign directory or evidence file",
                        lambda path: self.confirm(
                            "IMPORT",
                            f"{v}  ·  {path}",
                            lambda: self.request("import_history", path=path, version=v),
                        ),
                    ),
                )
            else:
                self.request(action)

        self.choose(
            "Settings",
            [
                (
                    "mono",
                    "Monochrome  /  " + ("on" if self.app.mono else "off"),
                    "Toggle for this session. Also honors NO_COLOR.",
                ),
                ("storage", "Storage report", "DI_EVOLUTION_HOME\n" + show(self.info.get("home"))),
                ("import", "Import historical evidence", "V4 campaign, V3 CSV or V2 SQLite."),
                ("cleanup", "Preview archive cleanup", "Dry run only. Nothing will be deleted."),
            ],
            select,
        )


class EvolutionApp(App):
    ENABLE_COMMAND_PALETTE = False
    TITLE = "Daily Investor  /  Evolution"

    def on_mount(self):
        self.mono = "NO_COLOR" in os.environ
        self.push_screen(Home())


def main() -> None:
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise ValueError("Interactive evolution requires a terminal. Use plan or run --headless.")
    EvolutionApp().run()
