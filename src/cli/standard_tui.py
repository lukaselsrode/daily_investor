"""Textual client of the shared standard search service."""

from cli.evo_ui import Page, Row
from research.evolution.choices import (
    DEFAULT_EFFORT,
    DEFAULT_HISTORY,
    DEFAULT_PROFILE,
    EFFORT,
    STANDARD,
    history_options,
    result_text,
)


class Results(Page):
    keys = "R Refresh   Enter Details   Esc Back"

    def __init__(self):
        super().__init__("Standard results", subtitle="Detached searches · R refreshes status")

    def on_mount(self):
        super().on_mount()
        self.shortcut("r")

    def shortcut(self, key):
        if key == "r":
            self.request("standard-status", self.render_jobs)

    def render_jobs(self, data):
        self.rows = [
            Row(
                r["status"] + " · " + r["id"],
                lambda item=r: self.report("Standard results", result_text(item)),
                result_text(r),
            )
            for r in data["items"]
        ]
        self.overview = "" if self.rows else "No standard searches yet."
        self.draw()


class Standard(Page):
    keys = "Enter Choose   P Preview   ? Help   Esc Back"

    def __init__(self):
        super().__init__(
            "Standard tuning",
            subtitle="1 Choose settings    2 Review history and cost    3 Confirm",
        )
        self.opts = {}
        self.overview = "Start with the defaults or adjust a row. Both objectives use the same market history. No work starts until you confirm."

    def on_mount(self):
        self.rebuild()
        super().on_mount()

    def rebuild(self):
        def change(k, v):
            self.opts[k] = v
            self.rebuild()
            self.draw()

        def pick(k, title, choices):
            self.choose(title, choices, lambda v: change(k, v))

        p = self.opts.get("profile", DEFAULT_PROFILE)
        e = self.opts.get("effort", DEFAULT_EFFORT)
        d = self.opts.get("dataset", DEFAULT_HISTORY)
        self.rows = [
            Row(
                "Tune · " + STANDARD[p],
                lambda: pick(
                    "profile", "Parameter group", [(k, v, k) for k, v in STANDARD.items()]
                ),
                "Optimize these settings together; other groups stay fixed.",
            ),
            Row(
                "Effort · " + EFFORT[e][0],
                lambda: pick(
                    "effort",
                    "Search effort",
                    [
                        (k, v[0], f"{v[1]} base iterations, population multiplier {v[2]}.")
                        for k, v in EFFORT.items()
                    ],
                ),
                "Effort changes search depth, not the amount of history.",
            ),
            Row(
                "History · " + ("Maximum" if d == "max" else d),
                lambda: self.request(
                    "datasets",
                    lambda data: pick("dataset", "Training history", history_options(data)),
                ),
                "Uses a full registered snapshot by default. Later dates remain excluded.",
            ),
            Row(
                "Review search →",
                self.preview,
                "Inspect the chronological split, cost and exact command.",
            ),
            Row("Past searches", lambda: self.push(Results())),
        ]

    def shortcut(self, key):
        if key == "p":
            self.preview()

    def preview(self):
        self.request("standard", self.review, **self.opts)

    def review(self, plan):
        page = Page(
            "Review standard tuning",
            subtitle="Training only · no changes to production",
        )
        page.overview = plan["summary"]

        def launch():
            page.request(
                "standard",
                lambda _: page.dismiss(True),
                expected=plan["signature"],
                **plan["options"],
            )

        page.rows = [
            Row("Start search →", lambda: page.confirm("RUN", "Start in the background?", launch)),
            Row("Tuned settings", lambda: page.report("Settings", "\n".join(plan["parameters"]))),
            Row("Terminal command", lambda: page.report("Command", plan["command"])),
        ]
        self.push(page, lambda ok: self.push(Results()) if ok else None)
