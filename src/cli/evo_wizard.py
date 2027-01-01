"""An in-memory campaign draft. Only the service may resolve or launch it."""

from __future__ import annotations

import asyncio
import csv
import json
import random
from copy import deepcopy
from functools import partial
from pathlib import Path

from textual import work

from cli import evo_ui
from cli.evo_review import Genome, Preview, number, population_summary, save_preset
from cli.evo_ui import Page, Row, pretty, show

CHAPTERS = (
    "General",
    "Seeds",
    "Population",
    "Islands",
    "Operators",
    "Genome",
    "Seeding",
    "Resources",
)


def preset_choices():
    return [
        ("quick", "Quick", "Mixed mutation · F · seed 42 · three islands."),
        ("balanced", "Balanced", "Matched D/F comparison · seeds 42, 7, 21 and 99."),
        (
            "continuity",
            "Evolutionary continuity",
            "Bring archived founders, variants and exploration together.",
        ),
        (
            "manual",
            "Manual strategy tournament",
            "Compare selected YAML strategies and their relatives.",
        ),
        ("experimental", "Experimental", "Explore heterogeneous specialist islands."),
        ("custom", "Custom", "Set all supported controls."),
    ]


# Labels, editor guidance. Types come from the service defaults, never from CLI strings.
CONTROLS = {
    "General": [
        ("id", "Campaign ID", "Use a unique slug, or leave empty for a generated ID."),
        ("description", "Description", "What hypothesis does this campaign test?"),
        (
            "arms",
            "Arms",
            "Comma-separated. D is isolated, F migrates. D,F compares matched starts.",
        ),
        (
            "dataset",
            "Dataset",
            "Training dataset accepted by the service. Use corrected for the standard panel.",
        ),
        ("start", "First session", "YYYY-MM-DD · leave empty for the first training date."),
        ("end", "Last session", "YYYY-MM-DD · leave empty for the last training date."),
    ],
    "Population": [
        ("rounds", "Generations", "Number of offspring generations after generation zero."),
        ("batch", "Offspring / generation", "Total across islands, per arm and seed."),
        (
            "tournament",
            "Tournament size",
            "Parent selection pressure. Survival uses Pareto rank and crowding.",
        ),
        ("finalists", "Finalists", "Number of finalists to retain for review."),
        (
            "retention",
            "Archive policies",
            "Comma-separated: survivor, pareto, imported, champion, distinct, all, favorite, incumbent, sharpe, calmar, portfolio, extinct, founder.",
        ),
    ],
    "Islands": [
        ("islands", "Islands", "Residents = number of islands × capacity per island."),
        (
            "capacity",
            "Residents / island",
            "Increase capacity if explicit founder selections exceed available seats.",
        ),
        (
            "roles",
            "Island roles",
            "Comma-separated, one per island: Refine, Combine, Explore, Mixed or Standard. Blank uses arm defaults.",
        ),
        (
            "migrants",
            "Migrants",
            "Ring exchanges per sending island on migrating arms (E/F/H). Zero disables.",
        ),
        (
            "interval",
            "Exchange every",
            "Interval in generations. No exchange after the last generation.",
        ),
        ("isolation", "Isolation period", "No exchange through this generation."),
        ("selection", "Migrant ties", "Crowding ties break by birth ID or resident slot."),
        (
            "assignment",
            "Placement mode",
            "Group by lineage or source, distribute randomly or evenly, or assign manually.",
        ),
        (
            "placements",
            "Manual placements",
            'JSON mapping of name, founder key or UID to zero-based island. Example: {"quality":0}. Requires manual mode.',
        ),
    ],
    "Operators": [
        ("crossover", "Crossover rate", "Probability from 0 to 1."),
        (
            "cross_mode",
            "Crossover mode",
            "Uniform draws individual fields. Block uses logical groups.",
        ),
        ("mutation", "Mutation rate", "Probability from 0 to 1."),
        (
            "weights",
            "Mutation weights",
            "Three numbers: small, joint, large. Specialist roles can override the mix.",
        ),
        ("magnitude", "Float magnitude", "Scale of numeric mutation."),
        ("boolean", "Boolean flips", "Boolean mutation probability from 0 to 1."),
        ("integer", "Integer step", "Magnitude for integer mutations."),
        ("immigrants", "Immigrant share", "Random immigrant fraction from 0 to 1."),
    ],
    "Resources": [
        (
            "workers",
            "Parallel workers",
            "Independent simulator workers. Check CPU and memory before launch.",
        ),
        (
            "limit",
            "Simulator call cap",
            "Hard ceiling, including reference measurements and retries.",
        ),
        ("seconds", "Wall seconds", "Wall-time budget in seconds."),
        ("retries", "Retries", "Allowed retries for a failed evaluation."),
        (
            "cache",
            "Cross-campaign cache",
            "Reuse only exact evaluation context and genome matches.",
        ),
        (
            "interaction_budget",
            "Interaction cap",
            "Optional cap for a separate interaction analysis. Zero sets no additional cap. Training does not launch analysis.",
        ),
    ],
}
CHOICES = {
    "assignment": ("balanced", "manual", "random", "lineage", "source"),
    "selection": ("crowding", "crowdingSlot"),
    "cross_mode": ("uniform", "block"),
}
SOURCE_LABELS = {
    "incumbent": "Incumbent",
    "manual": "YAML strategies",
    "archive": "Archive picks",
    "variant": "Founder mutations",
    "random": "Random",
    "broad": "Stratified broad",
}


def parse(key, current, text):
    if isinstance(current, list):
        try:
            values = [
                s.strip()
                for s in next(csv.reader([text], skipinitialspace=True, strict=True))
                if s.strip()
            ]
        except csv.Error as exc:
            raise ValueError("Check commas and paired double quotes.") from exc
        if key == "seeds":
            seeds = [int(v) for v in values]
            if not seeds or len(set(seeds)) != len(seeds):
                raise ValueError("Supply at least one seed, with no duplicates.")
            return seeds
        if key == "weights":
            if len(values) != 3:
                raise ValueError("Enter three comma-separated weights.")
            return [number(v) for v in values]
        return values
    if isinstance(current, dict):
        result = json.loads(text or "{}")
        if not isinstance(result, dict):
            raise ValueError("Use a JSON object.")
        return result
    if key in {"crossover", "mutation", "boolean", "immigrants", "magnitude"}:
        return number(text)
    if isinstance(current, int):
        return number(text, "int")
    if isinstance(current, float):
        return number(text)
    return text


def initial_value(value):
    if isinstance(value, list):
        return ", ".join(
            '"' + v.replace('"', '""') + '"'
            if isinstance(v, str) and any(c in v for c in ',"')
            else str(v)
            for v in value
        )
    return value if isinstance(value, str) else show(value)


def generate_seeds(raw):
    count = int(raw)
    if not 1 <= count <= 256:
        raise ValueError("Generate between 1 and 256 seeds at a time.")
    return random.SystemRandom().sample(range(2**31), count)


def draft_allocation(options):
    """Score-free first-seed estimate. A full service plan also persists a replay preset."""
    from research.evolution import planning, service
    from research.evolution.seeding import founders

    # Validate before materializing rows: a mistyped population could be enormous.
    options = planning.options(service.home(), options)
    seed = options["seeds"][0]
    sources = [evo_ui.api("inspect", uid=uid) for uid in options["archive"]]
    return seed, founders(options, seed, sources)


class Wizard(Page):
    keys = "←→ Steps  1–8 Jump  Enter Edit  / Find  S Save  P Preview  ? Help  Esc Back"
    help_text = (
        "\n".join(f"{i}  {name}" for i, name in enumerate(CHAPTERS, 1))
        + "\n\nA seed controls random streams. A founder is a generation-zero strategy. "
        "A genome is its canonical effective configuration. An individual is a specific member. "
        "Lineage tracks ancestry, not necessarily inherited parameter values.\n\n"
        "S saves settings, including seeds. P validates and displays exact founders and cost without training."
    )

    def __init__(self, options, chapter="General"):
        super().__init__()
        self.options = deepcopy(options)
        self.original = deepcopy(options)
        self.chapter = chapter
        self.allocation_status = ""
        self.rebuild()

    def on_mount(self):
        super().on_mount()
        if self.chapter == "Seeding":
            self.calculate()

    @property
    def capacity(self):
        return self.options["islands"] * self.options["capacity"]

    def back(self):
        if self.options != self.original or self.options.get("archive"):
            self.confirm("DISCARD", "Leave this draft? Saved presets are unaffected.", self.dismiss)
        else:
            self.dismiss()

    def shortcut(self, key):
        idx = CHAPTERS.index(self.chapter)
        if key in tuple("12345678"):
            self.go(CHAPTERS[int(key) - 1])
        elif key == "right" and idx < len(CHAPTERS) - 1:
            self.go(CHAPTERS[idx + 1])
        elif key == "left" and idx:
            self.go(CHAPTERS[idx - 1])
        elif key == "p":
            self.preview()
        elif key == "s":
            save_preset(self, self.options)

    def go(self, chapter):
        self.chapter = chapter
        self.filter_text = ""
        self.changed(0)
        self.rail.focus()

    def change(self, key, value):
        self.options[key] = value
        self.changed()

    def changed(self, index=None):
        self.allocation_status = ""
        self.rebuild()
        self.draw(index)
        if self.chapter == "Seeding":
            self.calculate()

    def preview(self):
        self.request("plan", lambda plan: self.push(Preview(plan)), options=deepcopy(self.options))

    def rebuild(self):
        o = self.options
        idx = CHAPTERS.index(self.chapter)
        self.heading = (
            f"Campaign  /  {idx + 1} of {len(CHAPTERS)}   {self.chapter}     ·   {o['preset']}"
        )
        self.subtitle_text = (
            f"{o['islands']} × {o['capacity']} = {self.capacity} seats  ·  "
            f"Seeds {len(o['seeds'])}  ·  Gen {o['rounds']}  ·  Cap {o['limit']} calls"
        )
        self.overview = ""
        self.rows = [self.control(*args) for args in CONTROLS.get(self.chapter, ())]
        if self.chapter == "General":
            self.overview = "TRAINING ONLY\nPenalized active Sharpe + Calmar. Independent incumbent comparator. Review the resolved context before launch."
        elif self.chapter == "Seeds":
            self.seed_rows()
        elif self.chapter == "Population":
            self.rows.extend(
                [
                    Row("Island count and capacity →", partial(self.go, "Islands")),
                    Row("Generation-zero sources →", partial(self.go, "Seeding")),
                ]
            )
        elif self.chapter == "Genome":
            self.rows.append(
                Row(
                    "Edit parameters and groups →",
                    self.genome,
                    "Search the reviewed registry.\n\nDraft overrides\n" + pretty(o["fields"]),
                )
            )
        elif self.chapter == "Seeding":
            self.seeding_rows()
        if idx + 1 < len(CHAPTERS):
            nxt = CHAPTERS[idx + 1]
            self.rows.append(
                Row("Next  /  " + nxt + " →", partial(self.go, nxt), "Edits remain in this draft.")
            )
        self.rows.extend(
            [
                Row(
                    "P  Preview generation zero",
                    self.preview,
                    "Validate, forecast and prepare a reproducible command. Zero simulator calls.",
                ),
                Row(
                    "S  Save preset",
                    partial(save_preset, self, o),
                    "Save settings and exact resolved seeds.",
                ),
            ]
        )

    def control(self, key, label, hint):
        value = self.options[key]
        summary = initial_value(value) or "auto"
        if len(summary) > 36:
            summary = (
                f"{len(value)} entries" if isinstance(value, (list, dict)) else summary[:33] + "…"
            )
        return Row(
            f"{label}  ·  {summary}",
            partial(self.edit, key, label, hint),
            f"{label}\n{show(value)}\n\n{hint}",
            key,
        )

    def edit(self, key, label, hint):
        value = self.options[key]
        apply = partial(self.change, key)
        if isinstance(value, bool):
            apply(not value)
        elif key in CHOICES:
            self.choose(label, [(v, v, hint) for v in CHOICES[key]], apply)
        else:
            self.ask(label, initial_value(value), hint, apply, partial(parse, key, value))

    def seed_rows(self):
        seeds = self.options["seeds"]
        self.overview = "RNG streams  /  " + show(seeds)
        self.rows = [
            self.control("seeds", "Seed list", "Replace with comma-separated unique integers."),
            Row(
                "Generate N unique seeds",
                lambda: self.ask(
                    "Generate unique seeds",
                    "1",
                    "Replaces the list. Seeds are resolved immediately.",
                    partial(self.change, "seeds"),
                    generate_seeds,
                ),
            ),
            Row("Reuse historical seeds", lambda: self.request("history", self.reuse_seeds)),
            Row(
                "Add one seed",
                self.add_seed,
                "Append one custom integer without replacing your list.",
            ),
        ]
        for seed in dict.fromkeys([42, 7, 21, 99, *seeds]):
            self.rows.append(
                Row(
                    ("[x] " if seed in seeds else "[ ] ") + str(seed),
                    partial(self.toggle_seed, seed),
                    "Space to add or remove this seed.",
                )
            )

    def add_seed(self):
        def append(raw):
            seed = int(raw)
            if seed in self.options["seeds"]:
                raise ValueError("Already selected. Toggle that seed below to remove it.")
            return seed

        self.ask("Add seed", "", "Enter one integer.", self.toggle_seed, append)

    def toggle_seed(self, seed):
        seeds = self.options["seeds"].copy()
        if seed in seeds:
            seeds.remove(seed)
        else:
            seeds.append(seed)
        self.change("seeds", seeds)

    def reuse_seeds(self, data):
        self.choose(
            "Reuse random streams",
            [
                (r["options"]["seeds"], r["id"], show(r["options"]["seeds"]))
                for r in data["items"]
                if r.get("options", {}).get("seeds")
            ],
            partial(self.change, "seeds"),
        )

    def genome(self):
        def open_editor(data):
            self.push(
                Genome(data["items"], self.options["fields"]),
                lambda rules: self.change("fields", rules) if rules is not None else None,
            )

        self.request("fields", open_editor)

    def seeding_rows(self):
        self.overview = self.allocation_status or "Checking generation zero…"
        o = self.options
        self.rows = [
            Row(
                "Select from Genetic Archive →",
                lambda: self.archive(self.capacity, self.add_archive),
                "Add selected genomes to generation 0. Edit the UID list below to remove picks.",
            ),
            self.control(
                "archive", "Archive IDs", "Comma-separated UIDs or genome IDs. Clear to remove all."
            ),
            self.control(
                "files",
                "YAML paths",
                "Comma-separated paths to files or directories. Quote paths containing commas. YAML may include name and tags.",
            ),
            Row(
                "Browse YAML files →",
                partial(self.browse, Path.cwd()),
                "Choose one file or a directory. Existing picks are preserved.",
            ),
            self.control(
                "project",
                "Project imports",
                "Off rejects incompatible founders. On explicitly permits projection. Inspect the diffs in Preview.",
            ),
            Row(
                "Allocation  ·  " + show(o["allocation"]),
                self.mix,
                "Choose a source mix or reset to the preset. Edit individual counts below.",
            ),
            self.control(
                "assignment", "Island assignment", "For manual placements use the Islands step."
            ),
        ]
        mix = o["allocation"] if isinstance(o["allocation"], dict) else {}
        for key, label in SOURCE_LABELS.items():
            self.rows.append(
                Row(
                    f"  {label}  ·  {mix.get(key, 'auto')}",
                    partial(self.amount, key, label),
                    "Custom mix: exact counts first, then percentages of remaining seats. All selected strategies are mandatory. Omit broad to absorb unused seats.",
                )
            )

    def add_archive(self, ids):
        current = self.options["archive"]
        self.change("archive", current + [uid for uid in ids if uid not in current])

    def browse(self, path):
        def selected(item):
            if item[0] == "dir":
                self.browse(item[1])
            else:
                self.change("files", [*self.options["files"], str(item[1])])

        choices = [
            (("dir", path.parent), "..  Parent", str(path.parent)),
            (("add", path), "Add all YAML here", str(path)),
        ]
        for p in sorted(path.iterdir()):
            if not p.name.startswith("."):
                if p.is_dir():
                    choices.append((("dir", p), p.name + "/", str(p)))
                elif p.suffix.lower() in (".yaml", ".yml"):
                    choices.append((("add", p), p.name, str(p)))
        self.choose("YAML  /  " + str(path), choices, selected)

    def mix(self):
        choices = [
            ({}, "Preset defaults", "Reset custom allocation."),
            ("cold", "Cold start", "Broad exploration only. Remove explicit selections first."),
            ("incumbent", "Incumbent centric", "Incumbent, variants and broad exploration."),
            ("manual", "Manual tournament", "Selected founders and their variants."),
            ("survivor", "Survivor warm start", "Select survivors from the archive first."),
            ("pareto", "Pareto warm start", "Choose Pareto members in the archive first."),
            ("hybrid", "Hybrid", "Incumbent, selected strategies, variants and exploration."),
        ]
        self.choose("Population seeding", choices, partial(self.change, "allocation"))

    def amount(self, key, label):
        allocation = self.options["allocation"]
        mix = allocation.copy() if isinstance(allocation, dict) else {}

        def update(raw):
            if raw:
                mix[key] = raw if raw.endswith("%") else int(raw)
            else:
                mix.pop(key, None)
            return mix

        self.ask(
            label,
            str(mix.get(key, "")),
            "Custom mix replaces automatic ratios. Use a count, 25%, or blank for automatic.",
            partial(self.change, "allocation"),
            update,
        )

    @work(exclusive=True, group="allocation")
    async def calculate(self):
        # Let the service handle rounding, projection, deduplication and placement.
        await asyncio.sleep(0.2)
        if self.chapter != "Seeding":
            return
        options = deepcopy(self.options)
        try:
            seed, rows = await asyncio.to_thread(draft_allocation, options)
            message = (
                "GEN 0  /  seed "
                + str(seed)
                + "\n"
                + population_summary(rows, self.capacity)
                + "\nP previews all seeds."
            )
        except (ValueError, OSError, ImportError, RuntimeError) as exc:
            message = "INVALID  /  " + str(exc) + "\nCheck selected sources and island capacity."
        if self.chapter == "Seeding" and options == self.options:
            self.overview = self.allocation_status = message
            self.inspect_row()
