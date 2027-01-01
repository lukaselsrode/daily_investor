"""Registry-backed editor and read-only review of service-resolved manifests."""

from __future__ import annotations

import math
from collections import defaultdict
from copy import deepcopy
from functools import partial

from cli.evo_ui import Page, Row, pretty, show


def number(raw, kind="float"):
    value = int(raw) if kind == "int" else float(raw)
    if not math.isfinite(value):
        raise ValueError("Use a finite number.")
    return value


def parse_bounds(field, raw, pair):
    values = [number(s, field["kind"]) for s in raw.split(",")]
    if len(values) != (2 if pair else 1):
        raise ValueError("Use two comma-separated bounds." if pair else "Use one value.")
    low, high = field["low"], field["high"]
    if not all(low <= v <= high for v in values):
        raise ValueError(f"Outside permitted interval {low} to {high}.")
    if pair and values[0] >= values[1]:
        raise ValueError("Low must be below high. Pin a single value instead.")
    return values if pair else values[0]


class Genome(Page):
    help_text = (
        "Enter on a group to set all its fields. Enter on a field to edit one rule. "
        "Evolve searches the reviewed domain; Freeze uses the incumbent. "
        "Inactive parameters have null effective identity, even if their values exist. "
        "An evolving parent can switch a conditional parameter on during evolution."
    )

    def __init__(self, registry, rules):
        super().__init__(
            "Genome  /  Search policy",
            subtitle="Enter Edit field or group   ·   / Search name or description   ·   Esc Done",
        )
        self.registry = {f["name"]: f for f in registry}
        self.rules = rules.copy()
        self.rebuild()

    def rule(self, field):
        return self.rules.get(field["name"], "evolve" if field.get("evolve", True) else "freeze")

    def activity(self, field):
        if not field.get("when"):
            return "active"
        name, expected = field["when"]
        parent = self.registry[name]
        value = self.rule(parent)
        if value == "evolve" or isinstance(value, list):
            return "conditional"
        if value == "freeze":
            value = parent.get("incumbent", parent["default"])
        return "active" if value == expected else "inactive"

    def rebuild(self):
        groups = defaultdict(list)
        for name, field in self.registry.items():
            groups[name.rpartition(".")[0]].append(field)
        self.rows = []
        for group, fields in groups.items():
            self.rows.append(
                Row(
                    "▸ " + group,
                    partial(self.group, group, fields),
                    f"{len(fields)} reviewed parameters\n\nChange the group together. This replaces pins and bounds.",
                )
            )
            for field in fields:
                name = field["name"]
                value = self.rule(field)
                state = self.activity(field)
                domain = field.get("choices") or [field.get("low"), field.get("high")]
                if field["kind"] == "bool":
                    domain = [True, False]
                detail = (
                    f"{name}\n{field.get('description', '')}\n\nPolicy    {show(value)}\nActivity  {state}"
                    f"\nType      {field['kind']}\nDomain    {show(domain)}"
                    f"\nIncumbent {show(field.get('incumbent', field['default']))}"
                    f"\nDefault   {show(field['default'])}\nRequires  {show(field.get('when'))}"
                    f"\nSimulator {show(field.get('sim'))}   Live {show(field.get('live'))}"
                )
                label = (
                    "  "
                    + name.rsplit(".", 1)[-1]
                    + "  ·  "
                    + ("inactive" if state == "inactive" else show(value))
                )
                self.rows.append(Row(label, partial(self.edit, field), detail, detail))

    def update_rules(self, fields, rule):
        for f in fields:
            self.rules[f["name"]] = rule
        # A parent's change can make a previous explicit child pin illegal.
        masked = [
            name
            for name, f in self.registry.items()
            if self.activity(f) == "inactive" and self.rules.get(name, "freeze") != "freeze"
        ]
        for name in masked:
            del self.rules[name]
        if masked:
            self.app.notify("Removed inactive controls: " + ", ".join(masked))
        self.rebuild()
        self.draw()

    def group(self, group, fields):
        self.choose(
            group,
            [
                (v, v.title() + " group", "Replace all rules in " + group)
                for v in ("evolve", "freeze")
            ],
            partial(self.update_rules, fields),
        )

    def edit(self, field):
        if self.activity(field) == "inactive":
            raise ValueError(f"Inactive. Change {field['when'][0]} first.")
        kind = field["kind"]
        choices = [
            ("evolve", "Evolve", "Search the full reviewed domain."),
            ("freeze", "Freeze", "Keep the incumbent value: " + show(field["default"])),
        ]
        if kind in ("bool", "choice"):
            values = [True, False] if kind == "bool" else field["choices"]
            choices.extend((v, "Pin " + show(v), "Use this value whenever active.") for v in values)
        else:
            choices.extend(
                [
                    ("pin", "Pin a value", "Use a scalar."),
                    ("range", "Limit range", "Evolve within a subrange."),
                ]
            )
        self.choose(field["name"], choices, partial(self.set_field, field))

    def set_field(self, field, rule):
        apply = partial(self.update_rules, [field])
        if field["kind"] not in ("int", "float") or rule not in ("range", "pin"):
            apply(rule)
            return
        pair = rule == "range"
        bounds = f"{field['low']}, {field['high']}"
        self.ask(
            field["name"],
            bounds if pair else str(field["default"]),
            ("Low, high" if pair else "Value") + "  ·  permitted " + bounds,
            apply,
            partial(parse_bounds, field, pair=pair),
        )

    def back(self):
        self.dismiss(self.rules)


def population_summary(rows, capacity):
    from research.evolution.seeding import summary

    stats = summary(rows)
    n = stats["allocated"]
    islands = stats["islands"]
    return (
        f"{n}/{capacity} allocated  ·  {capacity - n} remaining\n"
        f"{stats['distinct']} distinct genomes  ·  {stats['duplicates']} duplicates\n"
        f"{stats['inherited']} inherited lineages  ·  {stats['explorationPct']:.1f}% exploration\n"
        "Islands  "
        + "  ".join(f"{i}:{count}" for i, count in islands.items())
        + "\n"
        + "  ".join(f"{key} {count}" for key, count in stats["counts"].items())
    )


def save_preset(page, options):
    def save(name):
        page.request(
            "save",
            lambda _: page.app.notify("Saved preset: " + name),
            name=name,
            options=deepcopy({**options, "id": ""}),
        )

    page.ask(
        "Save training preset",
        "",
        "Name (slug). Includes resolved seeds; a fresh campaign ID will be generated.",
        save,
    )


class Preview(Page):
    keys = "Enter Inspect   / Filter   S Save preset   L Launch   Tab Panel   Esc Edit"
    help_text = (
        "Read the budget, warnings and exact strategies. Each seed has one founder roster "
        "shared across matched arms. Press L and type RUN (PARTIAL if below forecast). "
        "Esc returns to the draft; any change requires a fresh plan."
    )

    def __init__(self, plan):
        self.plan = plan
        opts = plan["options"]
        from research.evolution.choices import coverage

        panel = plan.get("context", {}).get("panel")
        dates = coverage(panel) if panel else "Review dataset details under Context"
        from research.evolution.planning import budget_warning

        forecast = plan["forecast"]
        self.risk = budget_warning(forecast)
        if self.risk:
            self.keys = "Esc Edit resources   L Accept partial run risk   S Save   Tab Panel"

        self.cost = (
            f"{forecast['slots']} slots  ·  ≤{forecast['upper']} calls before retries  ·  cap {forecast['limit']} calls\n"
            f"{opts['workers']} workers  ·  {opts['seconds']}s wall  ·  retries {opts['retries']}  ·  cache {show(opts['cache'])}"
        )
        warning = "\n".join(map(str, plan.get("warnings") or []))
        overview = (
            f"{plan['id']}  /  Training only\n{dates}\nArms {show(opts['arms'])}   Seeds {show(opts['seeds'])}\n"
            f"Reference: {forecast.get('reference', 1)}  ·  with retries: {show(forecast.get('withRetries'))} before cap.\n"
            "Reference, uncached evaluations and retries cost calls. Cache hits do not. "
            "Actual calls depend on duplicates and failures.\n\n"
            + ("WARNINGS\n" + warning if warning else "No plan warnings.")
        )
        if self.risk:
            overview = self.risk + "\n\n" + overview
        super().__init__("Review  /  " + plan["id"], subtitle=self.cost)
        self.rows = [
            Row(
                "01  Budget and warnings",
                partial(self.report, "Forecast", overview + "\n\n" + pretty(forecast)),
                overview,
            ),
            Row(
                "02  Reproduce headlessly",
                partial(self.report, "Command", plan["command"]),
                plan["command"],
            ),
            Row(
                "03  Evaluation context",
                partial(self.report, "Context", pretty(plan["context"])),
                pretty(plan["context"]),
            ),
            Row(
                "04  Resolved settings",
                partial(self.report, "Settings", pretty(opts)),
                pretty(opts),
            ),
            Row(
                " S  Save preset",
                self.save,
                "Keep settings and resolved seeds without reserving the ID.",
            ),
            Row(
                " L  Accept partial run risk" if self.risk else " L  Launch detached",
                self.launch,
                overview,
            ),
        ]
        for seed, rows in plan["founders"].items():
            summary = population_summary(rows, opts["capacity"] * opts["islands"])
            self.rows.append(
                Row(
                    f"▸ Seed {seed}  /  {len(rows)} founders",
                    partial(self.report, "Allocation", summary),
                    summary,
                )
            )
            for founder in rows:
                name = f"{seed}  ·  {founder['island']}:{founder['slot']}  {founder['name']}  /  {founder['source']}"
                if founder.get("duplicate"):
                    name += "  · duplicate"
                if founder.get("projected"):
                    name += "  · projected"
                self.rows.append(
                    Row(
                        name,
                        partial(self.inspect_founder, founder),
                        partial(self.founder_detail, founder),
                        keywords=founder["configId"] + " " + str(founder.get("sourceUid") or ""),
                    )
                )

    @staticmethod
    def founder_detail(founder):
        return (
            f"{founder['name']}  /  {founder['source']}\n"
            f"Island {founder['island']}   Slot {founder['slot']}\n"
            f"Genome  {founder['configId']}\n"
            f"Inherited  {show(founder.get('sourceUid'))}\n"
            f"Variant of  {show(founder.get('variantOf'))}\n"
            f"Projected fields  {show(founder.get('projected'))}\n\n"
            "Changes from incumbent\n"
            + pretty(founder.get("diff", {}))
            + "\n\nEnter for all values and activity masks."
        )

    def inspect_founder(self, founder):
        self.report(founder["name"], pretty(founder))

    def shortcut(self, key):
        if key == "s":
            self.save()
        if key == "l":
            self.launch()

    def save(self):
        save_preset(self, self.plan["options"])

    def launch(self):
        self.confirm(
            "PARTIAL" if self.risk else "RUN",
            self.risk
            or f"{self.plan['id']}  /  Retrospective only\n{self.cost}\nRuns independently after exit.",
            lambda: self.request(
                "run",
                self.launched,
                options=deepcopy(self.plan["options"]),
                expected=self.plan["signature"],
                detach=True,
                **({"allow_partial": True} if self.risk else {}),
            ),
        )
