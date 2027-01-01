"""Exercise the terminal on fixture data, without a ledger, subprocess or simulator."""

import asyncio
import sys
from copy import deepcopy
from types import SimpleNamespace

import pytest
from textual.screen import Screen
from textual.widgets import Input

from cli import evo_ui, evo_wizard, evolution_tui
from cli.evo_review import Genome, Preview, parse_bounds, population_summary
from cli.evo_wizard import Wizard, generate_seeds, parse, preset_choices

UIDS = ["old/F/42/B27", "old/D/7/A03"]
SWITCH = "candidate_selection.use_absolute_score_floor"
FLOOR = "candidate_selection.absolute_score_floor"
OTHER = "exit_decision.positive_pnl_exit_downgrade"
REGISTRY = [
    dict(name=SWITCH, kind="bool", default=True, description="Toggle switch", sim=True, live=False),
    dict(name=FLOOR, kind="float", default=0.2, low=0, high=1, when=[SWITCH, True]),
    dict(name=OTHER, kind="bool", default=True, evolve=False),
]


def profile(preset="quick"):
    return dict(
        id="",
        description="",
        preset=preset,
        arms=["F"],
        seeds=[42],
        islands=3,
        capacity=8,
        rounds=8,
        batch=12,
        workers=2,
        limit=160,
        seconds=900,
        retries=1,
        cache=True,
        interval=2,
        isolation=0,
        migrants=1,
        selection="crowding",
        roles=[],
        crossover=0.9,
        cross_mode="uniform",
        mutation=1.0,
        weights=[1, 1, 1],
        magnitude=0.1,
        boolean=0.25,
        integer=1,
        immigrants=0.0,
        tournament=2,
        fields={},
        files=[],
        project=False,
        archive=[],
        assignment="balanced",
        placements={},
        allocation={},
        retention=["pareto"],
        finalists=5,
        start="",
        end="",
        dataset="corrected",
        interaction_budget=0,
    )


class ArchiveFixture(Screen):
    def __init__(self, capacity):
        super().__init__()
        self.capacity = capacity

    def on_key(self, event):
        if event.key == "enter":
            event.stop()
            self.dismiss(UIDS.copy())


class MonitorFixture(Screen):
    def __init__(self, campaign):
        super().__init__()
        self.campaign = campaign

    def on_key(self, event):
        if event.key == "escape":
            event.stop()
            self.dismiss()


def plan(o):
    if o["capacity"] < 2:
        raise ValueError("Increase island capacity")
    sources = [
        "incumbent",
        *["archive" for _ in o["archive"]],
        *["manual" for _ in o["files"]],
        "variant",
    ]
    rows = []
    for i in range(o["capacity"] * o["islands"]):
        source = sources[i] if i < len(sources) else "random"
        rows.append(
            dict(
                name=f"founder-{i}",
                slot=i % o["capacity"],
                island=i // o["capacity"],
                source=source,
                sourceUid=o["archive"][i - 1] if source == "archive" else None,
                lineage=[str(i)],
                configId=str(i),
            )
        )
    return dict(
        id="resolved",
        options={**o, "id": "resolved"},
        founders={str(s): rows for s in o["seeds"]},
        forecast=dict(slots=120, upper=121, limit=o["limit"]),
        context={"kind": "retrospective"},
        command="fixture command",
        signature="fixture-signature",
        warnings=["Check provenance"],
    )


@pytest.fixture
def fixture_app(monkeypatch):
    calls = []

    def api(action, **kw):
        calls.append((action, deepcopy(kw)))
        if action == "home":
            return dict(
                genomes=91,
                running=["resolved"],
                cpu=4,
                dataset="test panel",
                incumbent="fixture",
                lineages=[3],
                last=dict(id="past", stats={"calls": 1}),
            )
        if action == "history":
            return {
                "items": [
                    dict(id=k, status=s, options={**profile(), "seeds": [33, 44]}, stats={})
                    for k, s in [
                        ("resolved", "running"),
                        ("past", "completed"),
                        ("paused", "interrupted"),
                    ]
                ]
            }
        if action == "plan":
            return plan(kw["options"])
        if action == "fields":
            return {"items": REGISTRY}
        if action in ("presets", "basket"):
            return {"items": ["saved"]}
        if action in ("clone", "load"):
            return {"options": {**profile(), "id": "previous", "seeds": [999]}}
        if action == "run":
            return {"id": kw["options"]["id"]}
        if action == "resume":
            return {"id": kw["id"]}
        if action == "compare":
            return {
                "items": [
                    {"uid": uid, "versusIncumbent": {SWITCH: [True, False]}} for uid in kw["ids"]
                ]
            }
        if action in ("interactions", "validation", "replay", "save"):
            return {"action": action}
        raise AssertionError(action)

    monkeypatch.setattr(evo_ui, "api", api)
    monkeypatch.setattr(
        evo_wizard,
        "draft_allocation",
        lambda options: next(iter(plan(options)["founders"].items())),
    )
    monkeypatch.setattr(evolution_tui, "defaults", profile)
    monkeypatch.setitem(
        sys.modules, "cli.evo_archive", SimpleNamespace(ArchiveScreen=ArchiveFixture)
    )
    monkeypatch.setitem(
        sys.modules, "cli.evo_monitor", SimpleNamespace(MonitorScreen=MonitorFixture)
    )
    return evolution_tui.EvolutionApp(), calls


async def enter(p, text):
    p.app.screen.query_one(Input).value = text
    await p.press("enter")
    await p.pause()


async def select(p, label):
    page = p.app.screen
    page.rail.highlighted = next(i for i, row in enumerate(page.visible_rows) if label in row.label)
    await p.press("enter")
    await p.pause()


def test_keyboard_generation_zero_to_detach_and_reattach(fixture_app):
    app, calls = fixture_app

    async def run():
        async with app.run_test(size=(80, 24)) as p:
            await p.pause()
            assert "91" in app.screen.overview and len(app.screen.rows) == 15
            await p.press("5")
            assert app.screen.capacity == 24
            await p.press("enter")
            wizard = app.screen
            assert isinstance(wizard, Wizard) and wizard.options["archive"] == UIDS
            await select(p, "YAML paths")
            await enter(p, "first.yaml, second.yaml")
            for source, value in [
                ("Incumbent", "1"),
                ("Founder mutations", "2"),
                ("Random", "50%"),
            ]:
                await select(p, source)
                await enter(p, value)
            await p.pause(0.35)
            assert "24/24" in wizard.overview
            await p.press("2", "enter")
            await enter(p, "12, 13")
            await p.press("4", "enter")
            await enter(p, "2")
            await p.press("6", "enter")
            await p.pause()
            assert isinstance(app.screen, Genome)
            await select(p, "use_absolute")
            await select(p, "Pin false")
            assert app.screen.activity(REGISTRY[1]) == "inactive"
            await select(p, "positive_pnl")
            await select(p, "Evolve")
            await p.press("escape", "p")
            await p.pause()
            review = app.screen
            assert isinstance(review, Preview)
            options = review.plan["options"]
            assert options["fields"] == {SWITCH: False, OTHER: "evolve"}
            assert options["files"] == ["first.yaml", "second.yaml"]
            assert options["seeds"] == [12, 13] and options["islands"] == 2
            assert options["allocation"] == {"incumbent": 1, "variant": 2, "random": "50%"}
            assert len(review.plan["founders"]["13"]) == 16
            await p.press("s")
            await enter(p, "my_seeds")
            assert ("save", dict(name="my_seeds", options={**options, "id": ""})) in calls
            await p.press("l", "enter")
            assert isinstance(app.screen, evo_ui.Prompt)
            await p.press("escape")
            assert not any(a == "run" for a, _ in calls)
            await p.press("l")
            await enter(p, "RUN")
            assert app.screen.campaign == "resolved"
            await p.press("escape", "7", "enter")
            await p.pause()
            assert app.screen.campaign == "resolved"
            assert [kw for a, kw in calls if a == "run"] == [
                dict(options=options, expected="fixture-signature", detach=True)
            ]
            assert not any(a == "resume" for a, _ in calls)

    asyncio.run(run())


def test_responsive_search_space_errors_and_presets(fixture_app):
    app, calls = fixture_app

    async def run():
        async with app.run_test(size=(64, 20)) as p:
            await p.pause()
            assert app.screen.has_class("narrow")
            await p.press("slash")
            await enter(p, "quick")
            assert len(app.screen.visible_rows) == 1
            await p.press("space", "right", "down", "enter")
            await enter(p, "3")
            assert len(set(app.screen.options["seeds"])) == 3
            await select(p, "Reuse historical")
            await p.press("enter")
            assert app.screen.options["seeds"] == [33, 44]
            await p.press("4", "down", "enter")
            await enter(p, "1")
            await p.press("p")
            await p.pause()
            assert "capacity" in app.screen.overview
            await p.press("escape", "8")
            await select(p, "cache")
            assert not app.screen.options["cache"]
            await p.resize_terminal(110, 35)
            await p.pause()
            assert not app.screen.has_class("narrow")
            await p.press("escape")
            await enter(p, "DISCARD")
            await p.press("escape", "3", "enter")
            await p.pause()
            assert app.screen.options["seeds"] == [999] and not app.screen.options["id"]
            assert {a for a, _ in calls} == {"home", "plan", "history", "presets", "load"}

    asyncio.run(run())


def test_resume_is_distinct_from_read_only_history(fixture_app):
    app, calls = fixture_app

    async def run():
        async with app.run_test(size=(80, 24)) as p:
            await p.pause()
            await p.press("9", "down", "enter")
            await p.pause()
            assert ("replay", {"id": "past"}) in calls
            await p.press("escape", "6", "enter")
            assert not any(a == "resume" for a, _ in calls)
            await enter(p, "RESUME")
            assert app.screen.campaign == "paused"
            assert ("resume", {"id": "paused", "detach": True}) in calls

    asyncio.run(run())


def test_registry_bounds_lists_presets_and_duplicate_display():
    assert len(preset_choices()) == 6
    assert parse_bounds(REGISTRY[1], "0, 0.6", True) == [0, 0.6]
    assert parse("roles", [], "") == []
    assert parse("weights", [], "1,2,3") == [1, 2, 3]
    assert parse("placements", {}, '{"Alpha":0}') == {"Alpha": 0}
    with pytest.raises(ValueError):
        parse("seeds", [], "42,42")
    with pytest.raises(ValueError):
        generate_seeds("0")
    for raw in ["0,inf", "1,0", "0,1.1", "nan,0.5"]:
        with pytest.raises(ValueError):
            parse_bounds(REGISTRY[1], raw, True)
    rows = plan(profile())["founders"]["42"]
    assert "1 duplicates" in population_summary([*rows, rows[0]], 25)


def test_real_panel_handoff_and_unscored_yaml_allocation(monkeypatch):
    """Real panels, domain, YAML loader and assignment; in-memory archive and file bytes."""
    from cli.evo_archive import ArchiveScreen
    from cli.evo_monitor import MonitorScreen
    from research.evolution import seed_imports, service

    app = evolution_tui.EvolutionApp()
    picks = []
    records = [
        dict(
            uid=uid,
            genome=str(i),
            name=f"old-{i}",
            campaign="old",
            arm=uid.split("/")[1],
            seed=int(uid.split("/")[2]),
            id=uid.split("/")[-1],
            genes={},
            survivor=True,
        )
        for i, uid in enumerate(UIDS)
    ]

    def dispatch(action, **kw):
        if action == "home":
            return dict(genomes=len(records))
        if action == "archive":
            return dict(items=records)
        if action == "basket":
            if "ids" in kw:
                picks[:] = kw["ids"]
            return {"items": picks.copy()}
        if action == "inspect":
            return next(row for row in records if row["uid"] == kw["uid"])
        if action == "history":
            return {
                "items": [
                    dict(id="example", status="running", stats={}, options=service.defaults())
                ]
            }
        if action == "attach":
            return dict(
                version=1,
                campaign="example",
                status="starting",
                stats={},
                runs=[],
                seq=0,
                kind="training",
            )
        raise AssertionError("Unexpected service call: " + action)

    def paths(files):
        for filename in files:
            yield SimpleNamespace(
                stem=filename,
                read_bytes=lambda: b"candidate_selection:\n  min_quality_score: 0.2\n",
            )

    monkeypatch.setattr(service, "api", dispatch)
    monkeypatch.setattr(seed_imports, "_paths", paths)

    async def run():
        async with app.run_test(size=(80, 24)) as p:
            await p.pause()
            await p.press("5")
            await app.workers.wait_for_complete()
            assert isinstance(app.screen, ArchiveScreen)
            await p.press("space", "down", "space", "g")
            assert set(app.screen.options["archive"]) == set(UIDS)
            await select(p, "YAML paths")
            await enter(p, "one.yaml,two.yaml")
            await app.workers.wait_for_complete()
            assert "manual 2" in app.screen.overview and "archive 2" in app.screen.overview
            await p.press("escape")
            await enter(p, "DISCARD")
            await p.press("7", "enter")
            await app.workers.wait_for_complete()
            assert isinstance(app.screen, MonitorScreen) and app.screen.campaign == "example"
            await p.press("escape")
            assert isinstance(app.screen, evolution_tui.Home)

    asyncio.run(run())


def test_review_only_actions_never_start_training(fixture_app):
    app, calls = fixture_app

    async def run():
        async with app.run_test(size=(80, 24)) as p:
            await p.pause()
            await select(p, "Compare Configurations")
            await enter(p, ",".join(UIDS))
            assert ("compare", dict(ids=UIDS)) in calls
            assert SWITCH in app.screen.current().detail
            await p.press("escape")
            await select(p, "Interaction Analysis")
            await enter(p, UIDS[0])
            assert ("interactions", dict(uid=UIDS[0], budget=0)) in calls
            await p.press("down", "enter")
            await enter(p, "4")
            assert isinstance(app.screen, evo_ui.Prompt)
            await p.press("escape")
            await select(p, "Validation and Robustness")
            await p.press("down", "enter")
            await p.pause()
            assert ("validation", dict(id="past")) in calls
            assert not any(action in ("run", "resume") or kw.get("budget") for action, kw in calls)

    asyncio.run(run())
