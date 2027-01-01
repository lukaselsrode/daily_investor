"""Headless keyboard and projection tests. No simulator, browser launch, or workspace writes."""

import asyncio
from copy import deepcopy

import pytest
from textual.app import App
from textual.widgets import DataTable, Input, Static

from cli import evo_archive as archive
from cli import evo_monitor as monitor


def individual(i):
    campaign = "alpha" if i < 101 else "beta"
    name = f"A{i:03}"
    return dict(
        uid=f"{campaign}/F/42/{name}",
        campaign=campaign,
        id=name,
        arm="F",
        seed=42,
        name=name,
        genome=f"g{i % 101}",
        genes={"signal": i, "off": None},
        favorite=False,
        preserve=False,
        tags=["fast"] if i % 2 else [],
        notes="",
        lineage=[f"root{i % 3}"],
        cluster=f"c{i % 2}",
        survivor=i % 2 == 0,
        pareto=i % 4 == 0,
        origin=i % 3,
        born=i // 10,
        founder=i < 10,
        sharpe=200 - i,
        optimizer="islands",
        validation="retrospective",
        end="2026-10-01",
    )


def projection():
    def candidate(i, origin, parent=None):
        return dict(
            id=i,
            configId="g" + i,
            status="complete",
            origin=origin,
            parents=[parent] if parent else [],
            born=int(bool(parent)),
            sourceUid=individual(0)["uid"] if i == "A" else None,
            genes={"signal": 3 if parent else 2, "flag": bool(origin), "off": None},
            mutation={"attempted": ["signal"], "effective": ["signal"], "steps": {"signal": -1}}
            if parent
            else {},
            sharpe=1,
            calmar=2,
            fitness=[0.8, 1.7],
            portfolio=0.123,
            bp=52,
            turnover=0.5,
            drawdown=-0.02,
            trades=10,
            pattern="same",
            tradePattern=i,
            concentration=0.27,
            overlap=0.75 if parent else None,
            tradeChanged=True if parent else None,
        )

    candidates = {
        c["id"]: c
        for c in (
            candidate("A", 0),
            candidate("B", 1),
            candidate("C", 0, "A"),
            candidate("D", 1, "B"),
        )
    }
    f0 = dict(
        generation=0,
        phase="initial",
        members=[["A"], ["B"]],
        frontier=["A"],
        hv=1,
        distance=0,
        moves=[],
        decisions=[],
    )
    f1 = dict(
        f0,
        generation=1,
        phase="before",
        members=[["C"], ["B"]],
        frontier=["C"],
        hv=2,
        decisions=[dict(id="C", kept=True), dict(id="D", kept=False)],
    )
    f2 = dict(
        f1,
        phase="after",
        members=[["C"], ["C"]],
        moves=[{"from": 0, "to": 1, "id": "C", "status": "accepted"}],
        decisions=[dict(id="B", kept=False)],
    )
    run = dict(
        arm="F", seed=42, roles=["Refine", "Explore"], candidates=candidates, frames=[f0, f1, f2]
    )
    return dict(
        campaign="pilot",
        status="running",
        seq=12,
        runs=[dict(run, seed=21), run],
        stats=dict(finished=8, hits=3, elapsed=30, workers=1, maxWorkers=2, calls=6, remaining=12),
    )


class Service:
    def __init__(self):
        self.rows = {r["uid"]: r for r in map(individual, range(103))}
        self.picks = []
        self.calls = []
        self.bundle = projection()
        self.status = "running"

    def __call__(self, action, **kw):
        self.calls.append(action)
        if action == "archive":
            start = kw["offset"]
            return {"items": list(self.rows.values())[start : start + kw["limit"]]}
        if action == "basket":
            self.picks = kw.get("ids", self.picks)
            return {"items": self.picks.copy()}
        if action in ("annotate", "inspect"):
            row = self.rows[kw.pop("uid")]
            row.update(kw)
            return row.copy()
        if action == "lineage":
            return {"nodes": [self.rows[kw["uid"]]], "edges": []}
        if action == "compare":
            return {
                "items": [self.rows[i] for i in kw["ids"]],
                "incumbent": {"signal": 42, "off": None},
                "notice": "Settings only",
            }
        if action in ("tree", "export"):
            return {"path": "fixture.html" if action == "tree" else "fixture.yaml"}
        if action == "attach":
            assert kw == {"id": "pilot"}
            return deepcopy(self.bundle)
        if action == "history":
            return {
                "items": [
                    dict(
                        id="pilot",
                        status=self.status,
                        options=dict(
                            arms=["F"], seeds=[21, 42], capacity=1, islands=2, batch=2, rounds=3
                        ),
                    )
                ]
            }
        if action == "browser":
            return {"url": "http://localhost/fixture"}
        raise AssertionError(f"unexpected action {action}")


@pytest.fixture
def service(monkeypatch):
    fake = Service()
    monkeypatch.setattr(archive, "api", fake)
    monkeypatch.setattr(monitor, "api", fake)
    return fake


class Host(App):
    mono = True

    def __init__(self, panel):
        super().__init__()
        self.panel = panel
        self.urls = []
        self.results = []

    def on_mount(self):
        self.push_screen(self.panel, self.results.append)

    def open_url(self, url):
        self.urls.append(url)


async def edit(app, pilot, key, value):
    await pilot.press(key)
    app.screen.query_one(Input).value = value
    await pilot.press("enter")


def test_archive_keyboard(service):
    async def exercise():
        screen = archive.ArchiveScreen(2)
        app = Host(screen)
        async with app.run_test(size=(80, 24)) as pilot:
            await app.workers.wait_for_complete()
            assert screen.grid.size.height >= 6
            assert len(screen.matches) == 103 and service.calls == ["archive", "basket"]
            await pilot.press("space", "]", "]", "down", "space")
            assert service.picks == [individual(i)["uid"] for i in (0, 101)]
            await pilot.press("b", "c")
            comparison = app.screen.query_one(DataTable)
            assert str(comparison.get_row_at(comparison.row_count - 1)[0]) == "signal"
            assert len(comparison.columns) == 4 and app.screen.notice == "Settings only"
            await pilot.press("enter")
            assert "Incumbent" in app.screen.body
            await pilot.press("escape")
            await pilot.press("escape", "enter")
            assert "genes" in app.screen.body
            await pilot.press("escape", "?", "escape", "g")
            assert app.results == [service.picks]
            reopened = archive.ArchiveScreen(1)
            await app.push_screen(reopened, app.results.append)
            await app.workers.wait_for_complete()
            await pilot.press("g")
            assert app.screen == reopened and reopened.picks == service.picks
            await pilot.press("escape")
            assert app.results[-1] is None

    asyncio.run(exercise())


def test_archive_filter_bulk_and_overlay(service):
    async def exercise():
        screen = archive.ArchiveScreen(104)
        app = Host(screen)
        async with app.run_test(size=(80, 24)) as pilot:
            await app.workers.wait_for_complete()
            await edit(app, pilot, "/", "campaign=alpha seed=42 tag:fast")
            assert len(screen.matches) == 50
            await pilot.press("u")
            assert len(service.picks) == 51  # all campaign survivors, not just filtered rows
            await edit(app, pilot, "x", "CLEAR")
            await pilot.press("p")
            assert len(service.picks) == 26
            await edit(app, pilot, "x", "CLEAR")
            await pilot.press("l")
            assert len(service.picks) == 3
            await edit(app, pilot, "x", "CLEAR")
            await edit(app, pilot, "/", "")
            await pilot.press("d")
            assert len(service.picks) == 2
            await pilot.press("right", "s", "s")
            assert screen.sort_key == "name" and screen.reverse
            uid = screen._current()["uid"]
            await pilot.press("f", "k")
            await edit(app, pilot, "n", "[test] notes")
            await edit(app, pilot, "m", "edited")
            await edit(app, pilot, "t", "new, steady")
            row = service.rows[uid]
            assert row["favorite"] and row["preserve"] and row["notes"] == "[test] notes"
            assert row["name"] == "edited" and row["tags"] == ["new", "steady"]
            await pilot.press("h", "escape", "o", "escape", "y")
            assert app.urls[0].endswith("fixture.html") and "fixture.yaml" in app.screen.body
            await pilot.press("escape", "a")
            assert len(service.picks) == 103

    asyncio.run(exercise())


def test_monitor_keyboard_and_live_reattach(service):
    async def exercise():
        screen = monitor.MonitorScreen("pilot")
        app = Host(screen)
        async with app.run_test(size=(80, 24)) as pilot:
            await app.workers.wait_for_complete()
            assert screen.grid.row_count == 4 and screen.grid.size.height >= 5
            assert "ETA 30s" in str(screen.query_one("#monitor-progress", Static).content)
            await pilot.press("enter")
            assert "genes" in app.screen.body
            await pilot.press("escape", "tab")
            assert screen.tab_name == "Islands"
            await pilot.press("3", "4", "5", "6")
            await app.workers.wait_for_complete()
            assert screen.tab_name == "Archive" and screen.history is not None
            await pilot.press("shift+tab", "1", "space", "[", "[")
            assert screen.paused and screen.frame_index == 0 and screen.grid.row_count == 2
            service.bundle["seq"] += 1
            screen._poll()
            assert screen.bundle["seq"] == 12
            await pilot.press("]", "p")
            assert screen._run()["seed"] == 21
            await pilot.press("l")
            await app.workers.wait_for_complete()
            assert screen.bundle["seq"] == 13 and screen._run()["seed"] == 42 and not screen.paused
            await pilot.resize_terminal(120, 36)
            await pilot.press("?", "escape", "o", "escape", "escape")
            assert app.results == [None] and app.urls == ["http://localhost/fixture"]
            assert set(service.calls) == {"attach", "history", "archive", "browser"}

    asyncio.run(exercise())


def test_monitor_pane_statistics_and_no_future_births():
    run = projection()["runs"][1]

    def pane(name, index=None):
        return monitor._pane(
            name, run, index, "pilot/F/42/", (set(), {individual(0)["uid"]: {"survivor": True}})
        )

    summary, _, rows = pane("Islands")
    assert rows[0][0]["accepted"] == ["C"] and "1 migration" in summary
    assert any(r.get("rejected") == ["D"] for r, _ in rows)
    assert not any(r.get("migrants") for r, _ in pane("Islands", 1)[2])
    summary, _, rows = pane("Fitness", 0)
    assert "HV 1" in summary and all(r.get("id") not in ("C", "D") for r, _ in rows)
    summary, _, rows = pane("Genetics")
    assert "founders alive 0/2" in summary
    assert next(r["absoluteSteps"] for r, _ in rows if r["parameter"] == "signal") == [1, 1]
    assert "1 duplicate" in pane("Behavior")[0]
    assert "1 resident descendants" in pane("Archive")[0]
    assert "1 historical survivors" in pane("Archive", 0)[0]


def test_monitor_inflight_interrupted_and_recovery(service):
    service.status = "interrupted"
    run = service.bundle["runs"][-1]
    run["frames"] = run["frames"][:1]
    run["candidates"]["C"]["status"] = "running"

    async def exercise():
        screen = monitor.MonitorScreen("pilot")
        app = Host(screen)
        async with app.run_test(size=(80, 24)) as pilot:
            await app.workers.wait_for_complete()
            assert screen.bundle["status"] == "interrupted"
            await pilot.press("3")
            assert str(screen.grid.get_row_at(2)[1]) == "—"  # pending, not rejected
            await pilot.press("[")
            assert screen.frame_index == 0 and screen.grid.row_count == 3
            service.status = "running"
            await pilot.press("l")
            await app.workers.wait_for_complete()
            assert screen.bundle["status"] == "running" and screen.grid.row_count == 5
            assert set(service.calls) == {"attach", "history"}

    asyncio.run(exercise())


def test_empty_archive_and_retry(service):
    service.rows.clear()

    async def exercise():
        screen = archive.ArchiveScreen(2)
        app = Host(screen)
        async with app.run_test() as pilot:
            await app.workers.wait_for_complete()
            await pilot.press("space", "g", "c", "s")
            assert not service.picks and app.screen == screen
            await edit(app, pilot, "/", "bogus:value")
            assert screen.query_text == ""
            service.rows[individual(0)["uid"]] = individual(0)
            await pilot.press("r")
            await app.workers.wait_for_complete()
            assert screen.grid.row_count == 1

    asyncio.run(exercise())
