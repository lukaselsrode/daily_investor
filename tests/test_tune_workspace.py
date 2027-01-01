"""The two interfaces must not own separate optimization or data rules."""

import pytest


def test_maximum_history_is_by_sessions_not_filename(tmp_path, monkeypatch):
    from research.evolution import worker
    from research.evolution import workspace as ws
    from research.evolution.service import api

    monkeypatch.setenv("DI_EVOLUTION_HOME", str(tmp_path))
    for name in ["corrected", "longer", "excluded"]:
        (tmp_path / "datasets" / name).mkdir(parents=True)

    def describe(p, start="", end=""):
        if p.name == "excluded":
            raise ValueError("outside calendar")
        return dict(
            sessions=909 if p.name == "longer" else 730,
            symbols=500,
            start="2021-10-20",
            end="2025-06-04",
            dataset=p.name,
            path=str(p),
        )

    monkeypatch.setattr(worker, "describe", describe)
    assert ws.resolve(tmp_path, "max") == "longer"
    assert ws.resolve(tmp_path, "corrected") == "corrected"
    plan = api("standard", profile="active_candidate_filters", effort="test")
    assert plan["panel"]["sessions"] == 909 and plan["train"] == 636 and plan["comparison"] == 273
    assert not (tmp_path / "standard").exists()
    with pytest.raises(ValueError, match="review"):
        api("standard", profile="active_candidate_filters", effort="test", expected="stale")
    assert not (tmp_path / "standard").exists()
    with pytest.raises(ValueError):
        api("standard", dataset="../other")
    with pytest.raises(ValueError):
        api("standard", effort="unlimited")
    with pytest.raises(ValueError):
        api("standard", profile="unknown")


@pytest.fixture
def trained_catalog(tmp_path, monkeypatch):
    from research.evolution import worker

    monkeypatch.setenv("DI_EVOLUTION_HOME", str(tmp_path))
    (tmp_path / "datasets/corrected").mkdir(parents=True)

    def describe(directory, *args):
        return dict(
            path=str(directory),
            dataset="test-digest",
            start="2021-10-20",
            end="2025-06-04",
            sessions=909,
            symbols=500,
        )

    monkeypatch.setattr(worker, "describe", describe)
    monkeypatch.setattr(worker, "load", lambda *_: pytest.fail("preview ran simulator"))
    return tmp_path


def test_standard_review_has_visible_launch_and_confirmation(trained_catalog):
    import asyncio

    pytest.importorskip("textual")
    from cli.evo_ui import Prompt
    from cli.evolution_tui import EvolutionApp
    from research.evolution.service import api

    expected = api("standard")["summary"]

    async def keys():
        app = EvolutionApp()
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            await pilot.press("1")
            await pilot.pause()
            await pilot.press("p")
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert app.screen.overview == expected
            assert app.screen.rail.display and app.screen.rail.has_focus
            await pilot.press("enter")
            assert isinstance(app.screen, Prompt)
            await pilot.press("escape")

    asyncio.run(keys())
    assert not (trained_catalog / "standard").exists()


def test_gui_uses_same_plan_and_invalidates_preview(trained_catalog):
    test = pytest.importorskip("streamlit.testing.v1")
    from research.evolution.service import api

    gui = test.AppTest.from_string(
        "from ui.components.tune_workspace import render; render()", default_timeout=20
    ).run()
    for route in ("Standard", "Genetic"):
        gui.radio(key="tuning-route").set_value(route).run()
        gui.button(key="tuning-review").click().run()
        assert not gui.exception and not gui.error
        plan = gui.session_state["tuning-preview"]["plan"]
        reference = api("standard") if route == "Standard" else api("plan", options=plan["options"])
        assert reference["signature"] == plan["signature"]
        assert any(b.label == "Start reviewed search" for b in gui.button)
    gui.number_input(key="tuning-quick-limit").set_value(10).run()
    gui.button(key="tuning-review").click().run()
    assert not any(b.label == "Start reviewed search" for b in gui.button)
    assert any("Partial run risk" in w.value for w in gui.warning)
    next(c for c in gui.checkbox if "partway" in c.label).check().run()
    assert any(b.label == "Start reviewed search" for b in gui.button)
    gui.number_input(key="tuning-quick-rounds").set_value(2).run()
    assert not any(b.label == "Start reviewed search" for b in gui.button)
    assert not (trained_catalog / "standard").exists()


def test_short_budget_needs_distinct_confirmation(trained_catalog):
    import asyncio

    pytest.importorskip("textual")
    from cli.evo_review import Preview
    from cli.evo_ui import Prompt
    from cli.evolution_tui import EvolutionApp
    from research.evolution.service import api

    plan = api("plan", options={"seeds": [17, 19], "rounds": 10, "limit": 160})

    async def keys():
        app = EvolutionApp()
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            await app.push_screen(Preview(plan))
            await pilot.pause()
            assert "Partial run risk" in app.screen.rows[0].detail
            await pilot.press("l", "R", "U", "N", "enter")
            assert isinstance(app.screen, Prompt)
            await pilot.press("escape")

    asyncio.run(keys())
    assert not (trained_catalog / "campaigns").exists()


def test_sealed_standard_checks_never_expand_panel(monkeypatch):
    from types import SimpleNamespace

    from tuning import tuner

    panel = SimpleNamespace(prices=range(909))
    seen = []

    def gate(*args, **kwargs):
        seen.append(kwargs["precomp"])
        return True, [], [{"status": "skipped: dates unavailable"}]

    monkeypatch.setattr(
        tuner,
        "paired_random_window_gate",
        lambda *a, **kw: (
            seen.append(kw["precomp"]) is None,
            [],
            dict(
                win_rate=1,
                wins=1,
                n_paired=1,
                tuned_median_excess=0,
                incumbent_median_excess=0,
                tuned_robust_score=0,
                incumbent_robust_score=0,
            ),
        ),
    )
    monkeypatch.setattr(tuner, "multi_horizon_confirm", gate)
    monkeypatch.setattr(tuner, "stress_gauntlet", gate)
    for f in ["_print_multi_horizon_table", "print_gauntlet_table"]:
        monkeypatch.setattr(tuner, f, lambda *_: None)

    def check():
        return tuner._post_selection_gates(
            dict(gates_passed=True, reasons=[]),
            None,
            None,
            {"stress_gauntlet": {"enabled": True}},
            None,
            "overall_strategy",
            precomp=panel,
        )

    passed, reasons = check()
    assert not passed and "stress" in reasons[0] and seen == [panel] * 3
    panel.prices = range(300)
    assert not check()[0] and len(seen) == 3
