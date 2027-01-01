"""D38: no dashboard page starts a real run or reaches a broker order with live execution off.

The process start and the broker are replaced: nothing real can run here.
"""

import ast
import pathlib

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import ui.utils as utils
from ui.components import execution, home, intents, logs, run_control

UI = pathlib.Path(utils.__file__).parent
PAGES = ["home", "run_control", "intents", "execution", "logs"]
LOCKED, UNLOCKED = {"allow_live_execution": False}, {"allow_live_execution": True}


@pytest.fixture
def started(monkeypatch, tmp_path):
    """Every process start, and the settings of the dashboard."""
    runs = []
    monkeypatch.setattr(utils.subprocess, "Popen", lambda cmd, **_: pytest.fail(f"real start: {cmd}"))
    monkeypatch.setattr(run_control, "stream_subprocess", lambda cmd, *_, **__: runs.append(cmd) or 0)
    for module in (intents, utils):
        monkeypatch.setattr(module, "DATA_DIR", tmp_path)
    return runs


def settings(monkeypatch, **ui):
    defaults = {"require_confirmation_phrase": True, "confirmation_phrase": "EXECUTE"}
    for module in (run_control, execution):
        monkeypatch.setattr(module, "ui_config", lambda: {**defaults, **ui})


def page(name, live):
    at = AppTest.from_string(f"from ui.components.{name} import render\nrender()", default_timeout=60)
    at.session_state["live_enabled"] = live
    return at.run()


def text(at):
    return " ".join(e.value for kind in ("info", "warning", "caption", "error") for e in getattr(at, kind))


def press_everything(at):
    for i in range(len(at.button)):
        if not at.button[i].disabled:
            at.button[i].click().run()
            assert not at.exception


@pytest.fixture
def forged(monkeypatch):
    """Every button reports a click, the disabled ones too: only the server's own check is left."""
    monkeypatch.setattr(st, "button", lambda *_, **__: True)


@pytest.mark.parametrize("name", PAGES)
@pytest.mark.parametrize("ui,live", [(LOCKED, False), (UNLOCKED, False), (LOCKED, True)])
def test_with_live_off_no_operations_page_starts_a_run(started, monkeypatch, name, ui, live):
    """LOCKED with live True: a switch left on from before the config was locked."""
    settings(monkeypatch, **ui)
    at = page(name, live)
    assert not at.exception
    if name == "run_control":
        at.selectbox[0].set_value("Full Strategy Run").run()
        for mode in at.radio[0].options:
            at.radio[0].set_value(mode).run()
            press_everything(at)
    else:
        press_everything(at)
    assert started == []


@pytest.mark.parametrize("ui,live", [(LOCKED, False), (UNLOCKED, False), (LOCKED, True), (UNLOCKED, True)])
def test_a_forged_click_starts_no_live_run(started, forged, monkeypatch, ui, live):
    """The last case has the switch on and no phrase typed."""
    settings(monkeypatch, **ui)
    at = page("run_control", live)
    started.clear()  # "Fetch Data", the first choice, starts on the forged click
    at.selectbox[0].set_value("Full Strategy Run").run()
    assert not at.exception and started == []
    for name in ("intents", "execution"):
        assert not page(name, live).exception
    assert started == []


def test_the_whole_operations_section_has_no_dry_run(started, monkeypatch):
    settings(monkeypatch, **UNLOCKED)
    at = AppTest.from_string("from ui.sections.operations import render\nrender()", default_timeout=60)
    at.session_state["live_enabled"] = False
    at.run()
    assert not at.exception
    assert not [b.label for b in at.button if "intent" in b.label.lower() or "dry" in b.label.lower()]
    assert "There is no dry run of the live strategy" in text(at)


def test_a_live_run_needs_the_switch_and_the_phrase(started, monkeypatch):
    settings(monkeypatch, **UNLOCKED)
    at = page("run_control", True)
    at.selectbox[0].set_value("Full Strategy Run").run()
    for typed in ("", "execute", "EXECUTE "):
        at.text_input(key="run_control_confirm").set_value(typed).run()
        if typed.strip() != "EXECUTE":
            press_everything(at)
            assert started == []
    at.button[0].click().run()
    assert [cmd[1:] for cmd in started] == [["-m", "cli", "run"]]


def test_research_runs_need_neither(started, monkeypatch):
    settings(monkeypatch, **LOCKED)
    at = page("run_control", False)
    at.selectbox[0].set_value("Backtest").run()
    at.button[0].click().run()
    assert started[0][3] == "backtest"


def test_intents_page_shows_a_file_that_exists(started, tmp_path):
    (tmp_path / "order_intents_2026_01_01.csv").write_text("symbol,side,amount\nAAA,buy,10\n")
    at = page("intents", False)
    assert not at.exception and not at.button
    assert at.dataframe[0].value["symbol"].tolist() == ["AAA"]


def test_only_run_control_can_start_a_process_and_nothing_calls_a_broker_order():
    """A new process start or order call in the dashboard must come past this list."""
    starts, orders = set(), set()
    for path in UI.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            called = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            owner = ast.unparse(func.value) if isinstance(func, ast.Attribute) else ""
            if called in {"Popen", "stream_subprocess", "system", "popen"} or owner == "subprocess":
                starts.add(path.name)
            if called in {
                "buy_fractional", "sell", "rebalance", "run_daily_strat", "cmd_run",
                "PortfolioManager",
            } or called.startswith(("order_", "deposit")) or owner.endswith(".orders"):
                orders.add(f"{path.name}:{called}")
    assert starts == {"utils.py", "run_control.py"} and orders == set()


def test_pages_are_the_ones_the_section_renders():
    source = (UI / "sections/operations.py").read_text()
    assert sorted(PAGES) == sorted(
        line.split("ui.components.")[1].split()[0]
        for line in source.splitlines() if "ui.components." in line)
    assert all(m.render for m in (home, logs))
