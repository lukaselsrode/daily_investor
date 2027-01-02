"""Only one live run at a time, and one typed phrase starts one run (D39b)."""

import subprocess
import sys
import textwrap

import pytest

from core import run_lock
from tests.test_ui_live_gate import UNLOCKED, page, press_everything, settings, started  # noqa: F401


@pytest.fixture(autouse=True)
def short_wait(monkeypatch):
    monkeypatch.setattr(run_lock, "_WAIT_S", 0.6, raising=False)
    monkeypatch.setattr(run_lock, "_PAUSE_S", 0.05, raising=False)


@pytest.fixture
def other_run(tmp_path):
    """A second process that holds the lock, as a run in a terminal would."""
    code = textwrap.dedent(f"""
        import sys; sys.path.insert(0, {run_lock.__file__.rsplit('/core/', 1)[0]!r})
        from core import run_lock
        run_lock._LOCK_FILE = {run_lock._LOCK_FILE!r}
        run_lock.one_live_run(lambda: (print("held", flush=True), sys.stdin.read()))()
    """)
    proc = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, text=True)
    assert proc.stdout.readline().strip() == "held"
    yield proc
    proc.kill()
    proc.wait()


def test_the_live_run_is_refused_while_another_goes(other_run, monkeypatch):
    import main
    from cli import run_dashboard

    seen = []
    monkeypatch.setattr(main, "AUTO_APPROVE", False)
    monkeypatch.setattr(main, "confirm", lambda q: seen.append(q))
    monkeypatch.setattr(run_dashboard, "_persist", lambda state: None)
    with pytest.raises(SystemExit), run_dashboard.capture_run("run", "safe"):
        main.run_daily_strat()
    assert seen == [] and run_lock.live_run_active()

    other_run.kill()  # a crash leaves nothing to clean up
    other_run.wait()
    assert not run_lock.live_run_active()
    main.run_daily_strat()
    assert len(seen) == 1 and not run_lock.live_run_active()


def test_a_look_at_the_lock_turns_no_run_away():
    """The page holds it for an instant. Here the look lasts a third of a second."""
    import fcntl
    import threading
    import time

    look = open(run_lock._LOCK_FILE, "a")
    fcntl.flock(look, fcntl.LOCK_SH)
    threading.Timer(0.3, look.close).start()
    started_at = time.monotonic()
    assert run_lock.one_live_run(lambda: "ran")() == "ran"
    assert time.monotonic() - started_at > 0.2


def test_the_wait_is_a_few_seconds():
    import importlib.util

    spec = importlib.util.find_spec("core.run_lock")
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)
    assert 2 <= fresh._WAIT_S <= 10


def test_the_refusal_names_the_run_that_holds_the_lock(other_run, caplog):
    refused = run_lock.one_live_run(lambda: "ran")()
    assert refused != "ran" and refused in caplog.text
    assert f"process {other_run.pid}" in refused and "since 20" in refused
    assert "waiting at a question" in refused


def test_each_run_replaces_the_name_of_the_one_before():
    import os

    for _ in range(2):
        assert f"process {os.getpid()};" in run_lock.one_live_run(run_lock.holder)()


def test_a_lock_file_without_a_name_is_no_obstacle(other_run):
    import pathlib

    pathlib.Path(run_lock._LOCK_FILE).write_text("{torn")
    assert "not known" in run_lock.one_live_run(lambda: "ran")()


def test_main_py_reports_a_refusal_and_exits_with_1(other_run, monkeypatch, tmp_path):
    """Before: exit code 0, no report, one log line."""
    import json

    import main
    from reporting import run_review

    monkeypatch.setattr(run_review, "directory", lambda: tmp_path / "reports")
    monkeypatch.setattr(main, "login", lambda: None)
    monkeypatch.setattr(main, "_raise_fd_limit", lambda: None)
    monkeypatch.setattr(sys, "argv", ["main.py"])
    with pytest.raises(SystemExit) as end:
        main.main()
    assert end.value.code == 1
    (path,) = (tmp_path / "reports").glob("*.json")
    report = json.loads(path.read_text())
    assert report["outcome"] == "FAILED" and report["attention_required"]
    assert f"process {other_run.pid}" in json.dumps(report)


def test_main_py_ends_normally_otherwise(monkeypatch):
    import main

    monkeypatch.setattr(main, "login", lambda: None)
    monkeypatch.setattr(main, "_raise_fd_limit", lambda: None)
    monkeypatch.setattr(main, "AUTO_APPROVE", False)
    monkeypatch.setattr(main, "confirm", lambda q: False)
    monkeypatch.setattr(sys, "argv", ["main.py"])
    assert main.main() is None


def test_the_lock_ends_with_an_error():
    def fails():
        assert run_lock.live_run_active()
        raise ValueError

    with pytest.raises(ValueError):
        run_lock.one_live_run(fails)()
    assert not run_lock.live_run_active()


def test_run_control_starts_nothing_while_a_run_goes(other_run, started, monkeypatch):  # noqa: F811
    settings(monkeypatch, **UNLOCKED)
    at = page("run_control", True)
    at.selectbox[0].set_value("Full Strategy Run").run()
    at.text_input(key="run_control_confirm").set_value("EXECUTE").run()
    assert at.button[0].disabled and any("in progress" in e.value for e in at.error)
    assert any(f"process {other_run.pid}" in e.value for e in at.error)
    press_everything(at)
    assert started == []


def test_one_phrase_starts_one_run(started, monkeypatch):  # noqa: F811
    settings(monkeypatch, **UNLOCKED)
    at = page("run_control", True)
    at.selectbox[0].set_value("Full Strategy Run").run()
    at.text_input(key="run_control_confirm").set_value("EXECUTE").run()
    at.button[0].click().run()
    assert len(started) == 1 and at.text_input(key="run_control_confirm").value == ""
    at.run()
    assert at.button[0].disabled
    press_everything(at)
    assert len(started) == 1


def test_a_click_without_the_phrase_starts_nothing(monkeypatch):
    """A click that reaches the server although the button is greyed out."""
    from types import SimpleNamespace

    from ui.components import run_control

    for typed, starts in (("", False), ("execute", False), ("EXECUTE", True)):
        state = {"run_control_confirm": typed}
        monkeypatch.setattr(run_control, "st", SimpleNamespace(session_state=state))
        run_control._start("daily-investor run", "EXECUTE")
        assert ("run_control_start" in state) is starts and state["run_control_confirm"] == ""


def test_a_question_ends_a_run_started_from_the_page():
    from ui.utils import stream_subprocess

    class Out:
        text = ""

        def empty(self):
            return self

        def code(self, text, **_):
            Out.text = text

    assert stream_subprocess([sys.executable, "-c", "input('Sell? ')"], Out()) != 0
    assert "EOFError" in Out.text
