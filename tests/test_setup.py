"""The newcomer path must not log in, request data, or clobber a user's files."""

import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_setup_is_discoverable_and_does_not_launch_a_job():
    menu = subprocess.check_output(["make"], text=True, cwd=ROOT)
    assert "make setup" in menu
    recipe = subprocess.check_output(["make", "-n", "setup"], text=True, cwd=ROOT)
    assert "scripts/setup.sh" in recipe
    assert "fetch-data" not in recipe and "--op-mode" not in recipe


def test_setup_preserves_incomplete_environment_and_local_settings(tmp_path):
    shutil.copy(ROOT / "Makefile", tmp_path)
    (tmp_path / "scripts").mkdir()
    shutil.copy(ROOT / "scripts/setup.sh", tmp_path / "scripts")
    marker = tmp_path / ".venv" / "keep"
    marker.parent.mkdir()
    marker.write_text("local")
    env = tmp_path / ".env"
    env.write_text("# local settings")
    result = subprocess.run(
        ["make", "setup"], cwd=tmp_path, text=True, capture_output=True, timeout=10
    )
    assert result.returncode != 0
    assert "make venv" in result.stderr
    assert marker.read_text() == "local" and env.read_text() == "# local settings"
    assert not list(tmp_path.glob(".venv.broken*"))


def test_locked_dashboard_is_expected_not_an_install_failure(monkeypatch):
    from unittest.mock import Mock

    from ui.components import execution

    screen = Mock(session_state={})
    monkeypatch.setattr(execution, "st", screen)
    monkeypatch.setattr(execution, "ui_config", lambda: {"allow_live_execution": False})
    execution.render()
    screen.error.assert_not_called()
    assert "locked" in screen.info.call_args.args[0]
    screen.button.assert_not_called()
