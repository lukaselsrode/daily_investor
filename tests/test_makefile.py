"""Make stays noninteractive; the trading and refresh recipes are never run here."""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def make(*args):
    return subprocess.check_output(["make", *args], cwd=ROOT, text=True, timeout=10)


def test_default_menu_fits_one_screen_and_links_to_reference():
    menu = make()
    assert len(menu.splitlines()) <= 16
    for command in ("make tui", "make fetch-data", "make backtest", "make check", "make help"):
        assert command in menu
    full = make("help")
    for detail in ("fmp-plan", "interaction-screen", "type-check", "SKIP_NEWS", "PRESET"):
        assert detail not in menu
        assert detail in full


def test_check_runs_both_project_gates():
    assert make("-n", "check") == make("-n", "test", "hygiene")
