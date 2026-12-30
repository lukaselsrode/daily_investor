"""Make stays noninteractive; the trading and refresh recipes are never run here."""

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def make(*args, env=None):
    return subprocess.check_output(["make", *args], cwd=ROOT, text=True, timeout=10, env=env)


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


def test_backfill_manual_flags_come_from_the_command_line_not_the_environment():
    """An exported SINCE/FROM_CSV/BROKER env var must never silently become a
    CLI flag — only `make backfill-manual SINCE=...` (command-line origin) may."""
    from_env = make("-n", "backfill-manual", env={**os.environ, "SINCE": "2020-01-01"})
    assert "--since" not in from_env
    from_cli = make("-n", "backfill-manual", "SINCE=2020-01-01")
    assert '--since "2020-01-01"' in from_cli
    # An EMPTY command-line value must inject nothing, not a dangling --since "".
    from_empty = make("-n", "backfill-manual", "SINCE=", "FROM_CSV=", "BROKER=")
    for flag in ("--since", "--from-csv", "--broker"):
        assert flag not in from_empty
