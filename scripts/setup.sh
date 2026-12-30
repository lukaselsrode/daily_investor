#!/bin/sh
# Called from the repository root by make setup and make venv.
set -eu

fail() {
    printf '\nSetup stopped. %s\n' "$1" >&2
    exit 1
}

python=.venv/bin/python
printf 'Daily Investor setup\n\n'
if [ -e .venv ] || [ -L .venv ]; then
    # Never clear an existing directory or install into another checkout.
    if [ -L .venv ] || [ ! -f .venv/pyvenv.cfg ] || [ ! -x "$python" ] ||
        ! "$python" -I -c '
import sys
from pathlib import Path
sys.exit(sys.prefix == sys.base_prefix or Path(sys.prefix).resolve() != Path(".venv").resolve())
'
    then
        fail 'Existing .venv left untouched. Inspect it or run make venv to rebuild.'
    fi
    echo '1/3  Reusing the Python environment in .venv.'
elif command -v uv >/dev/null 2>&1; then
    echo '1/3  Creating .venv with uv.'
    uv venv --quiet --python "$1" .venv || fail 'Check the Python download and retry make setup.'
else
    echo '1/3  Creating .venv with Python 3.'
    python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null ||
        fail 'Install uv or Python 3.10 or newer, then run make setup again.'
    python3 -m venv .venv || fail 'Check that Python has venv support, or install uv.'
fi

echo '2/3  Installing Daily Investor, the dashboard and development tools.'
if command -v uv >/dev/null 2>&1; then
    uv pip install --quiet --python "$python" -e '.[ui,dev]' ||
        fail 'Dependency installation failed. Fix the error above and retry make setup.'
else
    "$python" -m pip --version >/dev/null 2>&1 ||
        fail 'This environment has no pip. Install uv or run make venv to rebuild.'
    "$python" -m pip install --quiet -e '.[ui,dev]' ||
        fail 'Dependency installation failed. Fix the error above and retry make setup.'
fi

echo '3/3  Checking the CLI, dashboard and configuration.'
"$python" -I -c 'import pandas, scipy, pyarrow, pytest, streamlit; from config import ConfigManager; ConfigManager.get()'
DAILY_INVESTOR_LOG_FILE=/dev/null .venv/bin/daily-investor --help >/dev/null
.venv/bin/streamlit --version >/dev/null

printf '\nReady. No account or API keys needed for setup.\n'
echo '  make ui           Open the dashboard'
echo '  make data-status  Check local data (empty is normal at first)'
echo '  make              Show everyday commands'
echo 'For your first backtest, see “Try a backtest” in README.md.'
