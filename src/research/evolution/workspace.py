"""Shared launch policy for terminal, Streamlit and CLI. No UI imports."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from core.paths import atomic_write_text
from research.v4_base import token

from . import worker
from .choices import DEFAULT_EFFORT, DEFAULT_HISTORY, DEFAULT_PROFILE, EFFORT, STANDARD, coverage
from .planning import generate, implementation, slug


def catalog(home):
    items = []
    errors = []
    for folder in sorted((home / "datasets").glob("*")):
        if not folder.is_dir() or folder.is_symlink() or folder.name == "max":
            continue
        try:
            name = slug(folder.name)
            meta = worker.describe(folder)
            if not meta["symbols"] or not meta["dataset"]:
                raise ValueError("Empty universe or missing dataset identity")
            items.append(dict(name=name, **meta))
        except (KeyError, TypeError, IndexError, ValueError, OSError) as exc:
            errors.append(f"{folder.name}: {exc}")
    items.sort(
        key=lambda p: (p["sessions"], p["symbols"], p["end"], p["name"] == "corrected"),
        reverse=True,
    )
    return dict(items=items, excluded=errors, cutoff=worker.LAST)


def resolve(home, name):
    if name != "max":
        slug(name)
        if (home / "datasets" / name).is_symlink():
            raise ValueError("Register a training snapshot, not a symbolic link")
        return name
    available = catalog(home)
    if available["items"]:
        return available["items"][0]["name"]
    if available["excluded"]:
        raise ValueError("No eligible training dataset. " + "; ".join(available["excluded"]))
    return resolve(home, "corrected")


def standard_plan(
    home, profile=DEFAULT_PROFILE, effort=DEFAULT_EFFORT, dataset=DEFAULT_HISTORY, start="", end=""
):
    from backtesting.simulator import split_price_window
    from tuning.tuner import BACKTEST_PARAMS, PARAM_NAMES, _get_active_indices

    if profile not in STANDARD or effort not in EFFORT:
        raise ValueError("Select a listed search and effort level")
    name = resolve(home, dataset)
    panel = worker.describe(home / "datasets" / name, start, end)
    params = [PARAM_NAMES[i] for i in _get_active_indices("overall_strategy", preset=profile)]
    if not params:
        raise ValueError("All parameters in this group are frozen")
    if not BACKTEST_PARAMS.get("use_out_of_sample_validation", True):
        raise ValueError("Standard requires the configured chronological split")
    train, val = split_price_window(panel["sessions"], BACKTEST_PARAMS.get("train_pct", 0.70))
    if train.stop <= 200 or val.start >= val.stop:
        raise ValueError("Choose more history to cover warm-up and comparison")
    _, iterations, population = EFFORT[effort]
    opts = dict(profile=profile, effort=effort, dataset=name, start=start, end=end)
    plan = dict(
        options=opts,
        panel=panel,
        train=train.stop,
        comparison=val.stop - val.start,
        parameters=params,
        iterations=iterations,
        population=population,
        environment=worker.environment(),
        implementation=implementation(),
        scope="overall_strategy",
        capital=BACKTEST_PARAMS["starting_capital"],
        notice="Comparison data helps choose the result. Not independent confirmation.",
    )
    plan["signature"] = token(plan)
    args = " ".join(f"--{k} {v}" for k, v in opts.items() if v)
    plan["command"] = f'make auto-tune ARGS="standard {args} --expected {plan["signature"]}"'
    plan["summary"] = (
        f"{STANDARD[profile]} · {EFFORT[effort][0]}\n{coverage(panel)}\n"
        f"{plan['train']} search / {plan['comparison']} comparison\n"
        f"{len(params)} settings · Sharpe and Calmar\n"
        f"DE base iterations {iterations}, population multiplier {population}. "
        "Polish and validation add work. No hard call cap.\n" + plan["notice"]
    )
    return plan


def status(home, ident):
    folder = home / "standard" / slug(ident)
    path = folder / "status.json"
    data = json.loads((path if path.exists() else folder / "launch.json").read_text())
    if data["status"] in ("running", "starting"):
        try:
            os.kill(data["pid"], 0)
        except ProcessLookupError:
            data["status"] = "interrupted"
    return data


def history(home):
    items = []
    for path in sorted((home / "standard").glob("std-*"), reverse=True):
        try:
            items.append(status(home, path.name))
        except (ValueError, KeyError, OSError):
            continue
    return items


def _state(folder, phase, **details):
    row = dict(
        id=folder.name, status=phase, pid=os.getpid(), log=str(folder / "run.log"), **details
    )
    atomic_write_text(folder / "status.json", json.dumps(row, allow_nan=False))
    return row


def standard(home, expected=None, **kw):
    plan = standard_plan(home, **kw)
    if expected is None:
        return plan
    if expected != plan["signature"]:
        raise ValueError("Inputs changed; review a fresh plan")
    folder = home / "standard" / generate().replace("evo-", "std-")
    folder.mkdir(mode=0o700, parents=True)
    atomic_write_text(folder / "plan.json", json.dumps(plan))
    env = os.environ.copy()
    env.update(
        DI_EVOLUTION_HOME=str(home),
        PYTHONPATH=str(Path(__file__).resolve().parents[2]),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    try:
        with (folder / "run.log").open("x") as log:
            proc = subprocess.Popen(
                [sys.executable, "-u", "-m", "research.evolution.workspace", folder.name],
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
    except OSError as exc:
        _state(folder, "failed", reason=str(exc))
        raise
    # The worker owns status from here. Never overwrite an early failure.
    row = dict(id=folder.name, status="starting", pid=proc.pid, log=str(folder / "run.log"))
    atomic_write_text(folder / "launch.json", json.dumps(row))
    return row


def execute(home, ident):
    from tuning import tuner

    folder = home / "standard" / slug(ident)
    _state(folder, "running")
    try:
        frozen = json.loads((folder / "plan.json").read_bytes())
        plan = standard_plan(home, **frozen["options"])
        if plan["signature"] != frozen["signature"]:
            raise ValueError("Data, baseline or runtime changed since preview")
        panel = worker.load(plan["panel"])
        result = tuner.run_auto_tune(
            research_panel=panel,
            preset=plan["options"]["profile"],
            maxiter=plan["iterations"],
            popsize=plan["population"],
            starting_capital=plan["capital"],
            scope=plan["scope"],
        )
        passed, reasons = tuner._LAST_GATE_OUTCOME or (False, ["No gate outcome"])
        selected = dict(zip(tuner.PARAM_NAMES, map(float, result[0])))
        _state(
            folder,
            "completed",
            gates=bool(passed),
            reasons=list(reasons),
            summary=plan["summary"],
            settings={k: selected[k] for k in plan["parameters"]},
            signature=plan["signature"],
            eligible=False,
        )
    except BaseException as exc:
        _state(folder, "failed", reason=str(exc))
        raise


if __name__ == "__main__":
    from .service import home

    execute(home(), sys.argv[1])
