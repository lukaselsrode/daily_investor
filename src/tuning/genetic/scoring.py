"""Workers: frozen panel + typed decisions. No fetching, optimization or YAML writes."""

import math
import platform
from pathlib import Path

import numpy as np
import scipy

from core.paths import CONFIG_FILE, RATIOS_FILE
from tuning import checkpoint, objective
from tuning.constants import _MIN_TRADES_HARD, _current_params
from tuning.profiles import expand_run_matrix, total_simulations
from util import BACKTEST_PARAMS as BP

# No simulator can be started until the parent reserves the entire worst-case arm cost.
WINDOWS = total_simulations(expand_run_matrix("standard", "mixed"))
TRAIN_FRAC = BP.get("train_pct", 0.70)


def environment(scope):
    return {
        "source": checkpoint.code_fingerprint(),
        "runtime": [platform.python_version(), np.__version__, scipy.__version__],
        "config": checkpoint._digest(
            {"settings": Path(CONFIG_FILE).read_text(), "ratios": Path(RATIOS_FILE).read_text()}
        ),
        "experiment": checkpoint.run_identity(
            run_matrix=expand_run_matrix("standard", "mixed"),
            clusters=[],
            scope=scope,
            regime_scope="all",
            maxiter=0,
            popsize=0,
            train_frac=TRAIN_FRAC,
            baseline=_current_params(),
        ),
    }


def raw_pair(result, scope):
    prefix = "active_" if scope == "active_sleeve_compounding" else ""
    pair = [getattr(result, prefix + name) for name in ("sharpe", "calmar")]
    if any(v is None or not math.isfinite(v) for v in pair):
        raise ValueError("Incomplete Sharpe/Calmar pair")
    return [float(v) for v in pair]


def training_scores(result, scope, anchor):
    raw = raw_pair(result, scope)
    if not all(
        math.isfinite(v)
        for v in (
            result.turnover_estimate,
            result.average_positions,
            result.total_return,
            result.trades_made,
        )
    ):
        raise ValueError("Incomplete simulation")
    fitness = []
    for metric in ("sharpe", "calmar"):
        loss = objective.make_objective(None, metric, scope=scope, incumbent_turnover=anchor)
        fitness.append(float(-loss(None, reference=result)))
    return dict(
        raw=raw,
        fitness=fitness,
        trades=int(result.trades_made),
        turnover=float(result.turnover_estimate),
        feasible=bool(result.total_return >= -0.95 and result.trades_made >= _MIN_TRADES_HARD),
    )
