"""Calendar-only V3 planning on an already isolated prefix. No loader or simulator."""

from __future__ import annotations

from datetime import date
from itertools import pairwise

from backtesting.regime_scope import FEATURE_WARMUP_DAYS
from backtesting.simulator import split_price_window
from backtesting.types import PrecomputedData
from tuning.constants import _MIN_TRADES_HARD
from tuning.genetic import scoring
from tuning.profiles import expand_run_matrix, total_simulations
from tuning.staged_tune import _shifted_run_matrix, confirmation_preflight

_LAST_SESSION = date(2025, 6, 4)
_RANKING_PERIODS = 2
# Design length in docs/genetic-v3-manifest.json, not an adequacy threshold.
_RANKING_SESSIONS = 200


def _sessions(panel: PrecomputedData) -> int:
    n = len(panel.prices)
    if panel.dates is not None:
        dates = [date.fromisoformat(str(d)) for d in panel.dates]
        if len(dates) != n or any(a >= b for a, b in pairwise(dates)):
            raise ValueError("Expected aligned, strictly increasing sessions")
        if dates and dates[-1] > _LAST_SESSION:
            raise ValueError("Exclude inspected history before planning")
    return n


def _blocks(stop: int) -> tuple[slice, slice, slice]:
    middle = stop - _RANKING_SESSIONS
    first = middle - _RANKING_SESSIONS
    return slice(FEATURE_WARMUP_DAYS, first), slice(first, middle), slice(middle, stop)


def diagnostic_windows(panel: PrecomputedData) -> dict[str, slice]:
    """Disjoint incumbent-only diagnostics, NOT the split used for nomination."""
    n = _sessions(panel)
    # Only longer blocks; never repeat V2's sparse 100-session experiment.
    if n - FEATURE_WARMUP_DAYS < (1 + _RANKING_PERIODS) * _RANKING_SESSIONS:
        return {}
    return {f"block_{i}": s for i, s in enumerate(_blocks(n), start=1)}


def plan(panel: PrecomputedData) -> dict:
    """Necessary calendar/capacity conditions only; trade sufficiency is not inferred."""
    n = _sessions(panel)
    frac = scoring.TRAIN_FRAC
    if frac != 0.70:
        raise ValueError("Expected the locked V2 train fraction")
    matrix = _shifted_run_matrix(expand_run_matrix("standard", "mixed"))
    specs = sorted({(cell["horizon_days"], cell["n_windows"]) for cell in matrix})
    evaluation_min = max(horizon + draws - 1 for horizon, draws in specs)
    # Every stock open consumes one slot. The counter resets only at the next
    # rebalance interval, even if several buy passes run. Day zero can buy.
    cap = scoring.BP["max_trades_per_week"]
    cadence = scoring.BP["rebalance_frequency_days"]
    if min(cap, cadence) <= 0:
        raise ValueError("Expected positive trade capacity and rebalance cadence")
    block_min = 1 + ((_MIN_TRADES_HARD - 1) // cap) * cadence
    train_min = FEATURE_WARMUP_DAYS + block_min + _RANKING_PERIODS * _RANKING_SESSIONS

    # Use the actual integer split, not ceil(evaluation_min / (1 - frac)).
    def minimum(train: int) -> int:
        size = train + evaluation_min
        while True:
            split = split_price_window(size, frac)[1].start
            if split >= train and size - split >= evaluation_min:
                return size
            size += 1

    required = minimum(train_min)
    required_split = split_price_window(required, frac)[1].start
    ranking = _RANKING_PERIODS * _RANKING_SESSIONS
    split = int(n * frac)
    evaluation = n - split
    refusal = None
    try:
        checked, _, checked_matrix = confirmation_preflight(panel, train_frac=frac)
    except ValueError as exc:
        refusal = str(exc)
    else:
        if checked != split or checked_matrix != matrix:
            raise ValueError("Judge and calendar planner disagree")
    feasible = refusal is None and split >= train_min and _RANKING_SESSIONS >= block_min
    spans = {}
    if feasible:
        discovery, first, second = _blocks(split)
        spans = {
            "context": [0, FEATURE_WARMUP_DAYS],
            "discovery": [discovery.start, discovery.stop],
            "ranking": [first.start, second.stop],
            "ranking_subperiods": [[first.start, first.stop], [second.start, second.stop]],
            "evaluation": [split, n],
        }
    return {
        "sessions": n,
        "train_fraction": frac,
        "split": split,
        "warmup_sessions": FEATURE_WARMUP_DAYS,
        "warmed_training_sessions": max(0, split - FEATURE_WARMUP_DAYS),
        "ranking_subperiods_required": _RANKING_PERIODS,
        "ranking_subperiod_sessions": _RANKING_SESSIONS,
        "hard_opens": _MIN_TRADES_HARD,
        "max_opens_per_interval": cap,
        "rebalance_sessions": cadence,
        "discovery_min_sessions_by_capacity": block_min,
        "ranking_min_sessions_by_capacity": _RANKING_PERIODS * block_min,
        "evaluation_sessions": evaluation,
        "evaluation_min_sessions": evaluation_min,
        "evaluation_shortfall": max(0, evaluation_min - evaluation),
        "judge_min_sessions": minimum(FEATURE_WARMUP_DAYS + 1),
        "required_sessions": required,
        "minimum_design_sessions": {
            "context": FEATURE_WARMUP_DAYS,
            "discovery_warmed": required_split - ranking - FEATURE_WARMUP_DAYS,
            "ranking": ranking,
            "evaluation": required - required_split,
        },
        "shortfall_sessions": max(0, required - n),
        "cells": len(matrix),
        "windows_per_arm": total_simulations(matrix),
        "seeds": sorted({cell["seed"] for cell in matrix}),
        "starts": [
            {"horizon": h, "required_per_seed": k, "available": max(0, evaluation - h + 1)}
            for h, k in specs
        ],
        "calendar_spans": spans,
        "preflight_error": refusal,
        "feasible": feasible,
        "trade_sufficiency": None,
    }
