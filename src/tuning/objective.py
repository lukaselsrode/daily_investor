"""
tuning/objective.py — Objective function factory and single-run optimizer.

make_objective():  builds the scipy-minimizable closure
_run_single():     runs differential_evolution for one objective
"""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Literal

import numpy as np

from backtesting.search_workspace import reuse_ranks
from backtesting.simulator import run_simulation
from backtesting.types import BacktestScope, PrecomputedData, SimResult
from util import BACKTEST_PARAMS

from . import telemetry
from .constants import (
    _MIN_TRADES_HARD,
    _MIN_TRADES_SOFT,
    _MIN_TRADES_SOFT_ACTIVE,
    _current_params,
    _effective_bounds,
    _expand_params,
    _get_active_indices,
    oc_force_enable_for,
)


def de_turnover_penalty(turnover: float, incumbent_turnover: float | None, bp: dict) -> float:
    """
    Incumbent-relative churn penalty for the DE objective.

    The validation gates reject any candidate whose turnover exceeds
    max_turnover_multiple x incumbent — but the optimizer used to spend most of
    its evaluations in exactly that region (the first tournament run produced
    5.5x-churn optima across the board). This penalty makes those regions
    unattractive DURING the search instead of after it:

      multiple <= soft limit            → 0 (low-turnover improvements unaffected)
      soft < multiple <= hard           → linear ramp 0 → weight
      multiple > hard                   → weight x (1 + overshoot)  (steep)

    Returns 0 when disabled, when incumbent-relative mode is off, or when the
    incumbent turnover is unavailable (the legacy trade-count penalty still
    applies in the objective either way).
    """
    if not bp.get("de_turnover_penalty_enabled", True):
        return 0.0
    if not bp.get("de_turnover_penalty_vs_incumbent", True):
        return 0.0
    if incumbent_turnover is None or incumbent_turnover <= 0:
        return 0.0
    soft = float(bp.get("de_turnover_soft_limit_multiple", 1.5))
    hard = float(bp.get("de_turnover_hard_limit_multiple", 2.5))
    weight = float(bp.get("de_turnover_penalty_weight", 1.0))
    multiple = float(turnover) / float(incumbent_turnover)
    if multiple <= soft:
        return 0.0
    if multiple <= hard:
        return weight * (multiple - soft) / max(hard - soft, 1e-9)
    return weight * (1.0 + (multiple - hard))


def gate_simulation(
    precomp: PrecomputedData,
    params: np.ndarray,
    backtest_cfg: dict,
    scope: BacktestScope = "overall_strategy",
    oc_enabled_override: bool | None = None,
) -> SimResult:
    """One simulation under the live backtest cost/contribution config — the
    shared evaluator for the post-selection gates (multi-horizon confirm and
    stress gauntlet), so their cost assumptions can never drift apart."""
    return run_simulation(
        precomp,
        params,
        backtest_cfg.get("starting_capital", 10_000.0),
        slippage_bps=backtest_cfg.get("slippage_bps", 10.0),
        commission_per_trade=backtest_cfg.get("commission_per_trade", 0.0),
        weekly_contribution=backtest_cfg.get("weekly_contribution", 0.0),
        rebalance_frequency_days=backtest_cfg.get("rebalance_frequency_days", 5),
        scope=scope,
        oc_enabled_override=oc_enabled_override,
    )


def make_objective(
    precomp: PrecomputedData,
    objective: Literal["sharpe", "calmar", "info_ratio"] = "sharpe",
    starting_capital: float = 10_000.0,
    slippage_bps: float = 0.0,
    commission_per_trade: float = 0.0,
    weekly_contribution: float = 0.0,
    rebalance_frequency_days: int = 5,
    scope: BacktestScope = "overall_strategy",
    incumbent_turnover: float | None = None,
    *,
    oc_enabled_override: bool | None = None,
    training_cache: dict | None = None,
) -> Callable[[np.ndarray], float]:
    """Return the function scipy minimizes (−metric + diversification penalty)."""
    call_count = [0]
    _min_soft = (
        _MIN_TRADES_SOFT_ACTIVE if scope == "active_sleeve_compounding" else _MIN_TRADES_SOFT
    )

    def _obj(params: np.ndarray, *, reference=None) -> float:
        # Score the display baseline with exactly the same penalties, without
        # counting it as a search evaluation or simulating it a second time.
        if reference is not None:
            result = reference
        else:
            call_count[0] += 1
            # The Sharpe and Calmar searches start from the same seeded population.
            # Share only scalar simulation outputs within that training split. Never
            # memoize a penalized score, a rounded proposal or a validation run.
            key = None
            if training_cache is not None:
                key = (
                    id(precomp),
                    starting_capital,
                    slippage_bps,
                    commission_per_trade,
                    weekly_contribution,
                    rebalance_frequency_days,
                    scope,
                    oc_enabled_override,
                    params.dtype,
                    params.shape,
                    params.tobytes(),
                )
            if training_cache is not None and key in training_cache:
                result = training_cache[key]
            else:
                result = run_simulation(
                    precomp,
                    params,
                    starting_capital,
                    slippage_bps=slippage_bps,
                    commission_per_trade=commission_per_trade,
                    weekly_contribution=weekly_contribution,
                    rebalance_frequency_days=rebalance_frequency_days,
                    scope=scope,
                    oc_enabled_override=oc_enabled_override,
                )
                if training_cache is not None and len(training_cache) < 4096:
                    training_cache[key] = SimpleNamespace(
                        **{
                            name: getattr(result, name, None)
                            for name in (
                                "total_return",
                                "trades_made",
                                "average_positions",
                                "turnover_estimate",
                                "sharpe",
                                "calmar",
                                "active_sharpe",
                                "active_calmar",
                                "active_information_ratio",
                            )
                        }
                    )

        if result.total_return < -0.95:
            return 10.0

        if scope == "active_sleeve_compounding":
            if objective == "info_ratio":
                score_val = result.active_information_ratio
            elif objective == "calmar":
                score_val = result.active_calmar
            else:
                score_val = result.active_sharpe
            score = float(score_val) if score_val is not None else 0.0
        else:
            # info_ratio (excess vs SPY) is only meaningful for the active stock sleeve;
            # at overall scope the index allocation makes it near-benchmark by construction,
            # so fall back to sharpe. Use --scope active_sleeve_compounding with info_ratio.
            if objective == "info_ratio":
                score = result.sharpe
            else:
                score = result.sharpe if objective == "sharpe" else result.calmar

        if not np.isfinite(score):
            return 10.0

        if result.trades_made < _MIN_TRADES_HARD:
            return 10.0

        penalty = 0.0
        if result.trades_made < _min_soft:
            shortfall = _min_soft - result.trades_made
            penalty = shortfall / _min_soft * 2.0

        bp = BACKTEST_PARAMS
        tp_threshold = bp.get("turnover_penalty_trade_count", 80)
        tp_weight = (
            bp.get("turnover_penalty_weight", 1.0)
            if bp.get("turnover_penalty_enabled", True)
            else 0.0
        )
        turnover_penalty = (
            max(0.0, result.trades_made - tp_threshold) / max(tp_threshold, 1) * tp_weight
        )

        # Incumbent-relative churn penalty — steer DE away from regions the
        # turnover gate will reject anyway (see de_turnover_penalty).
        churn_penalty = de_turnover_penalty(
            float(result.turnover_estimate),
            incumbent_turnover,
            bp,
        )

        diversity_penalty = max(0.0, 5.0 - result.average_positions) * 0.4

        if reference is None and call_count[0] % 50 == 0:
            _display = "active_" + objective if scope == "active_sleeve_compounding" else objective
            print(
                f"  [{call_count[0]} evals] {_display}={score:.3f} "
                f"ret={result.total_return:.1%} trades={result.trades_made} "
                f"avg_pos={result.average_positions:.1f} turn={result.turnover_estimate:.2f}"
            )
        return -score + penalty + turnover_penalty + churn_penalty + diversity_penalty

    return _obj


@reuse_ranks()
def _run_single(
    precomp: PrecomputedData,
    objective: Literal["sharpe", "calmar", "info_ratio"],
    starting_capital: float,
    maxiter: int,
    popsize: int,
    scope: BacktestScope = "overall_strategy",
    preset: str | None = None,
    *,
    training_cache: dict | None = None,
) -> tuple[np.ndarray, SimResult]:
    from scipy.optimize import differential_evolution

    bp = BACKTEST_PARAMS
    active = _get_active_indices(scope, preset=preset)
    frozen_vals = _current_params()
    eff_bounds = _effective_bounds(scope, preset=preset)
    active_bounds = [eff_bounds[i] for i in active]
    # OC slots actively searched with the exit disabled in config: force-enable it
    # for every evaluation in this run so the dimensions are live (None otherwise).
    _oc_ov = oc_force_enable_for(active)

    def _simulate(full_params: np.ndarray) -> SimResult:
        return run_simulation(
            precomp,
            full_params,
            starting_capital,
            slippage_bps=bp["slippage_bps"],
            commission_per_trade=bp["commission_per_trade"],
            weekly_contribution=bp["weekly_contribution"],
            rebalance_frequency_days=bp["rebalance_frequency_days"],
            scope=scope,
            oc_enabled_override=_oc_ov,
        )

    # Incumbent turnover anchor for the incumbent-relative churn penalty —
    # computed ONCE per optimization (one extra sim), not per evaluation.
    incumbent_turnover: float | None = None
    baseline = None
    if bp.get("de_turnover_penalty_enabled", True) and bp.get(
        "de_turnover_penalty_vs_incumbent", True
    ):
        try:
            baseline = _simulate(frozen_vals)
            incumbent_turnover = float(baseline.turnover_estimate) or None
            if incumbent_turnover:
                print(
                    f"  churn penalty anchor: incumbent turnover {incumbent_turnover:.2f} "
                    f"(soft {bp.get('de_turnover_soft_limit_multiple', 1.5)}x, "
                    f"hard {bp.get('de_turnover_hard_limit_multiple', 2.5)}x)"
                )
        except Exception as _exc:
            print(f"  churn penalty anchor unavailable ({_exc}) — incumbent-relative penalty off")

    obj_fn_full = make_objective(
        precomp,
        objective,
        starting_capital,
        slippage_bps=bp["slippage_bps"],
        commission_per_trade=bp["commission_per_trade"],
        weekly_contribution=bp["weekly_contribution"],
        rebalance_frequency_days=bp["rebalance_frequency_days"],
        scope=scope,
        incumbent_turnover=incumbent_turnover,
        oc_enabled_override=_oc_ov,
        training_cache=training_cache,
    )

    def _obj(reduced: np.ndarray) -> float:
        return obj_fn_full(_expand_params(reduced, active, frozen_vals))

    study = telemetry.current()
    anchor = None
    if study is not None:
        with telemetry.diagnostic():
            if baseline is None:
                baseline = _simulate(frozen_vals)
            anchor = -obj_fn_full(frozen_vals, reference=baseline)
    n_active = len(active)
    if n_active == 0:
        return frozen_vals, _simulate(frozen_vals)

    # DOF advisory: more active params on the same window = higher overfit risk.
    # Rule of thumb: aim for >= ~10 days of history per tuned parameter. The robust
    # multi-window objective + OOS validation gates are the real guard; this only
    # flags risk (e.g. when composing several presets into a large joint surface).
    _hist_days = int(precomp.prices.shape[0])
    _dof_ratio = _hist_days / max(n_active, 1)
    if n_active >= 12 and _dof_ratio < 10:
        print(
            f"⚠ DOF advisory: {n_active} active params over {_hist_days}d "
            f"(~{_dof_ratio:.0f} d/param). Overfit risk is high — prefer the robust "
            f"multi-window objective + OOS validation, or co-tune fewer params."
        )
    # Scale DE iterations mildly with the search dimension (population already scales
    # as popsize × n_active); aids convergence on larger composed surfaces.
    eff_maxiter = maxiter if n_active <= 8 else min(maxiter + (n_active - 8), maxiter * 2)

    # One bar per optimizer run, one tick per generation. The callback returns None,
    # so it never stops the search (DE may still converge before maxiter).
    from core.progress import open_track

    _gen_bar = open_track(eff_maxiter, f"Optimizer · {n_active} params", "generations")

    def _on_generation(intermediate_result=None, convergence=None) -> None:
        fun = getattr(intermediate_result, "fun", None)
        _gen_bar.advance(note=f"best {-float(fun):.4f}" if fun is not None else None)

    try:
        label = (
            "sharpe"
            if objective == "info_ratio" and scope != "active_sleeve_compounding"
            else objective
        )
        name = f"{label} · penalized · {_hist_days}d"
        with telemetry.track_search(
            _obj, name, anchor, active_bounds, eff_maxiter, popsize
        ) as evaluate:
            result = differential_evolution(
                evaluate,
                bounds=active_bounds,
                maxiter=eff_maxiter,
                popsize=popsize,
                tol=0.02,
                seed=42,
                workers=1,
                disp=False,
                polish=True,
                callback=_on_generation,
            )
    finally:
        _gen_bar.close()
    best_full = _expand_params(result.x, active, frozen_vals)
    sim = _simulate(best_full)
    if study is not None and study.single and baseline is not None:
        from types import SimpleNamespace

        with telemetry.diagnostic():
            study.compare(
                label,
                frozen_vals,
                best_full,
                precomp,
                SimpleNamespace(train_result=baseline, validation_result=None),
                SimpleNamespace(train_result=sim, validation_result=None),
                None,
                [],
            )
    return best_full, sim
