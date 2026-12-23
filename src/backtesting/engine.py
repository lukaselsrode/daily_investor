"""
backtesting/engine.py — BacktestEngine.

High-level entry point for all simulation runs. Orchestrates:
  load_and_precompute  →  split_price_window  →  run_backtest_report

BacktestEngine is intentionally thin — all heavy numerics live in backtest.py.
"""

from __future__ import annotations

import logging

import numpy as np

from .data_loader import load_and_precompute, split_price_window
from .results import BacktestResult, ValidationResult
from .simulator import run_backtest_report, run_simulation
from .types import BacktestReport, PrecomputedData, SimResult
from .validator import WalkForwardValidator

logger = logging.getLogger(__name__)


class BacktestEngine:
    """
    Orchestrates data loading, window splitting, simulation, and validation.

    Quick single-run:
        engine = BacktestEngine()
        result = engine.run(n_days=90)

    Walk-forward with gates:
        result = engine.run_walk_forward(n_days=90, params=my_params)
        if result.passed:
            write_config(result.report)
    """

    def __init__(self, config: dict | None = None) -> None:
        self._cfg = config
        self._validator = WalkForwardValidator(config)

    # ------------------------------------------------------------------
    # Low-level: single simulation over a precomputed dataset
    # ------------------------------------------------------------------

    def simulate(
        self,
        precomp: PrecomputedData,
        params: np.ndarray | None = None,
        **kwargs,
    ) -> SimResult:
        """Run one simulation pass. Returns a raw SimResult."""
        return run_simulation(precomp, params, **kwargs)  # type: ignore[arg-type]

    # ------------------------------------------------------------------
    # Mid-level: train + optional validation report
    # ------------------------------------------------------------------

    def run_report(
        self,
        precomp: PrecomputedData,
        params: np.ndarray,
        train_slice: slice,
        val_slice: slice | None = None,
    ) -> BacktestReport:
        """
        Run train (and optionally validation) simulation on an existing
        precomp and return a BacktestReport.
        """
        return run_backtest_report(precomp, params, train_slice, val_slice)

    # ------------------------------------------------------------------
    # High-level: load data + run report in one call
    # ------------------------------------------------------------------

    def run(
        self,
        n_days: int = 90,
        params: np.ndarray | None = None,
        mode: str | None = None,
        train_pct: float = 0.70,
        with_validation: bool = True,
        save_artifacts: bool = False,
        run_label: str | None = None,
        cluster_tracking: bool = False,
        scope: str = "overall_strategy",
        regime_scope: str = "all",
    ) -> BacktestResult:
        """
        Load data, split window, run train + optional validation, return BacktestResult.

        Args:
            n_days:          Total trading days to simulate.
            params:          Parameter vector. None → use current config defaults.
            mode:            Universe selection mode (see backtest.select_backtest_universe).
            train_pct:       Fraction of window used for training (rest = validation).
            with_validation: Whether to run the out-of-sample validation pass.
            save_artifacts:  If True, persist CSV/JSON artifacts to reports/backtests/.
            run_label:       Optional human-readable tag appended to artifact file names.
        """
        precomp = load_and_precompute(n_days, mode=mode)
        if regime_scope != "all":
            from .regime_scope import apply_regime_scope

            precomp, regime_meta = apply_regime_scope(precomp, regime_scope)
            logger.info(
                "Regime-scoped backtest: %s -> %s (%s/%s days, slice=%s:%s)",
                regime_meta["requested"],
                regime_meta["effective"],
                regime_meta["selected_days"],
                regime_meta["total_days"],
                regime_meta["start_day"],
                regime_meta["end_day"],
            )
        actual_n = precomp.prices.shape[0]

        train_slice, val_slice = split_price_window(actual_n, train_pct)
        effective_val = val_slice if with_validation else None

        report = run_backtest_report(
            precomp,
            params,
            train_slice,
            effective_val,
            cluster_tracking=cluster_tracking,
            scope=scope,
        )

        if save_artifacts:
            try:
                from .artifacts import save_backtest_result

                saved_paths = save_backtest_result(report, run_label=run_label, scope=scope)
                logger.info("Backtest artifacts saved: %s", list(saved_paths.values()))
            except Exception as exc:
                logger.warning("Could not save backtest artifacts: %s", exc)

        return BacktestResult(
            report=report,
            n_days=actual_n,
            mode=precomp.mode,
        )

    # ------------------------------------------------------------------
    # Walk-forward validation
    # ------------------------------------------------------------------

    def run_walk_forward(
        self,
        n_days: int = 90,
        params: np.ndarray | None = None,
        mode: str | None = None,
        train_pct: float = 0.70,
        backtest_cfg: dict | None = None,
        apply_flag: bool = False,
        force_apply: bool = False,
    ) -> ValidationResult:
        """
        Load data, run walk-forward split, evaluate gates.

        Returns ValidationResult — caller inspects .passed before writing config.
        Use .should_apply() to get the write-or-not decision including the
        apply_flag / force_apply / auto_apply_if_valid logic.
        """
        precomp = load_and_precompute(n_days, mode=mode)
        actual_n = precomp.prices.shape[0]

        return self._validator.split_and_validate(
            precomp=precomp,
            params=params,  # type: ignore[arg-type]
            n_days=actual_n,
            train_pct=train_pct,
            backtest_cfg=backtest_cfg,
        )
