"""
backtesting/engine.py — BacktestEngine.

High-level entry point for all simulation runs. Orchestrates:
  load_and_precompute  →  split_price_window  →  run_backtest_report

BacktestEngine is intentionally thin — all heavy numerics live in backtest.py.
"""

from __future__ import annotations

import logging

import numpy as np

from .data_loader import load_and_precompute
from .results import BacktestResult
from .simulator import run_backtest_report, split_price_window

logger = logging.getLogger(__name__)


class BacktestEngine:
    """
    Orchestrates data loading, window splitting, and simulation.

        result = BacktestEngine().run(n_days=90)
    """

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

        from core import progress

        if progress.observation_scope() is not None:
            progress.stage(
                "Simulate",
                f"{train_slice.stop} training · {actual_n - train_slice.stop if with_validation else 0} validation days",
            )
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
            dates=tuple(precomp.dates) if precomp.dates is not None else (),
            benchmark=precomp.benchmark_symbol,
        )
