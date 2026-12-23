"""
backtesting/validator.py — WalkForwardValidator.

Checks a train/validation BacktestReport against the configurable ABSOLUTE
validation gates (excess return, max drawdown, Sharpe) before any config write
is allowed. The caller decides whether to write config.
"""

from __future__ import annotations

from util import BACKTEST_PARAMS

from .types import BacktestReport


class WalkForwardValidator:
    """Out-of-sample gate check on the held-out window the optimizer never saw."""

    def validate_report(
        self,
        report: BacktestReport,
        backtest_cfg: dict | None = None,
    ) -> tuple[bool, list[str]]:
        """
        Check a BacktestReport against validation gates.
        Returns (passed, failure_reasons).
        These are the ABSOLUTE gates; tuner.validate_tuned_params() layers the
        incumbent-relative gates on top, and the random-window gates live only in
        the tuner (they need the incumbent param vector and a second data load).
        """
        bp = backtest_cfg if backtest_cfg is not None else BACKTEST_PARAMS

        if report.validation_result is None:
            return False, ["No validation window available — cannot validate"]

        vr = report.validation_result
        reasons: list[str] = []

        min_exc = bp.get("min_validation_excess_return", 0.0)
        val_excess = vr.total_return - report.validation_benchmark_return
        if val_excess < min_exc:
            reasons.append(f"Validation excess return {val_excess:+.2%} < {min_exc:+.2%}")

        max_dd = bp.get("max_validation_drawdown", -0.20)
        if vr.max_drawdown < max_dd:
            reasons.append(f"Validation max drawdown {vr.max_drawdown:.2%} < {max_dd:.2%}")

        min_sh = bp.get("min_validation_sharpe", 0.25)
        if vr.sharpe < min_sh:
            reasons.append(f"Validation Sharpe {vr.sharpe:.3f} < {min_sh:.3f}")

        return len(reasons) == 0, reasons
