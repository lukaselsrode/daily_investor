"""
tuning/stability.py — StabilityAnalyzer and module-level run_stability_scan.

RESEARCH / DIAGNOSTIC ONLY — never writes config.yaml.
Runs the optimizer across multiple windows and objectives to detect
unstable or overfit parameters.
"""

from __future__ import annotations

import logging

import numpy as np

from backtesting.data_loader import load_and_precompute
from backtesting.simulator import run_backtest_report, split_price_window
from util import BACKTEST_PARAMS, STABILITY_PARAMS

from . import telemetry
from .constants import PARAM_NAMES
from .objective import _run_single
from .results import StabilityReport
from .tuner import validate_tuned_params

logger = logging.getLogger(__name__)


def run_stability_scan(
    windows: list[int] | None = None,
    objectives: list[str] | None = None,
    mode: str | None = None,
    starting_capital: float = 10_000.0,
    output_dir: str | None = None,
    *,
    on_window_error: str = "raise",
) -> dict:
    """
    Run the optimizer across multiple time windows and objectives to assess
    parameter stability and strategy robustness.

    DIAGNOSTIC ONLY — results are never applied to config.yaml.

    A window that fails to load, to optimize or to report RAISES: a table built on the
    windows that survived says nothing about the horizons that were asked for.
    on_window_error="skip" is for exploration only. It counts the failures and, if there are
    any, gives no stability table, no verdict and no report files.

    Returns a dict with:
        window_results:     list of per-window result dicts
        stability_df:       pd.DataFrame of per-parameter stability metrics
        output_paths:       dict of file paths written to output_dir
        requested_windows:  list of horizons asked for
        failed_windows:     dict of horizon -> reason
    """
    if on_window_error not in ("raise", "skip"):
        raise ValueError(f"on_window_error must be 'raise' or 'skip', got {on_window_error!r}")
    try:
        from scipy.optimize import differential_evolution  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("scipy is required. Install: pip install scipy") from exc

    from reporting import compute_parameter_stability, generate_all_reports

    sp = STABILITY_PARAMS
    bp = BACKTEST_PARAMS
    windows = windows or sp["windows"]
    objectives = objectives or sp["objectives"]
    output_dir = output_dir or sp["output_dir"]
    maxiter = sp["scan_maxiter"]
    popsize = sp["scan_popsize"]
    cv_thr = sp["unstable_cv_threshold"]
    spread_thr = sp["unstable_spread_threshold"]

    print(
        f"\n{'=' * 64}\n"
        f"STABILITY SCAN — RESEARCH / DIAGNOSTIC ONLY\n"
        f"Never modifies config.yaml.\n"
        f"Windows in days: {', '.join(map(str, windows))}\n"
        f"Objectives: {', '.join(objectives)}\n"
        f"Output: {output_dir}\n"
        f"{'=' * 64}\n"
    )

    window_results: list[dict] = []
    failed: dict[int, str] = {}

    def _window_failed(n_days: int, step: str, exc: Exception) -> None:
        if on_window_error == "raise":
            raise RuntimeError(
                f"stability scan: the {n_days}d window failed ({step}: {exc}). The scan gives no "
                "result on a partial window set. Pass on_window_error='skip' only to explore."
            ) from exc
        failed[n_days] = f"{step}: {exc}"
        print(f"  ⚠ {n_days}d window failed ({step}: {exc})")

    for w_idx, n_days in enumerate(windows):
        print(f"\n[{w_idx + 1}/{len(windows)}] Window: {n_days}d …")

        try:
            precomp = load_and_precompute(n_days, mode=mode, require_vix=True)
        except Exception as e:
            _window_failed(n_days, "load", e)
            continue

        train_sl, val_sl = split_price_window(n_days, bp.get("train_pct", 0.70))

        # The canonical slicer — a hand-rolled field list here silently left newer
        # per-day panels (PIT factors, dollar volume, VIX, dates) in full-load coordinates.
        from backtesting.regime_scope import slice_precomp

        tune_precomp = slice_precomp(precomp, train_sl)

        per_obj: dict = {}
        try:
            for obj in objectives:
                print(f"  Optimizing {obj} …", end=" ", flush=True)
                params, result = _run_single(
                    tune_precomp,
                    obj,
                    starting_capital,
                    maxiter,
                    popsize,  # type: ignore[arg-type]
                )
                per_obj[obj] = {"params": params, "result": result}
                print(
                    f"Return {result.total_return:+.1%}  "
                    f"{obj}={result.sharpe if obj == 'sharpe' else result.calmar:+.3f}  "
                    f"Opens {result.trades_made:,}"
                )
        except Exception as e:
            _window_failed(n_days, f"optimize {obj}", e)
            continue

        avg_params = np.mean([v["params"] for v in per_obj.values()], axis=0)

        try:
            report = run_backtest_report(precomp, avg_params, train_sl, val_sl)
            vr = report.validation_result
            val_passed, reasons = validate_tuned_params(report, bp)
            val_excess = (vr.total_return - report.validation_benchmark_return) if vr else 0.0
            val_sharpe = vr.sharpe if vr else 0.0
            val_drawdown = vr.max_drawdown if vr else 0.0
            avg_result = report.train_result
            if (study := telemetry.current()) is not None:
                with telemetry.diagnostic():
                    study.report(
                        precomp,
                        avg_params,
                        report,
                        f"{n_days}d scan",
                        val_passed,
                        reasons,
                        note="Absolute validation only. Each horizon fits a different vector.",
                    )
        except Exception as e:
            _window_failed(n_days, "report", e)
            continue

        sharpe_p = per_obj.get("sharpe", {})
        calmar_p = per_obj.get("calmar", {})
        sc_spread_vec = []
        if (
            sharpe_p
            and calmar_p
            and sharpe_p.get("params") is not None
            and calmar_p.get("params") is not None
        ):
            sc_spread_vec = np.abs(sharpe_p["params"] - calmar_p["params"])
        unstable_count = int(np.sum(sc_spread_vec > spread_thr)) if len(sc_spread_vec) else 0

        window_results.append(
            {
                "window": n_days,
                "params_avg": avg_params,
                "params_sharpe": sharpe_p["params"] if sharpe_p else None,
                "params_calmar": calmar_p["params"] if calmar_p else None,
                "result_sharpe": sharpe_p["result"] if sharpe_p else None,
                "result_calmar": calmar_p["result"] if calmar_p else None,
                "val_excess_return": val_excess,
                "val_sharpe": val_sharpe,
                "val_drawdown": val_drawdown,
                "turnover": avg_result.turnover_estimate,
                "trades": avg_result.trades_made,
                "unstable_params": unstable_count,
                "validation_passed": val_passed,
            }
        )

        status = "✓ passed" if val_passed else "✗ failed"
        print(
            f"  Validation: {status}  ·  Excess return {val_excess:+.2%}  "
            f"Sharpe {val_sharpe:+.3f}\n"
            f"  Unstable settings: {unstable_count:,}"
        )

    counts = {"requested_windows": list(windows), "failed_windows": failed}
    if failed or not window_results:
        import pandas as pd

        print(
            f"\n⚠ {len(failed)} of {len(windows)} requested windows failed: "
            f"{', '.join(f'{d}d' for d in failed)}. Partial scan: no stability table, no verdict, "
            "no report files. Not evidence."
        )
        return {
            "window_results": window_results,
            "stability_df": pd.DataFrame(),
            "output_paths": {},
            **counts,
        }

    stability_df = compute_parameter_stability(
        window_results, PARAM_NAMES, cv_threshold=cv_thr, spread_threshold=spread_thr
    )

    n_unstable = (
        int((stability_df["stability"] == "UNSTABLE").sum()) if not stability_df.empty else 0
    )
    max_allow = sp["max_unstable_params"]

    print(f"\n{'=' * 64}")
    print(f"Stability scan complete: {len(window_results)} of {len(windows)} requested windows")
    print(f"Unstable parameters: {n_unstable} (threshold: {max_allow})")
    if n_unstable > max_allow:
        print(f"⚠ {n_unstable} unstable params exceed max_unstable_params={max_allow}")
        print("  Consider fixing the most volatile params and re-tuning.")
    else:
        print("✓ Parameter count within stability budget.")
    print(f"{'=' * 64}")

    if (study := telemetry.current()) is not None:
        with telemetry.diagnostic():
            study.history = {row["param"]: row for row in stability_df.to_dict("records")}
            study.source = f"This scan · {len(window_results)} windows"
    output_paths = generate_all_reports(window_results, stability_df, PARAM_NAMES, output_dir)

    print("\nOutputs written:")
    for label, path in output_paths.items():
        print(f"  {label}: {path}")

    return {
        "window_results": window_results,
        "stability_df": stability_df,
        "output_paths": output_paths,
        **counts,
    }


class StabilityAnalyzer:
    """
    Multi-window, multi-objective parameter stability scanner.

    Output:
      - StabilityReport with per-window results and stability_df
      - CSV summary per parameter (mean, stddev, CV across windows)
      - Heatmap PNGs (requires matplotlib)
      - Human-readable robustness report
      - Instability flags: STABLE / MODERATELY_STABLE / UNSTABLE
    """

    def scan(
        self,
        windows: list[int] | None = None,
        mode: str | None = None,
        output_dir: str | None = None,
        on_window_error: str = "raise",
    ) -> StabilityReport:
        raw = run_stability_scan(
            windows=windows,
            mode=mode,
            output_dir=output_dir,
            on_window_error=on_window_error,
        )
        return StabilityReport(
            window_results=raw.get("window_results", []),
            stability_df=raw.get("stability_df"),
            output_paths=raw.get("output_paths", {}),
            failed_windows=raw.get("failed_windows", {}),
        )
