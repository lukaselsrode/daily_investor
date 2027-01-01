"""
ui/services/backtest_service.py — Thin orchestration wrapper for backtest execution.

UI components and CLI should call these functions instead of importing
BacktestEngine or random_window_backtest directly.  This keeps the call sites
consistent and makes it easy to add caching or logging in one place.

Caching
-------
load_precomp() caches the last PrecomputedData in st.session_state keyed by
(n_days, mode, survivorship_free, require_vix).  Downloading 308 tickers from yfinance takes ~35 s; this avoids
re-downloading on every button click within the same Streamlit session as long as
the parameters haven't changed.  The cache is intentionally per-session (not
cross-session) because the underlying data files change daily.
"""

from __future__ import annotations


def load_precomp(n_days: int, mode: str | None = None, *, require_vix: bool = False):
    """Load (or return cached) PrecomputedData for the given parameters.

    Caches in st.session_state under key '_precomp_cache' so that subsequent
    runs with the same (n_days, mode) within the same Streamlit session skip the
    yfinance download. NOTE: backtests now span the FULL liquid universe
    (~2700+ symbols, max_symbols=0) so the first load is multi-minute, not seconds —
    the cache makes repeat runs instant. Call this instead of load_and_precompute()
    directly from UI code.

    require_vix: every page that tunes sets it. The load then raises when regime labels
    lack VIX, and a panel cached by a plain backtest is never handed to a tune.
    """
    from backtesting.data_loader import load_and_precompute
    from util import BACKTEST_PARAMS

    try:
        import streamlit as st

        cache = st.session_state.setdefault("_precomp_cache", {})
    except Exception:
        # Outside Streamlit context (tests, CLI): no session to cache in.
        cache = {}
    # Include the survivorship-free flag in the cache key so the UI toggle actually takes effect —
    # otherwise flipping it would return the stale precomp loaded under the previous setting.
    base = (n_days, mode, bool(BACKTEST_PARAMS.get("survivorship_free", False)))
    key = (*base, require_vix)
    if key not in cache and (*base, True) in cache:
        key = (*base, True)  # a panel that passed the check also serves a plain backtest
    if key not in cache:
        cache[key] = load_and_precompute(n_days, mode=mode, require_vix=require_vix)
    return cache[key]


def run_single_backtest(
    n_days: int,
    mode: str | None = None,
    params=None,
    save_artifacts: bool = False,
    cluster_tracking: bool = False,
    scope: str = "overall_strategy",
    regime_scope: str = "all",
):
    """Run one historical backtest window. Returns BacktestResult."""
    from backtesting.engine import BacktestEngine

    return BacktestEngine().run(
        n_days=n_days,
        mode=mode,
        params=params,
        save_artifacts=save_artifacts,
        cluster_tracking=cluster_tracking,
        scope=scope,
        regime_scope=regime_scope,
    )


def run_random_windows(
    n_days: int,
    n_windows: int,
    window_days: int,
    mode: str | None = None,
    params=None,
    seed: int = 42,
    progress_callback=None,
    scope: str = "overall_strategy",
    regime_scope: str = "all",
):
    """Sample N random windows and aggregate results. Returns RandomWindowSummary."""
    from backtesting.random_walk import random_window_backtest

    precomp = load_precomp(n_days, mode=mode)
    return random_window_backtest(
        precomp,
        params=params,
        n_windows=n_windows,
        window_days=window_days,
        seed=seed,
        progress_callback=progress_callback,
        scope=scope,
        regime_scope=regime_scope,
    )


def run_robust_scan(
    n_days: int,
    run_matrix: list[dict],
    mode: str | None = None,
    params=None,
    scope: str = "overall_strategy",
    on_cell_error: str = "skip",
    regime_scope: str = "all",
    progress_callback=None,
):
    """Load precomp for n_days then run the multi-cell robust scan. Returns RobustScanResult.

    Default on_cell_error="skip": UI pages are display-only exploration — show the
    surviving cells (failed_cells is surfaced) rather than aborting the whole scan.
    Gate/DE paths call tuning.robust_scan directly and keep its raise default.
    """
    from tuning.robust_scan import run_robust_scan as _run

    precomp = load_precomp(n_days, mode=mode)
    return _run(
        precomp,
        params=params,
        run_matrix=run_matrix,
        scope=scope,
        regime_scope=regime_scope,
        progress_callback=progress_callback,
        on_cell_error=on_cell_error,
    )
