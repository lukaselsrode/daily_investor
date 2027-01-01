"""
backtesting/random_walk.py — Randomized walk-forward backtest engine.

Samples N random windows of M trading days from a pre-loaded PrecomputedData,
runs the strategy simulation on each, and computes a robust_score that rewards
consistency across many market regimes rather than one lucky historical window.

Public API
----------
random_window_backtest(precomp, params, n_windows, window_days, seed, ...) -> RandomWindowSummary
compute_robust_score(summary) -> float

robust_score formula
---------------------
  robust_score =
      median_excess_return
    + W_SHARPE      * median_sharpe
    + W_PCT_BEATING * pct_beating_benchmark
    - W_DRAWDOWN    * abs(worst_decile_drawdown)
    - W_TURNOVER    * median_turnover
    - W_STD_EXCESS  * std_excess_return

  Rewards:  excess return vs SPY (the dominant term), risk-adjusted performance,
  consistency. Penalizes: deep drawdowns, high turnover, return volatility.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from util import BACKTEST_PARAMS

from .cluster_tracker import cluster_window
from .regime_scope import eligible_window_starts, regime_labels, slice_precomp
from .search_workspace import simulation_counts
from .simulator import run_simulation
from .types import BacktestScope, PrecomputedData

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class WindowResult:
    """Metrics for a single random backtest window."""

    window_id: int
    start_day: int
    end_day: int
    strategy_return: float
    benchmark_return: float
    excess_return: float
    sharpe: float
    max_drawdown: float
    calmar: float
    turnover: float
    trades: int
    avg_positions: float
    wins_benchmark: bool
    # Equity curves — stored for fan chart visualization
    equity_curve: np.ndarray | None = None
    benchmark_equity: np.ndarray | None = None
    # Active sleeve metrics — populated when scope == "active_sleeve_compounding"
    active_return: float | None = None
    active_excess_return: float | None = None
    active_sharpe: float | None = None
    active_drawdown: float | None = None
    active_equity_curve: np.ndarray | None = None
    wins_benchmark_active: bool | None = None
    # Active-sleeve turnover (trade notional / avg sleeve value); None when the
    # simulator does not expose it.
    active_turnover: float | None = None
    # SimResult.terminal_liquidation of this window (D11 counters).
    terminal_liquidation: dict | None = None
    # SimResult.archetype_classification_failures of this window (D18).
    archetype_classification_failures: int = 0
    # SimResult.cached_basis_holdings of this window (D31).
    cached_basis_holdings: int = 0


@dataclass
class RandomWindowSummary:
    """Aggregated results across all random windows."""

    n_windows: int
    window_days: int
    params_used: np.ndarray
    scope: BacktestScope = "overall_strategy"
    window_results: list[WindowResult] = field(default_factory=list)
    # Per-metric summaries
    median_strategy_return: float = 0.0
    median_benchmark_return: float = 0.0
    median_excess_return: float = 0.0
    median_sharpe: float = 0.0
    median_drawdown: float = 0.0
    median_calmar: float = 0.0
    median_turnover: float = 0.0
    pct_beating_benchmark: float = 0.0
    worst_decile_return: float = 0.0
    worst_decile_drawdown: float = 0.0
    std_excess_return: float = 0.0
    robust_score: float = 0.0
    # Active sleeve aggregate metrics — populated when scope == "active_sleeve_compounding"
    median_active_excess_return: float | None = None
    median_active_sharpe: float | None = None
    pct_active_beating_benchmark: float | None = None
    worst_decile_active_drawdown: float | None = None
    active_robust_score: float | None = None
    # Provenance + methodology disclosure: which config produced this, how many
    # windows were requested vs failed, and how overlapped/independent the sampled
    # windows actually are (windows are drawn with replacement-free STARTS but may
    # overlap in DAYS — stats below quantify it; treat sign tests accordingly).
    config_hash: str = ""
    n_total_days: int = 0
    requested_windows: int = 0
    n_failed_windows: int = 0
    mean_window_overlap: float = 0.0
    distinct_day_coverage: float = 1.0
    # Sum over the windows; a name failing in two windows counts twice.
    archetype_classification_failures: int = 0
    cached_basis_holdings: int = 0

    def to_dataframe(self) -> pd.DataFrame:
        if not self.window_results:
            return pd.DataFrame()
        rows = [
            {
                "window_id": w.window_id,
                "start_day": w.start_day,
                "end_day": w.end_day,
                "strategy_return": w.strategy_return,
                "benchmark_return": w.benchmark_return,
                "excess_return": w.excess_return,
                "sharpe": w.sharpe,
                "calmar": w.calmar,
                "max_drawdown": w.max_drawdown,
                "turnover": w.turnover,
                "trades": w.trades,
                "avg_positions": w.avg_positions,
                "beats_benchmark": w.wins_benchmark,
            }
            for w in self.window_results
        ]
        return pd.DataFrame(rows)

    def summary_dict(self) -> dict:
        return {
            "n_windows": self.n_windows,
            "window_days": self.window_days,
            "median_return": f"{self.median_strategy_return:+.1%}",
            "median_benchmark": f"{self.median_benchmark_return:+.1%}",
            "median_excess": f"{self.median_excess_return:+.1%}",
            "median_sharpe": f"{self.median_sharpe:.3f}",
            "median_drawdown": f"{self.median_drawdown:.1%}",
            "pct_beating": f"{self.pct_beating_benchmark:.0%}",
            "worst_decile_return": f"{self.worst_decile_return:+.1%}",
            "worst_decile_dd": f"{self.worst_decile_drawdown:.1%}",
            "std_excess": f"{self.std_excess_return:.3f}",
            "robust_score": f"{self.robust_score:.4f}",
            "config_hash": self.config_hash,
            "requested_windows": self.requested_windows,
            "n_failed_windows": self.n_failed_windows,
            "archetype_classification_failures": self.archetype_classification_failures,
            "cached_basis_holdings": self.cached_basis_holdings,
            "mean_window_overlap": f"{self.mean_window_overlap:.2f}",
            "distinct_day_coverage": f"{self.distinct_day_coverage:.2f}",
        }


# ---------------------------------------------------------------------------
# Robust score
# ---------------------------------------------------------------------------

# Term weights — terms must be in COMPARABLE UNITS so median excess-vs-SPY dominates
# the ranking (project rule: results are judged on excess vs SPY, never isolated
# Sharpe/Calmar). On real 45-60d windows median_excess is a per-window return ~±0.05
# while annualized short-window sharpe is ~±2: the old 0.50 sharpe weight made the
# score ~95% Sharpe. 0.05 * sharpe (~±0.10) and 0.10 * pct_beating (~0-0.10) keep
# both as tie-breakers of the same magnitude as the excess term, not its master.
ROBUST_W_SHARPE = 0.05
ROBUST_W_PCT_BEATING = 0.10
ROBUST_W_DRAWDOWN = 0.50
ROBUST_W_TURNOVER = 0.25
ROBUST_W_STD_EXCESS = 0.25


def compute_robust_score(
    median_excess: float,
    median_sharpe: float,
    pct_beating: float,
    worst_decile_dd: float,
    median_turnover: float,
    std_excess: float,
) -> float:
    """
    Combines multiple robustness signals into a single scalar. Higher is better.

    median excess-vs-SPY is the dominant reward term; sharpe and pct_beating are
    deliberately down-weighted (ROBUST_W_SHARPE / ROBUST_W_PCT_BEATING) so they act
    as same-magnitude tie-breakers rather than swamping a per-window return ~±0.05
    with an annualized Sharpe ~±2 — see the weight-constant comment above.
    """
    return (
        median_excess
        + ROBUST_W_SHARPE * median_sharpe
        + ROBUST_W_PCT_BEATING * pct_beating
        - ROBUST_W_DRAWDOWN * abs(worst_decile_dd)
        - ROBUST_W_TURNOVER * median_turnover
        - ROBUST_W_STD_EXCESS * std_excess
    )


# ---------------------------------------------------------------------------
# Precomp window slicer — the ONE canonical implementation lives in regime_scope.
# Re-exported under the old private name for callers (research/regime_sizing).
# ---------------------------------------------------------------------------

_slice_precomp = slice_precomp


class _WindowSlices:
    """Bounded views of ONE immutable substrate, never simulation outputs.

    Stable slice identity lets cluster_tracker reuse its walk-forward fits. It
    still owns the label cache and keys it by actual rebalance days and k.
    """

    def __init__(self):
        self.source: PrecomputedData | None = None
        self.prepared: PrecomputedData | None = None
        self.views: dict[tuple[int, int], PrecomputedData] = {}
        self.starts: dict[tuple[int, str], np.ndarray] = {}
        self.cluster_rows: dict[tuple[int, int], np.ndarray] = {}

    def eligible(self, source: PrecomputedData, days: int, scope: str) -> np.ndarray:
        if source is not self.source:
            self.starts.clear()
            self.views.clear()
            self.prepared = None
            self.source = source
        # Only scoped draws need the expensive frozen classifier. Keep the
        # normal all-days path (including its short-history warnings) intact.
        if scope == "all":
            return eligible_window_starts(source, days, scope)[0]
        key = days, scope
        if key not in self.starts:
            starts = eligible_window_starts(source, days, scope)[0]
            if len(self.starts) >= 16:
                self.starts.pop(next(iter(self.starts)))
            self.starts[key] = starts
        return self.starts[key]

    def prepare(self, source: PrecomputedData) -> PrecomputedData:
        # Re-evaluate missing labels once per scan: the active classifier
        # can change independently of the frozen eligibility classifier.
        prepared = source
        if source.regime_labels_daily is None:
            labels = regime_labels(source)
            if (
                source is self.source
                and self.prepared is not None
                and np.array_equal(self.prepared.regime_labels_daily, labels)
            ):
                return self.prepared
            prepared = source._replace(regime_labels_daily=labels)
        if prepared is not self.prepared:
            self.views.clear()
            self.cluster_rows.clear()
            self.prepared = prepared
        return prepared

    def window(self, source: PrecomputedData, start: int, end: int) -> PrecomputedData:
        if source is not self.prepared:
            return _slice_precomp(source, slice(start, end))
        key = start, end
        if key not in self.views:
            view = _slice_precomp(source, slice(start, end))
            # Cover both standard matrices without retaining arbitrary custom grids.
            if len(self.views) >= 512:
                self.views.pop(next(iter(self.views)))
            self.views[key] = view
        return self.views[key]


class _WindowScan:
    """One fixed vector/config/schedule. Only the slices can outlive this scan."""

    def __init__(self, slices: _WindowSlices):
        self.slices = slices
        self.prepared: PrecomputedData | None = None
        self.results: dict[tuple[int, int], WindowResult] = {}


# ---------------------------------------------------------------------------
# Core engine
# ---------------------------------------------------------------------------


def random_window_backtest(
    precomp: PrecomputedData,
    params: np.ndarray,
    n_windows: int = 20,
    window_days: int = 60,
    seed: int = 42,
    starting_capital: float | None = None,
    weekly_contribution: float | None = None,
    slippage_bps: float | None = None,
    commission_per_trade: float | None = None,
    rebalance_frequency_days: int | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    scope: BacktestScope = "overall_strategy",
    regime_scope: str = "all",
    on_window_error: str = "raise",
    oc_enabled_override: bool | None = None,
    *,
    _scan: _WindowScan | None = None,
) -> RandomWindowSummary:
    """
    Sample n_windows random sub-windows of window_days each from precomp and
    run the strategy simulation on each. Returns aggregated metrics and
    per-window results.

    Args:
        precomp:                  Precomputed data (must have >= window_days + 1 rows).
        params:                   Strategy parameter vector. None → the FULL live-config
                                  vector (tuning.constants._current_params).
        n_windows:                Number of random windows to evaluate.
        window_days:              Length of each window in trading days.
        seed:                     Random seed for reproducibility.
        starting_capital:         Capital deployed at the start of each window.
                                  None → backtest.starting_capital from config.
        weekly_contribution:      Cash added each rebalance cycle.
                                  None → backtest.weekly_contribution from config.
        slippage_bps:             Slippage in basis points per trade.
        commission_per_trade:     Fixed commission per trade.
        rebalance_frequency_days: Days between rebalance cycles.
        progress_callback:        Optional callable(current, total) for UI progress.

    Returns:
        RandomWindowSummary with per-window results and aggregate statistics.
    """
    n_total = precomp.prices.shape[0]

    if params is None:
        # The FULL live vector, as run_backtest_report does. The 16-slot
        # get_default_params() silently dropped every slot past 15 — the regime tilt,
        # candidate filters and sizing/exit overrides — so the "default" run was not
        # the configured strategy.
        from tuning.constants import _current_params

        params = _current_params()

    # Robust scores must be measured under the same capital/contribution schedule as
    # gate_simulation (tuning/objective.py). The old $10k / $0-per-week defaults scored
    # a lump-sum strategy that the live account — which deploys weekly — never runs.
    if starting_capital is None:
        starting_capital = float(BACKTEST_PARAMS.get("starting_capital", 10_000.0))
    if weekly_contribution is None:
        weekly_contribution = float(BACKTEST_PARAMS.get("weekly_contribution", 0.0))
    # Cost/cadence defaults follow config like capital does, so robust scores and
    # the tuning gates (tuning/objective.gate_simulation, config-sourced) can never
    # drift apart when cfg changes — the old hardcoded 10bps/5d only matched by luck.
    if slippage_bps is None:
        slippage_bps = float(BACKTEST_PARAMS.get("slippage_bps", 10.0))
    if commission_per_trade is None:
        commission_per_trade = float(BACKTEST_PARAMS.get("commission_per_trade", 0.0))
    if rebalance_frequency_days is None:
        rebalance_frequency_days = int(BACKTEST_PARAMS.get("rebalance_frequency_days", 5))

    if n_total < window_days + 1:
        raise ValueError(
            f"PrecomputedData has only {n_total} days; need at least {window_days + 1} "
            f"for window_days={window_days}."
        )

    rng = np.random.default_rng(seed)
    # Do not let an invalid slice index (e.g. 10.0) alias a valid integer key.
    if not isinstance(window_days, (int, np.integer)):
        _scan = None
    if _scan is None:
        eligible_starts, _regime_meta = eligible_window_starts(precomp, window_days, regime_scope)
    else:
        eligible_starts = _scan.slices.eligible(precomp, window_days, regime_scope)
    # ALWAYS attach point-in-time regime labels computed on the FULL load before slicing.
    # Short sliced windows have no 200DMA history of their own, so without precomputed
    # labels every day of every window would default to "bullish" — structurally
    # disabling regime tilts/defensive logic in exactly this harness.
    if _scan is not None:
        if _scan.prepared is None:
            _scan.prepared = _scan.slices.prepare(precomp)
        precomp = _scan.prepared
    elif precomp.regime_labels_daily is None:
        precomp = precomp._replace(regime_labels_daily=regime_labels(precomp))
    n_possible = len(eligible_starts)

    if n_possible <= 0:
        raise ValueError(
            f"No valid start indices for window_days={window_days} with {n_total} total days "
            f"and regime_scope={regime_scope!r}."
        )

    actual_n = min(n_windows, n_possible)
    if actual_n < n_windows:
        logger.warning(
            "Only %d unique start positions available (requested %d windows). Using %d.",
            n_possible,
            n_windows,
            actual_n,
        )

    # Sample without replacement from eligible starts (actual_n <= n_possible).
    raw_positions = rng.choice(n_possible, size=actual_n, replace=False)
    start_indices = sorted(int(eligible_starts[pos]) for pos in set(int(p) for p in raw_positions))[
        :actual_n
    ]

    if on_window_error not in ("raise", "skip"):
        raise ValueError(f"on_window_error must be 'raise' or 'skip', got {on_window_error!r}")

    results: list[WindowResult] = []
    n_failed = 0
    counts = simulation_counts.get()

    for wid, start in enumerate(start_indices):
        if progress_callback is not None:
            progress_callback(wid, len(start_indices))

        end = start + window_days
        s = slice(start, end)

        try:
            if _scan is None:
                win_precomp = _slice_precomp(precomp, s)
            else:
                cached = _scan.results.get((start, end))
                if cached is not None:
                    # Each draw still owns its position in this cell and its
                    # mutable curves, even if another seed drew the same span.
                    draw = deepcopy(cached)
                    draw.window_id = wid
                    results.append(draw)
                    if counts is not None:
                        counts.hits += 1
                    continue
                win_precomp = _scan.slices.window(precomp, start, end)
            # archetype_aware is left at its config-following default on purpose: the
            # robust scan must simulate the same per-archetype exit ladder live runs.
            context = (
                cluster_window(win_precomp, start, _scan.slices.cluster_rows)
                if _scan is not None and precomp is _scan.slices.prepared
                else nullcontext()
            )
            with context:
                if counts is not None:
                    counts.sims += 1
                sim = run_simulation(
                    win_precomp,
                    params,
                    starting_capital=starting_capital,
                    slippage_bps=slippage_bps,
                    commission_per_trade=commission_per_trade,
                    weekly_contribution=weekly_contribution,
                    rebalance_frequency_days=rebalance_frequency_days,
                    scope=scope,
                    oc_enabled_override=oc_enabled_override,
                )

            bench_arr = precomp.benchmark_prices[s]
            if len(bench_arr) >= 2 and np.isfinite(bench_arr).all() and bench_arr[0] > 0:
                bench_ret = float(bench_arr[-1] / bench_arr[0]) - 1.0
            else:
                # A broken benchmark is a FAILED window, not a 0% benchmark: the old
                # fallback scored the window's excess as its raw return — silent and
                # flattering in exactly one direction.
                raise ValueError(
                    f"benchmark prices invalid in window days {start}-{end} "
                    "(NaN or non-positive start)"
                )

            excess = sim.total_return - bench_ret

            # Build indexed benchmark equity for this window
            bench_win = precomp.benchmark_prices[s]
            bench_eq = (bench_win / max(bench_win[0], 1e-9)) if len(bench_win) > 0 else None

            results.append(
                WindowResult(
                    window_id=wid,
                    start_day=start,
                    end_day=end,
                    strategy_return=sim.total_return,
                    benchmark_return=bench_ret,
                    excess_return=excess,
                    sharpe=sim.sharpe,
                    max_drawdown=sim.max_drawdown,
                    calmar=sim.calmar,
                    turnover=sim.turnover_estimate,
                    trades=sim.trades_made,
                    avg_positions=sim.average_positions,
                    wins_benchmark=excess > 0,
                    # Contribution-adjusted curve when the sim exposes it: the raw
                    # daily_values include deposits, which inflated the fan chart vs
                    # the pure-price benchmark overlay (~$400/week looked like alpha).
                    equity_curve=(
                        _ca.copy()
                        if (_ca := getattr(sim, "ca_equity_curve", None)) is not None
                        and len(_ca) > 0
                        else (sim.equity_curve.copy() if len(sim.equity_curve) > 0 else None)
                    ),
                    benchmark_equity=bench_eq,
                    active_return=sim.active_total_return,
                    active_excess_return=sim.active_excess_return,
                    active_sharpe=sim.active_sharpe,
                    active_drawdown=sim.active_max_drawdown,
                    active_equity_curve=(
                        sim.active_equity_curve.copy()
                        if sim.active_equity_curve is not None and len(sim.active_equity_curve) > 0
                        else None
                    ),
                    wins_benchmark_active=(
                        sim.active_excess_return > 0
                        if sim.active_excess_return is not None
                        else None
                    ),
                    active_turnover=getattr(sim, "active_turnover_estimate", None),
                    terminal_liquidation=getattr(sim, "terminal_liquidation", None),
                    archetype_classification_failures=getattr(
                        sim, "archetype_classification_failures", 0
                    ),
                    cached_basis_holdings=getattr(sim, "cached_basis_holdings", 0),
                )
            )
            if _scan is not None:
                # Index only completed, validated results already held by summaries.
                _scan.results[start, end] = results[-1]
        except Exception as exc:
            if on_window_error == "raise":
                # Silently dropping failed windows scored configs on SURVIVOR windows:
                # a challenger that crashes on exactly its stress windows would be
                # judged on the easy remainder, unpaired from the incumbent's set.
                # The DE objective catches this and ranks the vector as a crash-score.
                raise RuntimeError(
                    f"Random window {wid} (days {start}-{end}) failed; refusing to "
                    f"score on a partial window set. Pass on_window_error='skip' only "
                    f"for exploratory runs."
                ) from exc
            n_failed += 1
            logger.warning("Window %d (days %d–%d) failed: %s", wid, start, end, exc)
            continue

    if not results:
        raise RuntimeError(
            "All random windows failed. Check data quality and window_days vs n_total."
        )
    if n_failed:
        logger.error(
            "%d of %d windows FAILED and were skipped — metrics cover a reduced window "
            "set; do NOT compare this summary against a run with a different set.",
            n_failed,
            len(start_indices),
        )

    returns = np.array([r.strategy_return for r in results])
    excess_arr = np.array([r.excess_return for r in results])
    sharpes = np.array([r.sharpe for r in results])
    dds = np.array([r.max_drawdown for r in results])
    calmars = np.array([r.calmar for r in results])
    turns = np.array([r.turnover for r in results])
    benches = np.array([r.benchmark_return for r in results])

    # method="lower": at n=20 the default linear interpolation of the 10th percentile
    # (index 1.9) put ZERO weight on the single worst window — the robust score's only
    # tail term was blind to a catastrophic outlier. "lower" always selects an actual
    # observed window at or below the decile.
    worst_decile_ret = float(np.percentile(returns, 10, method="lower"))
    worst_decile_dd = float(np.percentile(dds, 10, method="lower"))
    pct_beating = float(np.mean([r.wins_benchmark for r in results]))
    std_excess = float(np.std(excess_arr, ddof=1)) if len(excess_arr) > 1 else 0.0

    med_excess = float(np.median(excess_arr))
    med_sharpe = float(np.median(sharpes))
    med_calmar = float(np.median(calmars))
    med_dd = float(np.median(dds))
    med_turnover = float(np.median(turns))

    robust = compute_robust_score(
        med_excess,
        med_sharpe,
        pct_beating,
        worst_decile_dd,
        med_turnover,
        std_excess,
    )

    _active_median_excess: float | None = None
    _active_median_sharpe: float | None = None
    _active_pct_beating: float | None = None
    _active_worst_dd: float | None = None
    _active_robust: float | None = None

    if scope == "active_sleeve_compounding":
        a_exc = [r.active_excess_return for r in results if r.active_excess_return is not None]
        a_sh = [r.active_sharpe for r in results if r.active_sharpe is not None]
        a_dd = [r.active_drawdown for r in results if r.active_drawdown is not None]
        a_beat = [r.wins_benchmark_active for r in results if r.wins_benchmark_active is not None]
        a_turn = [r.active_turnover for r in results if r.active_turnover is not None]
        if a_exc:
            _active_median_excess = float(np.median(a_exc))
            _active_median_sharpe = float(np.median(a_sh)) if a_sh else 0.0
            _active_pct_beating = float(np.mean(a_beat)) if a_beat else 0.0
            _active_worst_dd = float(np.percentile(a_dd, 10, method="lower")) if a_dd else 0.0
            # Same excess-dominant weighting as the overall robust score. Turnover must
            # be the ACTIVE sleeve's own (the overall figure divides by the TOTAL
            # portfolio, ~10x the sleeve, so the penalty was denominator-diluted and
            # unit-inconsistent); 0.0 (no penalty) when the sim doesn't expose it.
            _active_robust = compute_robust_score(
                _active_median_excess,
                _active_median_sharpe,
                _active_pct_beating,
                _active_worst_dd,
                float(np.median(a_turn)) if a_turn else 0.0,
                float(np.std(a_exc, ddof=1)) if len(a_exc) > 1 else 0.0,
            )

    # Overlap disclosure: starts are drawn without replacement but windows can share
    # days; distinct-day coverage says how much of the nominal window-days are unique.
    _starts_run = sorted(r.start_day for r in results)
    _cov: set[int] = set()
    for _st in _starts_run:
        _cov.update(range(_st, _st + window_days))
    _distinct_cov = (
        len(_cov) / float(len(_starts_run) * window_days) if _starts_run else 1.0
    )
    _ovs = [
        max(0, _starts_run[i] + window_days - _starts_run[j]) / window_days
        for i in range(len(_starts_run))
        for j in range(i + 1, len(_starts_run))
    ]
    _mean_overlap = float(np.mean(_ovs)) if _ovs else 0.0

    try:
        import hashlib as _hashlib
        import json as _json

        from util import _app as _cfg_dict

        _cfg_hash = _hashlib.sha256(
            _json.dumps(_cfg_dict, sort_keys=True, default=str).encode()
        ).hexdigest()[:12]
    except Exception:
        _cfg_hash = ""

    return RandomWindowSummary(
        n_windows=len(results),
        window_days=window_days,
        params_used=params.copy(),
        scope=scope,
        window_results=results,
        config_hash=_cfg_hash,
        n_total_days=n_total,
        requested_windows=n_windows,
        n_failed_windows=n_failed,
        archetype_classification_failures=sum(
            r.archetype_classification_failures for r in results
        ),
        cached_basis_holdings=sum(r.cached_basis_holdings for r in results),
        mean_window_overlap=_mean_overlap,
        distinct_day_coverage=_distinct_cov,
        median_strategy_return=float(np.median(returns)),
        median_benchmark_return=float(np.median(benches)),
        median_excess_return=med_excess,
        median_sharpe=med_sharpe,
        median_drawdown=med_dd,
        median_calmar=med_calmar,
        median_turnover=med_turnover,
        pct_beating_benchmark=pct_beating,
        worst_decile_return=worst_decile_ret,
        worst_decile_drawdown=worst_decile_dd,
        std_excess_return=std_excess,
        robust_score=robust,
        median_active_excess_return=_active_median_excess,
        median_active_sharpe=_active_median_sharpe,
        pct_active_beating_benchmark=_active_pct_beating,
        worst_decile_active_drawdown=_active_worst_dd,
        active_robust_score=_active_robust,
    )
