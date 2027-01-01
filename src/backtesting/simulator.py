"""
backtesting/simulator.py — Simulation engine: scoring, candidate selection, run_simulation,
run_backtest_report, compare_candidate_selection_modes.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from core.types import TradeRecord
from util import (
    ARCHETYPE_PARAMS,
    BACKTEST_PARAMS,
    CANDIDATE_SELECTION_PARAMS,
    CONTRARIAN_PENALTY_PARAMS,
    CONTRIBUTION_TIMING_PARAMS,
    DIVIDEND_PARAMS,
    ETF_ALLOCATION_PARAMS,
    EXIT_DECISION_PARAMS,
    HARVEST_PARAMS,
    INDEX_PCT,
    MAX_ITERATIONS,
    METRIC_THRESHOLD,
    REBALANCE_PARAMS,
    REGIME_PARAMS,
    RISK_LIMITS,
    SCORE_WEIGHTS,
    SCORING_PARAMS,
    SELL_RULES,
    SLEEVE_VOL_OVERLAY,
)

from .decision_overrides import decisions
from .search_workspace import (
    TYPE_POOL_ENTRIES,
    memoize_rank,
    momentum_pool,
    simulation_counts,
    type_pool,
)
from .types import (
    BacktestReport,
    CandidatePoolDiagnostics,
    PrecomputedData,
    SimResult,
    StockBuyRecord,
)

# Local aliases for nested scoring sub-blocks.
MOMENTUM_WARMUP_PARAMS = SCORING_PARAMS["momentum_warmup"]
MOMENTUM_INPUT_PARAMS = SCORING_PARAMS["momentum_inputs"]
# Warm-up bin scores (per 52w-position bin), shared with data_loader's day-0 scoring.
# These — NOT the params[10:16] momentum sub-weights — are what
# _momentum_score_warmup_vec indexes by bin_indices.
_MBIN_SCORES = np.array(MOMENTUM_WARMUP_PARAMS["position_bin_scores"], dtype=np.float64)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level sell constants
# ---------------------------------------------------------------------------

# Read from config so live (sell_engine.py) and backtest can never diverge.
_TAKE_PROFIT_FLOOR_MULTIPLIER = float(SELL_RULES.get("take_profit_value_floor_multiplier", 1.2))
# Read stop-loss from config so live and backtest always stay in sync
_STOP_LOSS_PCT = float(SELL_RULES.get("stop_loss_pct", -0.20))
# Defensive-regime stop tightening (regime.defensive.stop_loss_tighten) — raises
# the stop floor on defensive days, mirroring the live SellDecisionEngine.
_STOP_TIGHTEN = float((REGIME_PARAMS.get("defensive", {}) or {}).get("stop_loss_tighten", 0.0))
# Archetype `allow_deeper_drawdown`: widen the catastrophic hard stop for flagged
# archetypes so high-conviction names get room to breathe before a failure exit.
_DEEPER_DD_FACTOR = float(SELL_RULES.get("allow_deeper_drawdown_factor", 1.5))
# Archetype `thesis_exit_requires_confirmation`: a soft weak-value exit must persist
# this many consecutive evaluations before it fires for a flagged archetype.
_THESIS_CONFIRM_EVALS = int(SELL_RULES.get("thesis_exit_confirm_evals", 2))
# Profit-armed trailing stop (sell_rules.trailing_stop_arm_gain): the trail only fires
# once a position's peak has cleared cost * (1 + arm_gain). 0.0 = legacy. Mirrors the
# live SellDecisionEngine.trailing_stop_armed exactly.
_TRAIL_ARM_GAIN = float(SELL_RULES.get("trailing_stop_arm_gain", 0.0))
_MIN_DAYS_HELD_BEFORE_VALUE_EXIT = SELL_RULES.get("min_days_held_before_value_exit", 21)
_MIN_HOLD_DAYS = RISK_LIMITS.get("minimum_hold_days", 0)
# portfolio.manager._check_wash_sale_risk: a literal there, no config key.
_WASH_SALE_DAYS = 30
# portfolio.manager._CONCENTRATE_MIN_BENCH, a literal there too.
_CONCENTRATE_MIN_BENCH = 3
# NOTE: sell_rules.minimum_days_before_take_profit is intentionally NOT enforced in
# the exit masks — the live SellDecisionEngine applies NO day gate to take-profit
# (the key is consumed by config/UI tooling only), so the simulator mirrors live.
_MIN_DAYS_BEFORE_TAKE_PROFIT = SELL_RULES.get("minimum_days_before_take_profit", 0)
# Hard exits the live SellDecisionEngine force-sells (sentiment cannot override):
# quality floor breach, and yield-trap + weak value. Same keys as sell_engine.py.
_SELL_LOW_QUALITY_BELOW = float(SELL_RULES.get("sell_low_quality_below", -999.0))
_SELL_YIELD_TRAP = bool(SELL_RULES.get("sell_yield_trap", False))

# Harvest partial exit — mirrors live HARVEST action (partial profit-taking)
_HARVEST_PROFIT_THRESHOLD = float(EXIT_DECISION_PARAMS.get("harvest_profit_threshold", 0.30))
_HARVEST_FRACTION = float(EXIT_DECISION_PARAMS.get("harvest_fraction", 0.40))


# ---------------------------------------------------------------------------
# Public entry: default params
# ---------------------------------------------------------------------------


def get_default_params() -> np.ndarray:
    """
    Build the 16-element params vector base from the current config values.

    Layout mirrors tuner._current_params():
      [0-3]  score_weights (value, quality, income, momentum)
      [4]    index_pct
      [5]    metric_threshold
      [6]    take_profit_pct
      [7]    sell_weak_value_below
      [8]    trailing_stop_pct
      [9]    value_pe_weight
      [10-15] momentum input sub-weights (rs_3m, rs_6m, risk_adj_3m, trend_structure, return_1m, return_5d)
    """
    sw = SCORE_WEIGHTS
    v2w = MOMENTUM_INPUT_PARAMS.get("weights", {})
    return np.array(
        [
            sw["value"],
            sw["quality"],
            sw["income"],
            sw["momentum"],
            INDEX_PCT,
            METRIC_THRESHOLD,
            SELL_RULES["take_profit_pct"],
            SELL_RULES["sell_weak_value_below"],
            SELL_RULES["trailing_stop_pct"],
            SCORING_PARAMS["factors"]["value"]["pe_weight"],
            v2w.get("rs_3m", 0.25),
            v2w.get("rs_6m", 0.25),
            v2w.get("risk_adj_3m", 0.20),
            v2w.get("trend_structure", 0.15),
            v2w.get("return_1m", 0.10),
            v2w.get("return_5d", 0.05),
        ]
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _col_arr(df: pd.DataFrame, name: str, default: float = 0.0) -> np.ndarray:
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce").fillna(default).values.astype(np.float64)
    return np.full(len(df), default, dtype=np.float64)


def _momentum_score_warmup_vec(
    bin_indices: np.ndarray,
    has_pos: np.ndarray,
    pos_52w: np.ndarray,
    return_1m: np.ndarray,
    mbin_scores: np.ndarray,
) -> np.ndarray:
    """Vectorized warm-up bin momentum scoring — used during the first ~63 trading
    days when rolling momentum-input features (rs_3m, rs_6m, …) aren't yet stable."""
    mp = MOMENTUM_WARMUP_PARAMS
    base = np.where(has_pos, mbin_scores[bin_indices], 0.0)

    has_r1m = np.isfinite(return_1m)
    low_pos = has_pos & (pos_52w < mp["return_1m_low_position_cutoff"]) & has_r1m
    recovery = low_pos & (return_1m >= mp["return_1m_recovery_threshold"])
    falling = low_pos & (return_1m <= mp["return_1m_falling_knife_threshold"])

    base = base + np.where(recovery, mp["return_1m_recovery_bonus"], 0.0)
    base = base - np.where(falling, mp["return_1m_falling_knife_penalty"], 0.0)
    return base


@memoize_rank
def _pct_rank_vec(arr: np.ndarray) -> np.ndarray:
    """Cross-sectional percentile rank scaled to [-1, 1]. NaN → 0.0 (neutral)."""
    out = np.zeros(len(arr))
    finite = np.isfinite(arr)
    if finite.sum() < 2:
        return out
    vals = arr[finite]
    # Invert the same permutation directly, preserving ties without a second sort.
    ranks = np.empty(len(vals), dtype=float)
    ranks[vals.argsort()] = np.arange(1, len(vals) + 1)
    ranks /= len(vals) + 1
    out[finite] = ranks * 2 - 1
    return out


def _thesis_intact_vec(
    qual: np.ndarray,
    mom: np.ndarray,
    pnl: np.ndarray,
    rank01: np.ndarray,
) -> np.ndarray:
    """
    Vectorized replica of exit_analysis._thesis_intact_score (0–1).
    Higher = thesis still looks valid despite the score-below-threshold exit signal.
    Components mirror the live scalar formula exactly; only finite components count.
    quality/momentum in [-1, 1]; pnl is fractional P/L; rank01 is the universe
    percentile rank in [0, 1].
    """
    acc = np.zeros_like(pnl, dtype=np.float64)
    denom = np.zeros_like(pnl, dtype=np.float64)

    q_fin = np.isfinite(qual)
    q_norm = np.clip((qual + 0.5) / 1.5, 0.0, 1.0)
    acc += np.where(q_fin, q_norm, 0.0)
    denom += q_fin

    m_fin = np.isfinite(mom)
    m_norm = np.where(mom >= 0.10, 1.0, np.where(mom >= 0.0, 0.6, np.maximum(0.0, 0.5 + mom)))
    acc += np.where(m_fin, m_norm, 0.0)
    denom += m_fin

    p_fin = np.isfinite(pnl)
    r_norm = np.where(pnl >= 0.05, 1.0, np.where(pnl >= 0.0, 0.7, np.maximum(0.0, 0.5 + pnl * 2.0)))
    acc += np.where(p_fin, r_norm, 0.0)
    denom += p_fin

    k_fin = np.isfinite(rank01)
    acc += np.where(k_fin, rank01, 0.0)
    denom += k_fin

    with np.errstate(invalid="ignore", divide="ignore"):
        tis = np.where(denom > 0, acc / denom, 0.5)
    return np.round(tis, 3)


def _progress_vec(
    prices: np.ndarray,
    peak: np.ndarray,
    mom: np.ndarray,
    reclaim_band: float,
    mom_floor: float,
) -> np.ndarray:
    """
    Vectorized replica of exit_analysis.is_progress — did each position make
    PROGRESS today? Progress = fresh high within `reclaim_band` of peak OR momentum
    at/above `mom_floor`. A progressing position resets its stall clock (never
    culled). Cross-checked against the scalar in tests/test_opportunity_cost_fidelity.py.
    NaN price/peak/momentum contribute no progress on that term (match the scalar).
    """
    with np.errstate(invalid="ignore"):
        price_term = (peak > 0.0) & np.isfinite(prices) & (prices >= peak * (1.0 - reclaim_band))
        mom_term = mom >= mom_floor
    return price_term | mom_term


def _dae_soft_exit_full_exit(
    cand: np.ndarray,
    snw: np.ndarray,
    pnl: np.ndarray,
    mom: np.ndarray,
    qual: np.ndarray,
    tis: np.ndarray,
    floors: dict,
) -> np.ndarray:
    """
    Vectorized replica of DecisionAdjustmentEngine._evaluate_soft_exit, restricted
    to the *full-exit* verdict over the score-below-threshold candidate set `cand`.

    Mirrors the live decision tree precedence exactly:
      1. confirmed_breakdown                          → EXIT  (full)
      2. HARVEST (large gain + momentum/thesis alive) → downgrade (NOT a full exit)
      3. TRIM    (moderate gain + positive momentum)  → downgrade (NOT a full exit)
      4. REVIEW  (any positive signal)                → HOLD   (not exited)
      5. all_negative (mom & qual bad, real loss)     → EXIT  (full)
      6. WATCH   (score not collapsed)                → HOLD   (not exited)
      7. EXIT    (score collapsed, no positives)      → EXIT  (full)

    Returns the boolean full-exit mask. HARVEST/TRIM downgrades and REVIEW/WATCH
    holds are deliberately excluded so they are NOT force-sold here — partial
    profit-taking is handled by the harvest/trim rules downstream. is_premature /
    premature-exit-probability are live-only diagnostics with no backtest analogue
    and are treated as absent (False / 0), which can only make exits *more* likely.
    """
    hard_score_floor = floors["hard_exit_score_below"]
    tis_hard_floor = floors["thesis_intact_hard_exit_below"]
    harvest_pct = floors["harvest_profit_threshold"]
    trim_pct = floors["trim_profit_threshold"]
    pnl_floor = floors["positive_pnl_review_floor"]
    mom_floor = floors["positive_momentum_review_floor"]
    qual_floor = floors["strong_quality_review_floor"]
    tis_floor = floors["thesis_intact_review_floor"]
    pnl_dg = floors["positive_pnl_exit_downgrade"]
    mom_dg = floors["positive_momentum_exit_downgrade"]
    qual_dg = floors["strong_quality_exit_downgrade"]

    positive_pnl = (pnl >= pnl_floor) & pnl_dg
    positive_mom = (mom >= mom_floor) & mom_dg
    strong_qual = (qual >= qual_floor) & qual_dg
    thesis_ok = tis >= tis_floor

    mom_bad = mom < -0.20
    qual_bad = qual < -0.20
    score_collapsed = snw < hard_score_floor
    thesis_broken = tis < tis_hard_floor

    confirmed_breakdown = score_collapsed & thesis_broken & mom_bad & qual_bad
    harvest_q = (pnl >= harvest_pct) & pnl_dg & (positive_mom | thesis_ok)
    trim_q = (pnl >= trim_pct) & pnl_dg & positive_mom & ~harvest_q
    has_any_positive = positive_pnl | positive_mom | strong_qual | thesis_ok
    all_negative = mom_bad & qual_bad & (pnl < -0.05)

    # Resolve the tree precedence into a single full-exit mask.
    full_exit = confirmed_breakdown.copy()
    remaining = cand & ~confirmed_breakdown
    remaining = remaining & ~harvest_q  # HARVEST downgrade — not a full exit
    remaining = remaining & ~trim_q  # TRIM downgrade — not a full exit
    remaining = remaining & ~has_any_positive  # REVIEW — hold
    full_exit |= remaining & all_negative
    remaining = remaining & ~all_negative
    remaining = remaining & score_collapsed  # WATCH (~collapsed) holds; collapsed falls through
    full_exit |= remaining  # EXIT — score collapsed, no positives
    return cand & full_exit


# peer-2 rel_volume slot — PARAM_NAMES.index("mom_rel_volume"); appended LAST in
# tuning.constants so it can be a literal here (same convention as slots 47-49,
# which avoids a module-level tuning import cycle). Pinned by tests/test_peer2_tuning.py.
_REL_VOLUME_SLOT = 102


def _mom_weights_with_rel_volume(params: np.ndarray) -> np.ndarray:
    """The 6 momentum sub-weights (slots 10-15) + the appended rel_volume weight.
    Legacy/short vectors → rel_volume 0.0 (off)."""
    rel_w = float(params[_REL_VOLUME_SLOT]) if len(params) > _REL_VOLUME_SLOT else 0.0
    return np.append(np.asarray(params[10:16], dtype=float), rel_w)


def _momentum_score_multifactor_vec(
    day: int,
    precomp: PrecomputedData,
    mom_weights_raw: np.ndarray,
) -> np.ndarray:
    """Vectorized cross-sectional momentum scoring — multi-factor blend of
    rs_3m, rs_6m, risk_adj_3m, trend_structure, return_1m, return_5d, plus the
    optional peer-2 rel_volume confirmation input (7th weight, 0.0 = off)."""
    cfg = MOMENTUM_INPUT_PARAMS
    pen = cfg["penalties"]
    n = precomp.prices.shape[1]
    zeros = np.zeros(n)

    # Survivorship-free loads ffill dead names' prices past their delist date so held
    # positions can mark — but a dead name must not sit in the cross-sectional rank
    # pool (a 2022 delisting parked at the bottom of every later day's momentum ranks
    # inflates alive names' rank scores against the ABSOLUTE min_momentum floor).
    # Exclude non-alive names from every rank input (NaN → out of the pool), then
    # hard-floor their own momentum to -1.0 so a held dead name has a DEFINED score
    # instead of a NaN one. That floor does NOT sell it: under the production weights the
    # dead-name composite (-0.10) sits between sell_weak_value_below and
    # hard_exit_score_below, so the exit tree answers REVIEW/WATCH. What closes the
    # position is the terminal liquidation in run_simulation (D11). tradeable_mask_daily
    # is None on static loads/tests → behavior byte-identical to the ungated path.
    _alive_daily = getattr(precomp, "tradeable_mask_daily", None)
    alive = _alive_daily[day].astype(bool) if _alive_daily is not None else None

    def _get(arr, default_val=0.0):
        # No NaN imputation: NaN flows to _pct_rank_vec, which excludes it from the
        # rank and scores it neutral 0.0 — matching live _pct_rank_series. Imputing
        # rs→0.0 / vol→0.20 here ranked missing-data names mid-pack against real
        # values (top-decile momentum in bear tapes). The default only fills a
        # wholly-absent array (feature not computed for this load).
        if arr is None:
            return np.full(n, default_val)
        return arr[day]

    rs3m = _get(precomp.rs_3m_daily)
    rs6m = _get(precomp.rs_6m_daily)
    ret3m = _get(precomp.ret_3m_daily)
    vol3m = _get(precomp.vol_3m_daily, 0.20)
    ret1m = precomp.return_1m_daily[day]
    ret5d = _get(precomp.ret_5d_daily)
    # NaN pos52/vol3m simply never trigger their penalties below (comparisons → False).
    pos52 = precomp.position_52w_daily[day]

    if alive is not None:
        dead = ~alive
        rs3m = np.where(dead, np.nan, rs3m)
        rs6m = np.where(dead, np.nan, rs6m)
        ret3m = np.where(dead, np.nan, ret3m)
        vol3m = np.where(dead, np.nan, vol3m)
        ret1m = np.where(dead, np.nan, ret1m)
        ret5d = np.where(dead, np.nan, ret5d)

    # NaN ret3m or NaN vol3m → NaN risk_adj → neutral 0.0 rank (matching live).
    safe_vol = np.clip(vol3m, 0.01, None)
    with np.errstate(invalid="ignore"):
        risk_adj = ret3m / safe_vol

    a50 = (
        precomp.above_50dma_daily[day] if precomp.above_50dma_daily is not None else zeros
    ).astype(bool)
    a200 = (
        precomp.above_200dma_daily[day] if precomp.above_200dma_daily is not None else zeros
    ).astype(bool)
    trend = np.select([a50 & a200, a50 & ~a200, ~a50 & a200], [0.5, 0.1, -0.1], default=-0.5)

    raw = np.abs(np.asarray(mom_weights_raw, dtype=float))
    raw_w = np.zeros(7)
    raw_w[: min(7, raw.size)] = raw[:7]
    total = raw_w.sum()
    if total < 1e-9:
        total = 1.0
    w = raw_w / total

    score = (
        w[0] * _pct_rank_vec(rs3m)
        + w[1] * _pct_rank_vec(rs6m)
        + w[2] * _pct_rank_vec(risk_adj)
        + w[3] * trend
        + w[4] * _pct_rank_vec(ret1m)
        + w[5] * _pct_rank_vec(ret5d)
    )
    if w[6] > 0.0:
        # rel_volume: NaN (no dollar-volume panel) ranks neutral 0.0, matching the
        # live peer scorer's treatment of a missing column — the weight still
        # normalizes, so live and sim stay aligned.
        rel = _get(precomp.rel_volume_daily, np.nan)
        if alive is not None:
            rel = np.where(~alive, np.nan, rel)
        score = score + w[6] * _pct_rank_vec(rel)

    score -= np.where(ret3m < pen["falling_knife_3m_threshold"], pen["falling_knife_penalty"], 0.0)
    score -= np.where(pos52 > pen["overextension_52w_threshold"], pen["overextension_penalty"], 0.0)
    score -= np.where(vol3m > pen["high_vol_annual_threshold"], pen["high_vol_penalty"], 0.0)

    score = np.clip(score, cfg["clamp_low"], cfg["clamp_high"])
    if alive is not None:
        # Held dead names keep a defined momentum (never NaN-silent); see above.
        score = np.where(alive, score, -1.0)
    return score


# ---------------------------------------------------------------------------
# Window split
# ---------------------------------------------------------------------------


def split_price_window(n_days: int, train_pct: float) -> tuple[slice, slice]:
    """Split n_days into train and validation slices."""
    train_end = max(1, int(n_days * train_pct))
    return slice(0, train_end), slice(train_end, n_days)


# ---------------------------------------------------------------------------
# Performance metrics
# ---------------------------------------------------------------------------


def compute_performance_metrics(daily_values: np.ndarray) -> dict:
    """Return sharpe, calmar, max_drawdown, total_return for a daily-value series."""
    if len(daily_values) < 2 or daily_values[0] <= 0:
        return {"sharpe": 0.0, "calmar": 0.0, "max_drawdown": 0.0, "total_return": 0.0}

    total_return = float(daily_values[-1] / daily_values[0]) - 1.0

    daily_rets = np.diff(daily_values) / daily_values[:-1]
    daily_rets = daily_rets[np.isfinite(daily_rets)]

    sharpe = 0.0
    if len(daily_rets) > 2 and daily_rets.std() > 0:
        sharpe = float((daily_rets.mean() / daily_rets.std()) * np.sqrt(252))

    cum = daily_values / daily_values[0]
    roll_max = np.maximum.accumulate(cum)
    drawdowns = np.where(roll_max > 0, cum / roll_max - 1.0, 0.0)
    max_drawdown = float(drawdowns.min())

    calmar = 0.0
    if max_drawdown < -0.001:
        calmar = float(total_return / abs(max_drawdown))

    return {
        "sharpe": sharpe,
        "calmar": calmar,
        "max_drawdown": max_drawdown,
        "total_return": total_return,
    }


def information_ratio(active_values: np.ndarray, bench_values: np.ndarray) -> float:
    """Annualized information ratio: mean(daily active-minus-benchmark) / std of same.

    The honest 'beats SPY' metric — rewards CONSISTENT outperformance of the benchmark,
    not just a higher raw number, and resists the lever-up-beta degenerate solution (a
    concentrated bet that wins a bull also inflates tracking-error variance → no free IR).
    Both inputs must be same-length, same-cadence equity series on the SAME basis
    (here both contribution-adjusted). Returns 0.0 when undefined.
    """
    n = min(len(active_values), len(bench_values))
    if n < 3 or active_values[0] <= 0 or bench_values[0] <= 0:
        return 0.0
    a = np.asarray(active_values[:n], dtype=np.float64)
    b = np.asarray(bench_values[:n], dtype=np.float64)
    a_ret = np.diff(a) / a[:-1]
    b_ret = np.diff(b) / b[:-1]
    excess = a_ret - b_ret
    excess = excess[np.isfinite(excess)]
    if len(excess) < 3 or excess.std() <= 0:
        return 0.0
    return float((excess.mean() / excess.std()) * np.sqrt(252))


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def _oversold_score_at_day(precomp: PrecomputedData, day: int, ma_window: int = 25) -> np.ndarray:
    """Cross-sectional 'oversold' score for mean-reversion (Kotegawa/BNF daily analog).

    Computes each stock's deviation BELOW its trailing `ma_window`-day moving average
    (negative deviation = oversold), then returns the cross-sectional percentile rank
    scaled to [-1, 1] where the MOST oversold names score HIGHEST. Causal: uses only
    prices up to and including `day`. In fear regimes oversold names bounce harder than
    the market (validated: +2-3% forward edge in defensive/neutral regimes); in bull
    regimes they underperform, which is why this is only blended in non-bull regimes.
    """
    n_stocks = precomp.prices.shape[1]
    if day < ma_window:
        return np.zeros(n_stocks)
    window = precomp.prices[day - ma_window : day]
    with np.errstate(invalid="ignore", divide="ignore"):
        ma = np.nanmean(window, axis=0)
        px = precomp.prices[day]
        dev = np.where((ma > 0) & np.isfinite(px), px / ma - 1.0, np.nan)
    # most oversold (most negative dev) -> highest score: rank ascending then map
    return _pct_rank_vec(-dev)


def _low_vol_score_at_day(precomp: PrecomputedData, day: int) -> np.ndarray:
    """Cross-sectional low-volatility 'quality' score (causal).

    Uses the precomputed daily annualized realized vol (vol_3m_daily) up to and
    including `day`; returns a cross-sectional percentile rank in [-1, 1] where the
    LOWEST-vol names score HIGHEST. Captures the low-volatility anomaly (low-vol
    stocks earn higher risk-adjusted, and on this substrate higher absolute,
    forward returns — full-sample fwd-IC +0.04@21d / +0.067@63d, strongest in bull
    and largely orthogonal to momentum: corr(-vol, rs_6m)≈+0.13). Used as a quality
    blend (slot 48), frozen-by-default. Falls back to zeros when vol is unavailable.
    """
    n_stocks = precomp.prices.shape[1]
    if precomp.vol_3m_daily is None:
        return np.zeros(n_stocks)
    vol = precomp.vol_3m_daily[day]
    if not np.any(np.isfinite(vol)):
        return np.zeros(n_stocks)
    # lowest vol -> highest score
    return _pct_rank_vec(-vol)


def _residmom_score_at_day(
    precomp: PrecomputedData, day: int, beta_win: int = 252, form_lo: int = 252, skip: int = 21
) -> np.ndarray:
    """Cross-sectional RESIDUAL-momentum score (Blitz-Huij-Martens 2011), causal.

    For each stock: estimate beta vs SPY over a trailing `beta_win`-day window, strip
    the market component, cumulate the residual return over the formation window
    [day-form_lo, day-skip], standardize by residual std, then cross-sectionally
    percentile-rank to [-1, 1] (highest residual momentum = highest score). Uses only
    prices up to `day`. Residual momentum strips market beta, so it does NOT load up on
    high-beta winners that crash in sharp reversals — the crash-resistance that makes it
    additive to raw relative-strength momentum (corr≈0.56 on this substrate, not a
    duplicate). Falls back to zeros when SPY prices are unavailable or the window is
    not yet filled.
    """
    n_stocks = precomp.prices.shape[1]
    spy = precomp.spy_prices
    if spy is None or day < beta_win or day < form_lo:
        return np.zeros(n_stocks)
    prices = precomp.prices
    # daily simple returns within the beta window
    lo_b = day - beta_win
    with np.errstate(invalid="ignore", divide="ignore"):
        stk_b = prices[lo_b + 1 : day + 1] / prices[lo_b:day] - 1.0  # (beta_win, N)
        spy_full = spy[lo_b + 1 : day + 1] / spy[lo_b:day] - 1.0  # (beta_win,)
    bmask = np.isfinite(spy_full)
    spy_b = spy_full[bmask]
    var = np.var(spy_b) if spy_b.size else 0.0
    if var <= 0 or spy_b.size < 60:
        return np.zeros(n_stocks)
    # formation-window market returns (a sub-slice of the beta window)
    f0, f1 = day - form_lo, day - skip
    with np.errstate(invalid="ignore", divide="ignore"):
        spy_form = spy[f0 + 1 : f1 + 1] / spy[f0:f1] - 1.0
    fmask = np.isfinite(spy_form)
    out = np.full(n_stocks, np.nan)
    for j in range(n_stocks):
        rj_b = stk_b[:, j]
        if np.isfinite(rj_b[bmask]).sum() < 60:
            continue
        cov = np.cov(rj_b[bmask], spy_b)[0, 1]
        beta = cov / var
        with np.errstate(invalid="ignore", divide="ignore"):
            rj_form = prices[f0 + 1 : f1 + 1, j] / prices[f0:f1, j] - 1.0
        resid = rj_form - beta * spy_form
        rr = resid[fmask & np.isfinite(rj_form)]
        if rr.size < 30:
            continue
        sd = np.std(rr)
        out[j] = np.sum(rr) / sd if sd > 0 else np.nan
    return _pct_rank_vec(out)


def _regime_tilted_weights(
    raw_sw: np.ndarray, params: np.ndarray, precomp: PrecomputedData, day: int
) -> np.ndarray:
    """Apply a regime-conditional momentum tilt to the raw score weights.

    Slot 46 (`regime.bullish.momentum_tilt`) is frozen-by-default (0.0 →
    behaviour-preserving). When present and positive AND the day's regime is
    confirmed bullish, shift up to `tilt` of total weight from value/quality/
    income into momentum, then renormalise. This makes the active sleeve more
    aggressive (momentum-led) in confirmed bull tapes while keeping its
    defensive quality/income tilt in neutral/defensive regimes. It only changes
    *which* stocks score high — never cash/share accounting.
    """
    sw = raw_sw / max(raw_sw.sum(), 1e-9)
    if len(params) <= 46:
        return sw
    tilt = float(params[46])
    if tilt <= 0.0:
        return sw
    if _detect_regime(precomp, day) != "bullish":
        return sw
    # Move `tilt` of weight away from value/quality/income (slots 0,1,2)
    # proportionally, and add it to momentum (slot 3). sw already sums to 1.
    non_mom = sw[0] + sw[1] + sw[2]
    move = min(tilt, non_mom)  # never take more than available
    if non_mom <= 1e-9:
        return sw
    scale = (non_mom - move) / non_mom
    tilted = sw.copy()
    tilted[0] *= scale
    tilted[1] *= scale
    tilted[2] *= scale
    tilted[3] += move
    return tilted


_VALUE_CLAMP = (
    float(SCORING_PARAMS["peer_standardization"].get("clamp_low", -1.0)),
    float(SCORING_PARAMS["peer_standardization"].get("clamp_high", 1.5)),
)


# Trailing window / minimum finite rows of the live `dollar_vol_21d` feature
# (data.volume_features._HORIZON_ROWS / _MIN_ROWS). Duplicated rather than imported so
# the simulator keeps no dependency on the ETL module; tests/test_sim_liquidity_gate.py
# pins them to the live values.
_DV21_WINDOW = 21
_DV21_MIN_ROWS = 12


def trailing_dollar_volume_panel(dollar_volume_daily: np.ndarray) -> np.ndarray:
    """(n_days, n_stocks) trailing-21-row mean dollar volume through day d-1.

    Row d averages rows [d-21, d-1] — it never sees day d, so gating a day-d buy on it
    is not same-day lookahead. NaN where fewer than `_DV21_MIN_ROWS` finite rows exist
    (the live feature's min_periods). Build it ONCE on the full load and slice it with
    the window, so a window at offset k keeps the history that precedes its day 0.
    """
    frame = pd.DataFrame(np.asarray(dollar_volume_daily, dtype=np.float64))
    return (
        frame.rolling(_DV21_WINDOW, min_periods=_DV21_MIN_ROWS)
        .mean()
        .shift(1)
        .to_numpy(dtype=np.float64)
    )


# Consecutive sessions without a real print a HELD name may go through before the simulator
# treats its series as ended (D11). Ten trading days is the longest trading suspension the
# SEC can order in one step (Exchange Act 12(k)), so a shorter silence is not evidence of
# an ending. On the frozen cache up to 2025-06-04, 121 of the 134 gaps of liquid names that
# later resumed were ten sessions or shorter.
TERMINAL_GRACE_SESSIONS = 10


def real_print_panel(
    prices: np.ndarray,
    dollar_volume_daily: np.ndarray | None,
    tradeable_mask_daily: np.ndarray | None,
) -> np.ndarray:
    """(n_days, n_stocks) bool: did the name really trade on day d?

    True on a native positive close with positive volume that is not an exact (close,
    volume) repeat of the PREVIOUS ROW: vendors pad a series after the last trade with
    zero-volume or repeated rows. Row d reads rows d-1 and d only, so the panel is causal.
    Built on the FULL load (a sliced window has no row before its first). Without volume
    data only the native close can be judged.
    """
    px = np.asarray(prices, dtype=np.float64)
    real = np.isfinite(px) & (px > 0)
    if tradeable_mask_daily is not None:
        real &= np.asarray(tradeable_mask_daily, dtype=bool)
    if dollar_volume_daily is not None:
        dv = np.asarray(dollar_volume_daily, dtype=np.float64)
        with np.errstate(invalid="ignore"):
            real &= np.isfinite(dv) & (dv > 0)
        # Same close and same close x volume ⇔ same (close, volume).
        real[1:] &= ~((px[1:] == px[:-1]) & (dv[1:] == dv[:-1]))
    return real


def _liquidity_gate(precomp: PrecomputedData, day: int, n: int) -> np.ndarray:
    """Mirror of the live `risk.min_dollar_volume` buy gate (portfolio/manager pre-filter
    + portfolio/risk): True where trailing 21d dollar volume through day-1 clears the floor.

    Tradability stays a hard GATE, never a score input. No-op when the floor is 0 or the
    precomp carries no dollar-volume panel (default yfinance loader).

    Where the trailing mean is undefined (the first rows of a full load, or a name with
    too few prints) PIT fails closed. Only static loads fall back to ADV x the latest prior close — the same
    ADV x price fallback the live ETL applies to a missing dollar_vol_21d. Without it the
    day-0 deployment of starting capital, the largest buy of a run, would go ungated.
    A name with neither figure fails closed, as live does.
    """
    min_dv = float(RISK_LIMITS.get("min_dollar_volume", 0.0))
    panel = getattr(precomp, "dollar_vol_21d_daily", None)
    if min_dv <= 0 or panel is None:
        return np.ones(n, dtype=bool)
    dv = panel[day]
    missing = ~np.isfinite(dv)
    if missing.any() and precomp.pe_comp_daily is None:
        dv = np.where(missing, precomp.volume_arr * precomp.prices[max(day - 1, 0)], dv)
    return np.isfinite(dv) & (np.nan_to_num(dv, nan=0.0) >= min_dv)


def _yield_traps_at_day(precomp: PrecomputedData, day: int) -> np.ndarray:
    """Use the same income vintage for entry, archetype policy and hard exits."""
    if precomp.yield_trap_mask_daily is not None:
        return precomp.yield_trap_mask_daily[day]
    if precomp.income_scores_daily is None and precomp.yield_trap_mask is not None:
        return precomp.yield_trap_mask
    return np.zeros(precomp.prices.shape[1], dtype=bool)


def _pit_or_static(precomp: PrecomputedData, day: int):
    """Return (pe_comp, pb_comp, value_penalty, quality, income) factor arrays for `day`.

    Uses the point-in-time DAILY panels when present (no static current-snapshot
    look-ahead); otherwise the static 1D arrays. On the static path the loader sets
    pe_comp == pb_comp == the live value_score (penalties/blends already inside), so
    the penalty entry is None. Consumed by BOTH composite scoring and the candidate
    gates so no look-ahead leaks through the gate even when the composite is PIT.
    """
    if precomp.pe_comp_daily is not None:
        pen = precomp.value_penalty_daily[day] if precomp.value_penalty_daily is not None else None
        return (
            precomp.pe_comp_daily[day],
            precomp.pb_comp_daily[day],
            pen,
            precomp.quality_scores_daily[day],
            precomp.income_scores_daily[day],
        )
    return (precomp.pe_comp, precomp.pb_comp, None, precomp.quality_scores, precomp.income_scores)


def _value_score_at_day(precomp: PrecomputedData, params: np.ndarray, day: int) -> np.ndarray:
    """The value factor of one day: PE/PB blend, and on PIT loads the penalties and clamp."""
    value_pe_w = params[9]
    _pe_c, _pb_c, _val_pen, _, _ = _pit_or_static(precomp, day)
    value_score = value_pe_w * _pe_c + (1.0 - value_pe_w) * _pb_c
    if _val_pen is not None:
        # Live-parity value factor: additive distress/negative-EPS/neither-ratio
        # penalties then the factor clamp (mirrors strategy.scoring.value.apply_value).
        value_score = np.clip(value_score - _val_pen, _VALUE_CLAMP[0], _VALUE_CLAMP[1])
    return value_score


def score_stocks_at_day(
    precomp: PrecomputedData,
    params: np.ndarray,
    day: int,
    *,
    momentum_score: np.ndarray | None = None,
) -> np.ndarray:
    """
    Score stocks using day-specific rolling momentum features.

    Routes to continuous multifactor scoring when the multi-factor arrays are
    populated, otherwise falls back to bin-based warm-up scoring.
    """
    raw_sw = params[:4]
    sw = _regime_tilted_weights(raw_sw, params, precomp, day)
    _, _, _, _qual_c, _inc_c = _pit_or_static(precomp, day)
    value_score = _value_score_at_day(precomp, params, day)

    if momentum_score is None:
        momentum_score = _momentum_score_at_day(precomp, params, day)

    # Residual-momentum blend (slot 49, frozen-by-default = 0.0). Blends a causal
    # cross-sectional residual-momentum score (beta-stripped, crash-resistant) into the
    # momentum factor: 0 = pure configured momentum, 1 = pure residual momentum. Strongest
    # single-factor fwd-IC on this substrate and only ~0.56 corr with rs_6m, so it adds
    # information; its edge is regime-shaped (cushions momentum's weak era). Scoring-only.
    if len(params) > 49:
        rm_blend = float(params[49])
        if rm_blend > 0.0:
            resid_mom = _residmom_score_at_day(precomp, day)
            momentum_score = (1.0 - rm_blend) * momentum_score + rm_blend * resid_mom

    quality_component = _qual_c
    # Low-vol quality blend (slot 48, frozen-by-default = 0.0). Blends a causal
    # cross-sectional low-volatility score into the quality factor: 0 = pure
    # configured quality, 1 = pure low-vol rank. Low-vol is a documented quality
    # anomaly, orthogonal to momentum, positive full-sample fwd-IC on this substrate.
    if len(params) > 48:
        lv_blend = float(params[48])
        if lv_blend > 0.0:
            low_vol = _low_vol_score_at_day(precomp, day)
            quality_component = (1.0 - lv_blend) * quality_component + lv_blend * low_vol

    composite = (
        sw[0] * value_score + sw[1] * quality_component + sw[2] * _inc_c + sw[3] * momentum_score
    )

    # Regime-conditional mean-reversion blend (slot 47, frozen-by-default = 0.0).
    # In NON-bull regimes (neutral/defensive fear tapes), blend an oversold score
    # into the composite: contrarian selection (buy names most below their 25d MA)
    # generates +2-3% forward edge in fear regimes, the mirror of momentum which
    # only works in bull. blend in [0,1]: 0 = pure composite, 1 = pure oversold.
    if len(params) > 47:
        mr_blend = float(params[47])
        if mr_blend > 0.0 and _detect_regime(precomp, day) != "bullish":
            oversold = _oversold_score_at_day(precomp, day)
            composite = (1.0 - mr_blend) * composite + mr_blend * oversold

    return composite


def _multifactor_inputs(precomp: PrecomputedData, weights: np.ndarray, day: int) -> tuple:
    """Exact raw scorer inputs. Day rows, not window offsets, identify overlapping slices."""

    def row(panel):
        return None if panel is None else panel[day]

    cfg = MOMENTUM_INPUT_PARAMS
    pen = cfg["penalties"]
    settings = np.array(
        [
            precomp.prices.shape[1],
            cfg["clamp_low"],
            cfg["clamp_high"],
            pen["falling_knife_3m_threshold"],
            pen["falling_knife_penalty"],
            pen["overextension_52w_threshold"],
            pen["overextension_penalty"],
            pen["high_vol_annual_threshold"],
            pen["high_vol_penalty"],
        ]
    )
    return (
        weights,
        settings,
        row(precomp.rs_3m_daily),
        row(precomp.rs_6m_daily),
        row(precomp.ret_3m_daily),
        row(precomp.vol_3m_daily),
        row(precomp.return_1m_daily),
        row(precomp.ret_5d_daily),
        row(precomp.position_52w_daily),
        row(precomp.above_50dma_daily),
        row(precomp.above_200dma_daily),
        row(precomp.rel_volume_daily) if weights[-1] != 0.0 else None,
        row(getattr(precomp, "tradeable_mask_daily", None)),
    )


def _momentum_score_at_day(precomp: PrecomputedData, params: np.ndarray, day: int) -> np.ndarray:
    pool = momentum_pool.get()
    if precomp.ret_3m_daily is not None:
        weights = _mom_weights_with_rel_volume(params)
        if pool is None:
            return _momentum_score_multifactor_vec(day, precomp, weights)
        inputs = _multifactor_inputs(precomp, weights, day)
        return pool.score(inputs, _momentum_score_multifactor_vec, day, precomp, weights)

    args = (
        precomp.bin_indices_daily[day],
        precomp.has_position_52w_daily[day],
        precomp.position_52w_daily[day],
        precomp.return_1m_daily[day],
        _MBIN_SCORES,
    )
    if pool is None:
        return _momentum_score_warmup_vec(*args)
    mp = MOMENTUM_WARMUP_PARAMS
    settings = np.array(
        [
            mp["return_1m_low_position_cutoff"],
            mp["return_1m_recovery_threshold"],
            mp["return_1m_falling_knife_threshold"],
            mp["return_1m_recovery_bonus"],
            mp["return_1m_falling_knife_penalty"],
        ]
    )
    return pool.score((*args, settings), _momentum_score_warmup_vec, *args)


def _detect_regime(
    precomp: PrecomputedData, day: int, *, legacy_missing_vix: bool = False
) -> str:
    """Market regime of one session, by the rule the live run uses (D14).

    A session without a finite VIX gets live's missing-VIX label: bullish or neutral from
    SPY against its 200-day mean, never "defensive". legacy_missing_vix=True is the "before"
    arm: SPY 5% under its 200-day mean was called defensive, a state live does not know.
    """
    labels = getattr(precomp, "regime_labels_daily", None)
    if labels is not None and day < len(labels):
        label = str(labels[day])
        if label in {"bullish", "neutral", "defensive"}:
            return label
    bench = precomp.benchmark_prices
    if day < 200 or not (np.isfinite(bench[day]) and bench[day] > 0):
        return "bullish"
    ma200 = float(np.nanmean(bench[max(0, day - 199) : day + 1]))
    vix_arr = getattr(precomp, "vix_prices", None)
    vix = None
    if vix_arr is not None and day < len(vix_arr) and np.isfinite(vix_arr[day]):
        vix = float(vix_arr[day])
    if vix is None and legacy_missing_vix:
        if bench[day] < ma200 * 0.95:
            return "defensive"
        return "neutral" if bench[day] < ma200 else "bullish"
    # The SHARED classifier with or without VIX, so backtest regime == live regime.
    from strategy.regimes.classifier import classify_regime

    return classify_regime(float(bench[day]), ma200, vix)


# ---------------------------------------------------------------------------
# Candidate selection
# ---------------------------------------------------------------------------


def _below_200dma(precomp: PrecomputedData, day: int) -> np.ndarray | None:
    """Live's `contrarian_watchlist` bucket: a close at or under the name's own 200-day mean.

    Live leaves a name with fewer than 200 closes alone, and the panel's False cannot tell it
    from a name below. A name without a six-month return is therefore left alone; one listed
    6 to 9 months ago is the remaining difference. None: no panel, or no mean yet that day.
    """
    above, six_months = precomp.above_200dma_daily, precomp.rs_6m_daily
    if above is None or six_months is None or not above[day].any():
        return None
    prices = precomp.prices[day]
    return ~above[day].astype(bool) & np.isfinite(six_months[day]) & np.isfinite(prices)


def _calendar_days(precomp: PrecomputedData) -> np.ndarray:
    """Calendar day number of each session. Without dates, five sessions are seven days."""
    n_days = len(precomp.prices)
    if precomp.dates is not None and len(precomp.dates) == n_days:
        try:
            return np.array(precomp.dates, dtype="datetime64[D]").astype(np.int64)
        except ValueError:
            logger.warning("Session labels are not dates: counting five sessions as seven days.")
    sessions = np.arange(n_days, dtype=np.int64)
    return sessions + 2 * (sessions // 5)


def _best_ranked(mask: np.ndarray, scores: np.ndarray, size: int) -> np.ndarray:
    """The `size` best-scored names of `mask`; the mask itself when it holds no more."""
    if np.count_nonzero(mask) <= size:
        return mask
    names = np.where(mask)[0]
    # Negate rather than reverse: equal scores retain ascending universe index.
    order = np.argsort(-scores[names], kind="stable")
    best = np.zeros(len(mask), dtype=bool)
    best[names[order[:size]]] = True
    return best


def select_candidates(
    day: int,
    composite_scores: np.ndarray,
    precomp: PrecomputedData,
    params: np.ndarray,
    cs_params: dict | None = None,
    *,
    mom_scores: np.ndarray | None = None,
    include_diagnostics: bool = True,
    real_print_row: np.ndarray | None = None,
    entry_scores: np.ndarray | None = None,
    live_pool: bool = True,
    cut: bool = True,
) -> tuple[np.ndarray, CandidatePoolDiagnostics | None]:
    """
    Choose the buy-eligible candidate mask.
    entry_scores: the scores to hold against the entry line and to rank by, where they differ
    from the composite (live's penalty below the 200-day mean). The line itself stays a
    percentile of the composite: live's is a fixed number, so a penalty does not move it.
    real_print_row (row `day` of real_print_panel) keeps vendor-padded rows out of the
    entry universe; None applies no such filter.
    live_pool: the pool holds `risk.max_sentiment_candidates` names, the key live reads (D25).
    False reads `candidate_selection.max_candidates` or vector slot 45, which live never does.
    cut=False returns every name that passes the gates, for a caller that cuts after the
    cooldown as live does; the diagnostics still describe the best-ranked pool.
    Returns (candidate_mask, diagnostics). Rebalances can opt out of the
    day-zero report and receive None in the second slot.
    """
    if cs_params is None:
        cs_params = CANDIDATE_SELECTION_PARAMS

    # Phase-2 vector override: when the tuner extends params with candidate-filter
    # slots (see _CS_FILTER_SLOT_OFFSET=40 in tuning/constants.py), those values
    # take precedence over the live config for this run.
    if params is not None and len(params) > 40:
        cs_params = dict(cs_params)
        cs_params["top_percentile"] = float(params[40])
        cs_params["min_quality_score"] = float(params[41])
        cs_params["min_momentum_score"] = float(params[42])
        if len(params) > 45:
            cs_params["max_candidates"] = round(float(params[45]))

    # PIT (or static) factor arrays for THIS day — the gate must use the same causal
    # quality/income the composite used, else look-ahead leaks through the gate.
    _pe_c, _pb_c, _val_pen, _qual_c, _inc_c = _pit_or_static(precomp, day)

    n = len(composite_scores)
    mode = cs_params["mode"]
    max_cands = (
        int(RISK_LIMITS["max_sentiment_candidates"]) if live_pool else cs_params["max_candidates"]
    )
    min_qual = cs_params["min_quality_score"]
    min_mom = cs_params["min_momentum_score"]
    min_cond_mom = cs_params["min_conditional_momentum_score"]
    allow_def = cs_params["allow_income_defensive_exception"]
    is_defensive = _detect_regime(precomp, day) == "defensive"

    # Keep the entry percentile on the share-eligible universe, not the broader
    # native-print peer pool used to score stocks and manage existing positions.
    _alive_daily = getattr(precomp, "tradeable_mask_daily", None)
    entry_universe = _alive_daily[day] if _alive_daily is not None else np.ones(n, dtype=bool)
    if precomp.share_adv_mask_daily is not None:
        entry_universe = entry_universe & precomp.share_adv_mask_daily[day]
    if real_print_row is not None:
        entry_universe = entry_universe & real_print_row

    valid = np.isfinite(composite_scores) & entry_universe
    if mode == "percentile":
        top_pct = cs_params["top_percentile"]
        valid_scores = composite_scores[valid]
        cutoff = (
            float(np.percentile(valid_scores, (1.0 - top_pct) * 100.0))
            if len(valid_scores)
            else float(params[5])
        )
    else:
        cutoff = float(params[5])

    ranked = composite_scores if entry_scores is None else entry_scores
    score_mask = ranked >= cutoff

    floor_excluded = 0
    if cs_params.get("use_absolute_score_floor", True):
        floor = cs_params["absolute_score_floor"]
        floor_gate = ranked >= floor
        if include_diagnostics:
            floor_excluded = int((score_mask & ~floor_gate).sum())
        score_mask = score_mask & floor_gate

    # Live-parity floor semantics (manager._apply_factor_floors): a floor <= 0.0
    # DISABLES its gate — everyone passes, including NaN scores. Floors > 0 keep the
    # NaN-fail-closed behavior (NaN >= floor is False). walk_forward_price_only_test
    # zeroes quality/income at load time, so its quality floor is also disabled —
    # otherwise min_quality_score (> 0) rejects every name and the mode can never
    # buy a stock. Income has no floor; the income-trap gate below self-disables
    # when income is all zero (has_income is False everywhere).
    _price_only = getattr(precomp, "mode", "") == "walk_forward_price_only_test"
    if min_qual <= 0.0 or _price_only:
        quality_gate = np.ones(n, dtype=bool)
    else:
        quality_gate = _qual_c >= min_qual

    if mom_scores is None:
        mom_scores = _momentum_score_at_day(precomp, params, day)
    if min_mom <= 0.0:
        mom_gate = np.ones(n, dtype=bool)
    else:
        mom_gate = mom_scores >= min_mom

    has_income = _inc_c > 0.0
    cond_mom_weak = mom_scores < min_cond_mom
    income_at_risk = has_income & cond_mom_weak & ~_yield_traps_at_day(precomp, day)
    income_trap_gate = ~income_at_risk | (allow_def & is_defensive)

    # Discretionary NEVER-BUY exclusions (industry/sector) — mirrors the live gate in
    # data/fundamentals.py so the backtest evaluates the same investable universe. Applied
    # as a candidate gate: excluded names never get bought (existing holds still managed).
    _disc_mask = getattr(precomp, "excluded_mask", None)
    disc_gate = ~_disc_mask if _disc_mask is not None else np.ones(n, dtype=bool)

    # Require both share and dollar liquidity before truncation so thin names cannot occupy slots.
    liq_gate = _liquidity_gate(precomp, day, n)

    final_mask = (
        score_mask & quality_gate & mom_gate & income_trap_gate & disc_gate & entry_universe & liq_gate
    )

    gated_mask = final_mask
    if cut or include_diagnostics:
        final_mask = _best_ranked(final_mask, ranked, max_cands)
    if cut:
        gated_mask = final_mask

    if not include_diagnostics:
        return gated_mask, None

    # Keep reductions and sector insertion in index order, not score order.
    selected = np.where(final_mask)[0]
    n_sel = len(selected)
    qual_excluded = int((score_mask & ~quality_gate).sum())
    mom_excluded = int((score_mask & quality_gate & ~mom_gate).sum())
    excl_mask = score_mask & quality_gate & mom_gate & ~income_trap_gate
    income_trap_excluded = int(excl_mask.sum())

    value_pe_w = float(params[9])
    # Diagnostics mirror the value factor actually scored (score_stocks_at_day):
    # PE/PB blend MINUS the additive penalty panel, then the live factor clamp.
    value_scores_diag = value_pe_w * _pe_c + (1.0 - value_pe_w) * _pb_c
    if _val_pen is not None:
        value_scores_diag = np.clip(value_scores_diag - _val_pen, _VALUE_CLAMP[0], _VALUE_CLAMP[1])

    avg_quality = float(_qual_c[selected].mean()) if n_sel else 0.0
    avg_momentum = float(mom_scores[selected].mean()) if n_sel else 0.0
    avg_income = float(_inc_c[selected].mean()) if n_sel else 0.0
    avg_value = float(value_scores_diag[selected].mean()) if n_sel else 0.0

    sector_counts: dict = {}
    for i in selected:
        s = precomp.sector_labels[i] if i < len(precomp.sector_labels) else "Unknown"
        sector_counts[s] = sector_counts.get(s, 0) + 1

    excl_names: list[str] = []
    for i in np.where(excl_mask)[0][:10]:
        if i < len(precomp.symbols):
            excl_names.append(precomp.symbols[i])

    diag = CandidatePoolDiagnostics(
        n_candidates=n_sel,
        score_cutoff=cutoff,
        avg_quality=avg_quality,
        avg_momentum=avg_momentum,
        avg_income=avg_income,
        avg_value=avg_value,
        sector_counts=sector_counts,
        n_income_trap_excluded=income_trap_excluded,
        n_quality_gate_excluded=qual_excluded,
        n_momentum_gate_excluded=mom_excluded,
        n_floor_excluded=floor_excluded,
        excluded_high_income_low_momentum=excl_names,
    )
    return gated_mask, diag


# ---------------------------------------------------------------------------
# Benchmark TWR
# ---------------------------------------------------------------------------


def _contrib_at(weekly_contribution: float | np.ndarray, d: int) -> float:
    """Contribution amount on day d — scalar legacy schedule or per-day array
    (contribution-timing overlay). Arrays carry the amount at index d directly."""
    if isinstance(weekly_contribution, np.ndarray):
        return float(weekly_contribution[d]) if d < len(weekly_contribution) else 0.0
    return float(weekly_contribution)


def _bench_twr(
    bench_prices: np.ndarray,
    starting_capital: float,
    weekly_contribution: float | np.ndarray,
    rebalance_freq: int,
) -> float:
    """Contribution-adjusted TWR for a buy-and-hold benchmark receiving the same cash schedule."""
    n = len(bench_prices)
    shares = 0.0
    cash = starting_capital
    ca = np.zeros(n)
    for d in range(n):
        p = bench_prices[d]
        contrib = 0.0
        if d == 0 and p > 0:
            shares = cash / p
            cash = 0.0
        elif d > 0 and d % rebalance_freq == 0 and p > 0:
            contrib = _contrib_at(weekly_contribution, d)
            prev_shares = shares  # capture pre-contribution shares for TWR
            shares += contrib / p
            cash = 0.0
        else:
            prev_shares = shares
        val = shares * p + cash
        if d == 0:
            ca[0] = val
        else:
            prev = prev_shares * bench_prices[d - 1]
            factor = (val - contrib) / max(prev, 1e-9)
            ca[d] = ca[d - 1] * factor
    return compute_performance_metrics(ca)["total_return"]


def _bench_daily_equity(
    bench_prices: np.ndarray,
    starting_capital: float,
    weekly_contribution: float | np.ndarray,
    rebalance_freq: int,
) -> np.ndarray:
    """Daily benchmark portfolio values matching the same contribution schedule as the strategy."""
    n = len(bench_prices)
    shares = 0.0
    vals = np.zeros(n)
    for d in range(n):
        p = bench_prices[d]
        if not np.isfinite(p) or p <= 0:
            vals[d] = vals[d - 1] if d > 0 else starting_capital
            continue
        if d == 0:
            shares = starting_capital / p
        elif d % rebalance_freq == 0:
            shares += _contrib_at(weekly_contribution, d) / p
        vals[d] = shares * p
    return vals


def _bench_daily_ca_equity(
    bench_prices: np.ndarray,
    starting_capital: float,
    weekly_contribution: float | np.ndarray,
    rebalance_freq: int,
) -> np.ndarray:
    """Contribution-adjusted daily benchmark series (same TWR basis as _bench_twr)."""
    n = len(bench_prices)
    shares = 0.0
    cash = starting_capital
    ca = np.zeros(n)
    for d in range(n):
        p = bench_prices[d]
        contrib = 0.0
        if d == 0 and p > 0:
            shares = cash / p
            cash = 0.0
        elif d > 0 and d % rebalance_freq == 0 and p > 0:
            contrib = _contrib_at(weekly_contribution, d)
            prev_shares = shares
            shares += contrib / p
            cash = 0.0
        else:
            prev_shares = shares
        val = shares * p + cash
        if d == 0:
            ca[0] = val
        else:
            prev = prev_shares * bench_prices[d - 1]
            factor = (val - contrib) / max(prev, 1e-9)
            ca[d] = ca[d - 1] * factor
    return ca


# ---------------------------------------------------------------------------
# Main simulation
# ---------------------------------------------------------------------------


def _build_archetype_thresholds(
    precomp: PrecomputedData,
    default_take_profit: float,
    default_trailing_stop: float,
    default_min_hold: int,
    arch_cfg_override: dict | None = None,
    params: np.ndarray | None = None,
    default_trim_gain: float | None = None,
    *,
    lazy: bool = False,
    initial_momentum: np.ndarray | None = None,
    with_value_score: bool = False,
) -> dict:
    """
    Classify each stock archetype from precomp quality/income/momentum scores.

    The types are those of day 0 until the caller moves them on: arrays["refresh"](day,
    momentum) makes `day` the day every later classification reads, and arrays["ensure"](mask)
    (lazy only) classifies the masked names not yet classified on that day, in place.
    with_value_score=True gives the classifier what live gives it from the same sources:
    the value score, and its own default (0.0) for a score that is missing.

    Returns a dict of per-stock arrays:
      tp, stop, harvest, trim, min_hold — lifecycle thresholds
      enabled, score_mult, pos_mult   — buy-side controls
      max_sleeve, min_score           — sleeve / score gating (NaN/None when unset)
      labels                          — archetype label per stock
    Falls back to defaults when archetype management is disabled or signals missing.

    When arch_cfg_override is provided (from `archetype_cfg_from_params(params)`),
    that takes precedence over ARCHETYPE_PARAMS so the tuner's lifecycle slots
    actually flow into per-position thresholds.
    """
    from portfolio.position_archetypes import (
        classify_archetype_full_from_scores,
        get_archetype_policy,
    )

    if default_trim_gain is None:
        default_trim_gain = float(EXIT_DECISION_PARAMS.get("trim_min_gain_pct", 0.08))
    n = precomp.quality_scores.shape[0]
    tp_arr = np.full(n, default_take_profit, dtype=np.float64)
    stop_arr = np.full(n, default_trailing_stop, dtype=np.float64)
    harvest_arr = np.full(n, default_take_profit, dtype=np.float64)
    # Per-archetype trim gain (policy.trim_profit_threshold) — mirrors live
    # sell_engine, which uses the archetype trim threshold when trim is enabled.
    trim_arr = np.full(n, default_trim_gain, dtype=np.float64)
    min_hold_arr = np.full(n, default_min_hold, dtype=np.int32)
    enabled_arr = np.ones(n, dtype=bool)
    score_mult_arr = np.ones(n, dtype=np.float64)
    pos_mult_arr = np.ones(n, dtype=np.float64)
    max_sleeve_arr = np.full(n, np.nan, dtype=np.float64)
    min_score_arr = np.full(n, np.nan, dtype=np.float64)
    confirm_arr = np.zeros(n, dtype=bool)  # thesis_exit_requires_confirmation
    deepdd_arr = np.zeros(n, dtype=bool)  # allow_deeper_drawdown
    labels = [""] * n
    buckets = [""] * n  # confidence bucket per stock (for attribution rollups)

    if arch_cfg_override is not None and arch_cfg_override:
        arch_cfg = arch_cfg_override
    else:
        arch_cfg = ARCHETYPE_PARAMS if ARCHETYPE_PARAMS.get("enabled", False) else None
    arrays = {
        "tp": tp_arr,
        "stop": stop_arr,
        "harvest": harvest_arr,
        "trim": trim_arr,
        "min_hold": min_hold_arr,
        "enabled": enabled_arr,
        "score_mult": score_mult_arr,
        "pos_mult": pos_mult_arr,
        "max_sleeve": max_sleeve_arr,
        "min_score": min_score_arr,
        "confirm": confirm_arr,
        "deepdd": deepdd_arr,
        "labels": labels,
        "buckets": buckets,
        # Names that could not be classified: they trade on the general levels (D18).
        "failures": [],
    }
    if arch_cfg is None:
        return arrays

    # Archetype classification feeds per-archetype caps / exits / min_score_to_buy — the
    # TRADE path — so it must use the CAUSAL PIT quality/income of its day when present, not
    # the static current-snapshot (which would leak look-ahead through the archetype policy).
    # Falls back to the static 1D arrays when PIT is off.
    # Sector/industry/market_cap come from precomp too, so the backtest classifier sees
    # more of what live sees.
    _ind_labels = precomp.industry_labels if precomp.industry_labels else ()
    _sec_labels = precomp.sector_labels if precomp.sector_labels else ()
    pit = precomp.quality_scores_daily is not None
    seen: dict = {}  # the signal rows classify() reads

    def read_day(day: int, momentum: np.ndarray | None) -> None:
        caps = precomp.market_caps
        if pit:  # never the latest market cap on a historical day
            caps = None if precomp.market_caps_daily is None else precomp.market_caps_daily[day]
        seen.update(
            quality=precomp.quality_scores_daily[day] if pit else precomp.quality_scores,
            income=(
                precomp.income_scores_daily[day]
                if precomp.income_scores_daily is not None
                else precomp.income_scores
            ),
            traps=_yield_traps_at_day(precomp, day),
            caps=caps,
            momentum=momentum,
            value=(
                _value_score_at_day(precomp, params, day)
                if with_value_score and params is not None
                else None
            ),
        )

    if pit and params is not None and precomp.ret_3m_daily is not None:
        # PIT path: classify with CAUSAL day-0 price-derived momentum, matching the
        # day-0 PIT quality/income above. precomp.momentum_scores comes from the
        # CURRENT snapshot, so using it classified a historical window's archetypes
        # (and their caps/exits/min_score policies) with future momentum.
        _mom0 = (
            initial_momentum
            if initial_momentum is not None
            else _momentum_score_at_day(precomp, params, 0)
        )
    else:
        _mom0 = None if pit else precomp.momentum_scores
    read_day(0, _mom0)

    failed: set[int] = set()  # a name counts once, however often it is classified
    policies: dict = {}  # type -> policy under this run's arch_cfg
    pool = type_pool.get()

    def score(row, i) -> float:
        value = float(row[i])
        return value if np.isfinite(value) or not with_value_score else 0.0

    def classify(i):
        try:
            _sec = _sec_labels[i] if i < len(_sec_labels) else None
            _ind = _ind_labels[i] if i < len(_ind_labels) else None
            _caps, _moms = seen["caps"], seen["momentum"]
            _mc = (
                float(_caps[i])
                if (_caps is not None and i < len(_caps) and np.isfinite(_caps[i]))
                else None
            )
            _mom = (
                float(_moms[i])
                if (_moms is not None and i < len(_moms) and np.isfinite(_moms[i]))
                else 0.0
            )
            _q, _inc, _yt = score(seen["quality"], i), score(seen["income"], i), bool(seen["traps"][i])
            _val = None if seen["value"] is None else score(seen["value"], i)
            # The type and its confidence follow from these inputs alone; arch_cfg only
            # picks the policy. So a search may reuse them across parameter vectors.
            key = (_q, _mom, _inc, _yt, _sec, _ind, _mc, _val)
            known = None if pool is None else pool.get(key)
            if known is None:
                # Use the full classifier to also capture confidence_bucket for attribution.
                _full = classify_archetype_full_from_scores(
                    quality_score=_q,
                    momentum_score=_mom,
                    income_score=_inc,
                    yield_trap=_yt,
                    archetype_cfg=arch_cfg,
                    sector=_sec,
                    industry=_ind,
                    market_cap=_mc,
                    value_score=_val,
                )
                policy, bucket = _full.policy, _full.confidence_bucket
                if pool is not None and len(pool) < TYPE_POOL_ENTRIES:
                    pool[key] = (policy.archetype, bucket)
            else:
                label, bucket = known
                if label not in policies:
                    policies[label] = get_archetype_policy(label, arch_cfg)
                policy = policies[label]
            buckets[i] = bucket
            tp_arr[i] = policy.harvest_profit_threshold
            stop_arr[i] = policy.trailing_stop_pct
            harvest_arr[i] = policy.harvest_profit_threshold
            trim_arr[i] = float(policy.trim_profit_threshold)
            min_hold_arr[i] = int(policy.minimum_hold_days)
            enabled_arr[i] = bool(policy.enabled)
            score_mult_arr[i] = float(policy.score_multiplier)
            pos_mult_arr[i] = float(policy.max_position_multiplier)
            max_sleeve_arr[i] = (
                np.nan if policy.max_active_weight is None else float(policy.max_active_weight)
            )
            min_score_arr[i] = (
                np.nan if policy.min_score_to_buy is None else float(policy.min_score_to_buy)
            )
            confirm_arr[i] = bool(policy.thesis_exit_requires_confirmation)
            deepdd_arr[i] = bool(policy.allow_deeper_drawdown)
            labels[i] = policy.archetype
        except Exception as exc:
            # General levels, as live without a policy; not the type of an earlier day.
            tp_arr[i] = harvest_arr[i] = default_take_profit
            stop_arr[i] = default_trailing_stop
            trim_arr[i] = default_trim_gain
            min_hold_arr[i] = default_min_hold
            score_mult_arr[i] = pos_mult_arr[i] = 1.0
            max_sleeve_arr[i] = min_score_arr[i] = np.nan
            enabled_arr[i] = True
            confirm_arr[i] = deepdd_arr[i] = False
            labels[i] = buckets[i] = ""
            if i not in failed:
                failed.add(i)
                arrays["failures"].append(f"{precomp.symbols[i]}: {type(exc).__name__}: {exc}")

    if lazy:
        # Every position starts flat and enters through _do_buy. Classify BEFORE
        # applying any policy to eligible names, using the signals of the day last read
        # (not the later date the name first qualified).
        ready = np.zeros(n, dtype=bool)

        def ensure(eligible):
            indices = np.flatnonzero(eligible & ~ready)
            for i in indices:
                classify(i)
            ready[indices] = True

        def refresh(day, momentum):
            read_day(day, momentum)
            ready[:] = False

        arrays["ensure"] = ensure
        arrays["refresh"] = refresh
    else:
        for i in range(n):
            classify(i)
    return arrays


def resolve_archetype_aware(flag: bool | None) -> bool:
    """None → follow archetype_management.enabled (live config); True/False → as given."""
    if flag is None:
        return bool(ARCHETYPE_PARAMS.get("enabled", False))
    return bool(flag)


def run_simulation(
    precomp: PrecomputedData,
    params: np.ndarray,
    starting_capital: float = 10_000.0,
    slippage_bps: float = 0.0,
    commission_per_trade: float = 0.0,
    weekly_contribution: float = 0.0,
    rebalance_frequency_days: int = 5,
    exit_check_frequency_days: int | None = None,
    cs_params: dict | None = None,
    archetype_aware: bool | None = None,
    cluster_tracking: bool = False,
    scope: str = "overall_strategy",
    accounting_trace: list | None = None,
    oc_enabled_override: bool | None = None,
    carried_cash_routing: str | None = None,
    defensive_buy_gate: bool = True,
    regime_max_buys: bool = True,
    terminal_liquidation: bool = True,
    terminal_grace_sessions: int = TERMINAL_GRACE_SESSIONS,
    type_value_score: bool = True,
    type_every_rebalance: bool = True,
    same_run_exit_scores: bool = True,
    below_200dma_penalty: bool = True,
    harvest_etfs_only: bool = True,
    wash_sale_block: bool = True,
    calendar_hold_days: bool = True,
    any_weak_score_counts: bool = True,
    live_buy_passes: bool = True,
    live_candidate_pool: bool = True,
    live_run_peak: bool = True,
    live_exit_days: bool = True,
    live_sale_cooldown: bool = True,
    live_exit_basis: bool = True,
) -> SimResult:
    """
    Simulate the strategy over the precomputed price history.

    terminal_liquidation=True (default): a held name with no real print (real_print_panel)
    for more than `terminal_grace_sessions` consecutive sessions is sold on that session at
    its last real close, exit_type "delisted_or_acquired", and names are never bought on a
    vendor-padded row. The decision reads prints up to that session only. The proceeds are
    ordinary carried cash of the scope, not same-run exit proceeds (live did not sell; the
    broker's payout is simply in the next run's pool). NOT MODELLED: deal consideration,
    acquirer shares, bankruptcy recovery and payout delay. False reproduces the pre-D11
    simulator, which carried such a holding at its last cached close to the end of the run.
    `SimResult.terminal_liquidation` counts no-print and frozen holdings and padded-row
    buys in either arm. `forced_liquidations` and `padded_row_universe_blocks` count what the
    rule itself does, so both are 0 by construction when it is off.

    Three live-faithful defaults (D22); False restores the earlier simulator, one by one:
    type_value_score: the type classifier reads the value score (and 0.0 for a missing
    score), as live's does. Without it no name can become `value_recovery` on value.
    type_every_rebalance: types are read anew at each rebalance, before the sell checks, for
    held names and buy candidates. False keeps the type of the window's day 0. Archetype
    rollups then book a position under its type of that day; a trade record has both types.
    same_run_exit_scores: the sell checks of a rebalance read that rebalance's scores and
    momentum, as live does (it refreshes the data, then sells, then buys). False reads the
    previous rebalance's. Day d scores use rows up to d and filings before d, the same
    vintage the buys of day d always used. Exit checks between rebalances read the last
    rebalance's types and scores in either arm.

    Five more live-faithful defaults (D23), each with False as its before arm. The first three
    also follow the config switch live reads:
    below_200dma_penalty: a name at or under its own 200-day mean enters with its score times
    `contrarian_penalty.score_multiplier` and at most `max_position_multiplier` of an equal
    share of the stock budget. Sell checks keep the plain score.
    harvest_etfs_only: take-profit, harvest and trim proceeds buy `harvest.harvest_etfs`, no
    leg under the minimum order, nothing under `min_harvest_amount`. Otherwise the ETF basket.
    wash_sale_block: no buy of a name sold at a loss in the last 30 calendar days.
    calendar_hold_days: holding periods are compared in calendar days, as live counts them.
    Otherwise in sessions. `hold_days` in the trade log stays in sessions.
    any_weak_score_counts: the second weak check counts every weak score past the minimum hold.
    Otherwise only those the decision-adjustment floors would already sell.

    live_buy_passes=True (default, live-faithful, D24): a rebalance buys in up to
    `max_iterations` passes, as live `rebalance()` does. A budget too small to spread is
    offered to the top max(3, 2 x affordable orders) names only; a name that was bought,
    blocked or capped is out for the run; each later pass offers ALL cash left to the names
    not reached yet; the run ends at the first pass that neither bought nor followed a sale.
    Names cool down before the ranking, which ignores the type's score multiplier. False
    reproduces the single pass down all ranks.

    live_candidate_pool=True (default, live-faithful, D25): every buy pass takes the
    `risk.max_sentiment_candidates` best-ranked names that pass the gates, are not cooling
    down after a sale and are not out for this run, so the pool refills on each pass. Names
    their type keeps out still use a place. `candidate_selection.max_candidates` (vector slot
    45) has no effect. False cuts once per rebalance to that setting, which live never reads,
    before the cooldown.

    Three more live-faithful defaults (D26), False restoring the earlier simulator:
    live_run_peak: the peak behind the trailing stop is the highest price seen on a run day
    (a rebalance), starting at the cost of the purchase. Live stores it when it runs and no
    other job does. The opportunity-cost stall clock reads that peak and is likewise reset on
    run days only. False takes the highest daily close, which arms and fires sooner.
    live_exit_days: sales happen on run days only. False adds a check on the window's last day
    and takes the cadence of `backtest.exit_check_frequency_days`.
    live_sale_cooldown: `cooldown_days_after_*` count CALENDAR days, and the stop-out one
    applies after any full sale at a loss, whatever the reason, as live records it. False
    counts sessions and applies it after a stop loss or trailing stop.

    live_exit_basis=True (default, live-faithful, D31): what live derives from the broker's
    gain or the stored peak is read on quoted prices: cached close x `level_multiplier_daily`,
    an average cost of dollars paid / quoted shares bought, and a peak of quoted prices. That
    is the stop, the trail and its arming, take-profit, harvest, trim, the gain in the
    weak-score review, progress behind the stall clock, and the loss flag behind the wash-sale
    block and the cooldown. A holding with a check day without a grounded level is judged
    wholly on the cached close from that day until it is sold (`cached_basis_holdings`).
    Fills, marks, returns and the trade log stay on the cached close. False judges every exit
    on it, where a dividend lowers past costs and peaks and so reads as a gain.

    regime_max_buys=True (default, live-faithful): the per-rebalance buy cap is replaced
    by `regime.<label>.max_buys_override` on a session with that label, as live
    `_resolve_regime_params` does (neutral: 4 instead of 8 in the shipped config). False
    reproduces the pre-D10 simulator (one cap in every regime).

    defensive_buy_gate=True (default, live-faithful): no stock buy on a session whose
    regime label is "defensive" — live `buy_cycle` returns before any candidate work in
    that regime, unconditionally (no config key). ETF buys of the contribution, exits
    and marks still run; the unspent stock budget follows the scope's cash routing.
    Pass False to reproduce the pre-D08 simulator as a "before" arm.

    carried_cash_routing=None (default) takes the scope's policy from
    backtesting.cash_routing: `overall_strategy` and `etf_allocation` re-split carried cash
    like the live run ("live_resplit"); `active_sleeve_compounding` keeps unspent cash in
    the sleeve ("hold_in_sleeve"). Pass "hold_in_sleeve" with either of the first two to
    reproduce the old accounting (pre-D02 / pre-D12) as a "before" arm. Asking the
    isolated-book scope for the re-split raises: its cash figures are not comparable.

    archetype_aware=None (default) follows the live config
    (archetype_management.enabled) so every caller — robust scan, tuner objective,
    UI backtests — simulates the per-archetype exit ladder that actually trades.
    Before 2026-09-09 the default was False: the robust-score windows and the DE
    objective silently ran the GLOBAL ladder (trail -0.44 / TP +0.80) while live ran
    the archetype ladder (trail -0.06..-0.22 / harvest +0.18..+0.70), so gauntlet
    verdicts on archetype knobs were blind to them. Pass True/False to force a mode.

    params layout (16 base slots — tuner presets APPEND more; see tuning/constants.py):
      [0] sw_value  [1] sw_quality  [2] sw_income  [3] sw_momentum
      [4] index_pct  [5] metric_threshold  [6] take_profit_pct
      [7] sell_weak_below  [8] trailing_stop  [9] value_pe_weight
      [10-15] momentum input sub-weights
              (rs_3m, rs_6m, risk_adj_3m, trend_structure, return_1m, return_5d)
    """
    n_days, n_stocks = precomp.prices.shape
    n_etfs = precomp.etf_prices.shape[1]
    archetype_aware = resolve_archetype_aware(archetype_aware)

    index_pct = float(params[4])
    metric_threshold = float(params[5])
    take_profit_pct = float(params[6])
    sell_weak_below = float(params[7])
    trailing_stop = float(params[8])

    _trim_cfg = decisions("exit_decision", EXIT_DECISION_PARAMS)
    _trim_enabled = bool(_trim_cfg.get("trim_enabled", True))
    _trim_fraction = float(_trim_cfg.get("trim_fraction", 0.33))
    _trim_min_gain = float(_trim_cfg.get("trim_min_gain_pct", 0.08))
    _trim_score_below = float(
        _trim_cfg.get(
            "trim_score_below",
            metric_threshold * (1.0 + float(_trim_cfg.get("trim_score_delta_threshold", -0.15))),
        )
    )
    _trim_to_etfs_pct = float(_trim_cfg.get("trim_to_etfs_pct", 0.85))
    _harvest_to_etfs_pct = float(HARVEST_PARAMS.get("harvest_to_etfs_pct", 1.0))
    # ── DAE soft-exit floors (mirror DecisionAdjustmentEngine._evaluate_soft_exit) ─
    # The faithful exit/hold/downgrade tree below is keyed on these floors. They are
    # now load-bearing in the backtest (previously the simulator only consulted
    # review_score_below + positive P/L, so these floors were inert).
    _dae_floors = {
        "hard_exit_score_below": float(_trim_cfg.get("hard_exit_score_below", 0.20)),
        "thesis_intact_hard_exit_below": float(
            _trim_cfg.get("thesis_intact_hard_exit_below", 0.35)
        ),
        "harvest_profit_threshold": _HARVEST_PROFIT_THRESHOLD,
        "trim_profit_threshold": float(_trim_cfg.get("trim_profit_threshold", 0.08)),
        "positive_pnl_review_floor": float(_trim_cfg.get("positive_pnl_review_floor", 0.00)),
        "positive_momentum_review_floor": float(
            _trim_cfg.get("positive_momentum_review_floor", 0.10)
        ),
        "strong_quality_review_floor": float(_trim_cfg.get("strong_quality_review_floor", 0.70)),
        "thesis_intact_review_floor": float(_trim_cfg.get("thesis_intact_review_floor", 0.60)),
        "positive_pnl_exit_downgrade": bool(_trim_cfg.get("positive_pnl_exit_downgrade", True)),
        "positive_momentum_exit_downgrade": bool(
            _trim_cfg.get("positive_momentum_exit_downgrade", True)
        ),
        "strong_quality_exit_downgrade": bool(_trim_cfg.get("strong_quality_exit_downgrade", True)),
    }
    # When the tuner appends exit-floor slots (active_exit_floors preset), let the
    # optimizer move the floors; otherwise they stay at the config values above.
    from tuning.constants import (
        contribution_timing_cfg_from_params,
        exit_floors_cfg_from_params,
        opportunity_cost_cfg_from_params,
        rebalance_cfg_from_params,
    )

    # Rebalance cadence + post-sell/stopout cooldowns (active_rebalance_cooldown preset).
    # Overrides the rebalance_frequency_days arg and the cooldown_sell/stop locals (read
    # below) when the slots are present; otherwise config/arg values are used. NOTE:
    # rebalance_frequency_days also gates contribution timing (is_contrib_day).
    _rebal_override = rebalance_cfg_from_params(params)
    if "rebalance_frequency_days" in _rebal_override:
        rebalance_frequency_days = int(_rebal_override["rebalance_frequency_days"])
    # Live sells only inside its weekly run, so exits are checked on the run days and a
    # breach in between waits. An explicit argument (1 = daily) asks another question.
    if exit_check_frequency_days is None:
        exit_check_frequency_days = (
            rebalance_frequency_days
            if live_exit_days
            else int(BACKTEST_PARAMS.get("exit_check_frequency_days", 1))
        )
    _dae_floors.update(exit_floors_cfg_from_params(params))

    # ── Contribution-timing overlay (buy-the-dip weekly contribution sizing) ──
    # The whole schedule depends only on benchmark prices + config, so it is
    # precomputed for every day here (after the rebalance-cadence override, which
    # gates contribution days). Disabled → flat `weekly_contribution` on every
    # contribution day, byte-identical to the pre-overlay simulator. The SAME
    # varied schedule feeds the benchmark comparators below, so excess-vs-SPY
    # stays apples-to-apples. Strictly config-gated: tuned slots refine the
    # overlay but never enable it.
    from portfolio.contribution_timing import (
        build_contribution_schedule,
        summarize_decisions,
    )

    _ct_cfg = None
    if CONTRIBUTION_TIMING_PARAMS.get("enabled", False):
        import copy as _ct_copy

        _ct_cfg = _ct_copy.deepcopy(CONTRIBUTION_TIMING_PARAMS)
        _ct_over = contribution_timing_cfg_from_params(params)
        if _ct_over:
            _ct_cfg["multiplier"].update(_ct_over.get("multiplier", {}))
            _ct_cfg["dip_signal"]["weights"].update(_ct_over.get("weights", {}))
    _ct_regimes = None
    if _ct_cfg is not None:
        _ct_regimes = precomp.regime_labels_daily
        if _ct_regimes is None:
            # Point-in-time labels via the canonical helper (same path the
            # random-window harness uses) so the defensive multiplier cap is
            # live in sims, not just in the live path.
            try:
                from backtesting.regime_scope import regime_labels as _ct_rl

                _ct_regimes = _ct_rl(precomp)
            except Exception:
                _ct_regimes = None
    _contrib_amounts, _ct_decisions = build_contribution_schedule(
        precomp.benchmark_prices,
        n_days,
        rebalance_frequency_days,
        weekly_contribution,
        _ct_cfg,
        regime_labels=_ct_regimes,
    )

    # ── Opportunity-cost ("max hold without progress") exit ───────────────────
    # Culls positions that make NO progress for _oc_stall_max_days, to recycle
    # active-sleeve capacity. The stall clock resets whenever a position makes
    # progress (fresh high within band OR momentum >= floor), so a running winner
    # is never culled. Frozen OFF by default — `_oc_enabled` follows config so it
    # can never leak into unrelated preset tunes (every tune passes the full
    # 104-slot vector). The active_opportunity_cost preset tunes the three
    # thresholds below; the TUNER entry points pass oc_enabled_override=True when
    # those slots are actively searched (constants.oc_force_enable_for), so the
    # search runs live while plain backtests keep the config behavior.
    _oc_cfg = _trim_cfg.get("opportunity_cost", {}) or {}
    _oc_enabled = (
        bool(_oc_cfg.get("enabled", False))
        if oc_enabled_override is None
        else bool(oc_enabled_override)
    )
    _oc_stall_max_days = int(_oc_cfg.get("stall_max_days", 120))
    _oc_reclaim_band = float(_oc_cfg.get("reclaim_band", 0.03))
    _oc_mom_floor = float(_oc_cfg.get("progress_momentum_floor", 0.10))
    _oc_overrides = opportunity_cost_cfg_from_params(params)
    if _oc_overrides:
        _oc_stall_max_days = _oc_overrides["stall_max_days"]  # already int-rounded
        _oc_reclaim_band = float(_oc_overrides["reclaim_band"])
        _oc_mom_floor = float(_oc_overrides["progress_momentum_floor"])
    # Momentum veto (frozen default off => behavior-preserving). When enabled, a
    # winner still trending up is NOT trimmed even if its cross-sectional score
    # decayed — converts "cut winners" into "cut only STALLED winners". Validated
    # marginal: improves rolling-window hit-rate vs SPY (30/45, sign-test p=0.036)
    # but Wilcoxon p=0.50 (gives up right-tail in strong bulls) and no clean
    # market-direction mechanism (non-monotonic). NOT wired live / NOT in best_alpha.
    # Reuses the formerly-dead `trim_requires_positive_momentum` config key.
    # Signal: a `trim_veto_ret1m_above` threshold (spare names whose trailing 1m
    # return >= thr) if set, else coarse price>=50DMA. See .session_tmp/trim_veto*.py.
    _trim_mom_veto = bool(_trim_cfg.get("trim_requires_positive_momentum", False))
    if scope == "active_sleeve_compounding":
        _trim_to_etfs_pct = 0.0
        _harvest_to_etfs_pct = 0.0
    # ── Carried-cash routing (D02, D12) ────────────────────────────────────────────
    # overall_strategy, etf_allocation: cash left unspent by a rebalance is new money at the next one
    # (deficit-aware ETF/stock split), same-run exit proceeds are recycled whole into
    # the stock budget, and an end-of-run sweep fills the ETF shortfall — the live
    # run's rules (portfolio/manager.py). The isolated stock book keeps its cash.
    from .cash_routing import ROUTING_RESPLIT, resolve_cash_routing, split_new_cash, sweep_amount

    _cash_routing = resolve_cash_routing(scope, carried_cash_routing)
    _resplit = _cash_routing == ROUTING_RESPLIT and n_etfs > 0 and index_pct > 0
    _deficit_routing = bool(REBALANCE_PARAMS.get("proportional_deficit_routing", True))
    _drift_tol = float(REBALANCE_PARAMS.get("drift_tolerance_pct", 0.03))
    _recycled_pending = 0.0  # full-exit proceeds not yet offered to a buy pass
    _route: dict | None = None  # today's routing record (audit trace)
    _gated_today = False  # stock buys withheld by the defensive-regime gate (D08)

    # ── Barroso–Santa-Clara vol-scaling overlay (frozen by default)
    # Scope-independent: scales the stock book's exposure by clip(tv/realized_vol).
    # No-op unless explicitly enabled in config. See util.SLEEVE_VOL_OVERLAY.
    _svo_cfg = SLEEVE_VOL_OVERLAY
    _svo_enabled = bool(_svo_cfg.get("enabled", False))
    _svo_tv = float(_svo_cfg.get("target_vol", 0.15))
    _svo_lb = int(_svo_cfg.get("lookback", 63))
    _svo_wmax = float(_svo_cfg.get("w_max", 1.0))
    _svo_band = float(_svo_cfg.get("deadband", 0.08))
    _svo_minhist = int(_svo_cfg.get("min_history", 63))
    _svo_switch = float(_svo_cfg.get("switch_bps", 20.0)) / 10_000.0
    _svo_cur_w = _svo_wmax  # current applied exposure weight (starts fully invested)

    base_slippage = slippage_bps / 10_000.0
    bp_cfg = BACKTEST_PARAMS
    use_vol_slip = bp_cfg.get("vol_slippage_scaling", True)
    vol_slip_mult = bp_cfg.get("vol_slippage_multiplier", 2.0)
    cooldown_sell = int(
        _rebal_override.get("cooldown_days_after_sell", bp_cfg.get("cooldown_days_after_sell", 3))
    )
    cooldown_stop = int(
        _rebal_override.get(
            "cooldown_days_after_stopout", bp_cfg.get("cooldown_days_after_stopout", 7)
        )
    )
    max_trades_week = bp_cfg.get("max_trades_per_week", 10)

    min_order = RISK_LIMITS["min_order_amount"]
    max_single_pct = RISK_LIMITS["max_single_position_pct"]
    max_sector_pct = RISK_LIMITS["max_sector_pct"]
    max_order_pct = RISK_LIMITS["max_order_pct_of_cash"]
    max_buys = RISK_LIMITS["max_buys_per_rebalance"]
    # Cap-proxy sizing: when on, budget is allocated ∝ dollar-volume (size) instead of ∝ score.
    # Ranking still by score (momentum-dominant); only the WEIGHTING changes. The per-name/sector/
    # cluster caps still bind, so this is a size-TILT within diversification, not concentration.
    _size_by_dv = bool(RISK_LIMITS.get("size_by_dollar_volume", False))
    # Live-liquidity-gate panel: the loader builds it on the full load. A precomp that
    # carries raw dollar volume but no panel (hand-built / older fixtures) derives it
    # ONCE per run here.
    if (
        precomp.dollar_vol_21d_daily is None
        and precomp.dollar_volume_daily is not None
        and float(RISK_LIMITS.get("min_dollar_volume", 0.0)) > 0
    ):
        precomp = precomp._replace(
            dollar_vol_21d_daily=trailing_dollar_volume_panel(precomp.dollar_volume_daily)
        )

    # Real-print panel (D11): built by the loader on the full load; derived once here for a
    # hand-built precomp. Needed in both arms (the counters measure the "before" arm too).
    _real_print = precomp.real_print_mask_daily
    if _real_print is None:
        _real_print = real_print_panel(
            precomp.prices, precomp.dollar_volume_daily, precomp.tradeable_mask_daily
        )
    _term_grace = int(terminal_grace_sessions)
    _term_stats: dict = {
        "enabled": bool(terminal_liquidation),
        "grace_sessions": _term_grace,
        "forced_liquidations": 0,
        "forced_liquidation_notional": 0.0,
        # held at the close of a session without a real print
        "no_print_position_days": 0,
        "no_print_position_value_days": 0.0,
        # ... of which beyond the grace: the frozen holdings the "before" arm carries
        "frozen_position_days": 0,
        "frozen_position_value_days": 0.0,
        "max_frozen_share_of_active_equity": 0.0,
        "position_days": 0,
        "position_value_days": 0.0,
        # name-dates on buy sessions removed from the entry universe / bought anyway
        "padded_row_universe_blocks": 0,
        "padded_row_buys": 0,
    }

    def _entry_print_row(day: int) -> np.ndarray | None:
        """Real-print row for the entry gate (None = gate off), counting what it blocks."""
        if not terminal_liquidation:
            return None
        listed = np.isfinite(precomp.prices[day]) & (precomp.prices[day] > 0)
        for mask in (precomp.tradeable_mask_daily, precomp.share_adv_mask_daily):
            if mask is not None:
                listed = listed & mask[day]
        _term_stats["padded_row_universe_blocks"] += int((listed & ~_real_print[day]).sum())
        return _real_print[day]

    # Position-sizing override: the active_position_sizing preset appends sizing
    # slots 43-45; when present they take precedence over live RISK_LIMITS.
    if len(params) > 45:
        max_single_pct = float(params[43])
        max_buys = round(float(params[44]))
    # Regime cap on buys per rebalance (D10). Live REPLACES max_buys with
    # regime.<label>.max_buys_override in a neutral / defensive regime
    # (portfolio/manager.py _resolve_regime_params), whatever the base cap is.
    _regime_max_buys: dict[str, int] = {}
    if regime_max_buys:
        for _label in ("neutral", "defensive"):
            _ovr = (REGIME_PARAMS.get(_label, {}) or {}).get("max_buys_override")
            if _ovr is not None:
                _regime_max_buys[_label] = int(_ovr)

    # Per-stock archetype thresholds + controls (used when archetype_aware=True)
    # Build a config override from the params tail (slots 16-39) so the tuner's
    # active_archetype_lifecycle preset takes effect during the sim.
    _arch_cfg_override: dict | None = None
    if len(params) > 15:
        try:
            from tuning.constants import archetype_cfg_from_params

            _arch_cfg_override = archetype_cfg_from_params(params)
        except Exception:
            _arch_cfg_override = None
    current_mom = _momentum_score_at_day(precomp, params, 0)
    if archetype_aware:
        _arch = _build_archetype_thresholds(
            precomp,
            take_profit_pct,
            trailing_stop,
            _MIN_HOLD_DAYS,
            arch_cfg_override=_arch_cfg_override,
            params=params,
            default_trim_gain=_trim_min_gain,
            lazy=True,
            initial_momentum=current_mom,
            with_value_score=type_value_score,
        )
        if type_every_rebalance and "refresh" in _arch:
            _arch["refresh"](0, current_mom)
        _arch_take_profit_arr = _arch["tp"]
        _arch_trailing_stop_arr = _arch["stop"]
        _arch_harvest_arr = _arch["harvest"]
        _arch_trim_gain_arr = _arch["trim"]
        _arch_min_hold_arr = _arch["min_hold"]
        _arch_enabled_arr = _arch["enabled"]
        _arch_score_mult_arr = _arch["score_mult"]
        _arch_pos_mult_arr = _arch["pos_mult"]
        _arch_max_sleeve_arr = _arch["max_sleeve"]
        _arch_min_score_arr = _arch["min_score"]
        _arch_confirm_arr = _arch["confirm"]
        _arch_deepdd_arr = _arch["deepdd"]
        _arch_labels = _arch["labels"]
        _arch_buckets = _arch.get("buckets", [""] * len(_arch_labels))
    else:
        _arch_take_profit_arr = None
        _arch_trailing_stop_arr = None
        _arch_harvest_arr = None
        _arch_trim_gain_arr = None
        _arch_min_hold_arr = None
        _arch_enabled_arr = None
        _arch_score_mult_arr = None
        _arch_pos_mult_arr = None
        _arch_max_sleeve_arr = None
        _arch_min_score_arr = None
        _arch_confirm_arr = None
        _arch_deepdd_arr = None
        _arch_labels = []
        _arch_buckets = []
    _arch_pnl: dict = {}
    _arch_pnl_by_confidence: dict[str, float] = {}
    _arch_trade_counts_by_confidence: dict[str, int] = {}
    _arch_buy_bucket: dict[int, str] = {}
    _arch_trade_counts: dict = {}
    _arch_exit_breakdown: dict = {}
    # Extended rollups
    _arch_buy_archetype: dict[int, str] = {}  # idx → archetype at last buy
    _arch_buy_cost_basis: dict[int, float] = {}  # idx → cost basis at last buy
    _arch_win_count: dict[str, int] = {}
    _arch_completed_sells: dict[str, int] = {}
    _arch_hold_days_sum: dict[str, float] = {}
    _arch_decision_source_counts: dict[str, dict[str, int]] = {}
    _arch_daily_value: dict[str, np.ndarray] = {}
    if archetype_aware:
        from portfolio.position_archetypes import ARCHETYPE_LABELS as _AL

        for _label in _AL:
            _arch_daily_value[_label] = np.zeros(n_days, dtype=np.float64)

    # Cluster concentration tracking (walk-forward, diagnostics only)
    _cluster_snapshots: list = []
    _cluster_labels_by_day: np.ndarray | None = None
    _cluster_pnl: dict[str, float] = {}
    _cluster_trade_counts: dict[str, int] = {}
    _cluster_win_count: dict[str, int] = {}
    _cluster_hold_days_sum: dict[str, float] = {}
    _cluster_buy_cluster: dict[int, str] = {}  # idx → cluster at last buy
    _cluster_decision_counts: dict[str, int] = {"allowed": 0, "downsized": 0, "blocked": 0}
    _cluster_violations_count: int = 0
    try:
        from util import CONCENTRATION_LIMIT_PARAMS as _CLP
    except Exception:
        _CLP = {}
    _max_cluster_w = float(_CLP.get("max_cluster_weight", 0.35))
    _max_sector_w = float(_CLP.get("max_sector_weight", 0.40))
    _n_clusters_ct = int(_CLP.get("n_clusters", 6))

    # Cluster cap enforcement (no-op when warn_only=true, the default).
    _cluster_cap_enabled = bool(
        _CLP.get("enabled", False)
        and not _CLP.get("warn_only", True)
        and (_CLP.get("apply_to", {}) or {}).get("active_sleeve", True)
    )
    _cluster_cap_limit = _max_cluster_w
    _cluster_cap_downsize = bool((_CLP.get("enforcement", {}) or {}).get("downsize_to_fit", True))

    # Auto-enable cluster_tracking when enforcement is on (we need the per-day labels).
    if _cluster_cap_enabled and not cluster_tracking:
        cluster_tracking = True

    if cluster_tracking:
        try:
            from .cluster_tracker import precompute_cluster_labels

            _rebal_days_for_ct = [d for d in range(0, n_days, rebalance_frequency_days)]
            _cluster_labels_by_day = precompute_cluster_labels(
                precomp,
                _rebal_days_for_ct,
                n_clusters=_n_clusters_ct,
            )
            logger.debug(
                "Cluster labels precomputed for %d rebalance days", len(_rebal_days_for_ct)
            )
        except Exception as exc:
            logger.warning("Cluster precomputation failed — tracking disabled: %s", exc)
            cluster_tracking = False

    _cs_params = cs_params if cs_params is not None else decisions(
        "candidate_selection", CANDIDATE_SELECTION_PARAMS
    )
    # One raw momentum panel feeds composite, candidate gates and soft exits.
    # Any residual blend stays local to the composite.
    current_scores = score_stocks_at_day(precomp, params, 0, momentum_score=current_mom)
    _below_penalty = below_200dma_penalty and bool(CONTRARIAN_PENALTY_PARAMS["enabled"])

    def _entry_view(day: int) -> tuple[np.ndarray, np.ndarray | None]:
        """(scores a buy is gated, ranked and sized on, names under the penalty)."""
        below = _below_200dma(precomp, day) if _below_penalty else None
        if below is None:
            return current_scores, None
        factor = float(CONTRARIAN_PENALTY_PARAMS["score_multiplier"])
        return np.where(below, current_scores * factor, current_scores), below

    entry_scores, _below = _entry_view(0)
    candidate_mask, _init_diag = select_candidates(
        0,
        current_scores,
        precomp,
        params,
        _cs_params,
        mom_scores=current_mom,
        real_print_row=_entry_print_row(0),
        entry_scores=entry_scores,
        live_pool=live_candidate_pool,
        cut=not live_candidate_pool,
    )
    _rank01 = None

    stock_shares = np.zeros(n_stocks)
    stock_avg_cost = np.zeros(n_stocks)
    stock_peak = np.zeros(n_stocks)
    # The same two on quoted prices (live_exit_basis). Dollars paid are the same on both, so the
    # cost only needs quoted shares bought per simulated share; a partial sale leaves that ratio.
    quoted_peak = np.zeros(n_stocks)
    quoted_share_ratio = np.ones(n_stocks)
    cached_basis = np.zeros(n_stocks, dtype=bool)  # a check day without a level: sticky
    cached_basis_holdings = 0
    # Last valid traded price per symbol (finite & > 0), updated every day a price
    # prints and seeded from the fill price at buy. Used to mark NaN-priced positions
    # and to fill forced exits — marking/filling at cost basis erased losses and let
    # zero-liquidity names exit at cost. NaN until a symbol has ever printed.
    stock_last_price = np.full(n_stocks, np.nan)
    # Last REAL print per symbol (D11): what a terminal liquidation is dated and priced on.
    # A buy needs a real print, so for a holding both are set from its first session on.
    stock_last_real_day = np.full(n_stocks, -1, dtype=np.int32)
    stock_last_real_price = np.full(n_stocks, np.nan)
    stock_day_bought = np.full(n_stocks, -1, dtype=np.int32)
    stock_day_sold = np.full(n_stocks, -99, dtype=np.int32)
    stock_stopout = np.zeros(n_stocks, dtype=bool)
    # Calendar day of the last full sale at a loss; live blocks a rebuy for 30 days after it.
    _calendar = _calendar_days(precomp)
    stock_loss_sale = np.full(n_stocks, np.iinfo(np.int64).min // 2, dtype=np.int64)
    _wash_block = (
        wash_sale_block
        and bool(DIVIDEND_PARAMS.get("wash_sale_warning"))
        and bool(DIVIDEND_PARAMS.get("block_rebuy_on_wash_sale_risk"))
    )
    # Bought back after an earlier sale: live then counts the hold from its own buy record.
    stock_reopened = np.zeros(n_stocks, dtype=bool)
    # Day index of the last time each position made progress (fresh high or strong
    # momentum). Drives the opportunity-cost stall clock. -1 = not held / no record.
    stock_last_progress_day = np.full(n_stocks, -1, dtype=np.int32)
    # Consecutive evaluations a held position has signalled a soft weak-value exit.
    # Drives archetype `thesis_exit_requires_confirmation`. Resets to 0 whenever the
    # weak signal is absent (incl. when not held), so a sold/rebought name starts fresh.
    stock_weak_streak = np.zeros(n_stocks, dtype=np.int32)
    etf_shares = np.zeros(n_etfs)

    def _level_row(day: int) -> np.ndarray:
        if precomp.level_multiplier_daily is None:
            return np.full(n_stocks, np.nan)
        return precomp.level_multiplier_daily[day].astype(np.float64)

    def _cooling(day: int) -> np.ndarray:
        """Names still waiting after their last sale."""
        wait = np.where(stock_stopout, cooldown_stop, cooldown_sell)
        if not live_sale_cooldown:
            return day - stock_day_sold < wait
        since = _calendar[day] - _calendar[np.maximum(stock_day_sold, 0)]
        return (stock_day_sold >= 0) & (since < wait)

    def _clear_flat_positions(idx: np.ndarray) -> None:
        """Reset per-position state for names in `idx` that an overlay just sold to zero.

        The de-risk overlays decrement shares directly (they are not the exit ladder),
        so a full rotation-out (frac 1.0) used to leave the old peak behind. The rebuy
        path keeps `max(stock_peak, p)`, so a name rebought well below that stale peak
        was instantly trail-armed and stopped out. Mirrors the normal sell-path reset.
        """
        flat = idx[stock_shares[idx] <= 0]
        if len(flat):
            stock_shares[flat] = 0.0
            stock_avg_cost[flat] = 0.0
            stock_peak[flat] = 0.0
            stock_day_bought[flat] = -1
            stock_last_progress_day[flat] = -1

    def _book_full_exit(
        i: int,
        day: int,
        price: float,
        proceeds: float,
        cost_basis: float,
        exit_type: str,
        source: str,
        hold_days: int,
    ) -> None:
        """Trade record, archetype/cluster rollups and entry-tracking reset of a full exit."""
        sym = precomp.symbols[i] if i < len(precomp.symbols) else str(i)
        _al = _arch_labels[i] if _arch_labels and i < len(_arch_labels) else ""
        _al_entry = _arch_buy_archetype.get(int(i), _al)
        _cls_entry = _cluster_buy_cluster.get(int(i), "")
        _pnl_i = proceeds - cost_basis
        trade_log.append(
            TradeRecord(
                date=str(day),
                symbol=sym,
                side="sell",
                quantity=float(stock_shares[i]),
                price=price,
                amount=proceeds,
                exit_type=exit_type,  # type: ignore[arg-type]
                pnl=_pnl_i,
                hold_days=hold_days,
                archetype=_al,
                archetype_at_entry=_al_entry,
                archetype_at_exit=_al,
                decision_source=source,
                cluster_id=_cls_entry,
            )
        )
        if _al:
            _arch_pnl[_al] = _arch_pnl.get(_al, 0.0) + _pnl_i
            _arch_trade_counts[_al] = _arch_trade_counts.get(_al, 0) + 1
            _arch_exit_breakdown.setdefault(_al, {})
            _arch_exit_breakdown[_al][exit_type] = _arch_exit_breakdown[_al].get(exit_type, 0) + 1
            _arch_completed_sells[_al] = _arch_completed_sells.get(_al, 0) + 1
            _arch_hold_days_sum[_al] = _arch_hold_days_sum.get(_al, 0.0) + float(hold_days)
            if _pnl_i > 0:
                _arch_win_count[_al] = _arch_win_count.get(_al, 0) + 1
            _arch_decision_source_counts.setdefault(_al, {})
            _arch_decision_source_counts[_al][source] = (
                _arch_decision_source_counts[_al].get(source, 0) + 1
            )
        if _cls_entry:
            _cluster_pnl[_cls_entry] = _cluster_pnl.get(_cls_entry, 0.0) + _pnl_i
            _cluster_trade_counts[_cls_entry] = _cluster_trade_counts.get(_cls_entry, 0) + 1
            _cluster_hold_days_sum[_cls_entry] = _cluster_hold_days_sum.get(
                _cls_entry, 0.0
            ) + float(hold_days)
            if _pnl_i > 0:
                _cluster_win_count[_cls_entry] = _cluster_win_count.get(_cls_entry, 0) + 1
        # Per-archetype, per-confidence-bucket attribution
        _bucket = _arch_buy_bucket.pop(int(i), "")
        if _al and _bucket:
            _key = f"{_al_entry}|{_bucket}"  # both as of the buy
            _arch_pnl_by_confidence[_key] = _arch_pnl_by_confidence.get(_key, 0.0) + _pnl_i
            _arch_trade_counts_by_confidence[_key] = (
                _arch_trade_counts_by_confidence.get(_key, 0) + 1
            )
        # Clear per-position entry tracking
        if int(i) in _arch_buy_archetype:
            del _arch_buy_archetype[int(i)]
        if int(i) in _arch_buy_cost_basis:
            del _arch_buy_cost_basis[int(i)]

    # ── Regime de-risk overlay (frozen off by default) ────────────────────────
    # On entry into a defensive regime (SPY > 5% below its 200DMA, optionally
    # lagged) rotate `_ro_frac` of the held stock book into the benchmark
    # instrument and hold it in a dedicated overlay bucket until the regime
    # clears, then unwind to cash. The overlay bucket is part of the ACTIVE
    # sleeve (it is added to port_val and is NOT part of etf_value), so the
    # active-equity curve `port_val - etf_value` tracks the benchmark return on
    # the de-risked capital — matching the validated return-space PoC
    # (.session_tmp/regime_real_pinned.py). This closes a live-vs-backtest gap:
    # the LIVE path already de-risks defensively via regime.defensive
    # .index_pct_override, but the backtest historically ignored it.
    _ro_cfg = REGIME_PARAMS.get("defensive", {}) if REGIME_PARAMS else {}
    _ro_frac = float(_ro_cfg.get("backtest_derisk_frac", 0.0))
    _ro_switch = float(_ro_cfg.get("backtest_derisk_switch_bps", 20.0)) / 10000.0
    _ro_lag = int(_ro_cfg.get("backtest_derisk_lag", 0))
    _ro_enabled = _ro_frac > 0.0
    _overlay_units = 0.0  # benchmark units held by the overlay
    _ro_active = False  # currently de-risked?
    _ro_days_active = 0  # telemetry: # days held in de-risked state
    _ro_rotations = 0  # telemetry: # of enter-defensive rotations
    _ro_switch_cost = 0.0  # telemetry: $ switch cost attributable to overlay
    _ro_max_value = 0.0  # telemetry: peak overlay bucket mark-to-market

    cash = float(starting_capital)
    daily_values = np.zeros(n_days)
    ca_daily_values = np.zeros(n_days)
    _active_daily = np.zeros(n_days) if scope == "active_sleeve_compounding" else None
    _ca_active_daily = np.zeros(n_days) if scope == "active_sleeve_compounding" else None
    # Flow-free daily mark-to-market return of the held stock book, used by the
    # vol-scaling overlay. Scope-independent (works in overall_strategy too).
    _svo_rets = np.full(n_days, np.nan)
    total_contributions = float(starting_capital)

    trades_made = 0
    repeat_buy_count = 0
    buy_amount = 0.0
    repeat_buy_amount = 0.0
    sells_made = 0
    trim_count = 0
    harvest_count = 0
    skipped_buys = 0
    cap_reductions = 0
    cooldown_skips = 0
    stopout_count = 0
    trades_this_week = 0
    week_start_day = 0
    total_positions_sum = 0
    max_positions = 0
    total_cash_pct_sum = 0.0
    total_friction = 0.0
    total_traded_notional = 0.0
    regime_days = {"bullish": 0, "neutral": 0, "defensive": 0}
    trade_log: list = []

    _cur_day = 0

    def _effective_slippage(stock_idx: int) -> float:
        if not use_vol_slip or precomp.vol_3m_daily is None:
            return base_slippage
        v = precomp.vol_3m_daily[max(0, min(n_days - 1, _cur_day))]
        vol = float(v[stock_idx]) if np.isfinite(v[stock_idx]) else 0.20
        return base_slippage * (1.0 + vol_slip_mult * vol)

    def _mark_fallback() -> np.ndarray:
        """Mark/fill price when today's print is missing: last valid traded price,
        falling back to cost basis only for a held name that never printed."""
        return np.where(np.isfinite(stock_last_price), stock_last_price, stock_avg_cost)

    def _etf_value(etf_prices_d: np.ndarray) -> float:
        """ETF sleeve value with un-held NaN prices zeroed.

        An ETF listed mid-window keeps LEADING NaNs after the loader's ffill, and
        0 shares x NaN = NaN poisoned port_val for every pre-inception day (metrics
        then went NaN silently — NaN <= 0 is False, so no exception). A NaN price on
        a HELD ETF stays NaN on purpose: that is a data fault worth failing on.
        """
        return float(np.sum(np.where(etf_shares > 0, etf_shares * etf_prices_d, 0.0)))

    def _mark_prices(prices_d: np.ndarray, valid: np.ndarray) -> np.ndarray:
        """Per-symbol mark price vector: today's print where valid, else last traded."""
        return np.where(valid, prices_d, _mark_fallback())

    def _mark_price_i(i: int, prices_d: np.ndarray, valid: np.ndarray) -> float:
        """Scalar mark price for symbol i — same fallback chain as _mark_prices."""
        if valid[i]:
            return float(prices_d[i])
        lp = stock_last_price[i]
        return float(lp) if np.isfinite(lp) else float(stock_avg_cost[i])

    def _current_portfolio_value(day: int) -> float:
        prices_d = precomp.prices[day]
        valid = np.isfinite(prices_d) & (prices_d > 0)
        sv = float(np.sum(stock_shares * _mark_prices(prices_d, valid)))
        ev = _etf_value(precomp.etf_prices[day]) if n_etfs > 0 else 0.0
        return cash + sv + ev

    def _sector_exposures(day: int) -> dict:
        prices_d = precomp.prices[day]
        valid = np.isfinite(prices_d) & (prices_d > 0)
        exposure: dict = {}
        for i in np.where(stock_shares > 0)[0]:
            s = precomp.sector_labels[i] if i < len(precomp.sector_labels) else "Unknown"
            val = float(stock_shares[i]) * _mark_price_i(i, prices_d, valid)
            exposure[s] = exposure.get(s, 0.0) + val
        return exposure

    def _archetype_sleeve_value(label: str, day: int) -> float:
        """Sum stock value across positions tagged to archetype label."""
        if not label or not _arch_labels:
            return 0.0
        prices_d = precomp.prices[day]
        valid = np.isfinite(prices_d) & (prices_d > 0)
        total = 0.0
        for k in np.flatnonzero(stock_shares > 0):
            if _arch_labels[k] == label:
                total += float(stock_shares[k]) * _mark_price_i(k, prices_d, valid)
        return total

    def _buy_passes(day: int, budget: float, sold: bool, limit: float = np.inf) -> None:
        """Live `rebalance()`: buy passes until one neither buys nor follows a sale.

        The first pass spends `budget`, later ones whatever cash is left. `limit` caps the
        whole run (volatility overlay)."""
        done = np.zeros(n_stocks, dtype=bool)
        for number in range(MAX_ITERATIONS):
            if cash < min_order:
                break
            spent = _do_buy(day, budget if number == 0 else min(cash, limit), done)
            limit -= spent
            if spent <= 0 and not (number == 0 and sold):
                break

    def _do_buy(day: int, budget: float, done: np.ndarray | None = None) -> float:
        """One buy pass; returns dollars spent. `done` marks the names live would not look at
        again in this run, and is updated. None: the single pass from before D24."""
        nonlocal cash, trades_made, skipped_buys, cap_reductions, cooldown_skips
        nonlocal total_friction, total_traded_notional, trades_this_week
        nonlocal repeat_buy_count, buy_amount, repeat_buy_amount
        nonlocal _cluster_violations_count, cached_basis_holdings

        if budget <= 0 or (done is None and budget < min_order):
            return 0.0
        prices_d = precomp.prices[day]
        level_d = _level_row(day) if live_exit_basis else None
        cooling = _cooling(day)
        eligible = candidate_mask & np.isfinite(prices_d) & (prices_d > 0)
        # Survivorship-free tradeability guard: delisted names' prices are ffilled past
        # their delist date (so holds can mark/exit) but must never be bought there.
        # candidate_mask is refreshed on rebalance days only, so re-gate per buy day.
        if precomp.tradeable_mask_daily is not None:
            eligible = eligible & precomp.tradeable_mask_daily[day]
        if precomp.share_adv_mask_daily is not None:
            eligible &= precomp.share_adv_mask_daily[day]
        if terminal_liquidation:
            eligible &= _real_print[day]
        if done is not None or live_candidate_pool:
            # Live drops recently sold names before it ranks: they take no seat and no share.
            if done is not None:
                eligible &= ~done
                done |= cooling
            cooldown_skips += int((eligible & cooling).sum())
            eligible &= ~cooling
        if live_candidate_pool:
            # Before the type gates below: a name they drop has used a place, as in live.
            eligible = _best_ranked(
                eligible, entry_scores, int(RISK_LIMITS["max_sentiment_candidates"])
            )

        # Apply per-archetype enabled-flag and min_score_to_buy filter
        if _arch_enabled_arr is not None and _arch_labels:
            if "ensure" in _arch:
                _arch["ensure"](eligible)
            eligible = eligible & _arch_enabled_arr
            ms = _arch_min_score_arr
            if ms is not None:
                # NaN means "no min" → always pass; finite values gate on raw score.
                min_gate = np.where(np.isfinite(ms), entry_scores >= ms, True)
                eligible = eligible & min_gate

        if not eligible.any():
            return 0.0
        if done is not None and budget < min_order:
            done |= eligible  # live gives up these names, then may offer all cash to others
            return 0.0

        # Effective score (used for both ranking AND budget allocation)
        if _arch_score_mult_arr is not None:
            eff_scores = entry_scores * _arch_score_mult_arr
        else:
            eff_scores = entry_scores

        total_score = eff_scores[eligible].sum()
        if total_score <= 0:
            return 0.0

        # Cap-proxy budget weights: dollar-volume (static volume × causal day price) as a size tilt.
        # Selection/ranking is unchanged (still by score); only how budget is split changes.
        if _size_by_dv:
            if precomp.dollar_volume_daily is not None:
                # CAUSAL trailing 21-day dollar-volume — the honest size proxy (no look-ahead).
                _w0 = max(0, day - 20)
                with np.errstate(invalid="ignore"):
                    _dv = np.nanmean(precomp.dollar_volume_daily[_w0 : day + 1], axis=0)
                _dv = np.where(np.isfinite(_dv) & (_dv > 0), _dv, 0.0)
            else:
                # Fallback (default loader has no daily volume): static volume × day price.
                _pd_day = precomp.prices[day]
                _dv = np.where(
                    np.isfinite(_pd_day) & (_pd_day > 0), precomp.volume_arr * _pd_day, 0.0
                )
            _total_dv = _dv[eligible].sum()
        else:
            _dv = None
            _total_dv = 0.0

        portfolio_value = _current_portfolio_value(day)
        sector_exp = _sector_exposures(day)
        # Active-sleeve target value — concentration caps bind the active sleeve, not
        # total PV. Mirrors portfolio/manager.buy_cycle (active_sleeve_value).
        _active_sleeve_val = max((1.0 - index_pct) * portfolio_value, 0.0)
        spent = 0.0
        commission_paid = 0.0
        buys_this_pass = 0

        # Live ranks before it applies the type's score multiplier, which only sizes the order.
        _rank_scores = eff_scores if done is None else entry_scores
        candidate_indices = sorted(np.where(eligible)[0], key=lambda i: -_rank_scores[i])

        # Live-parity allocation floor (manager.buy_cycle sizing-parity fix): every
        # allocation is floored at min_candidate_allocation_pct × the STOCK BUDGET,
        # so small budgets never fragment into noise-sized picks.
        min_alloc_floor = budget * float(RISK_LIMITS.get("min_candidate_allocation_pct", 0.0))

        # Small-budget concentration — mirrors portfolio/manager.buy_cycle. When
        # spreading the budget proportionally (after the min-alloc floor) drops even
        # the top candidate's slice below min_order BUT the budget can clear one
        # order, fund the top-ranked candidates at >= min_order each, down the ranks
        # as a ladder, instead of buying nothing. Only the bench takes part: live cuts the
        # list for its news check, but the cut also holds when every name on it is blocked.
        _concentrate = False
        if candidate_indices:
            if _size_by_dv and _total_dv > 0:
                _best_w = max(_dv[i] for i in candidate_indices) / _total_dv
            else:
                _best_w = max(eff_scores[i] for i in candidate_indices) / total_score
            _best_alloc = min(max(_best_w * budget, min_alloc_floor), budget)
            _concentrate = _best_alloc < min_order <= budget
        if _concentrate and done is not None:
            _bench = max(_CONCENTRATE_MIN_BENCH, 2 * int(budget // min_order))
            candidate_indices = candidate_indices[:_bench]
            total_score = eff_scores[candidate_indices].sum()
            if _size_by_dv:
                _total_dv = _dv[candidate_indices].sum()
        # Live reads cluster weights from the holdings the pass started with.
        _pass_shares = stock_shares if done is None else stock_shares.copy()

        # Track archetype sleeve consumption within this rebalance pass so we cap
        # against running totals, not the stale day-start value.
        sleeve_consumed: dict[str, float] = {}

        n_cands_total = len(candidate_indices)
        _max_buys_today = (
            _regime_max_buys.get(_detect_regime(precomp, day), max_buys)
            if _regime_max_buys
            else max_buys
        )
        for rank_pos, i in enumerate(candidate_indices):
            if buys_this_pass >= _max_buys_today or trades_this_week >= max_trades_week:
                skipped_buys += 1
                if done is not None:
                    done[i] = True
                continue
            if done is not None:
                if budget - spent < min_order:
                    break  # the names from here on stay available to the next pass
                done[i] = True

            if cooling[i]:
                cooldown_skips += 1
                continue
            if _wash_block and _calendar[day] - stock_loss_sale[i] <= _WASH_SALE_DAYS:
                skipped_buys += 1
                continue

            # Live-parity sizing (manager.buy_cycle): the budget SHRINKS as buys
            # fill — each name gets (score / total) × the REMAINING stock budget,
            # floored at min_alloc_floor and capped at what is left.
            remaining_budget = budget - spent
            if remaining_budget < min_order:
                break  # live: "Stock budget below min order — exiting buy loop"
            if _size_by_dv and _total_dv > 0:
                alloc = (_dv[i] / _total_dv) * remaining_budget
            else:
                alloc = (eff_scores[i] / total_score) * remaining_budget
            alloc = min(max(alloc, min_alloc_floor), remaining_budget)

            # Concentration ladder: floor this (top-ranked) name at min_order and
            # cap at the budget still unspent this pass, so the budget funnels into
            # the top few names. Once the unspent budget can't clear another order,
            # stop; when the remainder after this order couldn't clear one, fold it
            # in (mirrors manager.buy_cycle — stranded cash is not a position).
            # Position / sector caps still apply (and can re-skip a name < min_order).
            if _concentrate:
                alloc = min(max(alloc, min_order), remaining_budget)
                if remaining_budget - alloc < min_order:
                    alloc = remaining_budget

            if _below is not None and _below[i]:
                _share = budget / max(n_cands_total, 1)
                alloc = min(alloc, _share * float(CONTRARIAN_PENALTY_PARAMS["max_position_multiplier"]))

            # Cash cap, mirroring RiskManager.can_buy exactly: max_order_pct of the
            # remaining stock budget (live passes stock_amount - stock_deployed as
            # available_cash), relaxed to 1/n_remaining_candidates (few candidates
            # left → deploy fully rather than strand cash to the ETF sweep) and to
            # 1/affordable (affordable = how many min_order orders the budget funds)
            # so the cap never fragments cash into slices below min_order — a $40
            # ladder budget was being halved to $20 < $30 and skipped (2026-09-02).
            n_remaining = n_cands_total - rank_pos
            _eff_order_pct = max_order_pct
            if n_remaining > 0:
                _eff_order_pct = max(_eff_order_pct, 1.0 / n_remaining)
            _afford = int(remaining_budget // min_order) if min_order > 0 else 0
            if _afford >= 1:
                _eff_order_pct = max(_eff_order_pct, 1.0 / _afford)
            _max_by_cash = remaining_budget * _eff_order_pct
            if alloc > _max_by_cash:
                alloc = _max_by_cash
                cap_reductions += 1

            # Per-archetype max_position_multiplier cap on max_single_pct
            _pos_mult = float(_arch_pos_mult_arr[i]) if _arch_pos_mult_arr is not None else 1.0
            _eff_max_single = max_single_pct * _pos_mult

            if portfolio_value > 0:
                cur_pos_val = float(stock_shares[i] * prices_d[i])
                room = portfolio_value * _eff_max_single - cur_pos_val
                if room <= 0:
                    skipped_buys += 1
                    continue
                if alloc > room:
                    alloc = room
                    cap_reductions += 1

            if portfolio_value > 0:
                sector = precomp.sector_labels[i] if i < len(precomp.sector_labels) else "Unknown"
                cur_sector = sector_exp.get(sector, 0.0)
                sector_room = portfolio_value * max_sector_pct - cur_sector
                if sector_room <= 0:
                    skipped_buys += 1
                    continue
                if alloc > sector_room:
                    alloc = sector_room
                    cap_reductions += 1
            else:
                sector = precomp.sector_labels[i] if i < len(precomp.sector_labels) else "Unknown"

            # ── GICS sector concentration cap (active-sleeve relative) ────────
            # Mirrors manager.buy_cycle: enforce max_sector_weight against the active
            # sleeve so one sector can't dominate the stock book. Only when cluster
            # enforcement is active (same config switch). "Unknown" sectors skipped.
            if _cluster_cap_enabled and _active_sleeve_val > 0 and sector and sector != "Unknown":
                _cur_sec_w = sector_exp.get(sector, 0.0) / _active_sleeve_val
                if _cur_sec_w + (alloc / _active_sleeve_val) > _max_sector_w:
                    _sec_fit = max(
                        0.0, _max_sector_w * _active_sleeve_val - sector_exp.get(sector, 0.0)
                    )
                    if _cluster_cap_downsize and _sec_fit >= min_order:
                        alloc = _sec_fit
                        cap_reductions += 1
                    else:
                        skipped_buys += 1
                        continue

            # ── Cluster concentration enforcement (config-gated) ──────────────
            # When the user flips warn_only=false, the simulator's `_do_buy()` enforces
            # cluster caps the same way as live `buy_cycle()`. Defaults are a no-op.
            _cls_for_buy: str | None = None
            if (
                _cluster_cap_enabled
                and _cluster_labels_by_day is not None
                and _active_sleeve_val > 0
            ):
                _rebal_idx = day // rebalance_frequency_days
                if _rebal_idx < _cluster_labels_by_day.shape[0]:
                    _cls = str(_cluster_labels_by_day[_rebal_idx][i])
                    _cls_for_buy = _cls
                    _cur_cw = 0.0
                    for _k in np.where(_pass_shares > 0)[0]:
                        if _k >= _cluster_labels_by_day.shape[1]:
                            continue
                        if str(_cluster_labels_by_day[_rebal_idx][_k]) == _cls:
                            _p_k = (
                                prices_d[_k]
                                if np.isfinite(prices_d[_k]) and prices_d[_k] > 0
                                else (
                                    stock_last_price[_k]
                                    if np.isfinite(stock_last_price[_k])
                                    else stock_avg_cost[_k]
                                )
                            )
                            _cur_cw += float(_pass_shares[_k] * _p_k)
                    # Active-sleeve denominator (not total PV) — see _active_sleeve_val.
                    _cur_cw = _cur_cw / _active_sleeve_val
                    _new_w = _cur_cw + (alloc / _active_sleeve_val)
                    if _new_w > _cluster_cap_limit:
                        _cluster_violations_count += 1
                        if _cluster_cap_downsize:
                            _headroom = max(0.0, _cluster_cap_limit - _cur_cw)
                            _fit = _headroom * _active_sleeve_val
                            if _fit >= min_order:
                                alloc = _fit
                                cap_reductions += 1
                                _cluster_decision_counts["downsized"] += 1
                            else:
                                _cluster_decision_counts["blocked"] += 1
                                skipped_buys += 1
                                continue
                        else:
                            _cluster_decision_counts["blocked"] += 1
                            skipped_buys += 1
                            continue
                    else:
                        _cluster_decision_counts["allowed"] += 1

            # Per-archetype max_active_weight sleeve cap (soft, post-rank)
            _al_i = _arch_labels[i] if _arch_labels and i < len(_arch_labels) else ""
            if (
                _al_i
                and _arch_max_sleeve_arr is not None
                and np.isfinite(_arch_max_sleeve_arr[i])
                and portfolio_value > 0
            ):
                base_sleeve = _archetype_sleeve_value(_al_i, day)
                running = sleeve_consumed.get(_al_i, 0.0)
                sleeve_cap_room = portfolio_value * float(_arch_max_sleeve_arr[i]) - (
                    base_sleeve + running
                )
                if sleeve_cap_room <= 0:
                    skipped_buys += 1
                    continue
                if alloc > sleeve_cap_room:
                    alloc = sleeve_cap_room
                    cap_reductions += 1

            if alloc < min_order:
                skipped_buys += 1
                continue

            p = prices_d[i]
            slip = _effective_slippage(i)
            effective_price = p * (1.0 + slip)
            shares = alloc / effective_price
            friction = alloc * slip + commission_per_trade
            total_friction += friction
            commission_paid += commission_per_trade
            stock_last_price[i] = p  # seed/refresh last traded price at the fill

            shares_before = stock_shares[i]
            avg_cost_before = stock_avg_cost[i]
            is_add = shares_before > 0
            if level_d is not None:
                if not is_add:
                    quoted_peak[i], quoted_share_ratio[i] = 0.0, 1.0
                    cached_basis[i] = not np.isfinite(level_d[i])
                    cached_basis_holdings += int(cached_basis[i])
                # An ungrounded holding never reads the quoted numbers.
                level_i = level_d[i] if np.isfinite(level_d[i]) else 1.0
                quoted_share_ratio[i] = (
                    quoted_share_ratio[i] * shares_before + shares / level_i
                ) / (shares_before + shares)
                if not live_run_peak:
                    quoted_peak[i] = max(quoted_peak[i], p * level_i)
                elif not is_add:
                    quoted_peak[i] = effective_price * level_i
            if is_add:
                old_cost = stock_avg_cost[i] * stock_shares[i]
                stock_avg_cost[i] = (old_cost + alloc) / (stock_shares[i] + shares)
                repeat_buy_count += 1
                repeat_buy_amount += alloc
            else:
                stock_avg_cost[i] = effective_price
                stock_day_bought[i] = day
                stock_reopened[i] = stock_day_sold[i] >= 0
                # A freshly bought name is "making progress" by definition (just
                # selected as a top candidate) — seed its stall clock at buy.
                stock_last_progress_day[i] = day
                trades_made += 1
                trades_this_week += 1
                _arch_buy_archetype[i] = _al_i
                _arch_buy_cost_basis[i] = alloc
                # Capture confidence bucket at buy for by-confidence attribution
                _buy_bucket = _arch_buckets[i] if _arch_buckets and i < len(_arch_buckets) else ""
                if _buy_bucket:
                    _arch_buy_bucket[i] = _buy_bucket
                # Capture cluster label at buy so sell-side rollups can attribute pnl
                if _cls_for_buy is not None:
                    _cluster_buy_cluster[i] = _cls_for_buy
            stock_shares[i] += shares
            _term_stats["padded_row_buys"] += int(not _real_print[day][i])
            # Log every fill, but only opens above start a lifetime or consume a weekly trade.
            buy_amount += alloc
            trade_log.append(
                StockBuyRecord(
                    date=str(day),
                    symbol=precomp.symbols[i] if i < len(precomp.symbols) else str(i),
                    side="buy",
                    buy_type="add" if is_add else "open",
                    quantity=shares,
                    price=effective_price,
                    amount=alloc,
                    commission=commission_per_trade,
                    shares_before=shares_before,
                    shares_after=stock_shares[i],
                    avg_cost_before=avg_cost_before,
                    avg_cost_after=stock_avg_cost[i],
                    reason="buy",
                    archetype=_al_i,
                    archetype_at_entry=_arch_buy_archetype.get(i, _al_i),
                    decision_source="archetype_rule" if _al_i else "global_rule",
                    cluster_id=_cls_for_buy or "",
                )
            )
            if not live_run_peak:
                stock_peak[i] = max(stock_peak[i], p)
            elif not is_add:  # live starts it at max(average cost, price); an add leaves it
                stock_peak[i] = effective_price
            sector_exp[sector] = sector_exp.get(sector, 0.0) + alloc
            if _al_i:
                sleeve_consumed[_al_i] = sleeve_consumed.get(_al_i, 0.0) + alloc
            spent += alloc
            total_traded_notional += alloc
            buys_this_pass += 1

        cash -= spent + commission_paid
        return spent

    # ── ETF/core sleeve allocation weights (single source of truth) ───────────
    # Defaults to config; an ETF-scope tune overrides it from the param vector's slots.
    # enabled:false / equal_weight reproduce the historical equal-weight ETF behavior
    # exactly (the weighted path collapses to 1/n_valid). Mirrors live buy_cycle.
    from portfolio.etf_allocation import etf_target_weights as _etf_tw
    from portfolio.etf_allocation import rebalance_plan as _etf_rebal_plan

    if scope == "etf_allocation":
        # ETF-allocation tuning: read the ETF bucket-weight slots from the param vector
        # (tuning.constants owns the slot layout). Lets every existing gate run an ETF
        # candidate just by passing its vector through — no gate plumbing changes.
        from tuning.constants import etf_alloc_params_from_params as _etf_from_vec

        _slot_p = _etf_from_vec(params)
        _etf_alloc_p = _slot_p if _slot_p is not None else ETF_ALLOCATION_PARAMS
    else:
        _etf_alloc_p = ETF_ALLOCATION_PARAMS
    _etf_syms = list(getattr(precomp, "etf_symbols", []) or [])
    _etf_alloc_on = (
        bool(_etf_alloc_p.get("enabled", False))
        and _etf_alloc_p.get("mode") != "equal_weight"
        and n_etfs > 0
        and len(_etf_syms) == n_etfs
    )
    etf_turnover_notional = 0.0  # one-way $ traded in band-breach rebalances
    _etf_inflow = np.zeros(n_days)  # net $ added to ETF sleeve per day (for sleeve TWR)
    _etf_daily = np.zeros(n_days)  # ETF sleeve $ value per day
    _etf_alloc_frac_sum = 0.0  # Σ etf_value/port_val (for avg allocation)
    _etf_alloc_frac_cnt = 0

    def _etf_weight_arr(
        day: int, valid_mask: np.ndarray, regime: str | None = None
    ) -> np.ndarray:
        """Per-column ETF weights summing to 1 over price-valid ETFs. Equal weight
        when allocation is off — byte-identical to the historical per_etf split."""
        if not _etf_alloc_on:
            w = valid_mask.astype(np.float64)
            s = w.sum()
            return w / s if s > 0 else w
        if regime is None:  # live routes profit with its default, the bullish weights
            regime = _detect_regime(precomp, day)
        valid_syms = [_etf_syms[j] for j in range(n_etfs) if valid_mask[j]]
        wd = _etf_tw(regime, valid_syms, params=_etf_alloc_p)
        arr = np.array([wd.get(_etf_syms[j], 0.0) for j in range(n_etfs)], dtype=np.float64)
        s = arr.sum()
        if s > 0:
            return arr / s
        w = valid_mask.astype(np.float64)
        return w / w.sum() if w.sum() > 0 else w

    # Live routes profit to its harvest ETFs (portfolio.harvest). A panel without any of them
    # keeps the basket: the money has to go to an index fund in either case.
    _harvest_cols = np.isin(_etf_syms, list(HARVEST_PARAMS.get("harvest_etfs") or []))
    _harvest_only = harvest_etfs_only and len(_harvest_cols) == n_etfs and _harvest_cols.any()
    _min_harvest = float(HARVEST_PARAMS.get("min_harvest_amount", 0.0))

    def _route_profit(day: int, proceeds: float, share: float, prices_row: np.ndarray) -> float:
        """Buy ETFs with `share` of realized profit-taking proceeds; returns dollars deployed."""
        if not _harvest_only:
            return _etf_buy_weighted(day, proceeds * share, prices_row)
        if proceeds < _min_harvest:
            return 0.0
        return _etf_buy_weighted(
            day, proceeds * share, np.where(_harvest_cols, prices_row, np.nan), regime="bullish"
        )

    def _etf_buy_weighted(
        day: int, budget: float, prices_row: np.ndarray, regime: str | None = None
    ) -> float:
        """Buy `budget` of ETFs split by target weights; returns dollars deployed.
        ETFs whose slice is below min_order are skipped (matches the old all-or-nothing
        skip when every equal slice was sub-min). Updates etf_shares; caller debits cash."""
        if budget <= 0 or n_etfs == 0:
            return 0.0
        valid = np.isfinite(prices_row) & (prices_row > 0)
        if not valid.any():
            return 0.0
        w = _etf_weight_arr(day, valid, regime)
        spent_ = 0.0
        for j in np.where(valid)[0]:
            amt = budget * w[j]
            if amt >= min_order:
                etf_shares[j] += amt / prices_row[j]
                spent_ += amt
        _etf_inflow[day] += spent_
        return spent_

    # Day 0: ETF buy + initial stock deployment
    _day0_budget = cash
    if n_etfs > 0 and index_pct > 0:
        if live_buy_passes and _resplit:
            _day0_budget = cash * (1.0 - index_pct)
        cash -= _etf_buy_weighted(0, cash * index_pct, precomp.etf_prices[0])
        _day0_budget = min(_day0_budget, cash)

    # Defensive-regime buy gate (D08): live makes no stock buy in a defensive regime
    # (portfolio/manager.py buy_cycle, hard-coded). Same label as the stop tightening.
    if defensive_buy_gate and _detect_regime(precomp, 0) == "defensive":
        _gated_today = True
    elif live_buy_passes:
        _buy_passes(0, _day0_budget, sold=False)
    else:
        _do_buy(0, cash)

    for d in range(n_days):
        _cur_day = d
        prices = precomp.prices[d]
        held = stock_shares > 0

        # Flow-free book return: mark-to-market change of the CURRENTLY held shares
        # from yesterday's close to today's, computed BEFORE any trades today (so no
        # contribution/buy/sell flow contaminates it). Scope-independent vol signal
        # for the BSC overlay. Uses constant shares across the d-1 -> d boundary.
        if _svo_enabled and d > 0:
            _pp = precomp.prices[d - 1]
            _vp = np.isfinite(prices) & (prices > 0) & np.isfinite(_pp) & (_pp > 0) & held
            if _vp.any():
                _v_prev = float(np.sum(stock_shares[_vp] * _pp[_vp]))
                _v_now = float(np.sum(stock_shares[_vp] * prices[_vp]))
                if _v_prev > 0:
                    _svo_rets[d] = _v_now / _v_prev - 1.0

        if d > 0 and (d - week_start_day) >= rebalance_frequency_days:
            trades_this_week = 0
            week_start_day = d

        valid_price = np.isfinite(prices) & (prices > 0)
        # Record today's print as the last valid traded price (in-place so closures see it).
        np.copyto(stock_last_price, prices, where=valid_price)

        # ── Terminal liquidation (D11) ───────────────────────────────────────────
        # Not an exit rule: it runs every session, ahead of the exit ladder and outside
        # its cash window, so the proceeds are carried cash rather than `_exit_proceeds`.
        np.copyto(stock_last_real_day, d, where=_real_print[d])
        np.copyto(stock_last_real_price, prices, where=_real_print[d])
        if terminal_liquidation:
            for i in np.flatnonzero(held & (d - stock_last_real_day > _term_grace)):
                qty, last_real = float(stock_shares[i]), float(stock_last_real_price[i])
                slip = _effective_slippage(i)
                gross = qty * last_real
                proceeds_i = gross * (1.0 - slip)
                total_friction += gross * slip + commission_per_trade
                cash += proceeds_i - commission_per_trade
                _book_full_exit(
                    int(i),
                    d,
                    last_real,
                    proceeds_i,
                    float(stock_avg_cost[i]) * qty,
                    "delisted_or_acquired",
                    "global_rule",
                    d - int(stock_day_bought[i]),
                )
                total_traded_notional += gross
                sells_made += 1
                stock_day_sold[i] = d
                stock_stopout[i] = False
                stock_shares[i] = 0.0
                stock_avg_cost[i] = 0.0
                stock_peak[i] = 0.0
                stock_day_bought[i] = -1
                stock_last_progress_day[i] = -1
                held[i] = False
                _term_stats["forced_liquidations"] += 1
                _term_stats["forced_liquidation_notional"] += gross

        _sells_before = sells_made  # a delisting above is no sale live made in this run
        _run_day = d % rebalance_frequency_days == 0
        if _run_day or not live_run_peak:
            stock_peak = np.where(held & valid_price, np.maximum(stock_peak, prices), stock_peak)

        # A breach between two runs waits for the next one, at the end of the window too.
        # Gate only the exit ladder: overlays, contributions and marks still run.
        _exits_today = (
            exit_check_frequency_days <= 1
            or d % exit_check_frequency_days == 0
            or (not live_exit_days and d == n_days - 1)
        )

        # What the exit rules read. Price, cost and peak always share one basis (D31).
        exit_price, exit_cost, exit_peak = prices, stock_avg_cost, stock_peak
        if live_exit_basis:
            level = _level_row(d)
            quoted = prices * level
            if _run_day or _exits_today or not live_run_peak:
                lost = held & ~cached_basis & ~np.isfinite(level)
                cached_basis |= lost
                cached_basis_holdings += int(lost.sum())
            if _run_day or not live_run_peak:
                seen = held & valid_price & np.isfinite(level)
                quoted_peak[seen] = np.maximum(quoted_peak[seen], quoted[seen])
            exit_price = np.where(cached_basis, prices, quoted)
            exit_cost = np.where(cached_basis, stock_avg_cost, stock_avg_cost / quoted_share_ratio)
            exit_peak = np.where(cached_basis, stock_peak, quoted_peak)

        # ── Rebalance data refresh ───────────────────────────────────────────────
        # Live refreshes the data, then sells, then buys: one vintage for the whole run.
        if d > 0 and d % rebalance_frequency_days == 0:
            _mom_d = _momentum_score_at_day(precomp, params, d)
            if archetype_aware and type_every_rebalance and "refresh" in _arch:
                _arch["refresh"](d, _mom_d)
                _arch["ensure"](held)
            _scores_d = score_stocks_at_day(precomp, params, d, momentum_score=_mom_d)
            if same_run_exit_scores:
                current_mom, current_scores, _rank01 = _mom_d, _scores_d, None

        # Progress counts when live can see it: on run days (live_run_peak), else daily.
        if _oc_enabled:
            progress_mask = held & _progress_vec(
                exit_price,
                exit_peak,
                current_mom,
                _oc_reclaim_band,
                _oc_mom_floor,
            )
            if _run_day or not live_run_peak:
                stock_last_progress_day = np.where(progress_mask, d, stock_last_progress_day)

        _confirm_checkpoint = (
            _arch_confirm_arr is not None and d > 0 and d % rebalance_frequency_days == 0
        )
        if _exits_today:
            with np.errstate(invalid="ignore", divide="ignore"):
                pct_from_avg = np.where(
                    held & (exit_cost > 0) & valid_price,
                    exit_price / exit_cost - 1.0,
                    0.0,
                )
                pct_from_peak = np.where(
                    held & (exit_peak > 0) & valid_price,
                    exit_price / exit_peak - 1.0,
                    0.0,
                )

            days_held = np.where(stock_day_bought >= 0, d - stock_day_bought, 0)
            # What the minimum holds are compared with. Live takes whole 24-hour days from the
            # broker's opening time, and a run sells before it buys: on the same weekday the
            # last day is not complete yet. A name bought back counts from its buy date.
            if calendar_hold_days:
                hold_clock = np.where(
                    stock_day_bought >= 0,
                    _calendar[d] - _calendar[stock_day_bought] - ~stock_reopened,
                    0,
                )
            else:
                hold_clock = days_held
            take_profit_ok = current_scores < metric_threshold * _TAKE_PROFIT_FLOOR_MULTIPLIER
            _eff_tp = _arch_take_profit_arr if _arch_take_profit_arr is not None else take_profit_pct
            _eff_stop = (
                _arch_trailing_stop_arr if _arch_trailing_stop_arr is not None else trailing_stop
            )
            _eff_minhold = _arch_min_hold_arr if _arch_min_hold_arr is not None else _MIN_HOLD_DAYS
            # Weak-value/thesis-exit hold gate — mirrors live sell_engine: min_days =
            # max(sell_rules.min_days_held_before_value_exit, archetype minimum_hold_days)
            # per name when archetype management is active; the flat config value otherwise.
            _eff_value_min_days = (
                np.maximum(_MIN_DAYS_HELD_BEFORE_VALUE_EXIT, _arch_min_hold_arr)
                if _arch_min_hold_arr is not None
                else _MIN_DAYS_HELD_BEFORE_VALUE_EXIT
            )

            if _oc_enabled:
                stall_days = np.where(stock_last_progress_day >= 0, d - stock_last_progress_day, 0)
                oc_mask = (
                    held
                    & ~progress_mask
                    & (stall_days >= _oc_stall_max_days)
                    & (hold_clock >= _eff_minhold)
                )
            else:
                oc_mask = np.zeros(len(held), dtype=bool)

            # Archetype allow_deeper_drawdown: widen the catastrophic hard stop for flagged
            # archetypes so high-conviction names get room before a failure exit.
            _eff_stoploss: np.ndarray | float
            if _arch_deepdd_arr is not None:
                _eff_stoploss = np.where(
                    _arch_deepdd_arr, _STOP_LOSS_PCT * _DEEPER_DD_FACTOR, _STOP_LOSS_PCT
                )
            else:
                _eff_stoploss = _STOP_LOSS_PCT
            # Defensive-regime stop tightening — same knob the live SellDecisionEngine
            # applies (regime.defensive.stop_loss_tighten), e.g. -0.30 → -0.25.
            if _STOP_TIGHTEN > 0 and _detect_regime(precomp, d) == "defensive":
                _eff_stoploss = _eff_stoploss + _STOP_TIGHTEN
            stop_loss_mask = held & (pct_from_avg <= _eff_stoploss)
            # Profit-armed trail: inert until the peak has cleared cost * (1 + arm_gain).
            if _TRAIL_ARM_GAIN > 0:
                trail_armed = (
                    held & (exit_cost > 0) & (exit_peak >= exit_cost * (1.0 + _TRAIL_ARM_GAIN))
                )
            else:
                trail_armed = held
            # An ARMED trail fires with NO hold-day gate — live sell_engine checks the
            # trailing stop before any min-days logic (the arm gate is the only delay).
            trail_mask = trail_armed & (pct_from_peak <= _eff_stop)
            # Live-parity hard exits (sentiment cannot override, no hold-day gate):
            # (a) quality floor breach — day-d PIT quality < sell_low_quality_below
            #     (NaN quality → no exit, matching live's None-skip);
            # (b) yield trap flagged AND composite below sell_weak (sell_yield_trap-gated).
            _qual_d = _pit_or_static(precomp, d)[3]  # day-d quality (PIT or static)
            with np.errstate(invalid="ignore"):
                quality_floor_mask = (
                    held & np.isfinite(_qual_d) & (_qual_d < _SELL_LOW_QUALITY_BELOW)
                )
                if _SELL_YIELD_TRAP:
                    yield_trap_mask = (
                        held & _yield_traps_at_day(precomp, d) & (current_scores < sell_weak_below)
                    )
                else:
                    yield_trap_mask = np.zeros(len(held), dtype=bool)
            # No day gate on take-profit: the live SellDecisionEngine fires TP whenever
            # pct >= take_profit and the name is no longer fundamentally cheap
            # (sell_rules.minimum_days_before_take_profit is config/UI-only, never
            # consulted by the live sell path).
            tp_mask = held & (pct_from_avg >= _eff_tp) & take_profit_ok
            # Score-below-threshold soft-exit candidates. The live SellDecisionEngine
            # raises a soft EXIT here; the DecisionAdjustmentEngine then runs its full
            # tree (confirmed-breakdown / harvest / trim / review / watch / exit) before
            # anything is sold. We replicate that tree faithfully so the exit floors
            # (hard_exit_score_below, positive_momentum/strong_quality/thesis_intact
            # review floors) are load-bearing — a weak score alone never forces an exit.
            _weak_cand = (
                held & (current_scores < sell_weak_below) & (hold_clock >= _eff_value_min_days)
            )
            if _weak_cand.any():
                if _rank01 is None:
                    _rank01 = (_pct_rank_vec(current_scores) + 1.0) / 2.0
                _tis = _thesis_intact_vec(_qual_d, current_mom, pct_from_avg, _rank01)
                weak_val_mask = _dae_soft_exit_full_exit(
                    _weak_cand,
                    snw=current_scores,
                    pnl=pct_from_avg,
                    mom=current_mom,
                    qual=_qual_d,
                    tis=_tis,
                    floors=_dae_floors,
                )
            else:
                weak_val_mask = np.zeros(len(held), dtype=bool)
            # Confirmation requires consecutive weak rebalance evaluations. Exit
            # checks between rebalances may use the streak but never advance it.
            if _arch_confirm_arr is not None:
                if _confirm_checkpoint:
                    _counts = _weak_cand if any_weak_score_counts else weak_val_mask
                    stock_weak_streak = np.where(_counts, stock_weak_streak + 1, 0)
                _confirmed_exit = (~_arch_confirm_arr) | (stock_weak_streak >= _THESIS_CONFIRM_EVALS)
                weak_val_mask = weak_val_mask & _confirmed_exit
            sell_mask = (
                stop_loss_mask
                | trail_mask
                | yield_trap_mask
                | quality_floor_mask
                | tp_mask
                | weak_val_mask
                | oc_mask
            )
        elif _confirm_checkpoint:
            # A rebalance without an exit check had an all-false weak mask.
            stock_weak_streak.fill(0)

        _cash_before_sells = cash
        _full_exit_today = bool(_exits_today and sell_mask.any())
        if _exits_today and sell_mask.any():
            sell_prices = _mark_prices(prices, valid_price)
            sell_notional = float(np.sum(stock_shares[sell_mask] * sell_prices[sell_mask]))
            sell_indices = np.where(sell_mask)[0]
            tp_notional = 0.0  # take-profit proceeds — routed to ETFs like live harvest
            for i in sell_indices:
                slip = _effective_slippage(i)
                proceeds_i = float(stock_shares[i] * sell_prices[i] * (1.0 - slip))
                total_friction += (
                    float(stock_shares[i] * sell_prices[i] * slip) + commission_per_trade
                )
                cash += proceeds_i - commission_per_trade
                is_stopout = bool(stop_loss_mask[i] or trail_mask[i])
                stock_day_sold[i] = d
                stock_stopout[i] = pct_from_avg[i] < 0 if live_sale_cooldown else is_stopout
                if pct_from_avg[i] < 0:
                    stock_loss_sale[i] = _calendar[d]
                if is_stopout:
                    stopout_count += 1
                cost_basis = float(stock_avg_cost[i] * stock_shares[i])
                if stop_loss_mask[i]:
                    _exit = "stop_loss"
                    _src = "global_rule"
                elif trail_mask[i]:
                    _exit = "trailing_stop"
                    _src = (
                        "archetype_rule" if _arch_trailing_stop_arr is not None else "global_rule"
                    )
                elif yield_trap_mask[i]:
                    # Live hard sell: yield trap + weak value (sell_engine, failure_exit).
                    _exit = "yield_trap"
                    _src = "global_rule"
                elif quality_floor_mask[i]:
                    # Live hard sell: quality_score below sell_low_quality_below.
                    _exit = "quality_floor"
                    _src = "global_rule"
                elif tp_mask[i]:
                    _exit = "take_profit"
                    _src = "archetype_rule" if _arch_take_profit_arr is not None else "global_rule"
                    # Live labels a take-profit full exit harvest_exit and routes
                    # harvest_to_etfs_pct of the proceeds into ETFs — accumulate for
                    # the post-loop routing below.
                    tp_notional += proceeds_i
                elif weak_val_mask[i]:
                    _exit = "weak_value"
                    _src = "global_rule"
                elif oc_mask[i]:
                    # Opportunity-cost cull — stalled, no progress for long enough.
                    _exit = "opportunity_cost"
                    _src = "global_rule"
                else:
                    _exit = "weak_value"
                    _src = "global_rule"
                _book_full_exit(
                    int(i), d, float(sell_prices[i]), proceeds_i, cost_basis, _exit, _src, int(days_held[i])
                )
            total_traded_notional += sell_notional
            sells_made += int(sell_mask.sum())
            stock_shares[sell_mask] = 0.0
            stock_avg_cost[sell_mask] = 0.0
            stock_peak[sell_mask] = 0.0
            stock_day_bought[sell_mask] = -1
            stock_last_progress_day[sell_mask] = -1
            # Route take-profit proceeds to the ETF sleeve — live labels these full
            # exits harvest_exit and HarvestManager.route_proceeds deploys
            # harvest_to_etfs_pct of them into ETFs (manager.py take-profit routing).
            # Same machinery + scope handling as the partial-harvest block below
            # (_harvest_to_etfs_pct is zeroed under active_sleeve_compounding).
            if n_etfs > 0 and tp_notional * _harvest_to_etfs_pct > 0:
                cash -= _route_profit(d, tp_notional, _harvest_to_etfs_pct, precomp.etf_prices[d])

        # ── Harvest exits (partial profit-taking — mirrors live HARVEST action) ─
        # Triggered when pct_from_avg >= harvest_profit_threshold AND the name is no
        # longer fundamentally cheap (take_profit_ok). Live has NO partial harvest
        # for still-cheap names: at pct >= the archetype harvest threshold the live
        # decision is full-exit if score < metric_threshold × floor_multiplier, else
        # HOLD — so what tp_mask spared above must be HELD here, not trimmed down.
        # Sells harvest_fraction (default 40%) of the position and routes
        # proceeds to ETFs, matching the live HarvestManager behaviour.
        if _exits_today:
            _eff_harvest = (
                _arch_harvest_arr if _arch_harvest_arr is not None else _HARVEST_PROFIT_THRESHOLD
            )
            harvest_mask = (
                held
                & ~sell_mask
                & (pct_from_avg >= _eff_harvest)
                & take_profit_ok
                & (hold_clock >= _eff_minhold)
            )
        if _exits_today and harvest_mask.any():
            harv_prices = _mark_prices(prices, valid_price)
            harv_indices = np.where(harvest_mask)[0]
            harv_notional = 0.0
            _harv_src = "archetype_rule" if _arch_harvest_arr is not None else "global_rule"
            for i in harv_indices:
                shares_to_sell = stock_shares[i] * _HARVEST_FRACTION
                if shares_to_sell <= 0:
                    continue
                slip = _effective_slippage(i)
                proceeds_i = float(shares_to_sell * harv_prices[i] * (1.0 - slip))
                total_friction += (
                    float(shares_to_sell * harv_prices[i] * slip) + commission_per_trade
                )
                harv_notional += proceeds_i
                cash += proceeds_i - commission_per_trade
                stock_shares[i] -= shares_to_sell
                # Live records a sell event on a partial harvest (was_loss=False), so
                # the 3d sell cooldown blocks a same-day/next-day rebuy — without it
                # the sim rebought the harvested name the same rebalance and churned
                # the cost basis. NOT a stopout (live stores was_loss=False, and the
                # latest sell event governs the cooldown window).
                stock_day_sold[i] = d
                stock_stopout[i] = False
                sym = precomp.symbols[i] if i < len(precomp.symbols) else str(i)
                cost_basis_i = float(stock_avg_cost[i] * shares_to_sell)
                _al = _arch_labels[i] if _arch_labels and i < len(_arch_labels) else ""
                _al_entry = _arch_buy_archetype.get(int(i), _al)
                _pnl_i = proceeds_i - cost_basis_i
                trade_log.append(
                    TradeRecord(
                        date=str(d),
                        symbol=sym,
                        side="sell",
                        quantity=shares_to_sell,
                        price=float(harv_prices[i]),
                        amount=proceeds_i,
                        exit_type="harvest_exit",
                        pnl=_pnl_i,
                        hold_days=int(days_held[i]),
                        is_partial=True,
                        archetype=_al,
                        archetype_at_entry=_al_entry,
                        archetype_at_exit=_al,
                        decision_source=_harv_src,
                    )
                )
                if _al:
                    _arch_pnl[_al] = _arch_pnl.get(_al, 0.0) + _pnl_i
                    _arch_trade_counts[_al] = _arch_trade_counts.get(_al, 0) + 1
                    _arch_exit_breakdown.setdefault(_al, {})
                    _arch_exit_breakdown[_al]["harvest_exit"] = (
                        _arch_exit_breakdown[_al].get("harvest_exit", 0) + 1
                    )
                    _arch_decision_source_counts.setdefault(_al, {})
                    _arch_decision_source_counts[_al][_harv_src] = (
                        _arch_decision_source_counts[_al].get(_harv_src, 0) + 1
                    )
            harvest_count += int(harvest_mask.sum())
            total_traded_notional += harv_notional
            sells_made += int(harvest_mask.sum())
            # Route harvest proceeds to ETF sleeve (same as live HarvestManager)
            if n_etfs > 0 and harv_notional * _harvest_to_etfs_pct > 0:
                cash -= _route_profit(d, harv_notional, _harvest_to_etfs_pct, precomp.etf_prices[d])

        # ── Trim exits (partial position reduction) ──────────────────────────
        if _exits_today and _trim_enabled:
            # Trim gain threshold is PER-ARCHETYPE when archetype management is on
            # (policy.trim_profit_threshold — mirrors live sell_engine), else the
            # global exit_decision.trim_min_gain_pct.
            _eff_trim_gain = _arch_trim_gain_arr if _arch_trim_gain_arr is not None else _trim_min_gain
            trim_mask = (
                held
                & ~sell_mask
                & ~harvest_mask
                & (pct_from_avg >= _eff_trim_gain)
                & (current_scores >= sell_weak_below)
                & (current_scores < _trim_score_below)
            )
            # Momentum veto: spare winners still trending up from trimming.
            # Trims only STALLED winners, preserving the run in still-ripping names.
            # Signal configurable: '50dma' (price>=50DMA, coarse) or a return_1m
            # threshold via trim_veto_ret1m_above (spare names whose last-month return
            # exceeds the threshold — only the hottest names are spared).
            if _trim_mom_veto:
                _r1m_thr = _trim_cfg.get("trim_veto_ret1m_above", None)
                if _r1m_thr is not None and precomp.return_1m_daily is not None:
                    _still_up = precomp.return_1m_daily[d] >= float(_r1m_thr)
                    trim_mask = trim_mask & ~_still_up
                elif precomp.above_50dma_daily is not None:
                    _still_up = precomp.above_50dma_daily[d].astype(bool)
                    trim_mask = trim_mask & ~_still_up
            if trim_mask.any():
                sell_prices_t = _mark_prices(prices, valid_price)
                trim_indices = np.where(trim_mask)[0]
                trim_notional = 0.0
                for i in trim_indices:
                    shares_to_sell = stock_shares[i] * _trim_fraction
                    if shares_to_sell <= 0:
                        continue
                    slip = _effective_slippage(i)
                    proceeds_i = float(shares_to_sell * sell_prices_t[i] * (1.0 - slip))
                    total_friction += (
                        float(shares_to_sell * sell_prices_t[i] * slip) + commission_per_trade
                    )
                    trim_notional += proceeds_i
                    cash += proceeds_i - commission_per_trade
                    stock_shares[i] -= shares_to_sell
                    # Live records a sell event on a trim (was_loss=False) — the 3d
                    # sell cooldown blocks the same-day rebuy/cost-basis churn.
                    # NOT a stopout.
                    stock_day_sold[i] = d
                    stock_stopout[i] = False
                    sym = precomp.symbols[i] if i < len(precomp.symbols) else str(i)
                    cost_basis_i = float(stock_avg_cost[i] * shares_to_sell)
                    _al = _arch_labels[i] if _arch_labels and i < len(_arch_labels) else ""
                    _al_entry = _arch_buy_archetype.get(int(i), _al)
                    _pnl_i = proceeds_i - cost_basis_i
                    trade_log.append(
                        TradeRecord(
                            date=str(d),
                            symbol=sym,
                            side="sell",
                            quantity=shares_to_sell,
                            price=float(sell_prices_t[i]),
                            amount=proceeds_i,
                            exit_type="trim_exit",
                            pnl=_pnl_i,
                            hold_days=int(days_held[i]),
                            is_partial=True,
                            archetype=_al,
                            archetype_at_entry=_al_entry,
                            archetype_at_exit=_al,
                            decision_source="global_rule",
                        )
                    )
                    if _al:
                        _arch_pnl[_al] = _arch_pnl.get(_al, 0.0) + _pnl_i
                        _arch_trade_counts[_al] = _arch_trade_counts.get(_al, 0) + 1
                        _arch_exit_breakdown.setdefault(_al, {})
                        _arch_exit_breakdown[_al]["trim_exit"] = (
                            _arch_exit_breakdown[_al].get("trim_exit", 0) + 1
                        )
                        _arch_decision_source_counts.setdefault(_al, {})
                        _arch_decision_source_counts[_al]["global_rule"] = (
                            _arch_decision_source_counts[_al].get("global_rule", 0) + 1
                        )
                trim_count += int(trim_mask.sum())
                total_traded_notional += trim_notional
                sells_made += int(trim_mask.sum())
                # Route trim proceeds to ETF sleeve
                if n_etfs > 0 and trim_notional * _trim_to_etfs_pct > 0:
                    cash -= _route_profit(d, trim_notional, _trim_to_etfs_pct, precomp.etf_prices[d])

        if _resplit and _full_exit_today:
            # Live `_exit_proceeds`: the cash the sell phase added, net of harvest
            # routing, and only when a position was fully exited. It stays stock
            # budget at the next buy pass instead of being re-split to ETFs.
            _recycled_pending += max(0.0, cash - _cash_before_sells)

        # ── Regime de-risk overlay: rotate book <-> benchmark on regime edges ──
        # Frozen off unless regime.defensive.backtest_derisk_frac > 0. The overlay
        # bucket (_overlay_units of the benchmark instrument) is part of the ACTIVE
        # sleeve, so its mark-to-market rides the benchmark return while de-risked.
        _bench_px_d = (
            precomp.benchmark_prices[d] if precomp.benchmark_prices is not None else float("nan")
        )
        if _ro_enabled and np.isfinite(_bench_px_d) and _bench_px_d > 0:
            _sig_day = max(0, d - _ro_lag)
            _is_def = _detect_regime(precomp, _sig_day) == "defensive"
            if _is_def and not _ro_active:
                # ENTER defensive: rotate _ro_frac of the held book into benchmark.
                _rot_notional = 0.0
                _held_idx = np.where(stock_shares > 0)[0]
                for i in _held_idx:
                    _sh = stock_shares[i] * _ro_frac
                    if _sh <= 0:
                        continue
                    _p_i = _mark_price_i(i, prices, valid_price)
                    _slip = _effective_slippage(i)
                    _proceeds = float(_sh * _p_i * (1.0 - _slip))
                    total_friction += float(_sh * _p_i * _slip)
                    _rot_notional += _proceeds
                    stock_shares[i] -= _sh
                _clear_flat_positions(_held_idx)
                if _rot_notional > 0:
                    _rot_net = _rot_notional * (1.0 - _ro_switch)
                    _overlay_units += _rot_net / _bench_px_d
                    total_friction += _rot_notional * _ro_switch
                    total_traded_notional += _rot_notional
                    _ro_switch_cost += _rot_notional * _ro_switch
                _ro_rotations += 1
                _ro_active = True
            elif (not _is_def) and _ro_active:
                # EXIT defensive: unwind overlay back to cash (redeployed by _do_buy).
                _unwind = _overlay_units * _bench_px_d
                if _unwind > 0:
                    _unwind_net = _unwind * (1.0 - _ro_switch)
                    cash += _unwind_net
                    total_friction += _unwind * _ro_switch
                    total_traded_notional += _unwind
                    _ro_switch_cost += _unwind * _ro_switch
                _overlay_units = 0.0
                _ro_active = False

        is_contrib_day = d > 0 and d % rebalance_frequency_days == 0
        contrib_today = float(_contrib_amounts[d]) if is_contrib_day else 0.0
        # Active-sleeve share of today's contribution: whatever _etf_buy_weighted
        # ACTUALLY deploys below is subtracted (see the contribution block). When
        # the ETF sleeve under-deploys (sub-min_order slice skipped / invalid
        # price), the residual stays in cash — which counts as ACTIVE sleeve value —
        # so it must be treated as an active inflow. The old (1 - index_pct) ×
        # contrib under-counted the inflow by the shortfall and minted fake active
        # return in the contribution-adjusted active TWR.
        active_contrib_today = (
            contrib_today if (is_contrib_day and _ca_active_daily is not None) else 0.0
        )
        if cluster_tracking and is_contrib_day and _cluster_labels_by_day is not None:
            try:
                from .cluster_tracker import record_cluster_snapshot

                _rebal_idx = d // rebalance_frequency_days
                if _rebal_idx < _cluster_labels_by_day.shape[0]:
                    _cls_labels_d = _cluster_labels_by_day[_rebal_idx]
                    _snap = record_cluster_snapshot(
                        day=d,
                        stock_shares=stock_shares,
                        prices=_mark_prices(precomp.prices[d], valid_price),
                        cluster_labels=_cls_labels_d,
                        sector_labels=precomp.sector_labels,
                        max_cluster_weight_threshold=_max_cluster_w,
                        max_sector_weight_threshold=_max_sector_w,
                    )
                    _cluster_snapshots.append(_snap)
            except Exception as exc:
                logger.debug("Cluster snapshot failed at day %d: %s", d, exc)
        if is_contrib_day:
            if not same_run_exit_scores:
                current_mom, current_scores, _rank01 = _mom_d, _scores_d, None
            entry_scores, _below = _entry_view(d)
            candidate_mask, _ = select_candidates(
                d,
                current_scores,
                precomp,
                params,
                _cs_params,
                mom_scores=current_mom,
                include_diagnostics=False,
                real_print_row=_entry_print_row(d),
                entry_scores=entry_scores,
                live_pool=live_candidate_pool,
                cut=not live_candidate_pool,
            )
            cash += contrib_today
            total_contributions += contrib_today
            _stock_budget = None  # None = every dollar of cash (hold_in_sleeve)
            _route = None

            if index_pct > 0 and n_etfs > 0:
                p_etf = precomp.etf_prices[d]
                if _resplit:
                    _recycled = min(max(0.0, _recycled_pending), cash)
                    _recycled_pending = 0.0
                    _route_pv = _current_portfolio_value(d) + (
                        _overlay_units * _bench_px_d
                        if (_ro_enabled and np.isfinite(_bench_px_d) and _bench_px_d > 0)
                        else 0.0
                    )
                    _etf_budget, _stock_budget = split_new_cash(
                        cash - _recycled,
                        _route_pv,
                        _etf_value(p_etf),
                        index_pct,
                        deficit_routing=_deficit_routing,
                        drift_tolerance=_drift_tol,
                    )
                    _stock_budget += _recycled
                    _route = {
                        "new_cash": cash - _recycled,
                        "recycled": _recycled,
                        "etf_budget": _etf_budget,
                        "stock_budget": _stock_budget,
                        "swept": 0.0,
                    }
                else:
                    _etf_budget = contrib_today * index_pct
                _etf_deployed = _etf_buy_weighted(d, _etf_budget, p_etf)
                cash -= _etf_deployed
                if _ca_active_daily is not None:
                    # Only the dollars that actually reached the ETF sleeve leave the
                    # active sleeve; any shortfall stays in (active) cash.
                    active_contrib_today = contrib_today - _etf_deployed
                # Band-breach rebalance toward target weights (turnover-bounded). No-op
                # when allocation is off (the historical sleeve is buy-only). Cash-neutral
                # within the sleeve: sells fund buys; tracked as one-way ETF turnover.
                if _etf_alloc_on:
                    valid_etfs = np.isfinite(p_etf) & (p_etf > 0)
                    cur_dollars = {
                        _etf_syms[j]: float(etf_shares[j] * p_etf[j])
                        for j in np.where(valid_etfs)[0]
                    }
                    tgt = _etf_tw(
                        _detect_regime(precomp, d),
                        [_etf_syms[j] for j in np.where(valid_etfs)[0]],
                        params=_etf_alloc_p,
                    )
                    _cons = _etf_alloc_p["constraints"]
                    deltas = _etf_rebal_plan(
                        cur_dollars,
                        tgt,
                        float(_cons["rebalance_band"]),
                        float(_cons["max_turnover_per_rebalance"]),
                    )
                    sym_to_col = {_etf_syms[j]: j for j in range(n_etfs)}
                    # Sells (negative) first so they fund the buys (cash-neutral).
                    for _sym, _d in sorted(deltas.items(), key=lambda kv: kv[1]):
                        j = sym_to_col.get(_sym)
                        if j is None or not (np.isfinite(p_etf[j]) and p_etf[j] > 0):
                            continue
                        etf_shares[j] += _d / p_etf[j]
                        cash -= _d
                        etf_turnover_notional += abs(_d) * 0.5

            # ── BSC vol-scaling overlay: set target exposure, de-risk pro-rata,
            # cap the buy budget so the stock book holds w*(stock+cash) in stock
            # and (1-w) in cash. Scope-independent. No-op unless enabled (frozen).
            _svo_budget_cap = None
            if _svo_enabled and d > _svo_minhist:
                _hist = _svo_rets[max(0, d - _svo_lb) : d]
                _hist = _hist[np.isfinite(_hist)]
                if len(_hist) > max(5, _svo_lb // 2):
                    _rv = float(np.std(_hist)) * np.sqrt(252.0)
                    if _rv > 1e-6:
                        _w_new = max(0.0, min(_svo_wmax, _svo_tv / _rv))
                        if abs(_w_new - _svo_cur_w) > _svo_band:
                            _svo_cur_w = _w_new
                _cur_sv = float(np.sum(stock_shares * _mark_prices(prices, valid_price)))
                _active_eq = _cur_sv + cash
                _target_sv = _svo_cur_w * _active_eq
                if _cur_sv > _target_sv and _cur_sv > 0:
                    _f = min(1.0, max(0.0, 1.0 - (_target_sv / _cur_sv)))
                    if _f > 0:
                        _derisk_notional = 0.0
                        _svo_held_idx = np.where(stock_shares > 0)[0]
                        for _i in _svo_held_idx:
                            _sh = stock_shares[_i] * _f
                            if _sh <= 0:
                                continue
                            _p_i = _mark_price_i(_i, prices, valid_price)
                            _slip = _effective_slippage(_i)
                            _proceeds = float(_sh * _p_i * (1.0 - _slip))
                            total_friction += float(_sh * _p_i * _slip)
                            _derisk_notional += _proceeds
                            cash += _proceeds
                            stock_shares[_i] -= _sh
                        _clear_flat_positions(_svo_held_idx)
                        cash -= _derisk_notional * _svo_switch
                        total_traded_notional += _derisk_notional
                _cur_sv2 = float(np.sum(stock_shares * _mark_prices(prices, valid_price)))
                _svo_budget_cap = max(0.0, _target_sv - _cur_sv2)

            # While de-risked, sweep free cash (contributions + any sell proceeds)
            # into the overlay so the active sleeve STAYS de-risked instead of
            # re-buying stocks during the downturn. Sweeps _ro_frac of free cash;
            # the remaining (1-frac) is deployable to stocks (partial de-risk).
            if _ro_active and np.isfinite(_bench_px_d) and _bench_px_d > 0:
                _sweep = cash * _ro_frac
                if _sweep >= min_order:
                    _sweep_net = _sweep * (1.0 - _ro_switch)
                    _overlay_units += _sweep_net / _bench_px_d
                    total_friction += _sweep * _ro_switch
                    total_traded_notional += _sweep
                    cash -= _sweep
                    _ro_switch_cost += _sweep * _ro_switch

            if defensive_buy_gate and _detect_regime(precomp, d) == "defensive":
                # No stock buys in a defensive regime. The budget is not spent: in
                # whole-portfolio scopes the sweep below fills the ETF shortfall and the rest
                # is re-split next rebalance; an isolated-book scope keeps it as cash.
                _gated_today = True
            elif cash >= min_order:
                _buy_budget = cash if _svo_budget_cap is None else min(cash, _svo_budget_cap)
                if _stock_budget is not None:
                    _buy_budget = min(_buy_budget, _stock_budget)
                if live_buy_passes:
                    _buy_passes(
                        d,
                        _buy_budget,
                        sold=sells_made > _sells_before,
                        limit=np.inf if _svo_budget_cap is None else _svo_budget_cap,
                    )
                elif _buy_budget >= min_order:
                    _do_buy(d, _buy_budget)

            if _route is not None:
                # End-of-run sweep (live `_compute_etf_sweep_amount`): whatever the stock
                # pass left is swept to ETFs up to the shortfall against index_pct of
                # portfolio value; the rest is carried and re-split next rebalance.
                _sweep_pv = _current_portfolio_value(d) + (
                    _overlay_units * _bench_px_d
                    if (_ro_enabled and np.isfinite(_bench_px_d) and _bench_px_d > 0)
                    else 0.0
                )
                _sweep_amt = sweep_amount(cash, _sweep_pv, _etf_value(p_etf), index_pct)
                if _sweep_amt >= min_order:
                    _swept = _etf_buy_weighted(d, _sweep_amt, p_etf)
                    cash -= _swept
                    _route["swept"] = _swept

        _overlay_value = (
            _overlay_units * _bench_px_d
            if (_ro_enabled and np.isfinite(_bench_px_d) and _bench_px_d > 0)
            else 0.0
        )
        if _ro_active:
            _ro_days_active += 1
        if _overlay_value > _ro_max_value:
            _ro_max_value = _overlay_value
        etf_value = _etf_value(precomp.etf_prices[d]) if n_etfs > 0 else 0.0
        _stock_marks = stock_shares * _mark_prices(prices, valid_price)
        stock_value = float(np.sum(_stock_marks))
        port_val = cash + stock_value + etf_value + _overlay_value
        _open = stock_shares > 0
        _silent = d - stock_last_real_day  # sessions since the last real print
        _frozen = _open & (_silent > _term_grace)
        _frozen_value = float(_stock_marks[_frozen].sum())
        _term_stats["position_days"] += int(_open.sum())
        _term_stats["position_value_days"] += stock_value
        _term_stats["no_print_position_days"] += int((_open & (_silent > 0)).sum())
        _term_stats["no_print_position_value_days"] += float(
            _stock_marks[_open & (_silent > 0)].sum()
        )
        _term_stats["frozen_position_days"] += int(_frozen.sum())
        _term_stats["frozen_position_value_days"] += _frozen_value
        if port_val > etf_value:
            _term_stats["max_frozen_share_of_active_equity"] = max(
                _term_stats["max_frozen_share_of_active_equity"],
                _frozen_value / (port_val - etf_value),
            )
        daily_values[d] = port_val
        _etf_daily[d] = etf_value
        if port_val > 0:
            _etf_alloc_frac_sum += etf_value / port_val
            _etf_alloc_frac_cnt += 1
        if _active_daily is not None:
            # Overlay is part of the ACTIVE sleeve (de-risked active capital riding
            # the benchmark), so it stays in the active curve: only the index sleeve
            # (etf_value) is excluded.
            _active_daily[d] = port_val - etf_value

        if accounting_trace is not None:
            accounting_trace.append(
                {
                    "d": d,
                    "cash": cash,
                    "stock_value": stock_value,
                    "etf_value": etf_value,
                    "overlay_value": _overlay_value,
                    "port_val": port_val,
                    "active_equity": port_val - etf_value,
                    # D02 audit columns: enough to check the cash and equity identities
                    # day by day without reading simulator state.
                    "contribution": contrib_today,
                    "etf_bought": float(_etf_inflow[d]),
                    "friction_total": total_friction,
                    "cash_routing": _cash_routing,
                    "route": dict(_route) if (is_contrib_day and _route is not None) else None,
                    "stock_buys_gated": _gated_today,  # D08: defensive-regime buy gate
                    "frozen_value": _frozen_value,  # D11: held past the no-print grace
                }
            )
        _gated_today = False

        if d == 0:
            ca_daily_values[0] = port_val
            if _ca_active_daily is not None:
                _ca_active_daily[0] = port_val - etf_value
        else:
            prev_port = daily_values[d - 1]
            factor = (port_val - contrib_today) / max(prev_port, 1e-9)
            ca_daily_values[d] = ca_daily_values[d - 1] * factor
            if _ca_active_daily is not None:
                prev_active = _active_daily[d - 1]
                active_equity_d = port_val - etf_value
                a_factor = (active_equity_d - active_contrib_today) / max(prev_active, 1e-9)
                _ca_active_daily[d] = _ca_active_daily[d - 1] * a_factor

        bench_p = precomp.benchmark_prices
        if d >= 200 and np.isfinite(bench_p[d]) and bench_p[d] > 0:
            ma200 = float(np.nanmean(bench_p[max(0, d - 199) : d + 1]))
            if bench_p[d] < ma200 * 0.95:
                regime_days["defensive"] += 1
            elif bench_p[d] < ma200:
                regime_days["neutral"] += 1
            else:
                regime_days["bullish"] += 1
        else:
            regime_days["bullish"] += 1

        n_pos = int((stock_shares > 0).sum())
        total_positions_sum += n_pos
        max_positions = max(max_positions, n_pos)
        total_cash_pct_sum += cash / max(port_val, 1e-9)

        # Per-archetype daily sleeve value (used for max DD + final sleeve weight)
        if archetype_aware and _arch_labels:
            for k in np.flatnonzero(stock_shares > 0):
                _ak = _arch_labels[k]
                if not _ak or stock_shares[k] <= 0:
                    continue
                _p = _mark_price_i(k, prices, valid_price)
                _arch_daily_value[_ak][d] += float(stock_shares[k] * _p)

    final_value = float(daily_values[-1])
    metrics = compute_performance_metrics(ca_daily_values)
    avg_port = (
        float(daily_values[daily_values > 0].mean()) if daily_values.any() else starting_capital
    )
    turnover = total_traded_notional / max(avg_port, 1.0)
    # Active-sleeve turnover: same numerator as turnover_estimate —
    # total_traded_notional is already stock-book-only (buys, sells, overlay/vol
    # rotations; ETF sleeve trades are tracked in etf_turnover_notional and
    # ETF-routed proceeds enter only via their stock-side sell) — over the average
    # ACTIVE sleeve value (cash + stock + overlay = port_val − etf sleeve).
    _active_vals = daily_values - _etf_daily
    _pos_active = _active_vals[_active_vals > 0]
    active_turnover_estimate = (
        float(total_traded_notional / _pos_active.mean()) if _pos_active.size else None
    )
    profit = final_value - total_contributions

    bench_twr_val = 0.0
    bench_equity = np.array([])
    bench_ca_equity = np.array([])
    if np.isfinite(precomp.benchmark_prices).all() and precomp.benchmark_prices[0] > 0:
        # The benchmark receives the SAME schedule the strategy did (varied when
        # the contribution-timing overlay is on), so excess comparisons isolate
        # stock selection rather than contribution timing.
        bench_twr_val = _bench_twr(
            precomp.benchmark_prices,
            starting_capital,
            _contrib_amounts,
            rebalance_frequency_days,
        )
        bench_equity = _bench_daily_equity(
            precomp.benchmark_prices,
            starting_capital,
            _contrib_amounts,
            rebalance_frequency_days,
        )
        bench_ca_equity = _bench_daily_ca_equity(
            precomp.benchmark_prices,
            starting_capital,
            _contrib_amounts,
            rebalance_frequency_days,
        )

    # ── Per-archetype rollups ───────────────────────────────────────────
    _arch_active_excess: dict[str, float] = {}
    _arch_win_rate: dict[str, float] = {}
    _arch_avg_hold: dict[str, float] = {}
    _arch_max_dd: dict[str, float] = {}
    _arch_sleeve_weight: dict[str, float] = {}
    _arch_realized_pnl: dict[str, float] = dict(_arch_pnl)
    _arch_unrealized_pnl: dict[str, float] = {}

    if archetype_aware and _arch_daily_value:
        last_port_val = float(daily_values[-1]) if n_days > 0 else 0.0
        # Unrealized PnL: open positions valued at last-day prices
        last_prices = precomp.prices[-1] if n_days > 0 else None
        if last_prices is not None:
            valid_last = np.isfinite(last_prices) & (last_prices > 0)
            for i in np.flatnonzero(stock_shares > 0):
                _al = _arch_labels[i]
                if not _al or stock_shares[i] <= 0:
                    continue
                _p = _mark_price_i(i, last_prices, valid_last)
                _val = float(stock_shares[i] * _p)
                _cost = float(stock_shares[i] * stock_avg_cost[i])
                _arch_unrealized_pnl[_al] = _arch_unrealized_pnl.get(_al, 0.0) + (_val - _cost)
        for _al, _series in _arch_daily_value.items():
            # Sleeve weight at end of sim
            if last_port_val > 0:
                _arch_sleeve_weight[_al] = float(_series[-1] / last_port_val)
            else:
                _arch_sleeve_weight[_al] = 0.0
            # Max drawdown of the sleeve value series (ignoring leading zeros)
            _nz = _series[_series > 0]
            if len(_nz) >= 2:
                _peak = np.maximum.accumulate(_nz)
                _dd = (_nz / _peak) - 1.0
                _arch_max_dd[_al] = float(_dd.min())
            else:
                _arch_max_dd[_al] = 0.0
        # Win rate, avg hold days, active excess
        for _al, _n in _arch_completed_sells.items():
            if _n > 0:
                _arch_win_rate[_al] = float(_arch_win_count.get(_al, 0)) / float(_n)
                _arch_avg_hold[_al] = float(_arch_hold_days_sum.get(_al, 0.0)) / float(_n)
        # Active excess: (sleeve realized + unrealized) / sleeve deployed_capital - bench_twr_val
        # Approximate deployed capital as average non-zero sleeve value.
        for _al, _series in _arch_daily_value.items():
            _nz = _series[_series > 0]
            avg_deployed = float(_nz.mean()) if len(_nz) else 0.0
            total_pnl = _arch_realized_pnl.get(_al, 0.0) + _arch_unrealized_pnl.get(_al, 0.0)
            if avg_deployed > 0:
                sleeve_return = total_pnl / avg_deployed
            else:
                sleeve_return = 0.0
            _arch_active_excess[_al] = float(sleeve_return - bench_twr_val)

    if cached_basis_holdings:
        logger.debug(
            "Exit basis: %d holding(s) judged on the dividend-adjusted close",
            cached_basis_holdings,
        )
    _arch_failures = _arch["failures"] if archetype_aware else []
    if _arch_failures:
        logger.warning(
            "ARCHETYPE CLASSIFICATION FAILED for %d name(s); they traded on the general "
            "exit levels, not their type's. First: %s",
            len(_arch_failures),
            _arch_failures[0],
        )

    # ── Per-cluster rollups (only when cluster_tracking ran) ────────────────
    _cluster_win_rate: dict[str, float] = {}
    _cluster_avg_hold: dict[str, float] = {}
    _cluster_sleeve_weight: dict[str, float] = {}
    _cluster_active_excess: dict[str, float] = {}
    _cluster_dominant_sectors: dict[str, str] = {}
    _cluster_dominant_archetypes: dict[str, str] = {}
    if _cluster_labels_by_day is not None and n_days > 0:
        # End-of-sim cluster sleeve weights + dominant labels
        last_port_val = float(daily_values[-1]) if n_days > 0 else 0.0
        last_rebal_idx = min(
            (n_days - 1) // rebalance_frequency_days,
            _cluster_labels_by_day.shape[0] - 1,
        )
        if last_rebal_idx >= 0 and last_port_val > 0:
            last_labels = _cluster_labels_by_day[last_rebal_idx]
            last_prices = precomp.prices[-1] if n_days > 0 else None
            if last_prices is not None:
                _per_cluster_value: dict[str, float] = {}
                _per_cluster_sectors: dict[str, dict[str, int]] = {}
                _per_cluster_archetypes: dict[str, dict[str, int]] = {}
                _valid_last = np.isfinite(last_prices) & (last_prices > 0)
                for k in np.where(stock_shares > 0)[0]:
                    if k >= last_labels.shape[0]:
                        continue
                    cls = str(last_labels[k])
                    _p = _mark_price_i(k, last_prices, _valid_last)
                    _val = float(stock_shares[k] * _p)
                    _per_cluster_value[cls] = _per_cluster_value.get(cls, 0.0) + _val
                    if k < len(precomp.sector_labels):
                        _sec = str(precomp.sector_labels[k])
                        _per_cluster_sectors.setdefault(cls, {})
                        _per_cluster_sectors[cls][_sec] = _per_cluster_sectors[cls].get(_sec, 0) + 1
                    if _arch_labels and k < len(_arch_labels) and _arch_labels[k]:
                        _arl = _arch_labels[k]
                        _per_cluster_archetypes.setdefault(cls, {})
                        _per_cluster_archetypes[cls][_arl] = (
                            _per_cluster_archetypes[cls].get(_arl, 0) + 1
                        )
                for cls, v in _per_cluster_value.items():
                    _cluster_sleeve_weight[cls] = float(v / last_port_val)
                for cls, sects in _per_cluster_sectors.items():
                    if sects:
                        _cluster_dominant_sectors[cls] = max(sects, key=sects.get)
                for cls, arcs in _per_cluster_archetypes.items():
                    if arcs:
                        _cluster_dominant_archetypes[cls] = max(arcs, key=arcs.get)

        # Win rate + avg hold (from sells)
        for cls, n in _cluster_trade_counts.items():
            if n > 0:
                _cluster_win_rate[cls] = float(_cluster_win_count.get(cls, 0)) / float(n)
                _cluster_avg_hold[cls] = float(_cluster_hold_days_sum.get(cls, 0.0)) / float(n)
        # Approximate per-cluster active excess: realized pnl / avg deployed - bench_twr
        for cls, pnl in _cluster_pnl.items():
            # Crude avg deployed: end-of-sim sleeve value (close enough for diagnostics)
            avg_deployed = _cluster_sleeve_weight.get(cls, 0.0) * (
                float(daily_values[-1]) if n_days else 0.0
            )
            if avg_deployed > 0:
                sleeve_return = pnl / avg_deployed
            else:
                sleeve_return = 0.0
            _cluster_active_excess[cls] = float(sleeve_return - bench_twr_val)

    _active_total_return: float | None = None
    _active_sharpe: float | None = None
    _active_calmar: float | None = None
    _active_max_drawdown: float | None = None
    _active_excess_return: float | None = None
    _active_information_ratio: float | None = None
    _active_equity_curve: np.ndarray | None = None
    if _active_daily is not None and _active_daily[0] > 0:
        _am = compute_performance_metrics(_ca_active_daily)
        _active_equity_curve = _ca_active_daily.copy()
        _active_total_return = _am["total_return"]
        _active_sharpe = _am["sharpe"]
        _active_calmar = _am["calmar"]
        _active_max_drawdown = _am["max_drawdown"]
        _active_excess_return = _active_total_return - bench_twr_val
        # Information ratio vs the SAME-basis (contribution-adjusted) benchmark series.
        if bench_ca_equity is not None and len(bench_ca_equity) >= 3:
            _active_information_ratio = information_ratio(_ca_active_daily, bench_ca_equity)

    # ── ETF/core sleeve diagnostics ───────────────────────────────────────────
    # Contribution-adjusted ETF sleeve TWR (inflows are external to sleeve return),
    # average ETF allocation fraction, one-way ETF turnover (Σ rebalance + drift notional
    # / mean sleeve value), and final per-ETF weights for the current-vs-proposed diff.
    _etf_sleeve_return: float | None = None
    _etf_excess_return: float | None = None
    _etf_turnover: float | None = None
    _etf_allocation_avg: float | None = None
    _etf_final_weights: dict[str, float] | None = None
    if n_etfs > 0 and _etf_daily.any():
        _first = int(np.argmax(_etf_daily > 0))
        if _etf_daily[_first] > 0:
            _etf_ca = np.zeros(n_days)
            _etf_ca[_first] = _etf_daily[_first]
            for _i in range(_first + 1, n_days):
                _prev = _etf_daily[_i - 1]
                _fac = (_etf_daily[_i] - _etf_inflow[_i]) / _prev if _prev > 1e-9 else 1.0
                _etf_ca[_i] = _etf_ca[_i - 1] * _fac
            _etf_sleeve_return = float(_etf_ca[-1] / _etf_ca[_first] - 1.0)
            _etf_excess_return = _etf_sleeve_return - bench_twr_val
        _mean_sleeve = float(_etf_daily[_etf_daily > 0].mean()) if (_etf_daily > 0).any() else 0.0
        _etf_turnover = float(etf_turnover_notional / _mean_sleeve) if _mean_sleeve > 0 else 0.0
        _etf_allocation_avg = (
            _etf_alloc_frac_sum / _etf_alloc_frac_cnt if _etf_alloc_frac_cnt > 0 else 0.0
        )
        _last_p = precomp.etf_prices[-1]
        _last_val = etf_shares * _last_p
        _tot = float(np.nansum(np.where(np.isfinite(_last_val), _last_val, 0.0)))
        if _tot > 0 and len(_etf_syms) == n_etfs:
            _etf_final_weights = {
                _etf_syms[j]: float(_last_val[j] / _tot)
                for j in range(n_etfs)
                if np.isfinite(_last_val[j]) and _last_val[j] > 0
            }

    return SimResult(
        final_value=final_value,
        total_return=metrics["total_return"],
        sharpe=metrics["sharpe"],
        calmar=metrics["calmar"],
        max_drawdown=metrics["max_drawdown"],
        trades_made=trades_made,
        repeat_buy_count=repeat_buy_count,
        buy_amount=float(buy_amount),
        repeat_buy_amount=float(repeat_buy_amount),
        sells_made=sells_made,
        skipped_buys=skipped_buys,
        cap_reductions=cap_reductions,
        average_positions=float(total_positions_sum / max(n_days, 1)),
        max_positions=max_positions,
        average_cash_pct=float(total_cash_pct_sum / max(n_days, 1)),
        turnover_estimate=turnover,
        active_turnover_estimate=active_turnover_estimate,
        friction_cost=total_friction,
        net_contributions=total_contributions,
        profit=profit,
        stopout_count=stopout_count,
        trim_count=trim_count,
        harvest_count=harvest_count,
        cooldown_skips=cooldown_skips,
        regime_days=regime_days,
        overlay_telemetry=(
            {
                "enabled": True,
                "frac": _ro_frac,
                "lag": _ro_lag,
                "days_active": _ro_days_active,
                "rotations": _ro_rotations,
                "switch_cost": float(_ro_switch_cost),
                "max_overlay_value": float(_ro_max_value),
            }
            if _ro_enabled
            else None
        ),
        benchmark_twr=bench_twr_val,
        contribution_timing=(
            {
                **summarize_decisions(_ct_decisions, float(_ct_cfg["base_weekly_contribution"])),
                "schedule": [
                    {
                        "day": dec.day,
                        "dip_score": dec.dip_score,
                        "multiplier": dec.multiplier,
                        "contribution": dec.adjusted_amount,
                        "carry_forward": dec.carry_forward,
                        "reason_codes": dec.reason_codes,
                    }
                    for dec in _ct_decisions
                ],
            }
            if _ct_cfg is not None and _ct_decisions
            else None
        ),
        pool_diagnostics=_init_diag,
        trade_log=trade_log,
        equity_curve=daily_values.copy(),
        ca_equity_curve=ca_daily_values,
        benchmark_equity=bench_equity,
        benchmark_ca_equity=bench_ca_equity,
        archetype_pnl=_arch_pnl,
        archetype_trade_counts=_arch_trade_counts,
        archetype_exit_breakdown=_arch_exit_breakdown,
        archetype_active_excess=_arch_active_excess,
        archetype_win_rate=_arch_win_rate,
        archetype_avg_hold_days=_arch_avg_hold,
        archetype_max_drawdown=_arch_max_dd,
        archetype_sleeve_weight=_arch_sleeve_weight,
        archetype_realized_pnl=_arch_realized_pnl,
        archetype_unrealized_pnl=_arch_unrealized_pnl,
        archetype_decision_source_counts=_arch_decision_source_counts,
        cluster_result=_build_cluster_result_if_needed(_cluster_snapshots, _n_clusters_ct)
        if cluster_tracking
        else None,
        cluster_pnl=_cluster_pnl,
        cluster_trade_counts=_cluster_trade_counts,
        cluster_win_rate=_cluster_win_rate,
        cluster_avg_hold_days=_cluster_avg_hold,
        cluster_sleeve_weight=_cluster_sleeve_weight,
        cluster_active_excess=_cluster_active_excess,
        cluster_dominant_sectors=_cluster_dominant_sectors,
        cluster_dominant_archetypes=_cluster_dominant_archetypes,
        cluster_violations_count=_cluster_violations_count,
        cluster_decision_counts=_cluster_decision_counts,
        archetype_pnl_by_confidence=_arch_pnl_by_confidence,
        archetype_trade_counts_by_confidence=_arch_trade_counts_by_confidence,
        scope=scope,
        active_equity_curve=_active_equity_curve,
        active_total_return=_active_total_return,
        active_sharpe=_active_sharpe,
        active_calmar=_active_calmar,
        active_max_drawdown=_active_max_drawdown,
        active_excess_return=_active_excess_return,
        active_information_ratio=_active_information_ratio,
        etf_sleeve_return=_etf_sleeve_return,
        etf_excess_return=_etf_excess_return,
        etf_turnover=_etf_turnover,
        etf_allocation_avg=_etf_allocation_avg,
        etf_final_weights=_etf_final_weights,
        terminal_liquidation=_term_stats,
        archetype_classification_failures=len(_arch_failures),
        cached_basis_holdings=cached_basis_holdings,
    )


def _build_cluster_result_if_needed(snapshots, n_clusters):
    if not snapshots:
        return None
    try:
        from .cluster_tracker import build_cluster_result

        return build_cluster_result(snapshots, n_clusters=n_clusters)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Report orchestration
# ---------------------------------------------------------------------------


def run_backtest_report(
    precomp: PrecomputedData,
    params: np.ndarray | None,
    train_slice: slice,
    val_slice: slice | None,
    cluster_tracking: bool = False,
    scope: str = "overall_strategy",
    oc_enabled_override: bool | None = None,
    carried_cash_routing: str | None = None,
    defensive_buy_gate: bool = True,
    regime_max_buys: bool = True,
) -> BacktestReport:
    """
    Run strategy on train window, optionally evaluate on validation window.
    params=None uses the FULL live config (``tuning.constants._current_params``,
    60-slot, archetype-aware) so the report reflects the strategy that would
    actually trade — not the stripped 16-slot ``get_default_params()`` base.
    """
    if params is None:
        from tuning.constants import _current_params

        params = _current_params()
    bp = BACKTEST_PARAMS
    _arch_enabled = bool(ARCHETYPE_PARAMS.get("enabled", False))

    # Canonical window slicer — slices EVERY per-day array (vix/spy/dollar-volume/…)
    # so offset windows (the validation slice!) stay calendar-aligned. Lazy import:
    # regime_scope imports this module at load time.
    from .regime_scope import regime_labels, slice_precomp

    # Attach point-in-time regime labels computed on the FULL load before slicing, so
    # the validation window (offset > 0) keeps its 200DMA context instead of resetting
    # to the day<200 "bullish" fallback at its day 0.
    if precomp.regime_labels_daily is None:
        precomp = precomp._replace(regime_labels_daily=regime_labels(precomp))

    train_precomp = slice_precomp(precomp, train_slice)
    train_n = train_precomp.prices.shape[0]
    _sim_kwargs = dict(
        starting_capital=bp["starting_capital"],
        slippage_bps=bp["slippage_bps"],
        commission_per_trade=bp["commission_per_trade"],
        weekly_contribution=bp["weekly_contribution"],
        rebalance_frequency_days=bp["rebalance_frequency_days"],
        archetype_aware=_arch_enabled,
        cluster_tracking=cluster_tracking,
        scope=scope,
        oc_enabled_override=oc_enabled_override,
        carried_cash_routing=carried_cash_routing,
        defensive_buy_gate=defensive_buy_gate,
        regime_max_buys=regime_max_buys,
    )
    counts = simulation_counts.get()
    if counts is not None:
        counts.requested += 1 + int(val_slice is not None)
        counts.sims += 1
    train_result = run_simulation(train_precomp, params, **_sim_kwargs)

    val_result: SimResult | None = None
    if val_slice is not None:
        val_precomp = slice_precomp(precomp, val_slice)
        if val_precomp.prices.shape[0] >= 5:
            if counts is not None:
                counts.sims += 1
            val_result = run_simulation(val_precomp, params, **_sim_kwargs)

    def _bench_metrics(price_slice: slice) -> dict:
        vals = precomp.benchmark_prices[price_slice]
        if len(vals) >= 2 and np.isfinite(vals).all() and vals[0] > 0:
            arr = vals / vals[0] * bp["starting_capital"]
            return compute_performance_metrics(arr)
        return {"total_return": 0.0, "sharpe": 0.0, "max_drawdown": 0.0}

    def _twr_for_slice(s: slice) -> float:
        vals = precomp.benchmark_prices[s]
        if len(vals) >= 2 and np.isfinite(vals).all() and vals[0] > 0:
            return _bench_twr(
                vals,
                bp["starting_capital"],
                bp["weekly_contribution"],
                bp["rebalance_frequency_days"],
            )
        return 0.0

    train_bench = _bench_metrics(train_slice)
    val_bench_return = 0.0
    if val_slice is not None:
        val_bench_return = _bench_metrics(val_slice)["total_return"]

    train_bench_twr = _twr_for_slice(train_slice)
    val_bench_twr = _twr_for_slice(val_slice) if val_slice is not None else 0.0
    excess = train_result.total_return - train_bench["total_return"]

    notes: list[str] = [f"Lookahead bias: {precomp.lookahead_bias_level}"]
    if precomp.lookahead_bias_level == "HIGH":
        notes.append("WARNING: universe selected by current value_metric — results not predictive")
    for label, res in (("train", train_result), ("validation", val_result)):
        if res is not None and res.cached_basis_holdings:
            logger.info(
                "Exit basis: %d holding(s) in the %s window on the dividend-adjusted close",
                res.cached_basis_holdings,
                label,
            )
            notes.append(
                f"{res.cached_basis_holdings} holding(s) in the {label} window had no grounded "
                "price level: exits judged on the dividend-adjusted close"
            )
    if _arch_enabled:
        notes.append("Archetype-aware exit thresholds active")
        for label, res in (("train", train_result), ("validation", val_result)):
            failed = res.archetype_classification_failures if res is not None else 0
            if failed:
                notes.append(
                    f"WARNING: {failed} name(s) could not be classified in the {label} window "
                    "and traded on the general exit levels"
                )

    import datetime
    import hashlib
    import json

    try:
        from util import _app as _cfg_dict

        _cfg_hash = hashlib.sha256(
            json.dumps(_cfg_dict, sort_keys=True, default=str).encode()
        ).hexdigest()[:12]
    except Exception:
        _cfg_hash = ""
    _ts = datetime.datetime.utcnow().isoformat(timespec="seconds")

    from strategy.scoring.composite import SCORING_MODEL_VERSION

    return BacktestReport(
        mode=precomp.mode,
        universe_selection=precomp.universe_selection,
        lookahead_bias_level=precomp.lookahead_bias_level,
        n_symbols=len(precomp.symbols),
        n_days=train_n,
        train_result=train_result,
        validation_result=val_result,
        benchmark_return=train_bench["total_return"],
        benchmark_sharpe=train_bench["sharpe"],
        benchmark_max_drawdown=train_bench["max_drawdown"],
        excess_return=excess,
        validation_benchmark_return=val_bench_return,
        notes=notes,
        train_benchmark_twr=train_bench_twr,
        val_benchmark_twr=val_bench_twr,
        trade_log=train_result.trade_log,
        config_hash=_cfg_hash,
        run_timestamp=_ts,
        scoring_engine_version=SCORING_MODEL_VERSION,
        peer_config=dict(SCORING_PARAMS.get("peer_standardization", {})),
        oc_enabled_override=oc_enabled_override,
    )


def _train_window_for_compare(precomp: PrecomputedData) -> tuple[dict, PrecomputedData, float]:
    """Shared setup for the mode-comparison runs: (config sim kwargs, train-window
    precomp, benchmark return over that window)."""
    bp = BACKTEST_PARAMS
    sim_kwargs = dict(
        starting_capital=bp["starting_capital"],
        slippage_bps=bp["slippage_bps"],
        commission_per_trade=bp["commission_per_trade"],
        weekly_contribution=bp["weekly_contribution"],
        rebalance_frequency_days=bp["rebalance_frequency_days"],
    )

    n_days = precomp.prices.shape[0]
    train_slice, _ = split_price_window(n_days, bp.get("train_pct", 0.70))

    # Canonical slicer — slices every per-day array (vix/spy/dollar-volume/…).
    from .regime_scope import slice_precomp

    bench_vals = precomp.benchmark_prices[train_slice]
    bench_ret = (
        float(bench_vals[-1] / bench_vals[0] - 1.0)
        if (len(bench_vals) >= 2 and np.isfinite(bench_vals).all() and bench_vals[0] > 0)
        else 0.0
    )
    return sim_kwargs, slice_precomp(precomp, train_slice), bench_ret


def compare_archetype_modes(
    precomp: PrecomputedData,
    params: np.ndarray | None = None,
) -> dict:
    """
    Run the same precomputed window twice — uniform thresholds vs archetype-aware —
    and return a comparison dict with keys ``uniform`` and ``archetype_aware``,
    each holding a SimResult, plus ``_delta`` sub-keys for the key deltas.

    Intended for: ``daily-investor backtest N --archetype-compare``
    """
    if params is None:
        params = get_default_params()

    sim_kwargs, train, bench_ret = _train_window_for_compare(precomp)

    uniform = run_simulation(train, params, archetype_aware=False, **sim_kwargs)
    arch = run_simulation(train, params, archetype_aware=True, **sim_kwargs)

    def _d(a, b):
        return round(b - a, 5) if (a is not None and b is not None) else None

    return {
        "uniform": uniform,
        "archetype_aware": arch,
        "_benchmark_return": bench_ret,
        "_n_days": train.prices.shape[0],
        "_delta": {
            "total_return": _d(uniform.total_return, arch.total_return),
            "sharpe": _d(uniform.sharpe, arch.sharpe),
            "calmar": _d(uniform.calmar, arch.calmar),
            "max_drawdown": _d(uniform.max_drawdown, arch.max_drawdown),
            "trades_made": _d(uniform.trades_made, arch.trades_made),
        },
    }


def compare_candidate_selection_modes(
    precomp: PrecomputedData,
    params: np.ndarray | None = None,
) -> dict:
    """
    Run the same precomputed data through three candidate selection modes and
    return a comparison dict: A_absolute, B_percentile, C_percentile_gates.
    """
    if params is None:
        params = get_default_params()

    sim_kwargs, train_precomp, bench_ret = _train_window_for_compare(precomp)

    cs_base = CANDIDATE_SELECTION_PARAMS
    _GATE_OFF = -999.0

    mode_configs = {
        "A_absolute": {
            "mode": "absolute",
            "top_percentile": cs_base["top_percentile"],
            "min_candidates": 0,
            "use_absolute_score_floor": False,
            "absolute_score_floor": _GATE_OFF,
            "min_quality_score": _GATE_OFF,
            "min_momentum_score": _GATE_OFF,
            "min_conditional_momentum_score": _GATE_OFF,
            "allow_income_defensive_exception": False,
        },
        "B_percentile": {
            "mode": "percentile",
            "top_percentile": cs_base["top_percentile"],
            "min_candidates": cs_base["min_candidates"],
            "use_absolute_score_floor": cs_base["use_absolute_score_floor"],
            "absolute_score_floor": cs_base["absolute_score_floor"],
            "min_quality_score": _GATE_OFF,
            "min_momentum_score": _GATE_OFF,
            "min_conditional_momentum_score": _GATE_OFF,
            "allow_income_defensive_exception": False,
        },
        "C_percentile_gates": dict(cs_base),
    }

    results: dict = {"_benchmark_return": bench_ret, "_n_days": train_precomp.prices.shape[0]}
    for label, cs in mode_configs.items():
        sim = run_simulation(train_precomp, params, cs_params=cs, **sim_kwargs)
        _, pool_diag = select_candidates(
            0, score_stocks_at_day(train_precomp, params, 0), train_precomp, params, cs
        )
        results[label] = {"sim": sim, "pool": pool_diag}

    return results
