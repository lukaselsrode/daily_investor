"""
tuning/constants.py — Parameter space definition and config-state helpers.

Constants:
    PARAM_NAMES, BOUNDS, _CONFIG_PATH_TO_PARAM_IDX
    _MIN_TRADES_HARD, _MIN_TRADES_SOFT

Helpers (pure functions of config state, no optimizer logic):
    _effective_bounds(), _get_active_indices(), _expand_params(), _current_params()
"""

from __future__ import annotations

import logging

import numpy as np

from util import (
    ARCHETYPE_PARAMS,
    BACKTEST_PARAMS,
    CANDIDATE_SELECTION_PARAMS,
    CONTRIBUTION_TIMING_PARAMS,
    ETF_ALLOCATION_PARAMS,
    EXIT_DECISION_PARAMS,
    INDEX_PCT,
    METRIC_THRESHOLD,
    REGIME_PARAMS,
    RISK_LIMITS,
    SCORE_WEIGHTS,
    SCORING_PARAMS,
    SELL_RULES,
    TUNING_PARAMS,
)

logger = logging.getLogger(__name__)

# Local alias for a nested scoring sub-block (used by the param-vector seeding logic).
VALUE_FACTOR_PARAMS = SCORING_PARAMS["factors"]["value"]

# ── Archetype lifecycle slot layout ────────────────────────────────────────
# 24 slots appended after slot 15 — slots 16-39 (_ARCH_SLOT_OFFSET = 16) — driven by
# the tuner's `active_archetype_lifecycle` preset. archetype_cfg_from_params reads
# them when `len(params) > _ARCH_SLOT_OFFSET` (otherwise the simulator falls back to
# ARCHETYPE_PARAMS from config).
_ARCH_KEYS: tuple[str, ...] = (
    "quality_compounder",
    "legacy_turnaround",
    "speculative_momentum",
    "value_recovery",
    "defensive_income",
    "core_default",
)
_ARCH_SHORT: dict[str, str] = {
    "quality_compounder": "qc",
    "legacy_turnaround": "lt",
    "speculative_momentum": "sm",
    "value_recovery": "vr",
    "defensive_income": "di",
    "core_default": "cd",
}
_ARCH_FIELDS: tuple[tuple[str, str, tuple[float, float]], ...] = (
    # (config field name, vector-name suffix, bounds)
    ("harvest_profit_threshold", "harvest", (0.10, 0.80)),
    ("trim_profit_threshold", "trim", (0.05, 0.50)),
    ("trailing_stop_pct", "trail", (-0.25, -0.04)),
    ("minimum_hold_days", "hold", (1.0, 60.0)),
)
# Per-archetype policy-switch BOOLEANS. They live in a SEPARATE slot group appended at
# the very end of the vector (not interleaved into _ARCH_FIELDS) so the existing slot
# layout — and the many index-based reads in the simulator hot path — never shift.
# Round-tripped as 0/1 so config changes flow into the backtest faithfully; frozen by
# default (the optimizer must never flip a qualitative policy switch on noise).
_ARCH_BOOL_FIELDS: tuple[tuple[str, str], ...] = (
    ("thesis_exit_requires_confirmation", "confirm"),
    ("allow_deeper_drawdown", "deepdd"),
)

_MIN_TRADES_HARD = 20
_MIN_TRADES_SOFT = 40
_MIN_TRADES_SOFT_ACTIVE = 60  # tighter bar for active_sleeve_compounding (more trades needed)

# Params unconditionally frozen when scope == "active_sleeve_compounding".
# These control passive/index allocation and must not be tuned by the active optimizer.
ACTIVE_SLEEVE_FROZEN: frozenset[str] = frozenset(
    {
        "index_pct",
        "risk.min_index_pct",
        "regime.defensive.index_pct_override",
        "regime.neutral.index_pct_override",
        "harvest.harvest_to_etfs_pct",
        "exit_decision.trim_to_etfs_pct",
    }
)

PARAM_NAMES: list[str] = [
    "sw_value",  # 0
    "sw_quality",  # 1
    "sw_income",  # 2
    "sw_momentum",  # 3
    "index_pct",  # 4
    "metric_threshold",  # 5
    "take_profit_pct",  # 6
    "sell_weak_below",  # 7
    "trailing_stop",  # 8
    "value_pe_weight",  # 9
    "mom_rs3m",  # 10
    "mom_rs6m",  # 11
    "mom_radj",  # 12
    "mom_trend",  # 13
    "mom_r1m",  # 14
    "mom_r5d",  # 15  (new in this consolidation — was implicit in v2)
]

# Score weights (slots 0-3) are SYMMETRIC (0.0, 1.0) — 2026-08-13.
#
# They were (0.05,0.80)/(0.05,0.60)/(0.00,0.40)/(0.00,0.90): momentum had been widened
# 0.40->0.90 for the active_alpha_engine preset and income was never rebalanced, so the
# box encoded an unintended prior. Because the simulator normalizes (sw = raw/sum), a
# Latin-hypercube draw over that box averaged ~32% momentum vs ~14% income — the search
# started momentum-led before seeing any data, and the DE-tuned income-led config of
# 2026-06-28 (raw income 0.5747) was not even expressible. Same bug class that silently
# reverted sell_weak_below in June: a bound excluding a previously-validated value.
#
# Symmetric and non-negative is the right shape: only the RATIO matters after
# normalization, every ratio is now reachable without cornering, and keeping weights
# >= 0 keeps the composite a convex combination of factors that each live in
# [-1, 1.5] — which is what makes the absolute thresholds (metric_threshold, the entry
# ladder, the sell floors) mean anything. Negative weights would silently rescale all
# of them. NOTE: widening the box does NOT imply a better weighting exists — the
# 2026-08-13 control run found equal weights tie the incumbent and every tuned
# weighting lost (see the equal-weight control gate in staged_tune).
BOUNDS: list[tuple[float, float]] = [
    (0.00, 1.00),  # 0 sw_value
    (0.00, 1.00),  # 1 sw_quality
    (0.00, 1.00),  # 2 sw_income
    (0.00, 1.00),  # 3 sw_momentum
    (RISK_LIMITS["min_index_pct"], 0.95),  # 4 index_pct
    (0.30, 1.50),  # 5 metric_threshold (upper bound = scoring clamp_high 1.5: composite
    #   scores cannot exceed it, so the old 3.00 ceiling let the tuner
    #   park the threshold in unreachable territory — live max ~0.86)
    (0.15, 1.00),  # 6 take_profit_pct
    (-0.45, 0.90),  # 7 sell_weak_below (lower bound extended below 0: the validated live value
    #   is -0.18 — 2026-06 regime-robust exit-ladder DE tune, "stop selling
    #   winners". The old (0.10, 0.90) floor silently dragged it back to +0.10
    #   on every re-tune, reverting that finding.)
    (-0.45, -0.05),  # 8 trailing_stop (widened to -0.45 to allow ride-winners regime)
    (0.30, 0.90),  # 9 value_pe_weight
    (0.00, 0.60),  # 10 mom_rs3m
    (0.00, 0.60),  # 11 mom_rs6m
    (0.00, 0.60),  # 12 mom_radj
    (0.00, 0.60),  # 13 mom_trend
    (0.00, 0.60),  # 14 mom_r1m
    (0.00, 0.30),  # 15 mom_r5d (new)
]

_CONFIG_PATH_TO_PARAM_IDX: dict[str, int] = {
    "score_weights.value": 0,
    "score_weights.quality": 1,
    "score_weights.income": 2,
    "score_weights.momentum": 3,
    "index_pct": 4,
    "metric_threshold": 5,
    "sell_rules.take_profit_pct": 6,
    "sell_rules.sell_weak_value_below": 7,
    "sell_rules.trailing_stop_pct": 8,
    "scoring.factors.value.pe_weight": 9,
    "scoring.momentum_inputs.weights.rs_3m": 10,
    "scoring.momentum_inputs.weights.rs_6m": 11,
    "scoring.momentum_inputs.weights.risk_adj_3m": 12,
    "scoring.momentum_inputs.weights.trend_structure": 13,
    "scoring.momentum_inputs.weights.return_1m": 14,
    "scoring.momentum_inputs.weights.return_5d": 15,
}

# ── Append archetype lifecycle slots 16-39 (24 entries) ────────────────────
_ARCH_SLOT_OFFSET = len(PARAM_NAMES)  # 16
for _ai, _alabel in enumerate(_ARCH_KEYS):
    _short = _ARCH_SHORT[_alabel]
    for _fi, (_field, _suffix, _bnd) in enumerate(_ARCH_FIELDS):
        _name = f"arch_{_short}_{_suffix}"
        _idx = _ARCH_SLOT_OFFSET + _ai * len(_ARCH_FIELDS) + _fi
        PARAM_NAMES.append(_name)
        BOUNDS.append(_bnd)
        _CONFIG_PATH_TO_PARAM_IDX[f"archetype_management.{_alabel}.{_field}"] = _idx

# ── Append candidate-selection filter slots 40-42 ──────────────────────────
# Three entry-side knobs that gate which stocks become buy candidates.
# Frozen by default; the `active_candidate_filters` preset unfreezes them.
_CS_FILTER_SLOT_OFFSET = len(PARAM_NAMES)  # 40
_CS_FILTER_FIELDS: tuple[tuple[str, str, tuple[float, float]], ...] = (
    # (PARAM_NAMES entry, config path under app.candidate_selection.*, bounds)
    ("cs_top_percentile", "top_percentile", (0.05, 0.50)),
    ("cs_min_quality_score", "min_quality_score", (0.00, 0.70)),
    ("cs_min_momentum_score", "min_momentum_score", (-0.30, 0.40)),
)
for _i, (_name, _cs_field, _bnd) in enumerate(_CS_FILTER_FIELDS):
    PARAM_NAMES.append(_name)
    BOUNDS.append(_bnd)
    # Config paths follow the same `app.candidate_selection.<field>` convention
    # but we expose them as `candidate_selection.<field>` for preset readability.
    _CONFIG_PATH_TO_PARAM_IDX[f"candidate_selection.{_cs_field}"] = _CS_FILTER_SLOT_OFFSET + _i

# ── Append position-sizing slots 43-45 ─────────────────────────────────────
# Breadth / sizing knobs: max position size, buys per rebalance, candidate-pool
# size. Frozen by default; the `active_position_sizing` preset unfreezes them.
_PS_SLOT_OFFSET = len(PARAM_NAMES)  # 43
_PS_FIELDS: tuple[tuple[str, str, tuple[float, float]], ...] = (
    ("ps_max_single_position_pct", "risk.max_single_position_pct", (0.03, 0.20)),
    ("ps_max_buys_per_rebalance", "risk.max_buys_per_rebalance", (3.0, 15.0)),
    ("ps_max_candidates", "candidate_selection.max_candidates", (5.0, 50.0)),
)
for _i, (_name, _path, _bnd) in enumerate(_PS_FIELDS):
    PARAM_NAMES.append(_name)
    BOUNDS.append(_bnd)
    _CONFIG_PATH_TO_PARAM_IDX[_path] = _PS_SLOT_OFFSET + _i

# ── Append regime-conditional tilt slot 46 ─────────────────────────────────
# Single scalar: in CONFIRMED-BULL regime (SPY > 200DMA), shift this fraction of
# total score weight from value/quality/income into momentum (renormalised),
# making the active sleeve more aggressive in bull tapes while keeping its
# defensive quality/income tilt in neutral/defensive regimes. Frozen by default
# (0.0 = behaviour-preserving). Unfrozen only via the `active_regime_tilt` preset.
# Scoring-only lever: changes *which* stocks rank high, never cash/share accounting.
_REGIME_TILT_SLOT = len(PARAM_NAMES)  # 46
PARAM_NAMES.append("regime_bull_momentum_tilt")
BOUNDS.append((0.0, 0.50))
_CONFIG_PATH_TO_PARAM_IDX["regime.bullish.momentum_tilt"] = _REGIME_TILT_SLOT

# ── Append regime-conditional mean-reversion blend slot 47 ─────────────────
# In NON-bull regimes, blend an 'oversold' (below-25d-MA) contrarian score into the
# composite. Mirror of momentum: contrarian works in fear regimes (+2-3% fwd edge),
# momentum works in bull. Simulator only; never a promotable search dimension.
# Scoring-only lever — changes which stocks rank high, never cash/share accounting.
_MEANREV_SLOT = len(PARAM_NAMES)  # 47
PARAM_NAMES.append("regime_defensive_mean_reversion_blend")
BOUNDS.append((0.0, 1.0))
_CONFIG_PATH_TO_PARAM_IDX["regime.defensive.mean_reversion_blend"] = _MEANREV_SLOT

# ── Append low-volatility quality blend slot 48 ────────────────────────────
# Blend a causal cross-sectional low-vol score into the QUALITY factor. Low-vol
# is a documented quality anomaly: on the 1550d substrate it has positive
# full-sample forward-IC (+0.04@21d, +0.067@63d), is strongest in bull regimes,
# and is largely orthogonal to momentum (corr(-vol, rs_6m)≈+0.13) so it adds new
# information rather than re-proxying it. Frozen by default (0.0 = pure configured
# quality). Scoring-only lever — changes which stocks rank high, never accounting.
_LOWVOL_SLOT = len(PARAM_NAMES)  # 48
PARAM_NAMES.append("quality_low_vol_blend")
BOUNDS.append((0.0, 1.0))
_CONFIG_PATH_TO_PARAM_IDX["scoring.quality_low_vol_blend"] = _LOWVOL_SLOT

# ── Append residual-momentum blend slot 49 ─────────────────────────────────
# Blend a causal cross-sectional RESIDUAL-momentum score into the MOMENTUM factor.
# Residual momentum (Blitz-Huij-Martens 2011) strips market beta: rolling 252d beta
# vs SPY, cumulate the market-residual return t-252..t-21, standardize by residual
# std. On the 1550d substrate it has the strongest forward-IC of any factor tested
# (+0.069@63d / t+3.3, +0.095 in bull / t+5.3), beats raw rs_6m, and is only ~0.56
# correlated with it (additive, not a duplicate). A 0.2-0.7 blend beats rs_6m-alone
# in the top-quintile PoC across every weight and horizon; its edge is regime-shaped
# (cushions momentum's weak era — the crash-resistance Blitz documents). Simulator
# only; never a promotable search dimension.
_RESIDMOM_SLOT = len(PARAM_NAMES)  # 49
PARAM_NAMES.append("momentum_residual_blend")
BOUNDS.append((0.0, 1.0))
_CONFIG_PATH_TO_PARAM_IDX["scoring.momentum_residual_blend"] = _RESIDMOM_SLOT

# ── Append DAE soft-exit floor slots 50-53 ─────────────────────────────────
# The faithful DecisionAdjustmentEngine soft-exit tree in the simulator is keyed
# on these floors: they decide when a score-below-threshold position is held
# (REVIEW / WATCH) versus fully exited. Previously inert in the backtest (the
# simulator only consulted review_score_below + positive P/L), they became
# load-bearing once the DAE tree was wired in — so they are now worth tuning.
# Frozen by default; the `active_exit_floors` preset unfreezes them.
_EXIT_FLOOR_SLOT_OFFSET = len(PARAM_NAMES)  # 50
_EXIT_FLOOR_FIELDS: tuple[tuple[str, str, tuple[float, float]], ...] = (
    # (PARAM_NAMES entry, config path, bounds)
    # hard_exit must sit BELOW sell_weak_value_below (slot 7, floor -0.45) for the
    # exit ladder to have a non-empty forced-exit zone — so its range extends below
    # slot 7's floor. The old (0.05, 0.40) could never satisfy the ladder once
    # sell_weak went negative.
    ("ef_hard_exit_score_below", "exit_decision.hard_exit_score_below", (-0.60, 0.40)),
    (
        "ef_positive_momentum_review_floor",
        "exit_decision.positive_momentum_review_floor",
        (0.00, 0.30),
    ),
    ("ef_strong_quality_review_floor", "exit_decision.strong_quality_review_floor", (0.40, 0.90)),
    ("ef_thesis_intact_review_floor", "exit_decision.thesis_intact_review_floor", (0.40, 0.80)),
)
for _i, (_name, _path, _bnd) in enumerate(_EXIT_FLOOR_FIELDS):
    PARAM_NAMES.append(_name)
    BOUNDS.append(_bnd)
    _CONFIG_PATH_TO_PARAM_IDX[_path] = _EXIT_FLOOR_SLOT_OFFSET + _i


def exit_floors_cfg_from_params(params) -> dict:
    """
    Build a DAE soft-exit floor override dict from the floor slots in *params*,
    keyed by the bare `exit_decision.*` field name (e.g. "hard_exit_score_below").
    Returns {} when params lacks the appended floor slots (len <= offset), so plain
    backtests keep reading the floors straight from config.
    """
    if params is None or len(params) <= _EXIT_FLOOR_SLOT_OFFSET:
        return {}
    out: dict = {}
    for _i, (_, _path, _) in enumerate(_EXIT_FLOOR_FIELDS):
        _idx = _EXIT_FLOOR_SLOT_OFFSET + _i
        if _idx < len(params):
            out[_path.split(".", 1)[1]] = float(params[_idx])
    return out


# ── Append opportunity-cost ("max hold without progress") slots 54-56 ──────
# Three tunable thresholds for the stall exit (the `enabled` flag stays a config
# toggle, not a tuned slot). Frozen by default; the `active_opportunity_cost`
# preset unfreezes them. The slots tune THRESHOLDS ONLY — the simulator follows
# `exit_decision.opportunity_cost.enabled` unless a caller passes
# `oc_enabled_override`. The tuner entry points (staged tune, auto-tune preset
# DE, tournament gates, validation) force-enable the exit for the WHOLE run when
# these slots are actively tuned (`oc_force_enable_for`), so the search is live
# and both arms score under the same environment; promoting the thresholds still
# requires shipping `enabled: true` alongside them, confirmed by a challenger-
# config A/B against the OC-off incumbent.
_OC_SLOT_OFFSET = len(PARAM_NAMES)
_OC_FIELDS: tuple[tuple[str, str, tuple[float, float]], ...] = (
    # (PARAM_NAMES entry, config path, bounds)
    ("oc_stall_max_days", "exit_decision.opportunity_cost.stall_max_days", (30.0, 252.0)),
    ("oc_reclaim_band", "exit_decision.opportunity_cost.reclaim_band", (0.00, 0.10)),
    (
        "oc_progress_momentum_floor",
        "exit_decision.opportunity_cost.progress_momentum_floor",
        (-0.10, 0.40),
    ),
)
for _i, (_name, _path, _bnd) in enumerate(_OC_FIELDS):
    PARAM_NAMES.append(_name)
    BOUNDS.append(_bnd)
    _CONFIG_PATH_TO_PARAM_IDX[_path] = _OC_SLOT_OFFSET + _i


def opportunity_cost_cfg_from_params(params) -> dict:
    """
    Build an opportunity-cost override dict from the stall slots in *params*, keyed
    by the bare field name. stall_max_days is rounded to a Python int. Returns {}
    when params lacks the appended slots (len <= offset), so plain backtests read
    the thresholds straight from config.
    """
    if params is None or len(params) <= _OC_SLOT_OFFSET:
        return {}
    out: dict = {}
    for _i, (_, _path, _) in enumerate(_OC_FIELDS):
        _idx = _OC_SLOT_OFFSET + _i
        if _idx < len(params):
            _field = _path.split(".")[-1]
            out[_field] = (
                round(float(params[_idx])) if _field == "stall_max_days" else float(params[_idx])
            )
    return out


# ── Append rebalance-cadence / cooldown slots 57-59 ────────────────────────
# Backtest rebalance cadence + post-sell/post-stopout re-buy cooldowns — the
# params the simulator actually consumes (NOT candidate_rotation.buy_cooldown_days,
# which is a live-only key the sim does not read). All ints. Frozen by default;
# the `active_rebalance_cooldown` preset unfreezes the cooldowns, the cadence never (D27).
_REBAL_SLOT_OFFSET = len(PARAM_NAMES)
_REBAL_FIELDS: tuple[tuple[str, str, tuple[float, float]], ...] = (
    # (PARAM_NAMES entry, config path, bounds)
    ("rb_rebalance_frequency_days", "backtest.rebalance_frequency_days", (1.0, 21.0)),
    ("rb_cooldown_days_after_sell", "backtest.cooldown_days_after_sell", (0.0, 15.0)),
    ("rb_cooldown_days_after_stopout", "backtest.cooldown_days_after_stopout", (0.0, 30.0)),
)
for _i, (_name, _path, _bnd) in enumerate(_REBAL_FIELDS):
    PARAM_NAMES.append(_name)
    BOUNDS.append(_bnd)
    _CONFIG_PATH_TO_PARAM_IDX[_path] = _REBAL_SLOT_OFFSET + _i


def rebalance_cfg_from_params(params) -> dict:
    """
    Build a rebalance-cadence / cooldown override dict from the slots in *params*,
    keyed by the bare field name (all values rounded to int). Returns {} when params
    lacks the appended slots (len <= offset), so plain backtests read config.
    """
    if params is None or len(params) <= _REBAL_SLOT_OFFSET:
        return {}
    out: dict = {}
    for _i, (_, _path, _) in enumerate(_REBAL_FIELDS):
        _idx = _REBAL_SLOT_OFFSET + _i
        if _idx < len(params):
            out[_path.split(".")[-1]] = max(0, round(float(params[_idx])))
    # rebalance cadence must be >= 1 day
    if "rebalance_frequency_days" in out:
        out["rebalance_frequency_days"] = max(1, out["rebalance_frequency_days"])
    return out


# ── Append per-archetype policy-switch BOOLEAN slots (a single group at the very END
# of the vector, so no existing slot index moves and the simulator's many index-based
# tail reads stay valid). 6 archetypes × 2 booleans = 12 slots. Paths reuse the
# archetype_management.<arch>.<field> convention so the classifier + archetype_cfg_from_params
# pick them up; they are frozen by default (every appended slot is) and intentionally
# NOT in presets._ARCH_FIELDS.
_ARCH_BOOL_SLOT_OFFSET = len(PARAM_NAMES)
for _ai, _alabel in enumerate(_ARCH_KEYS):
    _short = _ARCH_SHORT[_alabel]
    for _fi, (_field, _suffix) in enumerate(_ARCH_BOOL_FIELDS):
        PARAM_NAMES.append(f"arch_{_short}_{_suffix}")
        BOUNDS.append((0.0, 1.0))
        _CONFIG_PATH_TO_PARAM_IDX[f"archetype_management.{_alabel}.{_field}"] = (
            _ARCH_BOOL_SLOT_OFFSET + _ai * len(_ARCH_BOOL_FIELDS) + _fi
        )


# ── Append contribution-timing overlay slots (END of vector) ───────────────
# Buy-the-dip weekly contribution sizing (portfolio/contribution_timing.py).
# Deliberately a TIGHT first surface: the multiplier mapping (4) plus the four
# heaviest dip-signal weights (the ma50/ma200 gap weights stay config-only).
# Weights are renormalized to sum 1.0 at decision time, so tuning them is safe.
# Frozen by default; the `contribution_timing` preset is stopped (D27). The slots
# only matter when contribution_timing.enabled is true in config (set it for
# the tuning run) — the simulator never force-enables the overlay.
_CT_SLOT_OFFSET = len(PARAM_NAMES)
_CT_FIELDS: tuple[tuple[str, str, tuple[float, float]], ...] = (
    # (PARAM_NAMES entry, config path, bounds)
    ("ct_dip_sensitivity", "contribution_timing.multiplier.dip_sensitivity", (0.0, 3.0)),
    ("ct_neutral_dip_score", "contribution_timing.multiplier.neutral_dip_score", (0.1, 0.7)),
    ("ct_min_multiplier", "contribution_timing.multiplier.min_multiplier", (0.25, 1.0)),
    ("ct_max_multiplier", "contribution_timing.multiplier.max_multiplier", (1.0, 3.0)),
    ("ct_w_return_1w", "contribution_timing.dip_signal.weights.return_1w", (0.0, 1.0)),
    ("ct_w_return_1m", "contribution_timing.dip_signal.weights.return_1m", (0.0, 1.0)),
    ("ct_w_drawdown_20d", "contribution_timing.dip_signal.weights.drawdown_20d", (0.0, 1.0)),
    ("ct_w_drawdown_60d", "contribution_timing.dip_signal.weights.drawdown_60d", (0.0, 1.0)),
)
for _i, (_name, _path, _bnd) in enumerate(_CT_FIELDS):
    PARAM_NAMES.append(_name)
    BOUNDS.append(_bnd)
    _CONFIG_PATH_TO_PARAM_IDX[_path] = _CT_SLOT_OFFSET + _i


def contribution_timing_cfg_from_params(params) -> dict:
    """
    Build a contribution-timing override dict from the appended slots in *params*:
    {"multiplier": {field: value, ...}, "weights": {field: value, ...}}. Returns {}
    when params lacks the slots (len <= offset), so plain backtests read config.
    """
    if params is None or len(params) <= _CT_SLOT_OFFSET:
        return {}
    out: dict = {"multiplier": {}, "weights": {}}
    for _i, (_, _path, _) in enumerate(_CT_FIELDS):
        _idx = _CT_SLOT_OFFSET + _i
        if _idx >= len(params):
            continue
        _field = _path.split(".")[-1]
        _group = "weights" if ".weights." in _path else "multiplier"
        out[_group][_field] = float(params[_idx])
    # Degenerate tuned mapping guard: min must stay below max.
    _m = out["multiplier"]
    if (
        "min_multiplier" in _m
        and "max_multiplier" in _m
        and _m["min_multiplier"] > _m["max_multiplier"]
    ):
        _m["min_multiplier"], _m["max_multiplier"] = _m["max_multiplier"], _m["min_multiplier"]
    return out


# ── ETF/core sleeve allocation slots (regime × bucket weights) ─────────────────
# Tunable ONLY under scope == "etf_allocation"; frozen-by-default otherwise so they
# never perturb an active-stock tune. Layout: 1 enabled flag + (3 regimes × 7 buckets)
# raw bucket weights, normalized within each regime at decision time. The simulator
# reads these (via etf_alloc_params_from_params) when scope == "etf_allocation".
# The slots are seeded from the config's own ETF mix (_etf_seed_weights); the code
# default below (a VALID core-heavy mix) only stands in where the config has none.
_ETF_REGIMES: tuple[str, ...] = ("bullish", "neutral", "defensive")
_ETF_BUCKETS: tuple[str, ...] = (
    "core_market",
    "growth",
    "semis",
    "dividend_defensive",
    "international",
    "real_estate",
    "small_cap",
)
_ETF_BUCKET_DEFAULT: dict[str, float] = {
    "core_market": 0.40,
    "growth": 0.10,
    "semis": 0.10,
    "dividend_defensive": 0.10,
    "international": 0.10,
    "real_estate": 0.10,
    "small_cap": 0.10,
}

_ETF_ENABLED_SLOT = len(PARAM_NAMES)
PARAM_NAMES.append("etf_alloc_enabled")
BOUNDS.append((0.0, 1.0))
_CONFIG_PATH_TO_PARAM_IDX["etf_allocation.enabled"] = _ETF_ENABLED_SLOT

_ETF_WEIGHT_SLOT_OFFSET = len(PARAM_NAMES)
for _r in _ETF_REGIMES:
    for _b in _ETF_BUCKETS:
        _CONFIG_PATH_TO_PARAM_IDX[f"etf_allocation.regime_weights.{_r}.{_b}"] = len(PARAM_NAMES)
        PARAM_NAMES.append(f"etf_bw_{_r[:4]}_{_b}")
        BOUNDS.append((0.0, 1.0))

# ── peer-2 scoring add-on slots ──────────────────────────────────────────────
# Appended strictly LAST: the simulator hardcodes params[10:16] and several
# _*_SLOT constants, so new slots must never shift existing indices. Only relative
# volume is tunable; the value benchmark blend has no simulator consumer.
_REL_VOLUME_SLOT = len(PARAM_NAMES)  # 102
PARAM_NAMES.append("mom_rel_volume")
BOUNDS.append((0.0, 0.40))
_CONFIG_PATH_TO_PARAM_IDX["scoring.momentum_inputs.weights.rel_volume"] = _REL_VOLUME_SLOT

_VALUE_BENCH_SLOT = len(PARAM_NAMES)  # 103
PARAM_NAMES.append("value_benchmark_blend")
BOUNDS.append((0.0, 0.60))
_CONFIG_PATH_TO_PARAM_IDX["scoring.factors.value.benchmark_blend"] = _VALUE_BENCH_SLOT

# Keep these slots in the vector for config fidelity and offline experiments, but
# never promote a difference that only the simulator (47/49), only live (103) or, since D25,
# neither of them (45, max_candidates) sees: both take the pool size from
# risk.max_sentiment_candidates. Slot 40 (top_percentile) is the simulator's entry line; live's
# is the fixed entry_threshold_override with its fallbacks (D26). Slot 57 is the simulator's run
# cadence: live has no such setting, and each simulated run brings a deposit (D27).
_MAX_CANDIDATES_PATH = "candidate_selection.max_candidates"
_MAX_CANDIDATES_SLOT = _CONFIG_PATH_TO_PARAM_IDX[_MAX_CANDIDATES_PATH]  # 45
_TOP_PERCENTILE_PATH = "candidate_selection.top_percentile"
_TOP_PERCENTILE_SLOT = _CONFIG_PATH_TO_PARAM_IDX[_TOP_PERCENTILE_PATH]  # 40
_CADENCE_PATH = "backtest.rebalance_frequency_days"
_CADENCE_SLOT = _CONFIG_PATH_TO_PARAM_IDX[_CADENCE_PATH]  # 57
_NON_PROMOTABLE_SLOTS = frozenset(
    {
        _MEANREV_SLOT,
        _RESIDMOM_SLOT,
        _VALUE_BENCH_SLOT,
        _MAX_CANDIDATES_SLOT,
        _TOP_PERCENTILE_SLOT,
        _CADENCE_SLOT,
    }
)
# Searched in the past, with the reason a move is refused now.
_RETIRED_SLOTS = {
    _MAX_CANDIDATES_PATH: "neither live nor the simulator reads it (D25); the pool size is "
    "risk.max_sentiment_candidates",
    _TOP_PERCENTILE_PATH: "live never reads it (D26); its entry line is "
    "candidate_selection.entry_threshold_override",
    _CADENCE_PATH: "live never reads it, and every simulated run brings a deposit, so the arms of a "
    "comparison would not get the same money (D27)",
}


# Simulator rules without a slot. Live reads none of them (entry D27, the trim veto D29).
_ONE_SIDED_SETTINGS = (
    "candidate_selection.mode",
    "candidate_selection.use_absolute_score_floor",
    "candidate_selection.absolute_score_floor",
    "candidate_selection.allow_income_defensive_exception",
    "exit_decision.trim_requires_positive_momentum",
)


def one_sided_frozen_paths() -> tuple[str, ...]:
    """Settings no search, lead or promotion may move, whatever the operator's list says."""
    slots = (p for p, i in _CONFIG_PATH_TO_PARAM_IDX.items() if i in _NON_PROMOTABLE_SLOTS)
    return (*slots, *_ONE_SIDED_SETTINGS)


def refuse_retired_moves(vector, incumbent, label: str) -> None:
    """Raise when a saved or supplied vector moves a slot that searches used to move but that
    live does not read: the move would not reach live."""
    for path, why in _RETIRED_SLOTS.items():
        i = _CONFIG_PATH_TO_PARAM_IDX[path]
        if min(len(vector), len(incumbent)) > i and vector[i] != incumbent[i]:
            raise ValueError(
                f"{label} moves {path} ({incumbent[i]:g} to {vector[i]:g}), but {why}. "
                f"Search again, or set slot {i} to the incumbent's value."
            )


# General exit levels that a holding's type replaces (D18): while archetype_management is
# enabled the simulator sells on the type's own take-profit and trail, so these two slots
# are dead dimensions there. Live still reads the general trail in the weak-score veto
# (portfolio/exit_analysis.py), which no simulation can see. trailing_stop_arm_gain is
# NOT here: it applies to every type and has no slot, so it was never searchable.
_TYPED_EXIT_LEVEL_PATHS = ("sell_rules.take_profit_pct", "sell_rules.trailing_stop_pct")


def typed_exit_level_frozen_paths() -> tuple[str, ...]:
    """The general exit levels no search may move now; empty when per-type levels are off."""
    return _TYPED_EXIT_LEVEL_PATHS if ARCHETYPE_PARAMS.get("enabled", False) else ()


def typed_exit_level_frozen_slots() -> frozenset[int]:
    return frozenset(_CONFIG_PATH_TO_PARAM_IDX[p] for p in typed_exit_level_frozen_paths())


def _scoring_addon_default_frozen_indices() -> set[int]:
    """Both peer-2 add-on slots default to frozen."""
    return {_REL_VOLUME_SLOT, _VALUE_BENCH_SLOT}


def etf_alloc_params_from_params(params) -> dict | None:
    """Build an ETF_ALLOCATION_PARAMS-shaped override from the ETF slots in *params*.

    Returns None when params lacks the ETF slots (plain/legacy vectors), so the
    simulator reads config instead. enabled is taken from the flag slot (≥0.5);
    mode is forced to regime_weights (the only slot-tunable mode in Milestone A).
    Buckets / constraints / universe are inherited from live config.
    """
    if params is None or len(params) <= _ETF_ENABLED_SLOT:
        return None
    from util import ETF_ALLOCATION_PARAMS as _BASE

    regime_weights: dict[str, dict[str, float]] = {r: {} for r in _ETF_REGIMES}
    for _ri, _r in enumerate(_ETF_REGIMES):
        for _bi, _b in enumerate(_ETF_BUCKETS):
            _idx = _ETF_WEIGHT_SLOT_OFFSET + _ri * len(_ETF_BUCKETS) + _bi
            if _idx < len(params):
                regime_weights[_r][_b] = float(params[_idx])
    return {
        **_BASE,
        "enabled": bool(float(params[_ETF_ENABLED_SLOT]) >= 0.5),
        "mode": "regime_weights",
        "regime_weights": regime_weights,
    }


def _etf_seed_weights() -> dict[str, dict[str, float]]:
    """{regime: {bucket: weight}}: the mix production trades, as far as the slots can say it.

    static_weights: the per-ETF default_weights summed by bucket. regime_weights: the
    configured mix, an absent bucket being 0 as it is live. No mix on file: code default.
    """
    p = ETF_ALLOCATION_PARAMS
    mixes = {r: (p.get("regime_weights") or {}).get(r) or {} for r in _ETF_REGIMES}
    if p.get("mode") == "static_weights":
        static = p.get("default_weights") or {}
        members = p.get("buckets") or {}
        mix = {b: sum(static.get(e) or 0.0 for e in members.get(b, ())) for b in _ETF_BUCKETS}
        mixes = {r: mix if any(mix.values()) else {} for r in _ETF_REGIMES}
    return {
        r: {b: float(mix.get(b, 0.0)) for b in _ETF_BUCKETS} if mix else dict(_ETF_BUCKET_DEFAULT)
        for r, mix in mixes.items()
    }


def etf_seed_mismatch(params) -> str | None:
    """Why the ETF slots of `params` do not trade the configured allocation, or None.

    The slots hold seven bucket weights, split equally inside a bucket. A config with
    unequal weights inside one, or with an ETF outside them, cannot be written that way.
    """
    from portfolio.etf_allocation import etf_target_weights

    universe = list(ETF_ALLOCATION_PARAMS["configured_universe"])
    slots = etf_alloc_params_from_params(params)
    for r in _ETF_REGIMES:
        want = etf_target_weights(r, universe)
        got = etf_target_weights(r, universe, params=slots)
        off = [e for e in universe if abs(want.get(e, 0.0) - got.get(e, 0.0)) > 1e-9]
        if off:
            return f"{r}: " + ", ".join(
                f"{e} {got.get(e, 0.0):.4f} instead of {want.get(e, 0.0):.4f}" for e in off
            )
    return None


def _etf_weight_slot_indices() -> set[int]:
    """The 21 regime×bucket weight slots (NOT the enabled flag)."""
    return {
        _idx
        for _path, _idx in _CONFIG_PATH_TO_PARAM_IDX.items()
        if _path.startswith("etf_allocation.regime_weights.")
    }


def archetype_cfg_from_params(params) -> dict:
    """
    Build an archetype-config override dict from the lifecycle slots in *params*.
    Returns {} when params has only the original 15 slots.

    Cross-parameter sanity enforced here (the optimizer's bounds are per-slot
    and would otherwise allow harvest < trim, which is incoherent):
      - harvest_profit_threshold >= trim_profit_threshold + 0.01
      - trailing_stop_pct <= -0.01  (must be negative)
      - minimum_hold_days >= 1
    """
    if params is None or len(params) <= _ARCH_SLOT_OFFSET:
        return {}
    cfg: dict = {"enabled": True}
    for _ai, _alabel in enumerate(_ARCH_KEYS):
        entry: dict = {}
        for _fi, (_field, _, _) in enumerate(_ARCH_FIELDS):
            _idx = _ARCH_SLOT_OFFSET + _ai * len(_ARCH_FIELDS) + _fi
            if _idx < len(params):
                _v = float(params[_idx])
                if _field == "minimum_hold_days":
                    entry[_field] = max(1, round(_v))
                elif _field == "trailing_stop_pct":
                    entry[_field] = min(_v, -0.01)
                else:
                    entry[_field] = _v
        # Policy-switch booleans from the appended tail group (absent in legacy vectors,
        # in which case the classifier falls back to its hardcoded per-archetype defaults).
        for _bi, (_bfield, _) in enumerate(_ARCH_BOOL_FIELDS):
            _bidx = _ARCH_BOOL_SLOT_OFFSET + _ai * len(_ARCH_BOOL_FIELDS) + _bi
            if _bidx < len(params):
                entry[_bfield] = bool(round(float(params[_bidx])))
        trim = entry.get("trim_profit_threshold")
        harv = entry.get("harvest_profit_threshold")
        if trim is not None and harv is not None and harv < trim + 0.01:
            entry["harvest_profit_threshold"] = trim + 0.01
        cfg[_alabel] = entry
    return cfg


def _effective_bounds(
    scope: str = "overall_strategy", preset: str | None = None
) -> list[tuple[float, float]]:
    bounds = list(BOUNDS)
    for path, rng in TUNING_PARAMS.get("parameter_bounds", {}).items():
        idx = _CONFIG_PATH_TO_PARAM_IDX.get(path)
        if idx is None:
            continue
        # Config bounds may only TIGHTEN the engineered interval — clamp BOTH sides
        # (a config min below the engineered floor previously widened the space).
        lo = max(float(rng.get("min", bounds[idx][0])), bounds[idx][0])
        hi = min(float(rng.get("max", bounds[idx][1])), bounds[idx][1])
        bounds[idx] = (lo, max(hi, lo))
    return bounds


def _get_active_indices(scope: str = "overall_strategy", preset: str | None = None) -> list[int]:
    # Operator-declared freezes from cfg config `tuning.frozen_parameters`. These are
    # AUTHORITATIVE: re-applied after the preset unfreeze below, so a preset can never
    # resurrect a slot the operator declared off-limits. (2026-08-07: a gauntlet stage
    # tuned scoring.momentum_residual_blend to 0.30 despite it being frozen in config —
    # that slot is implemented ONLY in the simulator, so an adopted value would have
    # changed backtest results while live scoring ignored it.)
    config_frozen = {
        _CONFIG_PATH_TO_PARAM_IDX[p]
        for p in TUNING_PARAMS.get("frozen_parameters", [])
        if p in _CONFIG_PATH_TO_PARAM_IDX
    }
    # Every appended slot family (archetype lifecycle onward — candidate filters, sizing,
    # regime/scoring blends, exit floors, opportunity cost, rebalance, archetype booleans,
    # contribution timing, ETF allocation, peer-2 add-ons) is frozen-by-default; only a
    # preset unfreezes it.
    frozen = config_frozen | set(range(_ARCH_SLOT_OFFSET, len(PARAM_NAMES)))
    if preset is not None:
        from .presets import apply_preset_to_frozen

        frozen = apply_preset_to_frozen(frozen, preset)
        # Operator freezes win over preset unfreezes — see config_frozen above.
        frozen |= config_frozen
    if scope == "active_sleeve_compounding":
        frozen |= {
            _CONFIG_PATH_TO_PARAM_IDX[p]
            for p in ACTIVE_SLEEVE_FROZEN
            if p in _CONFIG_PATH_TO_PARAM_IDX
        }
    if scope == "etf_allocation":
        # Hard guarantee: under the ETF scope ONLY the 21 regime×bucket weight slots
        # may be active. Freeze every other slot — provably leaving all active-stock
        # parameters (and the enabled flag) untouched, regardless of preset.
        _etf_weights = _etf_weight_slot_indices()
        frozen |= set(range(len(PARAM_NAMES))) - _etf_weights
    elif opened := _etf_weight_slot_indices() - frozen:
        logger.warning(
            "FROZEN for this run: %d ETF weights. In a stock scope the simulator does not read "
            "them and promotion refuses them; use the etf_allocation scope.",
            len(opened),
        )
        frozen |= opened
    # Last, so neither a preset nor a scope can reopen them.
    dead = typed_exit_level_frozen_slots() - frozen
    if dead:
        logger.warning(
            "FROZEN for this run: %s. Per-type exit levels (archetype_management.enabled) "
            "replace them, so the simulator cannot see a change. Tune "
            "archetype_management.<type>.* instead, or switch per-type levels off.",
            [p for p in _TYPED_EXIT_LEVEL_PATHS if _CONFIG_PATH_TO_PARAM_IDX[p] in dead],
        )
        frozen |= dead
    siblings = {
        _MAX_CANDIDATES_PATH: [path for _name, path, _bounds in _PS_FIELDS],
        _TOP_PERCENTILE_PATH: [
            f"candidate_selection.{field}" for _name, field, _bounds in _CS_FILTER_FIELDS
        ],
        _CADENCE_PATH: [path for _name, path, _bounds in _REBAL_FIELDS],
    }
    for path, family in siblings.items():
        if any(_CONFIG_PATH_TO_PARAM_IDX[p] not in frozen for p in family if p != path):
            logger.warning("FROZEN for this run: %s: %s.", [path], _RETIRED_SLOTS[path])
    active = [i for i in range(len(PARAM_NAMES)) if i not in frozen]
    _warn_dead_active_dimensions(active)
    return active


def _warn_dead_active_dimensions(active: list[int]) -> None:
    """Warn LOUDLY when the active subset includes slots whose feature is disabled
    in config — the simulator never force-enables either feature, so the optimizer
    would spend its budget moving knobs that cannot affect a single result.
    Warn-only on purpose: auto-dropping would silently change the search space."""
    active_set = set(active)
    for label, offset, fields, enabled in (
        (
            "opportunity-cost",
            _OC_SLOT_OFFSET,
            _OC_FIELDS,
            bool(
                ((EXIT_DECISION_PARAMS or {}).get("opportunity_cost", {}) or {}).get(
                    "enabled", False
                )
            ),
        ),
        (
            "contribution-timing",
            _CT_SLOT_OFFSET,
            _CT_FIELDS,
            bool((CONTRIBUTION_TIMING_PARAMS or {}).get("enabled", False)),
        ),
    ):
        if enabled:
            continue
        dead = [offset + i for i in range(len(fields)) if offset + i in active_set]
        if dead and label == "opportunity-cost":
            logger.warning(
                "opportunity-cost slot(s) %s are active with the feature DISABLED in "
                "config: the tuner entry points force-enable the OC exit for this run "
                "(both arms, every tier) so the search is live. Shipping the tuned "
                "thresholds still requires `exit_decision.opportunity_cost.enabled: "
                "true` — confirm via a challenger-config A/B vs the OC-off incumbent. "
                "Callers outside the tuners (plain backtests) keep it off.",
                [PARAM_NAMES[i] for i in dead],
            )
        elif dead:
            logger.warning(
                "tuning %d DEAD dimension(s): %s slot(s) %s are active but the %s "
                "feature is DISABLED in config — the simulator never force-enables it, "
                "so these slots cannot affect any result. Enable it for the tuning run "
                "or drop the preset.",
                len(dead),
                label,
                [PARAM_NAMES[i] for i in dead],
                label,
            )


def oc_force_enable_for(active: list[int] | set[int]) -> bool | None:
    """True when the active subset tunes OC slots while config ships the exit
    DISABLED — tuner entry points then pass oc_enabled_override=True through the
    whole run so slots 54-56 are live in every simulation (both arms, every tier:
    search, replication, anti-ratchet, gates, validation). None otherwise: follow
    config. Contribution timing deliberately has NO such override — it was
    rejected outright (2026-06), not parked pending thresholds."""
    enabled = bool(
        ((EXIT_DECISION_PARAMS or {}).get("opportunity_cost", {}) or {}).get("enabled", False)
    )
    if enabled:
        return None
    oc_slots = {_OC_SLOT_OFFSET + i for i in range(len(_OC_FIELDS))}
    return True if oc_slots & set(active) else None


def _expand_params(reduced: np.ndarray, active: list[int], frozen_vals: np.ndarray) -> np.ndarray:
    full = frozen_vals.copy()
    for j, i in enumerate(active):
        full[i] = reduced[j]
    return full


def _or_mid(value, bnd: tuple[float, float]) -> float:
    """Config value for a slot, or the midpoint of its bounds when config omits it."""
    return float((bnd[0] + bnd[1]) / 2.0 if value is None else value)


def _float_or_zero(read) -> float:
    """float(read()) — 0.0 (off) when the config block is missing or malformed."""
    try:
        return float(read())
    except (TypeError, ValueError, AttributeError):
        return 0.0


def _current_params(etf_seed_from_config: bool = True) -> np.ndarray:
    """The live config as a full parameter vector.

    etf_seed_from_config=False is the "before" arm of D17: ETF weight slots from
    etf_allocation.regime_weights and the code default, whatever mode production runs.
    """
    sw = SCORE_WEIGHTS
    mi_w = SCORING_PARAMS["momentum_inputs"]["weights"]
    mom_sub = [
        mi_w.get("rs_3m", 0.25),
        mi_w.get("rs_6m", 0.25),
        mi_w.get("risk_adj_3m", 0.20),
        mi_w.get("trend_structure", 0.15),
        mi_w.get("return_1m", 0.10),
        mi_w.get("return_5d", 0.05),
    ]
    base = [
        sw["value"],
        sw["quality"],
        sw["income"],
        sw["momentum"],
        INDEX_PCT,
        METRIC_THRESHOLD,
        SELL_RULES["take_profit_pct"],
        SELL_RULES["sell_weak_value_below"],
        SELL_RULES["trailing_stop_pct"],
        VALUE_FACTOR_PARAMS["pe_weight"],
        *mom_sub,
    ]
    # Archetype lifecycle slots 16-39 — read from ARCHETYPE_PARAMS, fall back to slot bounds midpoint
    arch_tail: list[float] = []
    for _alabel in _ARCH_KEYS:
        entry = (ARCHETYPE_PARAMS or {}).get(_alabel, {}) or {}
        for _field, _suffix, _bnd in _ARCH_FIELDS:
            arch_tail.append(_or_mid(entry.get(_field), _bnd))
    # Candidate-filter slots 40-42 — read from live CANDIDATE_SELECTION_PARAMS
    cs_tail = [
        _or_mid((CANDIDATE_SELECTION_PARAMS or {}).get(_cs_field), _bnd)
        for _name, _cs_field, _bnd in _CS_FILTER_FIELDS
    ]
    # Position-sizing slots 43-45 — read from live RISK_LIMITS / CANDIDATE_SELECTION_PARAMS
    ps_tail: list[float] = []
    for _name, _path, _bnd in _PS_FIELDS:
        if _path == "candidate_selection.max_candidates":
            _default = (CANDIDATE_SELECTION_PARAMS or {}).get("max_candidates")
        else:
            _default = (RISK_LIMITS or {}).get(_path.split(".", 1)[1])
        ps_tail.append(_or_mid(_default, _bnd))
    # Slots 46-49, all default 0.0 (off): regime momentum tilt and defensive
    # mean-reversion blend (REGIME_PARAMS), low-vol quality blend and
    # residual-momentum blend (SCORING_PARAMS).
    regime_tail: list[float] = [
        _float_or_zero(lambda: (REGIME_PARAMS or {}).get("bullish", {}).get("momentum_tilt", 0.0)),
        _float_or_zero(
            lambda: (REGIME_PARAMS or {}).get("defensive", {}).get("mean_reversion_blend", 0.0)
        ),
        _float_or_zero(lambda: (SCORING_PARAMS or {}).get("quality_low_vol_blend", 0.0)),
        _float_or_zero(lambda: (SCORING_PARAMS or {}).get("momentum_residual_blend", 0.0)),
    ]
    # DAE soft-exit floor slots 50-53 — read from EXIT_DECISION_PARAMS.
    ef_tail = [
        _or_mid((EXIT_DECISION_PARAMS or {}).get(_path.split(".", 1)[1]), _bnd)
        for _name, _path, _bnd in _EXIT_FLOOR_FIELDS
    ]
    # Opportunity-cost slots 54-56 — read from EXIT_DECISION_PARAMS["opportunity_cost"].
    _oc_cfg = (EXIT_DECISION_PARAMS or {}).get("opportunity_cost", {}) or {}
    oc_tail = [
        _or_mid(_oc_cfg.get(_path.split(".")[-1]), _bnd) for _name, _path, _bnd in _OC_FIELDS
    ]
    # Rebalance/cooldown slots 57-59 — read from BACKTEST_PARAMS.
    rb_tail = [
        _or_mid((BACKTEST_PARAMS or {}).get(_path.split(".", 1)[1]), _bnd)
        for _name, _path, _bnd in _REBAL_FIELDS
    ]
    # Appended per-archetype policy-switch booleans (0/1), read from config. Absent in
    # config → 0.0 (False); the shipped config sets all of them explicitly.
    arch_bool_tail: list[float] = []
    for _alabel in _ARCH_KEYS:
        entry = (ARCHETYPE_PARAMS or {}).get(_alabel, {}) or {}
        for _bfield, _ in _ARCH_BOOL_FIELDS:
            arch_bool_tail.append(1.0 if bool(entry.get(_bfield, False)) else 0.0)
    # Contribution-timing slots — read from CONTRIBUTION_TIMING_PARAMS subtrees.
    _ct_mult = (CONTRIBUTION_TIMING_PARAMS or {}).get("multiplier", {}) or {}
    _ct_wts = ((CONTRIBUTION_TIMING_PARAMS or {}).get("dip_signal", {}) or {}).get(
        "weights", {}
    ) or {}
    ct_tail = [
        _or_mid((_ct_wts if ".weights." in _path else _ct_mult).get(_path.split(".")[-1]), _bnd)
        for _name, _path, _bnd in _CT_FIELDS
    ]
    # ETF-allocation slots: the flag and the mix production trades, so that the
    # etf_allocation scope scores a real incumbent.
    etf_seed = _etf_seed_weights()
    if not etf_seed_from_config:
        _cfg_rw = ETF_ALLOCATION_PARAMS.get("regime_weights", {}) or {}
        etf_seed = {r: {**_ETF_BUCKET_DEFAULT, **(_cfg_rw.get(r) or {})} for r in _ETF_REGIMES}
    etf_tail: list[float] = [float(ETF_ALLOCATION_PARAMS.get("enabled", False))]
    etf_tail += [float(etf_seed[_r][_b]) for _r in _ETF_REGIMES for _b in _ETF_BUCKETS]
    # peer-2 scoring add-on slots — seeded from live config (0.0 = off).
    addon_tail: list[float] = [
        float(mi_w.get("rel_volume", 0.0)),
        float(
            ((SCORING_PARAMS or {}).get("factors", {}).get("value", {}) or {}).get(
                "benchmark_blend", 0.0
            )
        ),
    ]
    return np.array(
        base
        + arch_tail
        + cs_tail
        + ps_tail
        + regime_tail
        + ef_tail
        + oc_tail
        + rb_tail
        + arch_bool_tail
        + ct_tail
        + etf_tail
        + addon_tail
    )
