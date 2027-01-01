"""Utilities for regime-scoped backtest and tuning data selection.

A regime scope does not change the strategy's live regime logic. It controls which
historical days/windows are eligible for an experiment so configs can be tuned and
validated separately on bullish, neutral, defensive/bearish, or all data.
"""

from __future__ import annotations

import logging
from typing import TypedDict

import numpy as np

from .simulator import _detect_regime
from .types import PrecomputedData

logger = logging.getLogger(__name__)

_ALIASES = {
    "bearish": "defensive",
    "defensive": "defensive",
    "bullish": "bullish",
    "neutral": "neutral",
    "all": "all",
}

# A regime block smaller than this is too small to tune/backtest on without severe
# overfitting — rare regimes (esp. defensive) often span only a few dozen days in a
# multi-year window. Slicing still proceeds, but callers are loudly warned.
MIN_REGIME_DAYS_FOR_TUNING = 90


class RegimeScopeMeta(TypedDict):
    requested: str
    effective: str
    total_days: int
    selected_days: int
    start_day: int | None
    end_day: int | None


def normalize_regime_scope(regime_scope: str | None) -> str:
    """Normalize user-facing regime scope; bearish is an alias for defensive."""
    raw = (regime_scope or "all").strip().lower()
    if raw not in _ALIASES:
        valid = ", ".join(sorted(_ALIASES))
        raise ValueError(f"Unknown regime_scope={regime_scope!r}; expected one of: {valid}")
    return _ALIASES[raw]


# Warn only once per process about the day<200 bullish fallback in fresh label computation.
_warned_warmup_bullish = False

# The longest rolling-feature window the loader computes (200-day MA / above_200dma).
# Window starts before this are feature-blind: ret_3m/rs/vol are NaN and the trend
# term scores every stock in the worst bucket, so early windows behave like cash
# tapes and dilute every random-window comparison.
FEATURE_WARMUP_DAYS = 200


def _frozen_regime_labels(precomp: PrecomputedData) -> np.ndarray:
    """Regime labels for WINDOW ELIGIBILITY only, computed with the schema-default
    RegimeConfig — never the live/challenger config.

    Window selection must be identical across the two arms of a config A/B at the
    same seed. The simulator's own labels (regime_labels / regime_labels_daily)
    rightly follow the active config, so using them for eligibility would let a
    config that moves VIX thresholds change WHICH windows are drawn — silently
    unpairing the comparison. Eligibility freezes the classifier's defaults; the
    sim inside each window still runs the active config's labels.
    """
    from config.schema import RegimeConfig
    from strategy.regimes.classifier import classify_regime

    frozen = RegimeConfig()
    bench = precomp.benchmark_prices
    vix_arr = getattr(precomp, "vix_prices", None)
    n = int(precomp.prices.shape[0])
    labels = np.empty(n, dtype=object)
    for d in range(n):
        if d < 200 or not (np.isfinite(bench[d]) and bench[d] > 0):
            labels[d] = "bullish"
            continue
        ma200 = float(np.nanmean(bench[max(0, d - 199) : d + 1]))
        vix = (
            float(vix_arr[d])
            if vix_arr is not None and d < len(vix_arr) and np.isfinite(vix_arr[d])
            else None
        )
        # Without VIX this is live's missing-VIX label, as in the simulator (D14).
        labels[d] = classify_regime(float(bench[d]), ma200, vix, regime_config=frozen)
    return labels


def sessions_without_vix(precomp: PrecomputedData) -> int:
    """Sessions past the 200-day warm-up whose regime label had no finite VIX to read."""
    n = int(precomp.prices.shape[0])
    vix = getattr(precomp, "vix_prices", None)
    if vix is None:
        return max(0, n - 200)
    return max(0, n - 200) - int(np.isfinite(vix[200:n]).sum())


def check_vix(precomp: PrecomputedData, *, required: bool) -> None:
    """Raise (tuning, validation) or warn with a count when regime labels lack VIX."""
    missing = sessions_without_vix(precomp)
    if not missing:
        return
    scored = max(0, int(precomp.prices.shape[0]) - 200)
    fact = f"{missing} of {scored} labelled sessions have no finite VIX"
    if required:
        raise RuntimeError(
            f"{fact}: their regime label cannot show a volatility spike, so the defensive buy "
            "gate, the stop tightening and the per-regime caps would not match live. "
            "Repair ^VIX in the price cache; a tune or a validation is not run without it."
        )
    logger.warning(
        "%s: labelled by live's missing-VIX rule (bullish or neutral, never defensive), so the "
        "defensive buy gate is OFF on them. Do not use this run to tune or to confirm.",
        fact,
    )


def regime_labels(precomp: PrecomputedData, *, legacy_missing_vix: bool = False) -> np.ndarray:
    """Return the simulator's point-in-time regime label for every day.

    Compute these on the FULL load (where 200-day MA context exists) and attach them
    via ``regime_labels_daily`` BEFORE slicing windows — a window sliced at offset k
    then carries correct labels instead of resetting the 200DMA warm-up at its day 0.
    Days < 200 of the full load have no 200DMA history and keep the bullish fallback
    (warned once). legacy_missing_vix=True labels sessions without VIX by the pre-D14 rule
    (the "before" arm); it does not change sessions with VIX or labels already attached.
    """
    stored = getattr(precomp, "regime_labels_daily", None)
    if stored is not None:
        return np.asarray(stored, dtype=object)
    n_days = int(precomp.prices.shape[0])
    global _warned_warmup_bullish
    if n_days > 0 and not _warned_warmup_bullish:
        logger.warning(
            "Regime labels: the first %d days lack 200DMA history and default to 'bullish'. "
            "Compute labels on the full load before slicing windows to avoid this in sub-windows.",
            min(200, n_days),
        )
        _warned_warmup_bullish = True
    return np.array(
        [_detect_regime(precomp, d, legacy_missing_vix=legacy_missing_vix) for d in range(n_days)],
        dtype=object,
    )


def slice_precomp(precomp: PrecomputedData, s: slice) -> PrecomputedData:
    """Slice ALL time-indexed (per-day) arrays in PrecomputedData, preserving static fields.

    This is the ONE canonical window slicer — run_backtest_report, the compare_* helpers
    and random_walk all delegate here. Every (n_days, …) field must be sliced together:
    omitting any per-day array (vix_prices, spy_prices, dollar_volume_daily, …) leaves it
    in FULL-load coordinates while the window is day-relative, silently corrupting regime
    detection, residual momentum and dollar-volume sizing for any window at offset > 0.
    """

    def _opt(arr: np.ndarray | None) -> np.ndarray | None:
        return arr[s] if arr is not None else None

    return precomp._replace(
        prices=precomp.prices[s],
        etf_prices=precomp.etf_prices[s],
        benchmark_prices=precomp.benchmark_prices[s],
        position_52w_daily=precomp.position_52w_daily[s],
        return_1m_daily=precomp.return_1m_daily[s],
        bin_indices_daily=precomp.bin_indices_daily[s],
        has_position_52w_daily=precomp.has_position_52w_daily[s],
        ret_5d_daily=_opt(precomp.ret_5d_daily),
        ret_3m_daily=_opt(precomp.ret_3m_daily),
        ret_6m_daily=_opt(precomp.ret_6m_daily),
        rs_3m_daily=_opt(precomp.rs_3m_daily),
        rs_6m_daily=_opt(precomp.rs_6m_daily),
        vol_3m_daily=_opt(precomp.vol_3m_daily),
        above_50dma_daily=_opt(precomp.above_50dma_daily),
        above_200dma_daily=_opt(precomp.above_200dma_daily),
        spy_prices=_opt(precomp.spy_prices),
        dollar_volume_daily=_opt(precomp.dollar_volume_daily),
        regime_labels_daily=_opt(precomp.regime_labels_daily),
        vix_prices=_opt(precomp.vix_prices),
        tradeable_mask_daily=_opt(precomp.tradeable_mask_daily),
        share_adv_mask_daily=_opt(precomp.share_adv_mask_daily),
        real_print_mask_daily=_opt(precomp.real_print_mask_daily),
        # Point-in-time factor panels: _pit_or_static indexes these by the WINDOW-relative
        # day, so leaving them unsliced made every window at offset > 0 score on the
        # fundamentals of the full load's first days (tests/test_slice_precomp_complete.py
        # fails on any per-day field forgotten here).
        pe_comp_daily=_opt(precomp.pe_comp_daily),
        pb_comp_daily=_opt(precomp.pb_comp_daily),
        quality_scores_daily=_opt(precomp.quality_scores_daily),
        income_scores_daily=_opt(precomp.income_scores_daily),
        yield_trap_mask_daily=_opt(precomp.yield_trap_mask_daily),
        market_caps_daily=_opt(precomp.market_caps_daily),
        value_penalty_daily=_opt(precomp.value_penalty_daily),
        rel_volume_daily=_opt(precomp.rel_volume_daily),
        dollar_vol_21d_daily=_opt(precomp.dollar_vol_21d_daily),
        level_multiplier_daily=_opt(precomp.level_multiplier_daily),
        dates=tuple(precomp.dates[s]) if precomp.dates is not None else None,
    )


def _longest_true_run(mask: np.ndarray) -> tuple[int, int] | None:
    best_start = best_end = None
    cur_start = None
    for i, ok in enumerate(mask.tolist() + [False]):
        if ok and cur_start is None:
            cur_start = i
        elif not ok and cur_start is not None:
            if best_start is None or i - cur_start > best_end - best_start:  # type: ignore[operator]
                best_start, best_end = cur_start, i
            cur_start = None
    if best_start is None or best_end is None:
        return None
    return best_start, best_end


def apply_regime_scope(
    precomp: PrecomputedData, regime_scope: str | None = "all"
) -> tuple[PrecomputedData, RegimeScopeMeta]:
    """Return precomp restricted to the longest contiguous block for the selected regime.

    Non-contiguous concatenation would fabricate price paths and invalid rebalance
    histories, so single-run/tuner uses the longest contiguous block. Random-window
    backtests use eligible_window_starts() instead and can sample from multiple blocks.
    """
    effective = normalize_regime_scope(regime_scope)
    n_total = int(precomp.prices.shape[0])
    if effective == "all":
        return precomp, {
            "requested": regime_scope or "all",
            "effective": "all",
            "total_days": n_total,
            "selected_days": n_total,
            "start_day": 0 if n_total else None,
            "end_day": n_total if n_total else None,
        }

    labels = regime_labels(precomp)
    precomp = precomp._replace(regime_labels_daily=labels)
    mask = labels == effective
    run = _longest_true_run(mask)
    if run is None:
        raise ValueError(f"No {effective} days available for regime_scope={regime_scope!r}")
    start, end = run
    selected = int(end - start)
    if selected < MIN_REGIME_DAYS_FOR_TUNING:
        logger.warning(
            "Regime scope %r yields only %d contiguous days (%d total %s days in a "
            "%d-day window) — too few to tune/backtest reliably; results are "
            "noise-dominated and will not generalize. Treat as indicative only.",
            effective,
            selected,
            int(mask.sum()),
            effective,
            n_total,
        )
    return slice_precomp(precomp, slice(start, end)), {
        "requested": regime_scope or "all",
        "effective": effective,
        "total_days": n_total,
        "selected_days": int(end - start),
        "start_day": int(start),
        "end_day": int(end),
    }


def eligible_window_starts(
    precomp: PrecomputedData,
    window_days: int,
    regime_scope: str | None = "all",
) -> tuple[np.ndarray, RegimeScopeMeta]:
    """Return start indices whose entire window belongs to the selected regime."""
    effective = normalize_regime_scope(regime_scope)
    n_total = int(precomp.prices.shape[0])
    max_start = n_total - window_days
    if max_start < 0:
        return np.array([], dtype=int), {
            "requested": regime_scope or "all",
            "effective": effective,
            "total_days": n_total,
            "selected_days": 0,
            "start_day": None,
            "end_day": None,
        }
    # Exclude the feature warm-up region from window starts when the load is long
    # enough: before FEATURE_WARMUP_DAYS the rolling features are NaN/zero-initialized
    # and the momentum trend term marks every stock in the worst bucket, so those
    # windows trade near-nothing and dilute every comparison with cash tapes.
    min_start = 0
    if max_start >= FEATURE_WARMUP_DAYS:
        min_start = FEATURE_WARMUP_DAYS
    elif max_start > 0:
        logger.warning(
            "Window starts include the %d-day feature warm-up region (load too short "
            "to exclude it): early windows are feature-blind and trade little.",
            FEATURE_WARMUP_DAYS,
        )
    if effective == "all":
        starts = np.arange(min_start, max_start + 1, dtype=int)
        return starts, {
            "requested": regime_scope or "all",
            "effective": "all",
            "total_days": n_total,
            "selected_days": n_total - min_start,
            "start_day": min_start if n_total else None,
            "end_day": n_total if n_total else None,
        }

    # Eligibility uses FROZEN default-config labels so the window draw cannot differ
    # between the arms of a config A/B at the same seed (the sim itself still runs
    # the active config's labels).
    labels = _frozen_regime_labels(precomp)
    wanted = labels == effective
    starts = [s for s in range(min_start, max_start + 1) if bool(np.all(wanted[s : s + window_days]))]
    if not starts:
        raise ValueError(
            f"No {window_days}d windows fully inside regime_scope={regime_scope!r} ({effective})"
        )
    arr = np.array(starts, dtype=int)
    return arr, {
        "requested": regime_scope or "all",
        "effective": effective,
        "total_days": n_total,
        "selected_days": int(wanted.sum()),
        "start_day": int(arr[0]),
        "end_day": int(arr[-1] + window_days),
    }
