"""
tuning/tuner.py — ParameterTuner and module-level run_tuner / run_auto_tune.

ParameterTuner wraps the research entry points. Production promotion is a
separate action requiring paired ladder evidence, never a tournament side effect.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import date
from io import BytesIO
from itertools import pairwise
from pathlib import Path
from typing import Literal

import numpy as np

from backtesting.data_loader import load_and_precompute
from backtesting.search_workspace import reuse_ranks
from backtesting.simulator import run_backtest_report, run_simulation
from backtesting.types import BacktestReport, BacktestScope, PrecomputedData, SimResult
from backtesting.validator import WalkForwardValidator
from core.paths import atomic_write_text
from util import BACKTEST_PARAMS

from . import telemetry
from .checkpoint import code_fingerprint
from .constants import (
    _CONFIG_PATH_TO_PARAM_IDX,
    _NON_PROMOTABLE_SLOTS,
    PARAM_NAMES,
    _current_params,
    _get_active_indices,
    oc_force_enable_for,
    refuse_retired_moves,
    typed_exit_level_frozen_slots,
)
from .gauntlet import print_gauntlet_table, stress_gauntlet
from .objective import _run_single, gate_simulation
from .reports import (
    apply_config_params,
    build_llm_review_payload,
    request_llm_tune_review,
    validate_llm_review_response,
)
from .results import AutoTuneResult, TuneResult

logger = logging.getLogger(__name__)

# Gate outcome of the most recent run_auto_tune() call — (passed, reasons).
# ParameterTuner.auto_tune() consumes this so validation_passed mirrors the gates (including
# incumbent-relative and random-window checks that a recompute would have to
# duplicate, including a second multi-day data load).
_LAST_GATE_OUTCOME: tuple[bool, list[str]] | None = None


# ---------------------------------------------------------------------------
# Gate helpers
# ---------------------------------------------------------------------------


def validate_tuned_params(
    report: BacktestReport,
    backtest_cfg: dict,
    incumbent_report: BacktestReport | None = None,
) -> tuple[bool, list[str]]:
    """
    Gate a tuned candidate on its held-out validation window.

    Absolute gates (min excess / max drawdown / min Sharpe) catch outright failures.
    When *incumbent_report* is given (the CURRENT config evaluated on the SAME
    train/val split), two relative gates are added — these exist because a tuned
    config once passed the absolute gates with +0.34% validation excess while the
    incumbent sat at +8.87% with 5x less turnover (overfit signature):

      • tuned validation excess-vs-SPY must beat the incumbent's by at least
        `min_excess_vs_incumbent` (default 0.0 — never apply a config that is
        worse out-of-sample than what we already run);
      • tuned validation turnover must not exceed the incumbent's by more than
        `max_turnover_multiple` (default 2.0 — churn blowups are how overfit
        configs harvest in-sample noise).
    """
    _, reasons = WalkForwardValidator().validate_report(report, backtest_cfg)
    vr = report.validation_result

    if (
        vr is not None
        and incumbent_report is not None
        and incumbent_report.validation_result is not None
    ):
        ivr = incumbent_report.validation_result
        val_excess = vr.total_return - report.validation_benchmark_return
        inc_excess = ivr.total_return - incumbent_report.validation_benchmark_return

        margin = backtest_cfg.get("min_excess_vs_incumbent", 0.0)
        # <= : an exact tie LOSES (promotion-ladder rule — matching the robust gates).
        if val_excess <= inc_excess + margin:
            reasons.append(
                f"Validation excess {val_excess:+.2%} does not beat incumbent config's "
                f"{inc_excess:+.2%} (+{margin:.2%} margin) on the same split"
            )

        turn_mult = backtest_cfg.get("max_turnover_multiple", 2.0)
        inc_turn = max(float(ivr.turnover_estimate), 1e-9)
        if float(vr.turnover_estimate) > inc_turn * turn_mult:
            reasons.append(
                f"Validation turnover {vr.turnover_estimate:.2f} > {turn_mult:.1f}x "
                f"incumbent's {ivr.turnover_estimate:.2f}"
            )

    return len(reasons) == 0, reasons


def paired_random_window_gate(
    tuned_params: np.ndarray,
    incumbent_params: np.ndarray,
    backtest_cfg: dict,
    mode: str | None = None,
    scope: BacktestScope = "overall_strategy",
    precomp=None,
    oc_enabled_override: bool | None = None,
) -> tuple[bool, list[str], dict]:
    """
    Reproducibility gate: tuned vs incumbent params on the SAME random sub-windows
    of a longer history than the tune saw (paired comparison — shared seed ⇒ shared
    windows). A single train/val split can be won by luck; a paired multi-window
    sweep on unseen history cannot.

    Pass requires (config under backtest.random_window_gate, defaults shown):
      • enabled: true
      • paired per-window win rate ≥ `min_win_rate` (0.5)
      • tuned median excess-vs-SPY > incumbent median excess  (always on)
      • tuned robust_score > incumbent robust_score           (always on)
        (robust_score is excess-dominant and already penalizes turnover/std/drawdown)

    Returns (passed, reasons, stats). `precomp` may be injected for tests; otherwise
    `history_days` (default 730) of data are loaded fresh so windows cover history
    the optimizer never trained on.
    """
    gw = backtest_cfg.get("random_window_gate", {}) or {}
    if not gw.get("enabled", True):
        return True, [], {"skipped": True}

    from backtesting.random_walk import random_window_backtest

    history_days = int(gw.get("history_days", 730))
    n_windows = int(gw.get("n_windows", 12))
    window_days = int(gw.get("window_days", 120))
    seed = int(gw.get("seed", 42))
    min_win_rate = float(gw.get("min_win_rate", 0.5))

    if precomp is None:
        precomp = load_and_precompute(history_days, mode=mode, require_vix=True)

    common = dict(
        n_windows=n_windows,
        window_days=window_days,
        seed=seed,
        # Same capital/contribution schedule as gate_simulation — None lets
        # random_window_backtest resolve the live config value.
        starting_capital=backtest_cfg.get("starting_capital"),
        weekly_contribution=backtest_cfg.get("weekly_contribution"),
        slippage_bps=backtest_cfg.get("slippage_bps", 10.0),
        commission_per_trade=backtest_cfg.get("commission_per_trade", 0.0),
        rebalance_frequency_days=backtest_cfg.get("rebalance_frequency_days", 5),
        scope=scope,
        oc_enabled_override=oc_enabled_override,
    )
    tuned_sum = random_window_backtest(precomp, tuned_params, **common)
    incumbent_sum = random_window_backtest(precomp, incumbent_params, **common)

    # Shared seed on the same precomp ⇒ identical windows; pair by window_id.
    inc_by_id = {w.window_id: w for w in incumbent_sum.window_results}
    paired = [
        (t, inc_by_id[t.window_id]) for t in tuned_sum.window_results if t.window_id in inc_by_id
    ]
    if (study := telemetry.current()) is not None:
        with telemetry.diagnostic():
            study.pairs = telemetry.matched(tuned_sum.window_results, incumbent_sum.window_results)
    wins = sum(1 for t, i in paired if t.excess_return > i.excess_return)
    win_rate = wins / len(paired) if paired else 0.0

    reasons: list[str] = []
    if win_rate < min_win_rate:
        reasons.append(
            f"Paired win rate {win_rate:.0%} ({wins}/{len(paired)} windows) < {min_win_rate:.0%}"
        )
    if tuned_sum.median_excess_return <= incumbent_sum.median_excess_return:
        reasons.append(
            f"Median excess-vs-SPY {tuned_sum.median_excess_return:+.2%} <= "
            f"incumbent's {incumbent_sum.median_excess_return:+.2%}"
        )
    if tuned_sum.robust_score <= incumbent_sum.robust_score:
        reasons.append(
            f"Robust score {tuned_sum.robust_score:.4f} <= incumbent's {incumbent_sum.robust_score:.4f}"
        )

    stats = {
        "win_rate": win_rate,
        "wins": wins,
        "n_paired": len(paired),
        "tuned_median_excess": tuned_sum.median_excess_return,
        "incumbent_median_excess": incumbent_sum.median_excess_return,
        "tuned_robust_score": tuned_sum.robust_score,
        "incumbent_robust_score": incumbent_sum.robust_score,
        "tuned_median_turnover": tuned_sum.median_turnover,
        "incumbent_median_turnover": incumbent_sum.median_turnover,
    }
    return len(reasons) == 0, reasons, stats


def multi_horizon_confirm(
    selected_params: np.ndarray,
    incumbent_params: np.ndarray,
    backtest_cfg: dict,
    mode: str | None = None,
    scope: BacktestScope = "overall_strategy",
    oc_enabled_override: bool | None = None,
    *,
    precomp=None,
) -> tuple[bool, list[str], list[dict]]:
    """
    Final confirmation tier — runs ONLY after the split, incumbent-relative,
    and random-window gates have all passed. The selected candidate and the
    incumbent are simulated on trailing windows (default 90/180/365/730d, same
    mode/scope as the tune) and compared on excess-vs-SPY, max drawdown, and
    turnover. Automates the manual "confirm with independent backtests before
    trusting a tune" step.

    Rules (config: backtest.multi_horizon_confirm). Windows are REGIME SAMPLES,
    treated symmetrically — no single window gets a fine-grained veto (the old
    0.5% improve-or-preserve rule on 180d was ~0.1 sigma of tracking error, a
    coin-flip that structurally entrenched whatever regime the incumbent was
    last tuned in):
      • sub-400d windows: excess may regress at most regress_tolerance
        (catastrophe-scale, ~0.7 sigma at 180d)
      • long windows (>400d): no catastrophic regime failure — excess regression
        beyond long_catastrophe_excess OR drawdown deeper by more than
        long_catastrophe_drawdown fails (~ the same z-score via sqrt-t scaling)
      • every window: turnover within max_turnover_multiple of the incumbent

    Returns (passed, reasons, rows). Disabled or no usable windows → passes
    (the prior gates remain in force).
    """
    cfg = backtest_cfg.get("multi_horizon_confirm", {}) or {}
    if not cfg.get("enabled", True):
        return True, [], []

    from backtesting.regime_scope import slice_precomp

    windows = sorted(int(w) for w in cfg.get("windows", [90, 180, 365, 730]))
    regress_tol = float(cfg.get("regress_tolerance", 0.04))
    long_excess = float(cfg.get("long_catastrophe_excess", 0.10))
    long_dd = float(cfg.get("long_catastrophe_drawdown", 0.05))
    turn_mult = float(backtest_cfg.get("max_turnover_multiple", 2.0))

    try:
        full = (
            precomp
            if precomp is not None
            else load_and_precompute(max(windows), mode=mode, require_vix=True)
        )
    except Exception as exc:
        return False, [f"multi-horizon confirm: could not load history ({exc})"], []
    n_full = full.prices.shape[0]
    if precomp is not None and (not windows or max(windows) > n_full):
        return False, ["Insufficient registered history for multi-horizon confirmation."], []

    rows: list[dict] = []
    reasons: list[str] = []
    for w in windows:
        if w > n_full:
            continue
        pc = full if w == n_full else slice_precomp(full, slice(n_full - w, n_full))
        sel = gate_simulation(pc, selected_params, backtest_cfg, scope, oc_enabled_override)
        inc = gate_simulation(pc, incumbent_params, backtest_cfg, scope, oc_enabled_override)
        sel_exc = sel.total_return - sel.benchmark_twr
        inc_exc = inc.total_return - inc.benchmark_twr
        delta = sel_exc - inc_exc
        row = {
            "window": w,
            "incumbent_excess": inc_exc,
            "selected_excess": sel_exc,
            "delta": delta,
            "incumbent_max_drawdown": inc.max_drawdown,
            "selected_max_drawdown": sel.max_drawdown,
            "incumbent_turnover": inc.turnover_estimate,
            "selected_turnover": sel.turnover_estimate,
        }
        rows.append(row)

        if w <= 400:
            if delta < -regress_tol:
                reasons.append(
                    f"{w}d: selected excess {sel_exc:+.2%} regresses incumbent {inc_exc:+.2%} "
                    f"beyond catastrophe tolerance {regress_tol:.1%}"
                )
        else:
            if delta < -long_excess:
                reasons.append(
                    f"{w}d: catastrophic excess regression {delta:+.2%} (limit -{long_excess:.0%})"
                )
            if sel.max_drawdown < inc.max_drawdown - long_dd:
                reasons.append(
                    f"{w}d: drawdown {sel.max_drawdown:.1%} deeper than incumbent "
                    f"{inc.max_drawdown:.1%} by more than {long_dd:.0%}"
                )
        inc_turn = max(float(inc.turnover_estimate), 1e-9)
        if float(sel.turnover_estimate) > inc_turn * turn_mult:
            reasons.append(
                f"{w}d: turnover {sel.turnover_estimate:.2f} > {turn_mult:.1f}x "
                f"incumbent's {inc.turnover_estimate:.2f}"
            )
    return len(reasons) == 0, reasons, rows


def _print_multi_horizon_table(rows: list[dict]) -> None:
    if not rows:
        return
    print(
        f"\n{'window':>7} {'inc_exc':>9} {'sel_exc':>9} {'delta':>8} "
        f"{'inc_DD':>8} {'sel_DD':>8} {'turn_Δ':>8}"
    )
    for r in rows:
        print(
            f"{r['window']:>6}d {r['incumbent_excess']:>+9.2%} {r['selected_excess']:>+9.2%} "
            f"{r['delta']:>+8.2%} {r['incumbent_max_drawdown']:>8.1%} "
            f"{r['selected_max_drawdown']:>8.1%} "
            f"{r['selected_turnover'] - r['incumbent_turnover']:>+8.2f}"
        )


# ---------------------------------------------------------------------------
# Candidate tournament — the selection layer between DE optimization and the
# gates. The arithmetic midpoint of the Sharpe- and Calmar-optimal vectors is
# not guaranteed to be a strategy either objective wants; instead, a small
# family of candidates (the optima, three blends, and three incumbent blends)
# is evaluated on the SAME train/validation split and the best gate-passing
# candidate is selected. The gates remain the final authority.
# ---------------------------------------------------------------------------


def build_tournament_candidates(
    sharpe_params: np.ndarray,
    calmar_params: np.ndarray,
    incumbent_params: np.ndarray,
) -> dict[str, np.ndarray]:
    """Ordered candidate_id → full param vector. Blends are convex combinations,
    so candidates stay inside any region the inputs occupy."""
    avg = 0.5 * sharpe_params + 0.5 * calmar_params
    return {
        "sharpe_opt": sharpe_params.copy(),
        "calmar_opt": calmar_params.copy(),
        "avg_50_50": avg,
        "avg_25_75": 0.25 * sharpe_params + 0.75 * calmar_params,
        "avg_75_25": 0.75 * sharpe_params + 0.25 * calmar_params,
        "incumbent_blend_25": 0.75 * incumbent_params + 0.25 * avg,
        "incumbent_blend_50": 0.50 * incumbent_params + 0.50 * avg,
        "incumbent_blend_75": 0.25 * incumbent_params + 0.75 * avg,
    }


def _coerce_vector(vec: np.ndarray, reference: np.ndarray, label: str) -> np.ndarray | None:
    """Fit an externally-supplied vector to the current param layout: shorter
    vectors (saved before newer slot families were appended) are padded with
    the reference (incumbent) tail; longer ones are rejected — a longer vector
    means it was saved under an UNKNOWN future layout and slot meanings can't
    be trusted."""
    vec = np.asarray(vec, dtype=float).ravel()
    if len(vec) == len(reference):
        return vec.copy()
    if len(vec) < len(reference):
        out = reference.copy()
        out[: len(vec)] = vec
        logger.info(
            "Candidate %s padded from %d to %d slots with incumbent values",
            label,
            len(vec),
            len(reference),
        )
        return out
    logger.warning(
        "Candidate %s has %d slots but the current layout has %d — skipped",
        label,
        len(vec),
        len(reference),
    )
    return None


def assemble_candidate_pool(
    sharpe_params: np.ndarray,
    calmar_params: np.ndarray,
    incumbent_params: np.ndarray,
    random_topk_vectors: dict[str, np.ndarray] | None = None,
    lead_vectors: dict[str, np.ndarray] | None = None,
    manual_vectors: dict[str, np.ndarray] | None = None,
) -> dict[str, dict]:
    """
    Full tournament pool: candidate_id → {"params", "source"}.

    Sources: the DE optima + blends ("de"/"blend"/"incumbent_blend"), top-K
    vectors from the robust-score random search ("random_search"), saved lead
    vectors from prior research ("lead"), and manually supplied vectors
    ("manual"). All enter the SAME evaluation, gates, and selection.
    """
    pool: dict[str, dict] = {}
    base_source = {
        "sharpe_opt": "de",
        "calmar_opt": "de",
        "avg_50_50": "blend",
        "avg_25_75": "blend",
        "avg_75_25": "blend",
        "incumbent_blend_25": "incumbent_blend",
        "incumbent_blend_50": "incumbent_blend",
        "incumbent_blend_75": "incumbent_blend",
    }
    for cid, vec in build_tournament_candidates(
        sharpe_params, calmar_params, incumbent_params
    ).items():
        pool[cid] = {"params": vec, "source": base_source[cid]}
    for group, source in (
        (random_topk_vectors, "random_search"),
        (lead_vectors, "lead"),
        (manual_vectors, "manual"),
    ):
        for cid, vec in (group or {}).items():
            fitted = _coerce_vector(vec, incumbent_params, cid)
            if fitted is None:
                continue
            if source != "random_search":
                refuse_retired_moves(fitted, incumbent_params, cid)
            if cid in pool:
                cid = f"{source}:{cid}"
            pool[cid] = {"params": fitted, "source": source}
    # Saved leads and manual candidates bypass preset resolution. Pin the same
    # slots on every pool-owned copy before evaluation, including legacy vectors.
    pinned = [
        i
        for i in _NON_PROMOTABLE_SLOTS | typed_exit_level_frozen_slots()
        if i < len(incumbent_params)
    ]
    for entry in pool.values():
        entry["params"][pinned] = incumbent_params[pinned]
    return pool


def _select_tournament_winner(rows: list[dict]) -> tuple[dict, bool]:
    """Pick the tournament winner: Pareto-non-dominated gate-passers ranked by
    selection score. With no passer, keep the best-scoring row (legacy-midpoint
    fallback) for DIAGNOSTICS only — nothing is written when gates failed.
    Prints the table + selection. Returns (selected_row, any_passed)."""
    passers = [r for r in rows if r["gates_passed"] and r["metrics"] is not None]
    if passers:
        non_dominated = _pareto_non_dominated(passers)
        pool = [r for r in passers if r["candidate_id"] in non_dominated] or passers
        selected = max(pool, key=lambda r: r["score"])
        note = "highest validation robust score among candidates passing gates."
    else:
        diagnostic = max(rows, key=lambda r: r["score"])
        selected = next(r for r in rows if r["candidate_id"] == "avg_50_50")
        if np.isfinite(diagnostic["score"]):
            selected = diagnostic
        note = "none passed gates — best-scoring candidate kept for diagnostics only."
    _print_tournament_table(rows, selected["candidate_id"] if passers else None)
    print(f"\nSelected candidate: {selected['candidate_id'] if passers else 'none (gates failed)'}")
    print(f"Reason: {note}")
    return selected, bool(passers)


def _post_selection_gates(
    selected: dict,
    selected_params: np.ndarray,
    incumbent_params: np.ndarray,
    backtest_cfg: dict,
    mode: str | None,
    scope: BacktestScope,
    oc_enabled_override: bool | None = None,
    *,
    precomp=None,
) -> tuple[bool, list[str]]:
    """The gate chain AFTER tournament selection: the candidate's own split-gate
    outcome, then the paired random-window gate, then multi-horizon confirmation.
    Later tiers run only while everything earlier passed — failed candidates
    never consume the expensive gates."""
    validation_passed, reasons = selected["gates_passed"], list(selected["reasons"])

    if validation_passed:
        gw_cfg = backtest_cfg.get("random_window_gate", {}) or {}
        if gw_cfg.get("enabled", True):
            required = int(gw_cfg.get("history_days", 730))
            available = required if precomp is None else len(precomp.prices)
            if available < required:
                return False, [
                    f"Insufficient registered history: {available} of {required} sessions."
                ]
            print(
                f"\nRandom-window gate: {gw_cfg.get('n_windows', 12)}x"
                f"{gw_cfg.get('window_days', 120)}d paired windows over "
                f"{available}d history …"
            )
            rw_passed, rw_reasons, rw_stats = paired_random_window_gate(
                selected_params,
                incumbent_params,
                backtest_cfg,
                mode=mode,
                scope=scope,
                oc_enabled_override=oc_enabled_override,
                **({"precomp": precomp} if precomp is not None else {}),
            )
            if rw_stats and not rw_stats.get("skipped"):
                print(
                    f"  paired win rate {rw_stats['win_rate']:.0%} "
                    f"({rw_stats['wins']}/{rw_stats['n_paired']})  |  median excess "
                    f"tuned {rw_stats['tuned_median_excess']:+.2%} vs incumbent "
                    f"{rw_stats['incumbent_median_excess']:+.2%}  |  robust score "
                    f"tuned {rw_stats['tuned_robust_score']:.4f} vs incumbent "
                    f"{rw_stats['incumbent_robust_score']:.4f}"
                )
            if precomp is not None and (not rw_stats or rw_stats.get("skipped")):
                return False, ["No paired window evidence."]
            validation_passed = rw_passed
            reasons.extend(rw_reasons)

    if validation_passed:
        mh_cfg = backtest_cfg.get("multi_horizon_confirm", {}) or {}
        if mh_cfg.get("enabled", True):
            print(
                f"\nMulti-horizon confirm: selected vs incumbent over "
                f"{mh_cfg.get('windows', [90, 180, 365, 730])} trailing days …"
            )
            mh_passed, mh_reasons, mh_rows = multi_horizon_confirm(
                selected_params,
                incumbent_params,
                backtest_cfg,
                mode=mode,
                scope=scope,
                oc_enabled_override=oc_enabled_override,
                **({"precomp": precomp} if precomp is not None else {}),
            )
            _print_multi_horizon_table(mh_rows)
            validation_passed = mh_passed
            reasons.extend(mh_reasons)

    if validation_passed:
        sg_cfg = backtest_cfg.get("stress_gauntlet", {}) or {}
        if sg_cfg.get("enabled", False):
            print(
                "\nStress gauntlet: selected vs incumbent through named "
                "bear/stress episodes (falsification, not win-requirements) …"
            )
            sg_passed, sg_reasons, sg_rows = stress_gauntlet(
                selected_params,
                incumbent_params,
                backtest_cfg,
                mode=mode,
                scope=scope,
                oc_enabled_override=oc_enabled_override,
                **({"precomp": precomp} if precomp is not None else {}),
            )
            print_gauntlet_table(sg_rows)
            validation_passed = sg_passed
            reasons.extend(sg_reasons)
            if precomp is not None and (
                not sg_rows or any(row.get("status") != "ok" for row in sg_rows)
            ):
                validation_passed = False
                reasons.append("Insufficient history for all stress episodes.")

    return validation_passed, reasons


def _source_random_candidates(
    tune_precomp,
    incumbent_params: np.ndarray,
    random_topk: int,
    backtest_cfg: dict,
    scope: BacktestScope,
    preset: str | None,
    train_days: int,
    oc_enabled_override: bool | None = None,
) -> dict[str, np.ndarray]:
    """Top-K vectors from the robust-score random search (shared-window ranking
    vs the incumbent baseline) for the tournament. Empty dict when disabled or
    when the search fails — candidate sourcing must never sink the tune."""
    out: dict[str, np.ndarray] = {}
    if random_topk <= 0:
        return out
    try:
        from .random_tune import run_random_weight_tune

        print(f"\nRobust random search for tournament candidates (top-{random_topk}) …")
        rs = run_random_weight_tune(
            tune_precomp,
            base_params=incumbent_params.copy(),
            n_samples=max(24, random_topk * 8),
            n_windows=10,
            window_days=min(120, max(30, train_days - 1)),
            seed=7,
            slippage_bps=backtest_cfg["slippage_bps"],
            rebalance_frequency_days=backtest_cfg["rebalance_frequency_days"],
            scope=scope,
            preset=preset,
            oc_enabled_override=oc_enabled_override,
        )
        for rank, cand in enumerate(rs.candidates[:random_topk], 1):
            out[f"random_top{rank}"] = cand.full_params
    except Exception as exc:
        print(f"  robust random search unavailable ({exc}) — continuing without")
    return out


def _load_lead_vectors(
    paths: list[str], incumbent: np.ndarray | None = None
) -> dict[str, np.ndarray]:
    """Load saved .npy lead vectors (e.g. prior research candidates); unreadable
    files are skipped with a warning, never fatal.

    Given the incumbent, a lead that moves a minimum hold or a post-sale cooldown is refused
    unless its sidecar says it was searched in calendar days: before D23 and D26 the same number
    meant sessions. The same holds for a per-type or general exit level and the progress band,
    which were measured on the dividend-adjusted close before D31. A lead that moves max_candidates or top_percentile is refused outright."""
    import os

    out: dict[str, np.ndarray] = {}
    for p in paths or []:
        try:
            name = f"lead:{os.path.splitext(os.path.basename(p))[0]}"
            vector = np.load(p)
        except Exception as exc:
            logger.warning("Could not load lead vector %s: %s", p, exc)
            continue
        if incumbent is not None:
            refuse_retired_moves(vector, incumbent, os.path.basename(p))
            units = _units(p)
            for unit, (suffixes, now, before, since) in _LEAD_UNITS.items():
                moved = [
                    field
                    for field, i in _CONFIG_PATH_TO_PARAM_IDX.items()
                    if field.endswith(suffixes)
                    and i < min(len(vector), len(incumbent))
                    and vector[i] != incumbent[i]
                ]
                if moved and units.get(unit) != now:
                    raise ValueError(
                        f"{os.path.basename(p)} moves {', '.join(moved)} and its sidecar does not "
                        f'say "{unit}": "{now}" ({now.replace("_", " ")}). Before {since} the '
                        f"simulator read them as {before}. Search again, or set these slots "
                        "to the incumbent's values."
                    )
        out[name] = vector
    return out


_CALENDAR = "calendar_days"
# sidecar key -> (slots whose meaning changed, what they mean now, before, since which ticket)
_LEAD_UNITS = {
    "hold_unit": ((".minimum_hold_days",), _CALENDAR, "sessions", "D23"),
    "cooldown_unit": (
        (".cooldown_days_after_sell", ".cooldown_days_after_stopout"),
        _CALENDAR,
        "sessions",
        "D26",
    ),
    "exit_basis": (
        (
            ".trailing_stop_pct",
            ".harvest_profit_threshold",
            ".trim_profit_threshold",
            ".take_profit_pct",
            ".reclaim_band",
        ),
        "quoted_price",
        "moves of the dividend-adjusted close",
        "D31",
    ),
}


def _units(path: str) -> dict:
    try:
        sidecar = json.loads(Path(path).with_suffix(".json").read_text())
    except (OSError, ValueError):
        return {}
    return sidecar if isinstance(sidecar, dict) else {}


def _selected_lead_path(n_days: int) -> Path:
    from data.cache import DATA_DIRECTORY

    return Path(DATA_DIRECTORY) / f"leads_selected_{n_days}d.npy"


def _panel_dates(precomp: PrecomputedData) -> tuple[date, ...]:
    if not precomp.dates or len(precomp.dates) != len(precomp.prices):
        raise ValueError("Missing or misaligned panel dates")
    dates = tuple(map(date.fromisoformat, precomp.dates))
    if any(a >= b for a, b in pairwise(dates)):
        raise ValueError("Panel dates must be strictly increasing")
    return dates


def _lead_metadata(payload: bytes, selection_end: date) -> dict[str, str]:
    """Bind the entire .npy (including dtype and shape) to its selection context."""
    meta = {
        "selection_end": selection_end.isoformat(),
        "slot_layout": code_fingerprint(),
        **{unit: now for unit, (_, now, _, _) in _LEAD_UNITS.items()},
    }
    context = json.dumps(meta, sort_keys=True).encode()
    return {**meta, "sha256": hashlib.sha256(context + payload).hexdigest()}


def _save_selected_lead(selected_params: np.ndarray, n_days: int, precomp: PrecomputedData) -> None:
    """Keep the plain .npy usable by --leads even if provenance is unavailable."""
    try:
        path = _selected_lead_path(n_days)
        sidecar = path.with_suffix(".json")
        buf = BytesIO()
        np.save(buf, np.asarray(selected_params, dtype=float), allow_pickle=False)
        payload = buf.getvalue()
        # Never leave a previous date attached, even when the same vector wins again.
        sidecar.unlink(missing_ok=True)
        path.write_bytes(payload)
        print(f"Selected vector saved: {path}  (re-test with --leads {path})")
    except Exception as exc:
        logger.warning("Could not save selected lead vector: %s", exc)
        return
    try:
        # The tournament ranks on validation, so the training cutoff is too early.
        metadata = _lead_metadata(payload, _panel_dates(precomp)[-1])
        atomic_write_text(sidecar, json.dumps(metadata))
    except Exception as exc:
        logger.warning("Selected lead lacks confirmation provenance: %s", exc)


def load_selected_lead_for_confirmation(
    n_days: int, precomp: PrecomputedData, split: int
) -> np.ndarray:
    """Accept only an exact tournament vector selected before the first scored row."""
    path = _selected_lead_path(n_days)
    try:
        metadata = json.loads(path.with_suffix(".json").read_text())
        selection_end = date.fromisoformat(metadata["selection_end"])
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Missing or invalid selection metadata for {path.name}") from exc

    # Decode the same bytes we verified. Never pad, flatten or take a trailing row.
    payload = path.read_bytes()
    if metadata != _lead_metadata(payload, selection_end):
        raise ValueError("Selected lead hash, selection date or slot layout mismatch")
    vector = np.load(BytesIO(payload), allow_pickle=False)
    if (
        vector.shape != (len(PARAM_NAMES),)
        or vector.dtype != float
        or not np.isfinite(vector).all()
    ):
        raise ValueError("Invalid selected lead vector")

    holdout_start = _panel_dates(precomp)[split]
    if holdout_start <= selection_end:
        raise ValueError(
            f"Holdout start {holdout_start} must be strictly after selection end {selection_end}"
        )
    return vector


# Isolated so the selection trade-offs can be adjusted without touching the
# tournament mechanics. Excess terms dominate (project rule: judge on excess);
# Calmar/Sharpe are tie-breakers; churn and incumbent-relative drawdown
# deterioration are penalized.
_SELECTION_W_CALMAR = 0.25
_SELECTION_W_SHARPE = 0.10
_SELECTION_W_TURNOVER = 0.25
_SELECTION_W_DRAWDOWN = 0.50


def candidate_selection_score(m: dict) -> float:
    """Validation robust score for tournament ranking (higher is better)."""
    return (
        m["val_excess"]
        + m["val_excess_vs_incumbent"]
        + _SELECTION_W_CALMAR * m["val_calmar"]
        + _SELECTION_W_SHARPE * m["val_sharpe"]
        - _SELECTION_W_TURNOVER * max(0.0, m["turnover_multiple"] - 1.0)
        - _SELECTION_W_DRAWDOWN * max(0.0, m["drawdown_worse_than_incumbent"])
    )


def _candidate_metrics(report: BacktestReport, incumbent_report: BacktestReport) -> dict | None:
    """Validation metrics vs SPY and vs the incumbent. None when either report
    lacks a validation window (the candidate then fails gates anyway)."""
    vr = report.validation_result
    ivr = incumbent_report.validation_result if incumbent_report is not None else None
    if vr is None or ivr is None:
        return None
    val_excess = vr.total_return - report.validation_benchmark_return
    inc_excess = ivr.total_return - incumbent_report.validation_benchmark_return
    inc_turn = max(float(ivr.turnover_estimate), 1e-9)
    return {
        "val_excess": float(val_excess),
        "val_excess_vs_incumbent": float(val_excess - inc_excess),
        "val_sharpe": float(vr.sharpe),
        "val_calmar": float(vr.calmar),
        "val_max_drawdown": float(vr.max_drawdown),
        "val_turnover": float(vr.turnover_estimate),
        "turnover_multiple": float(vr.turnover_estimate) / inc_turn,
        # max_drawdown is negative; positive when the candidate draws down DEEPER.
        "drawdown_worse_than_incumbent": max(0.0, float(ivr.max_drawdown) - float(vr.max_drawdown)),
    }


def _pareto_non_dominated(rows: list[dict]) -> set[str]:
    """IDs of candidates not dominated on (excess↑, calmar↑, drawdown↑ [less
    negative], turnover↓). Dominated = another candidate is >= on all four with
    at least one strict improvement."""

    def dominates(a: dict, b: dict) -> bool:
        ge = (
            a["val_excess"] >= b["val_excess"]
            and a["val_calmar"] >= b["val_calmar"]
            and a["val_max_drawdown"] >= b["val_max_drawdown"]
            and a["val_turnover"] <= b["val_turnover"]
        )
        strict = (
            a["val_excess"] > b["val_excess"]
            or a["val_calmar"] > b["val_calmar"]
            or a["val_max_drawdown"] > b["val_max_drawdown"]
            or a["val_turnover"] < b["val_turnover"]
        )
        return ge and strict

    out: set[str] = set()
    for r in rows:
        if r.get("metrics") is None:
            continue
        if not any(
            other is not r
            and other.get("metrics") is not None
            and dominates(other["metrics"], r["metrics"])
            for other in rows
        ):
            out.add(r["candidate_id"])
    return out


def run_candidate_tournament(
    precomp,
    candidate_pool: dict[str, dict],
    train_sl,
    val_slice,
    scope: BacktestScope,
    backtest_cfg: dict,
    incumbent_report: BacktestReport,
    oc_enabled_override: bool | None = None,
    *,
    incumbent_params: np.ndarray | None = None,
) -> list[dict]:
    """Evaluate every candidate (id → {params, source}) on the same split and
    gate each with validate_tuned_params (absolute + incumbent-relative +
    turnover). Returns rows of {candidate_id, source, params, report, metrics,
    gates_passed, reasons, score}; score is -inf without validation metrics.
    Supply incumbent_params only for an incumbent run on this same split and settings.
    """

    def vector_key(params: np.ndarray) -> tuple:
        # No rounding: even adjacent floats can fall on opposite sides of a gate.
        vec = np.asarray(params)
        return vec.dtype, vec.shape, vec.tobytes()

    incumbent_key = vector_key(incumbent_params) if incumbent_params is not None else None
    # Only this call shares a panel, split, scope, OC override and incumbent.
    evaluations = {}
    rows: list[dict] = []
    for cid, entry in candidate_pool.items():
        params = entry["params"]
        key = vector_key(params)
        if key not in evaluations:
            if key == incumbent_key:
                report = incumbent_report
            else:
                report = run_backtest_report(
                    precomp,
                    params,
                    train_sl,
                    val_slice,
                    scope=scope,
                    oc_enabled_override=oc_enabled_override,
                )
            passed, reasons = validate_tuned_params(report, backtest_cfg, incumbent_report)
            metrics = _candidate_metrics(report, incumbent_report)
            score = candidate_selection_score(metrics) if metrics is not None else float("-inf")
            evaluations[key] = report, passed, reasons, metrics, score

        report, passed, reasons, metrics, score = evaluations[key]
        rows.append(
            {
                "candidate_id": cid,
                "source": entry.get("source", "de"),
                "params": params,
                "report": report,
                "metrics": metrics.copy() if metrics is not None else None,
                "gates_passed": passed,
                "reasons": list(reasons),
                "score": score,
            }
        )
    return rows


def _print_tournament_table(rows: list[dict], selected_id: str | None) -> None:
    print("\nValidation candidates (candidate_id and source)")
    print("Excess = ahead of benchmark. Change = vs. current settings.")
    for row in rows:
        metrics = row.get("metrics")
        mark = "  ·  selected" if row["candidate_id"] == selected_id else ""
        status = "PASS" if metrics is not None and row["gates_passed"] else "FAIL"
        print(f"{status}  {row['candidate_id']}  ·  {row.get('source', '')}{mark}")
        if metrics is None:
            print("  No validation metrics available.")
            continue
        print(
            f"  Excess: {metrics['val_excess']:+.2%}  Change: {metrics['val_excess_vs_incumbent']:+.2%}  "
            f"Drawdown: {metrics['val_max_drawdown']:.1%}"
        )
        print(
            f"  Sharpe: {metrics['val_sharpe']:.2f}  Calmar: {metrics['val_calmar']:.2f}  "
            f"Turnover: {metrics['val_turnover']:.2f}  Score: {row['score']:+.4f}"
        )


# ---------------------------------------------------------------------------
# Single-objective public entry point
# ---------------------------------------------------------------------------


def _load_tune_precomp(n_days: int, mode: str | None, preset: str | None, regime_scope: str):
    """Shared tune setup: validate the preset, require scipy, load history and apply
    the regime scope. Returns (precomp, n_days actually available)."""
    if preset is not None:
        from .presets import validate_preset

        validate_preset(preset)

    try:
        from scipy.optimize import differential_evolution  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("scipy is required. Install: pip install scipy") from exc

    precomp = load_and_precompute(n_days, mode=mode, require_vix=True)
    if regime_scope != "all":
        from backtesting.regime_scope import apply_regime_scope

        precomp, regime_meta = apply_regime_scope(precomp, regime_scope)
        n_days = precomp.prices.shape[0]
        print(
            f"Regime scope: {regime_meta['requested']} → {regime_meta['effective']} "
            f"({regime_meta['selected_days']}/{regime_meta['total_days']} days, "
            f"slice={regime_meta['start_day']}:{regime_meta['end_day']})"
        )
    return precomp, n_days


def run_tuner(
    n_days: int = 90,
    objective: Literal["sharpe", "calmar", "info_ratio"] = "sharpe",
    starting_capital: float = 10_000.0,
    maxiter: int = 25,
    popsize: int = 8,
    mode: str | None = None,
    scope: BacktestScope = "overall_strategy",
    preset: str | None = None,
    regime_scope: str = "all",
) -> tuple[np.ndarray, SimResult]:
    """Optimize a single objective. Returns (best_params, SimResult)."""
    precomp, n_days = _load_tune_precomp(n_days, mode, preset, regime_scope)
    _preset_label = f", preset={preset}" if preset else ""
    print(
        f"\nOptimizing {len(PARAM_NAMES)} parameters over {n_days} trading days "
        f"(objective: {objective}, mode={precomp.mode}, scope={scope}{_preset_label})."
    )
    print(f"scipy differential_evolution: popsize={popsize}, maxiter={maxiter}")
    print("This may take several minutes …\n")
    return _run_single(
        precomp, objective, starting_capital, maxiter, popsize, scope=scope, preset=preset
    )


# ---------------------------------------------------------------------------
# Dual-objective auto-tune
# ---------------------------------------------------------------------------


def _llm_review_step(
    bp: dict,
    selected: dict,
    selected_params: np.ndarray,
    sharpe_params: np.ndarray,
    sharpe_result: SimResult,
    calmar_params: np.ndarray,
    calmar_result: SimResult,
    train_report: BacktestReport,
    precomp,
) -> None:
    """Advisory only. Adjustments are new, unevaluated candidates, never writes."""
    print(
        f"\n[LLM review] Sending candidates to {bp.get('llm_review_model', 'claude-sonnet-4-6')} …"
    )
    try:
        tr = train_report.train_result
        vr = train_report.validation_result

        def _llm_entry(cid: str, params, train_metrics) -> dict:
            """One review-payload row — shared shape for every candidate."""
            return {
                "candidate_id": cid,
                "alpha_params": dict(zip(PARAM_NAMES, params.tolist())),
                "train_return": train_metrics.total_return,
                "train_sharpe": train_metrics.sharpe,
                "train_calmar": train_metrics.calmar,
                "train_max_drawdown": train_metrics.max_drawdown,
                "train_trades": train_metrics.trades_made,
                "train_avg_positions": train_metrics.average_positions,
                "train_max_positions": train_metrics.max_positions,
                "train_avg_cash_pct": train_metrics.average_cash_pct,
                "train_turnover": train_metrics.turnover_estimate,
                "train_friction_cost": train_metrics.friction_cost,
                "val_return": vr.total_return if vr else None,
                "val_sharpe": vr.sharpe if vr else None,
                "val_max_drawdown": vr.max_drawdown if vr else None,
                "bench_return": train_report.benchmark_return,
                "bench_sharpe": train_report.benchmark_sharpe,
                "bench_max_drawdown": train_report.benchmark_max_drawdown,
                "excess_return": train_report.excess_return,
                "lookahead_bias_level": precomp.lookahead_bias_level,
                "notes": train_report.notes,
            }

        candidates = [
            _llm_entry("sharpe_opt", sharpe_params, sharpe_result),
            _llm_entry("calmar_opt", calmar_params, calmar_result),
            _llm_entry(f"selected:{selected['candidate_id']}", selected_params, tr),
        ]
        payload = build_llm_review_payload(
            candidates,
            mode=precomp.mode,
            universe_selection=precomp.universe_selection,
            benchmark_symbol=precomp.benchmark_symbol,
            validation_cfg=bp,
        )
        response = request_llm_tune_review(payload)
        valid, errors = validate_llm_review_response(response, candidates)
        if not valid:
            print(f"[LLM review] Response invalid — ignoring: {errors}")
        else:
            print(
                f"[LLM review] Recommended: {response['recommended_candidate_id']}  "
                f"confidence={response.get('confidence', '?'):.0%}\n"
                f"  Rationale: {response.get('rationale', '')}\n"
            )
            if response.get("risk_warnings"):
                for w in response["risk_warnings"]:
                    print(f"  ⚠ {w}")
            if response.get("proposed_adjustments"):
                print("[LLM review] Advisory only; no adjustments applied.")
    except Exception as e:
        print(f"[LLM review] Failed ({e}) — continuing without LLM input")


def run_auto_tune(
    n_days: int = 90,
    starting_capital: float = 10_000.0,
    maxiter: int = 25,
    popsize: int = 8,
    mode: str | None = None,
    apply: bool = False,
    force_apply: bool = False,
    llm_review: bool = False,
    scope: BacktestScope = "overall_strategy",
    preset: str | None = None,
    regime_scope: str = "all",
    random_topk: int = 0,
    lead_vector_paths: list[str] | None = None,
    extra_candidates: dict[str, np.ndarray] | None = None,
    *,
    research_panel: PrecomputedData | None = None,
) -> tuple:
    """
    Run Sharpe + Calmar optimizations, then a candidate TOURNAMENT (the optima,
    sharpe/calmar blends, and incumbent blends — see build_tournament_candidates)
    evaluated on the held-out split; the best gate-passing, Pareto-non-dominated
    candidate is selected. Legacy apply flags do not authorize production writes.

    Returns (selected_params, sharpe_result, calmar_result, selected_result,
    sharpe_params, calmar_params) — the first/fourth slots held the blind
    average before the tournament existed; callers' tuple shape is unchanged.
    """
    global _LAST_GATE_OUTCOME
    _LAST_GATE_OUTCOME = None

    bp = BACKTEST_PARAMS
    use_val = bp.get("use_out_of_sample_validation", True)
    train_pct = bp.get("train_pct", 0.70)

    if research_panel is None:
        precomp, n_days = _load_tune_precomp(n_days, mode, preset, regime_scope)
    else:
        # The offline workspace supplies one sealed panel for search AND every gate.
        # Avoid refreshing history, publishing leads, or consulting a remote reviewer.
        if regime_scope != "all" or lead_vector_paths or llm_review or apply or force_apply:
            raise ValueError("Incompatible option for sealed research")
        precomp = research_panel
        n_days = len(precomp.prices)
        mode = precomp.mode

    from backtesting import simulator

    train_sl, val_sl = simulator.split_price_window(n_days, train_pct)

    # The canonical slicer — a hand-rolled field list here silently left newer per-day
    # panels (PIT factors, dollar volume, VIX, dates) in full-load coordinates.
    from backtesting.regime_scope import regime_labels, slice_precomp

    # Match run_backtest_report's full-panel labeling once, before either path slices.
    if precomp.regime_labels_daily is None:
        precomp = precomp._replace(regime_labels_daily=regime_labels(precomp))
    tune_precomp = slice_precomp(precomp, train_sl)
    train_days = tune_precomp.prices.shape[0]

    print(
        f"\nAuto-tune: {len(PARAM_NAMES)} params, {n_days} days "
        f"({train_days} train / {n_days - train_days} val), "
        f"mode={precomp.mode}, bias={precomp.lookahead_bias_level}."
    )
    print(f"scipy differential_evolution: popsize={popsize}, maxiter={maxiter}")
    _preset_label = f", preset={preset}" if preset else ""

    # Before the searches: a refused lead must not cost hours first.
    lead_vectors = _load_lead_vectors(lead_vector_paths or [], _current_params())
    for name, vector in (extra_candidates or {}).items():
        refuse_retired_moves(np.ravel(vector), _current_params(), name)

    training_cache = {}
    with reuse_ranks():
        print(f"\n[1/2] Optimizing for Sharpe (scope={scope}{_preset_label}) …\n")
        sharpe_params, sharpe_result = _run_single(
            tune_precomp,
            "sharpe",
            starting_capital,
            maxiter,
            popsize,
            scope=scope,
            preset=preset,
            training_cache=training_cache,
        )

        print(f"\n[2/2] Optimizing for Calmar (scope={scope}{_preset_label}) …\n")
        calmar_params, calmar_result = _run_single(
            tune_precomp,
            "calmar",
            starting_capital,
            maxiter,
            popsize,
            scope=scope,
            preset=preset,
            training_cache=training_cache,
        )
    del training_cache

    val_slice = val_sl if use_val else None

    # Incumbent = the config we're currently running, on the SAME split/scope.
    # Needed FIRST: it seeds the incumbent-blend candidates and anchors the
    # relative gates. Gate at the SAME scope the parameters were optimized at:
    # an active-sleeve preset tune gated at "overall_strategy" is ~77% benchmark
    # (index_pct frozen), so the gates would pass/fail on index noise.
    incumbent_params = _current_params()
    # OC slots actively tuned with the exit disabled: force-enable it for EVERY
    # simulation in this run — search, tournament, incumbent arm, all gates — so
    # the dimensions are live and both arms score in the same environment.
    _oc_ov = oc_force_enable_for(_get_active_indices(scope, preset=preset))
    if _oc_ov:
        print(
            "NOTE: opportunity-cost slots are tuned while the exit is disabled in "
            "config — force-enabling the OC exit for this run (both arms, every "
            "gate). Shipping the result requires exit_decision.opportunity_cost."
            "enabled: true, confirmed by a challenger-config A/B."
        )
    report_bp = simulator.BACKTEST_PARAMS.copy()
    incumbent_report = run_backtest_report(
        precomp,
        incumbent_params,
        train_sl,
        val_slice,
        scope=scope,
        oc_enabled_override=_oc_ov,
    )

    # ── Candidate tournament (multi-source) ───────────────────────────────────
    # Replaces the blind (sharpe + calmar) / 2 midpoint: the DE optima, blends,
    # incumbent blends — plus optional robust-search top-K, saved lead vectors,
    # and manually supplied vectors — are each evaluated on the same split,
    # gated individually, Pareto-filtered, and ranked by the selection score.
    random_topk_vectors = _source_random_candidates(
        tune_precomp,
        incumbent_params,
        random_topk,
        bp,
        scope,
        preset,
        train_days,
        oc_enabled_override=_oc_ov,
    )
    candidate_pool = assemble_candidate_pool(
        sharpe_params,
        calmar_params,
        incumbent_params,
        random_topk_vectors=random_topk_vectors,
        lead_vectors=lead_vectors,
        manual_vectors=extra_candidates,
    )
    rows = run_candidate_tournament(
        precomp,
        candidate_pool,
        train_sl,
        val_slice,
        scope,
        bp,
        incumbent_report,
        oc_enabled_override=_oc_ov,
        incumbent_params=incumbent_params,
    )
    selected, _ = _select_tournament_winner(rows)

    selected_params = selected["params"]
    if research_panel is None:
        _save_selected_lead(selected_params, n_days, precomp)
    train_report = selected["report"]
    # This tournament used the same precomp, train_sl, scope and OC override.
    # Reports use simulator config capital, not necessarily the caller's capital.
    selected_result = getattr(train_report, "train_result", None)
    if not (
        selected_result is not None
        and getattr(selected_result, "scope", None) == scope
        and getattr(train_report, "n_days", None) == train_days
        and getattr(train_report, "mode", None) == precomp.mode
        and report_bp == bp == simulator.BACKTEST_PARAMS
        and starting_capital == report_bp["starting_capital"]
    ):
        selected_result = run_simulation(
            tune_precomp,
            selected_params,
            starting_capital,
            slippage_bps=bp["slippage_bps"],
            commission_per_trade=bp["commission_per_trade"],
            weekly_contribution=bp["weekly_contribution"],
            rebalance_frequency_days=bp["rebalance_frequency_days"],
            scope=scope,
            oc_enabled_override=_oc_ov,
        )

    _sel_vr = train_report.validation_result
    _inc_vr = incumbent_report.validation_result
    if use_val and _sel_vr is not None and _inc_vr is not None:
        _t_exc = _sel_vr.total_return - train_report.validation_benchmark_return
        _i_exc = _inc_vr.total_return - incumbent_report.validation_benchmark_return
        print(
            f"\nValidation window (excess vs SPY):  selected {_t_exc:+.2%}  vs  incumbent {_i_exc:+.2%}"
            f"   |  turnover: selected {_sel_vr.turnover_estimate:.2f}"
            f" vs incumbent {_inc_vr.turnover_estimate:.2f}"
        )

    validation_passed, reasons = _post_selection_gates(
        selected,
        selected_params,
        incumbent_params,
        bp,
        mode,
        scope,
        oc_enabled_override=_oc_ov,
        **({"precomp": precomp} if research_panel is not None else {}),
    )

    if reasons:
        print("\n⚠  Validation gates FAILED:")
        for r in reasons:
            print(f"   • {r}")
    else:
        print("\n✓  Validation gates passed.")

    _LAST_GATE_OUTCOME = (validation_passed, list(reasons))
    if (study := telemetry.current()) is not None:
        with telemetry.diagnostic():
            study.compare(
                selected["candidate_id"],
                incumbent_params,
                selected_params,
                precomp,
                incumbent_report,
                train_report,
                validation_passed,
                reasons,
                note="Validation used for selection. Paired gate uses portfolio excess.",
            )

    use_llm = llm_review or bp.get("llm_review_enabled", False)

    if use_llm and research_panel is None:
        _llm_review_step(
            bp,
            selected,
            selected_params,
            sharpe_params,
            sharpe_result,
            calmar_params,
            calmar_result,
            train_report,
            precomp,
        )

    if apply or force_apply or bp.get("auto_apply_if_valid"):
        print("Config NOT written: tournament results are not promotion evidence.")

    # Tuple shape preserved for callers: slots [0]/[3] carried the blind average
    # before the tournament; they now carry the SELECTED candidate.
    return (
        selected_params,
        sharpe_result,
        calmar_result,
        selected_result,
        sharpe_params,
        calmar_params,
    )


# ---------------------------------------------------------------------------
# ParameterTuner — typed wrapper
# ---------------------------------------------------------------------------


class ParameterTuner:
    """
    Conservative parameter optimizer backed by scipy differential_evolution.

    Runs in a reduced parameter space defined by config.tuning.frozen_parameters.
    """

    @staticmethod
    def _active_param_names(
        scope: BacktestScope = "overall_strategy", preset: str | None = None
    ) -> list[str]:
        """Names of the slots actually tunable for the given scope/preset."""
        active_idx = set(_get_active_indices(scope, preset=preset))
        return [PARAM_NAMES[i] for i in sorted(active_idx)]

    @property
    def active_params(self) -> list[str]:
        return self._active_param_names()

    def tune(
        self,
        n_days: int,
        objective: str = "sharpe",
        starting_capital: float = 10_000.0,
        mode: str | None = None,
        scope: BacktestScope = "overall_strategy",
        preset: str | None = None,
        regime_scope: str = "all",
    ) -> TuneResult:
        params, sim = run_tuner(
            n_days=n_days,
            objective=objective,  # type: ignore[arg-type]
            starting_capital=starting_capital,
            mode=mode,
            scope=scope,
            preset=preset,
            regime_scope=regime_scope,
        )
        return TuneResult(
            params=params,
            sim=sim,
            objective=objective,
            n_days=n_days,
            active_params=self._active_param_names(scope, preset),
        )

    def auto_tune(
        self,
        n_days: int,
        apply: bool = False,
        force_apply: bool = False,
        mode: str | None = None,
        llm_review: bool = False,
        starting_capital: float = 10_000.0,
        scope: BacktestScope = "overall_strategy",
        preset: str | None = None,
        regime_scope: str = "all",
        random_topk: int = 0,
        lead_vector_paths: list[str] | None = None,
        extra_candidates: dict | None = None,
    ) -> AutoTuneResult:
        # Clear any stale stash so we only consume the outcome of THIS call
        # (run_auto_tune may be replaced in tests; it resets the stash itself
        # when it actually runs).
        global _LAST_GATE_OUTCOME
        _LAST_GATE_OUTCOME = None
        raw = run_auto_tune(
            n_days=n_days,
            starting_capital=starting_capital,
            mode=mode,
            apply=apply,
            force_apply=force_apply,
            llm_review=llm_review,
            scope=scope,
            preset=preset,
            regime_scope=regime_scope,
            random_topk=random_topk,
            lead_vector_paths=lead_vector_paths,
            extra_candidates=extra_candidates,
        )
        avg_params, sharpe_result, calmar_result, avg_result, sharpe_params, calmar_params = raw

        # run_auto_tune stashes the exact tournament gate outcome
        # (absolute + incumbent-relative + random-window gates) before it returns;
        # consume it rather than recomputing an approximation that could disagree.
        validation_passed, validation_reasons = _LAST_GATE_OUTCOME or (False, [])

        return AutoTuneResult(
            avg_params=avg_params,
            sharpe_params=sharpe_params,
            calmar_params=calmar_params,
            sharpe_result=sharpe_result,
            calmar_result=calmar_result,
            avg_result=avg_result,
            n_days=n_days,
            validation_passed=validation_passed,
            validation_reasons=validation_reasons,
            config_written=False,  # Tournament validation is research only.
            active_params=self._active_param_names(scope, preset),
        )

    def apply_params(self, params: np.ndarray, **promotion_inputs) -> None:
        apply_config_params(params, **promotion_inputs)
