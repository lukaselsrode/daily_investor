"""
scripts/gauntlet_tune_peer3.py — full-gauntlet staged tune under peer-3, sized to finish.

RESEARCH ONLY — never writes config.

Why this exists: `auto-tune-all --profile standard` uses the standard matrix for
DE search and final confirmation. On the full universe that matrix is 18
entries × 10 windows = 180 backtests per objective call, so one cluster costs ~59k
full-universe backtests — a 2026-08-06 run burned 39 hours without finishing its
first cluster. The search budget is what explodes, not the confirmation.

So: search with the CHEAP matrix (quick profile, ~15 backtests/call) across all five
interaction clusters, then confirm the winner with the EXPENSIVE standard matrix on
the temporally-disjoint holdout. Search precision is second-order — the confirmation
is what decides adopt/reject, and it keeps full rigor.

Everything else matches the house rules: full survivorship-free universe, multi-window,
active_sleeve_compounding scope, excess-vs-SPY, holdout disjoint from the tuning slice.

Usage:  PYTHONPATH=src python3 scripts/gauntlet_tune_peer3.py [n_days] [clusters_csv]
        RESUME=1 ... to continue after an interruption
        MAX_SECONDS=N ... wall-clock budget per stage
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, "src")

CHECKPOINT = os.environ.get("CHECKPOINT", "gauntlet_peer3")
RESUME = os.environ.get("RESUME", "").strip() in ("1", "true", "True")
MAX_SECONDS = float(os.environ["MAX_SECONDS"]) if os.environ.get("MAX_SECONDS") else None

# Cheap search matrix / expensive confirmation matrix.
SEARCH_PROFILE = ("quick", "short")
CONFIRM_PROFILE = ("standard", "mixed")
SEARCH_MAXITER, SEARCH_POPSIZE = 6, 4


def _weights(v: np.ndarray) -> str:
    w = np.asarray(v[:4], dtype=float)
    s = w.sum() or 1.0
    val, qual, inc, mom = w / s
    return f"value {val:.4f} | quality {qual:.4f} | income {inc:.4f} | momentum {mom:.4f}"


def main() -> None:
    from backtesting.data_loader import load_and_precompute
    from cli.commands import _print_validation
    from strategy.scoring.composite import SCORING_MODEL_VERSION
    from tuning.constants import _get_active_indices
    from tuning.interaction_screen import DEFAULT_CLUSTERS
    from tuning.profiles import expand_run_matrix, projected_tune_cost
    from tuning.staged_tune import confirm_staged, run_staged_tune

    t0 = time.time()
    n_days = int(sys.argv[1]) if len(sys.argv) > 1 else 1300
    clusters_arg = sys.argv[2] if len(sys.argv) > 2 else ""
    clusters = ([c.strip() for c in clusters_arg.split(",") if c.strip()]
                or list(DEFAULT_CLUSTERS))
    search_matrix = expand_run_matrix(*SEARCH_PROFILE)
    confirm_matrix = expand_run_matrix(*CONFIRM_PROFILE)
    # Per-stage DOF: each cluster's true active-dimension count (3-10 dims — the old
    # flat n_params=5 misstated the total), plus the final joint pass at its worst
    # case (the union of every cluster).
    _scope = "active_sleeve_compounding"
    stage_dims = [len(_get_active_indices(_scope, preset=c)) for c in clusters]
    stage_dims.append(len(_get_active_indices(_scope, preset="+".join(clusters))))
    cost = projected_tune_cost(
        search_matrix, maxiter=SEARCH_MAXITER, popsize=SEARCH_POPSIZE,
        n_params=stage_dims,
    )
    print(
        f"Gauntlet tune — engine={SCORING_MODEL_VERSION}, {n_days}d, "
        f"scope=active_sleeve_compounding\n"
        f"  search matrix:  {len(search_matrix)} entries (profile {SEARCH_PROFILE[0]}), "
        f"maxiter={SEARCH_MAXITER} popsize={SEARCH_POPSIZE}\n"
        f"  confirm matrix: {len(confirm_matrix)} entries (profile {CONFIRM_PROFILE[0]})\n"
        f"  clusters: {clusters}\n"
        f"  projected search cost: {cost['sims_per_objective_call']:,} sims/call × "
        f"{min(cost['evals_per_stage'])}–{max(cost['evals_per_stage'])} evals/stage "
        f"({min(stage_dims)}–{max(stage_dims)} active dims) = "
        f"~{cost['sims_total']:,} total\n"
        f"  checkpoint: {CHECKPOINT}{' (resuming)' if RESUME else ''}"
        + (f", max {MAX_SECONDS:.0f}s/stage" if MAX_SECONDS else ""),
        flush=True,
    )

    print("Loading full-universe data …", flush=True)
    try:
        precomp = load_and_precompute(n_days, strict_tuning=True)
    except Exception as exc:
        print(f"VERDICT: INCONCLUSIVE — data load failed: {exc}")
        return
    print(f"  loaded in {time.time() - t0:.0f}s", flush=True)

    stage_t = [time.time()]

    def _cb(done: int, total: int, label: str) -> None:
        now = time.time()
        print(
            f"  [{done}/{total}] {label}  (+{now - stage_t[-1]:.0f}s, "
            f"{now - t0:.0f}s total)",
            flush=True,
        )
        stage_t.append(now)

    try:
        staged = run_staged_tune(
            precomp, clusters=clusters, run_matrix=search_matrix,
            scope=_scope, maxiter=SEARCH_MAXITER,
            popsize=SEARCH_POPSIZE, progress_callback=_cb, regime_scope="all",
            checkpoint=CHECKPOINT, resume=RESUME, max_seconds=MAX_SECONDS,
        )
    except Exception as exc:
        print(f"VERDICT: INCONCLUSIVE — preflight or discovery failed: {exc}")
        return

    print("\nStaged trace:")
    print(staged.trace_df().to_string(index=False), flush=True)
    print(
        f"\nrobust score (search matrix): {staged.baseline_score:.4f} (baseline) → "
        f"{staged.final_score:.4f} (final); discovery selections: "
        f"{staged.accepted_clusters or 'none'}"
    )
    print(f"noise band: {staged.noise_band:.4f} — a promotion must clear the largest gain "
          f"posted by a cluster that did NOT replicate")
    if staged.promotion_blocked_reason:
        print(f"\n🚫 ANTI-RATCHET BLOCKED THE PROMOTION — {staged.promotion_blocked_reason}")
    elif not staged.accepted_clusters:
        print("\nNo cluster cleared replication + the noise band — the incumbent holds.")
    incumbent = staged.original_params
    print(f"\nincumbent weights: {_weights(incumbent)}")
    print(f"proposed  weights: {_weights(staged.final_params)}")

    changed = [
        (i, float(incumbent[i]), float(staged.final_params[i]))
        for i in range(min(len(incumbent), len(staged.final_params)))
        if abs(float(incumbent[i]) - float(staged.final_params[i])) > 1e-6
    ]
    if changed:
        from tuning.constants import PARAM_NAMES
        print(f"\nchanged slots ({len(changed)}):")
        for i, a, b in changed:
            name = PARAM_NAMES[i] if i < len(PARAM_NAMES) else f"slot{i}"
            print(f"  {name:38s} {a:+.4f} → {b:+.4f}")
    else:
        print("\nNo slot changed — staged tune kept the incumbent everywhere.")

    print("\nConfirming on the STANDARD matrix (holdout, disjoint from tuning) …", flush=True)
    verdict = confirm_staged(precomp, staged)
    _print_validation(verdict, staged.promotable)
    if verdict["confirmed"]:
        np.save("data/gauntlet_peer3_proposed.npy", staged.final_params)
        print(f"\nproposed vector saved: data/gauntlet_peer3_proposed.npy  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
