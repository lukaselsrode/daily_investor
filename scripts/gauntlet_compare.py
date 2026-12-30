"""scripts/gauntlet_compare.py — stress-gauntlet: value-led candidate vs income-led incumbent.

RESEARCH ONLY — never writes config. Runs the codebase's own multi-window robust validator
(tuning.staged_tune.validate_full_windowed — the same one `auto-tune-all` uses) on TWO fixed
configs at active_sleeve_compounding scope, with index_pct PINNED to the user's 0.90 (the 10%
"play money" sleeve is a fixed allocation choice, not a tunable). Goal: does the value-led open
optimum beat the bear-validated income-led incumbent robustly for that 10% sleeve?

Usage:  PYTHONPATH=src python3 scripts/gauntlet_compare.py [profile] [n_days]
        profile retained for compatibility; confirmation is always standard/mixed.
"""
from __future__ import annotations

import sys

import numpy as np

from backtesting.data_loader import load_and_precompute
from cli.commands import _print_validation
from tuning.constants import _current_params
from tuning.staged_tune import confirmation_preflight, validate_full_windowed
from tuning.tuner import _coerce_vector

PINNED_INDEX_PCT = 0.90  # user constraint: keep the active sleeve at 10%, regardless.


def _norm_weights(v: np.ndarray) -> str:
    w = v[:4].astype(float)
    s = w.sum() or 1.0
    val, qual, inc, mom = (w / s)
    return f"value {val:.3f} | quality {qual:.3f} | income {inc:.3f} | momentum {mom:.3f}"


def main() -> None:
    try:
        n_days = int(sys.argv[2]) if len(sys.argv) > 2 else 1300
        print(f"Gauntlet compare — standard/mixed, 180 windows per arm, {n_days}d, "
              f"scope=active_sleeve_compounding, index_pct pinned {PINNED_INDEX_PCT}")
        precomp = load_and_precompute(n_days, strict_tuning=True)
        confirmation_preflight(precomp)
        incumbent = _current_params().astype(float)
        if incumbent[4] != PINNED_INDEX_PCT:
            raise ValueError("Pinned index_pct differs from the original incumbent")
        raw = np.load("data/leads_selected_365d.npy").astype(float)
        if raw.ndim not in (1, 2) or not raw.size:
            raise ValueError("Invalid saved lead vector")
        # Older vectors inherit the incumbent tail; unknown layouts are rejected.
        cand = _coerce_vector(raw[-1] if raw.ndim == 2 else raw, incumbent, "leads_selected_365d")
        if cand is None:
            raise ValueError("Lead vector has more slots than the current param layout")
        cand[4] = PINNED_INDEX_PCT
    except Exception as exc:
        print(f"VERDICT: INCONCLUSIVE — {exc}")
        return
    for name, params in (("INCUMBENT", incumbent), ("CANDIDATE", cand)):
        print(f"{name}: {_norm_weights(params)}  metric_threshold: {params[5]:.4f}")
    _print_validation(validate_full_windowed(precomp, cand, original=incumbent), True)


if __name__ == "__main__":
    main()
