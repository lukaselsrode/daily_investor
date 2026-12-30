"""
tuning/profiles.py — Robustness and horizon profiles for the Robust Window Scan.

Rather than exposing individual knobs (window_days, n_windows, seed), the UI
presents two high-level selectors that expand into a concrete run matrix:

  robustness profile  — how thorough the scan is (seeds, windows/horizon, samples)
  horizon profile     — which window lengths to test (days)

  expand_run_matrix(robustness, horizon) → list[dict]
  Each dict: {horizon_days, seed, n_windows, weight_samples}
"""

from __future__ import annotations

ROBUSTNESS_PROFILES: dict[str, dict] = {
    "quick": {
        "seeds": [42],
        "windows_per_horizon": 5,
        "weight_samples": 20,
        "description": "Fast sanity check (~seconds per horizon)",
    },
    "standard": {
        "seeds": [7, 42, 99],
        "windows_per_horizon": 10,
        "weight_samples": 40,
        "description": "Normal research (a few minutes)",
    },
    "deep": {
        "seeds": [1, 7, 21, 42, 99],
        "windows_per_horizon": 15,
        "weight_samples": 80,
        "description": "Stronger robustness check (~10 min per run)",
    },
    "exhaustive": {
        "seeds": [1, 3, 7, 21, 42, 69, 99, 123],
        "windows_per_horizon": 25,
        "weight_samples": 150,
        "description": "Overnight research",
    },
}

HORIZON_PROFILES: dict[str, list[int]] = {
    "short": [30, 60, 90],
    "medium": [90, 120, 180],
    "long": [180, 252, 365],
    "mixed": [30, 60, 90, 120, 180, 365],
}

_ROBUSTNESS_LABELS: dict[str, str] = {
    "quick": "Quick",
    "standard": "Standard",
    "deep": "Deep",
    "exhaustive": "Exhaustive",
}

_HORIZON_LABELS: dict[str, str] = {
    "short": "Short-term",
    "medium": "Medium-term",
    "long": "Long-term",
    "mixed": "Mixed",
}


def expand_run_matrix(
    robustness: str,
    horizon: str,
    *,
    custom_horizons: list[int] | None = None,
    custom_seeds: list[int] | None = None,
    windows_override: int | None = None,
) -> list[dict]:
    """
    Expand a (robustness, horizon) profile pair into a list of run-cell dicts.

    Each cell: {horizon_days, seed, n_windows, weight_samples}

    custom_horizons / custom_seeds / windows_override are for the advanced expander —
    they take precedence over the profile defaults when provided.
    """
    if robustness not in ROBUSTNESS_PROFILES:
        raise ValueError(
            f"Unknown robustness profile: {robustness!r}. Valid: {list(ROBUSTNESS_PROFILES)}"
        )
    if horizon not in HORIZON_PROFILES and custom_horizons is None:
        raise ValueError(f"Unknown horizon profile: {horizon!r}. Valid: {list(HORIZON_PROFILES)}")

    rp = ROBUSTNESS_PROFILES[robustness]
    horizons = custom_horizons if custom_horizons is not None else HORIZON_PROFILES[horizon]
    seeds = custom_seeds if custom_seeds is not None else rp["seeds"]
    n_windows = windows_override if windows_override is not None else rp["windows_per_horizon"]

    return [
        {
            "horizon_days": h,
            "seed": s,
            "n_windows": n_windows,
            "weight_samples": rp["weight_samples"],
        }
        for h in horizons
        for s in seeds
    ]


def total_simulations(run_matrix: list[dict]) -> int:
    """Total number of individual window simulations across all cells."""
    return sum(cell["n_windows"] for cell in run_matrix)


def sims_per_objective_call(run_matrix: list[dict]) -> int:
    """Window requests behind ONE DE objective evaluation (one robust-scan).

    One objective call requests n_windows per cell before eligibility caps and reuse —
    `weight_samples` is consumed only by the UI weight tuner, never by the DE
    path, so multiplying it in (as this once did) overstated the DE cost by up
    to 40× on the standard profile.
    """
    return total_simulations(run_matrix)


def de_budget(maxiter: int, popsize: int, free_dims: int) -> int:
    """SciPy's default population, initialization plus generations, before polish."""
    return (maxiter + 1) * max(5, popsize * max(1, free_dims))


def projected_tune_cost(
    run_matrix: list[dict],
    *,
    maxiter: int,
    popsize: int,
    n_params: int | list[int] | tuple[int, ...] = 5,
    n_stages: int = 1,
    joint_params: int | None = None,
) -> dict:
    """Fresh-run budgets in requested windows, not predicted simulator invocations.

    n_params counts free (unequal-bound) dimensions per launched search. sims_total
    stays DE-only for single-search callers. For staged runs pass the selected
    union separately: only multiple promoted marginals trigger that search.
    Replication and anti-ratchet are upper bounds; polish is data-dependent.
    """
    per_call = sims_per_objective_call(run_matrix)
    if isinstance(n_params, (list, tuple)):
        dims = list(n_params)
    else:
        dims = [n_params] * n_stages
    evals = [de_budget(maxiter, popsize, d) for d in dims]
    sims = [per_call * e for e in evals]
    joint = (
        de_budget(maxiter, popsize, joint_params)
        if len(dims) > 1 and joint_params is not None
        else 0
    )
    standard = total_simulations(expand_run_matrix("standard", "mixed"))
    return {
        "sims_per_objective_call": per_call,
        "evals_per_stage": evals,
        "sims_per_stage": sims,
        "stages": len(dims),
        "sims_total": sum(sims),
        "baseline_sims": 2 * per_call,
        "joint_evals": joint,
        "joint_sims": joint * per_call,
        "replication_sims": (len(dims) + bool(joint)) * per_call,
        "anti_ratchet_sims": per_call if dims else 0,
        "polish_sims": None,
        "confirmation_per_arm": standard,
        "control_per_arm": standard,
    }


def staged_cost(clusters, run_matrix, scope, maxiter, popsize):
    """Budget actual free slots, with a separate worst-case joint search."""
    from .constants import _effective_bounds, _get_active_indices

    def free_dims(preset):
        active = _get_active_indices(scope, preset=preset)
        if not active:  # _tune_subset skips an empty preset, not equal bounds
            return None
        bounds = _effective_bounds(scope, preset=preset)
        return sum(bounds[i][0] != bounds[i][1] for i in active)

    dims = [d for c in clusters if (d := free_dims(c)) is not None]
    return projected_tune_cost(
        run_matrix,
        maxiter=maxiter,
        popsize=popsize,
        n_params=dims,
        joint_params=free_dims("+".join(clusters)) if len(dims) > 1 else None,
    )


def effort_caption(
    robustness: str,
    horizon: str,
    *,
    custom_horizons: list[int] | None = None,
    custom_seeds: list[int] | None = None,
    windows_override: int | None = None,
) -> str:
    """One-line description shown below the profile selectors."""
    try:
        matrix = expand_run_matrix(
            robustness,
            horizon,
            custom_horizons=custom_horizons,
            custom_seeds=custom_seeds,
            windows_override=windows_override,
        )
    except ValueError:
        return ""
    rp = ROBUSTNESS_PROFILES[robustness]
    n_cells = len(matrix)
    n_sims = total_simulations(matrix)
    n_seeds = len(set(c["seed"] for c in matrix))
    n_horizons = len(set(c["horizon_days"] for c in matrix))
    return (
        f"{_ROBUSTNESS_LABELS.get(robustness, robustness)} + "
        f"{_HORIZON_LABELS.get(horizon, horizon)}: "
        f"{n_horizons} horizons × {n_seeds} seeds = "
        f"{n_cells} cells × {matrix[0]['n_windows']} windows = "
        f"**{n_sims} requested simulations** "
        f"(weight_samples={rp['weight_samples']} — used only by the UI weight tuner)"
    )
