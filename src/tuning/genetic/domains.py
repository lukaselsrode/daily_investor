"""Typed research surface. Unmapped configuration (including realism) stays frozen."""

from dataclasses import replace
from math import ceil, floor

from backtesting.decision_overrides import overrides as overrides
from tuning import constants as tc
from util import ARCHETYPE_PARAMS
from util import CANDIDATE_SELECTION_PARAMS as CS
from util import EXIT_DECISION_PARAMS as EX

from .types import Gene

MODE = "candidate_selection.mode"
FLOOR = "candidate_selection.use_absolute_score_floor"
TRIM = "exit_decision.trim_enabled"
CONDITIONS = {
    "candidate_selection.top_percentile": (MODE, "percentile"),
    "candidate_selection.absolute_score_floor": (FLOOR, True),
    "exit_decision.trim_fraction": (TRIM, True),
    "exit_decision.trim_requires_positive_momentum": (TRIM, True),
    "exit_decision.positive_momentum_review_floor": (
        "exit_decision.positive_momentum_exit_downgrade",
        True,
    ),
    "exit_decision.strong_quality_review_floor": (
        "exit_decision.strong_quality_exit_downgrade",
        True,
    ),
}


def genes(scope):
    if scope not in ("overall_strategy", "active_sleeve_compounding"):
        raise ValueError("Unsupported search scope")
    blocked = set(tc.TUNING_PARAMS.get("frozen_parameters", []))
    if scope == "active_sleeve_compounding":
        blocked.update(tc.ACTIVE_SLEEVE_FROZEN)
    # The same freezes as the standard tuner: levels the per-type exits replace, and knobs
    # that only the simulator or only live reads, whatever the operator's list says.
    blocked.update(tc.typed_exit_level_frozen_paths())
    blocked.update(
        name
        for name, idx in tc._CONFIG_PATH_TO_PARAM_IDX.items()
        if idx in tc._NON_PROMOTABLE_SLOTS
    )
    bounds = tc._effective_bounds(scope)
    base = tc._current_params()
    space = {}
    for name, idx in tc._CONFIG_PATH_TO_PARAM_IDX.items():
        if name.startswith(
            ("contribution_timing.", "etf_allocation.", "exit_decision.opportunity_cost.")
        ):
            continue
        if name.startswith("archetype_management.") and not ARCHETYPE_PARAMS.get("enabled"):
            continue
        low, high = bounds[idx]
        leaf = name.split(".")[-1]
        if leaf in {f[0] for f in tc._ARCH_BOOL_FIELDS}:
            kind = "bool"
            default = bool(base[idx])
        elif leaf in {
            "minimum_hold_days",
            "max_buys_per_rebalance",
            "max_candidates",
        } or name.startswith("backtest."):
            kind = "int"
            default = int(base[idx])
            low, high = ceil(low), floor(high)
        else:
            kind = "float"
            default = float(base[idx])
        if low < high:
            space[name] = Gene(name, kind, default, low, high)
    space[MODE] = Gene(MODE, "choice", CS["mode"], choices=("percentile", "absolute"))
    for name, settings, default in (
        (FLOOR, CS, True),
        ("candidate_selection.allow_income_defensive_exception", CS, False),
        (TRIM, EX, True),
        ("exit_decision.trim_requires_positive_momentum", EX, False),
        ("exit_decision.positive_pnl_exit_downgrade", EX, True),
        ("exit_decision.positive_momentum_exit_downgrade", EX, True),
        ("exit_decision.strong_quality_exit_downgrade", EX, True),
    ):
        space[name] = Gene(name, "bool", bool(settings.get(name.split(".")[-1], default)))
    for name, value, low, high in (
        ("candidate_selection.absolute_score_floor", CS["absolute_score_floor"], -1.0, 1.5),
        ("exit_decision.trim_fraction", EX.get("trim_fraction", 0.33), 0.01, 1.0),
    ):
        limit = tc.TUNING_PARAMS.get("parameter_bounds", {}).get(name, {})
        low, high = max(low, limit.get("min", low)), min(high, limit.get("max", high))
        if low < high:
            space[name] = Gene(name, "float", float(value), low, high)
    for name, (parent, expected) in CONDITIONS.items():
        if name not in space:
            continue
        if parent in blocked:
            if space[parent].default != expected:
                blocked.add(name)
        else:
            space[name] = replace(space[name], when=(parent, expected))
    return {n: g for n, g in space.items() if n not in blocked}


def resolve(candidate, scope):
    from .run import _check

    space = genes(scope)
    vector = tc._current_params().copy()
    extras = {}
    for name, value in candidate.items():
        if name not in space:
            raise ValueError(f"Frozen or unknown gene: {name}")
        gene = space[name]
        _check(gene, value)
        if gene.when:
            parent, required = gene.when
            if candidate.get(parent, space[parent].default) != required:
                raise ValueError(f"Inactive parameter: {name}")
        slot = tc._CONFIG_PATH_TO_PARAM_IDX.get(name)
        if slot is None:
            extras[name] = value
        else:
            vector[slot] = value
    if vector[:4].sum() <= 0 or vector[10:16].sum() + vector[tc._REL_VOLUME_SLOT] <= 0:
        raise ValueError("Zero score or momentum weight total")
    hard = vector[tc._CONFIG_PATH_TO_PARAM_IDX["exit_decision.hard_exit_score_below"]]
    trim = EX.get("trim_score_below", vector[5] * (1 + EX.get("trim_score_delta_threshold", -0.15)))
    if not hard < vector[7] < trim <= vector[5]:
        raise ValueError("Inverted exit ladder")
    if vector[45] < CS.get("min_candidates", 1):
        raise ValueError("Candidate cap below required minimum")
    return vector, extras
