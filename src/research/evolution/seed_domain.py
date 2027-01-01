"""Reviewed subset of the native active-sleeve domain, never a YAML-driven allow-all.

To register a field, verify both consumers and add its description here. Native
Gene supplies bounds, types, defaults and dependencies; the operator's freeze
list and the scope exclusions win. Additions start frozen, not silently tuned.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tuning.genetic.types import Gene


# simulator.select_candidates (vector and scoped decisions) vs portfolio.manager's
# live factor floors and independent entry ladder. The latter does NOT consume the
# simulator's rank/absolute gates, so they are frozen and only name recorded fields.
_SIM_ONLY = {
    "candidate_selection.max_candidates": "Recorded campaigns only: frozen since D25, no effect.",
    "candidate_selection.use_absolute_score_floor": "Recorded campaigns only: frozen since D27, live has no such floor.",
    "candidate_selection.absolute_score_floor": "Recorded campaigns only: frozen since D27, live has no such floor.",
    "candidate_selection.mode": "Recorded campaigns only: frozen since D27, live has no such mode.",
    "candidate_selection.top_percentile": "Recorded campaigns only: frozen since D26, live has no such line.",
}
# DAE soft-exit flags/floors: simulator.py and DecisionAdjustmentEngine._evaluate_soft_exit.
_REVIEWED = {
    **_SIM_ONLY,
    "candidate_selection.min_momentum_score": "Entry momentum floor; nonpositive disables the gate.",
    "candidate_selection.min_quality_score": "Entry quality floor; nonpositive disables the gate.",
    "exit_decision.positive_pnl_exit_downgrade": "Allow a gain (on quoted prices since D31) to soften an exit.",
    "exit_decision.positive_momentum_exit_downgrade": "Allow positive momentum to soften an exit.",
    "exit_decision.positive_momentum_review_floor": "Momentum needed for a positive exit signal.",
    "exit_decision.strong_quality_exit_downgrade": "Allow strong quality to soften an exit.",
    "exit_decision.strong_quality_review_floor": "Quality needed for a strong exit signal.",
    "exit_decision.thesis_intact_review_floor": "Minimum intact-thesis score for exit review; its gain is quoted since D31.",
}


def _checked(g: Gene, value):
    from tuning.genetic.run import _check

    try:
        _check(g, value)
    except (ValueError, OverflowError):
        # Native errors echo repr(value); never copy untrusted YAML into a report.
        raise ValueError(f"Invalid {g.kind} or out of bounds: {g.name}") from None
    if g.kind == "float":
        return float(value) if value else 0.0  # normalize int scalars and negative zero
    return value


def _space():
    from research.v3_records import SCOPE
    from tuning.genetic.domains import genes
    from tuning.genetic.ladder import FIELDS

    native = genes(SCOPE)
    result = {}
    for name in dict.fromkeys([*FIELDS, *_REVIEWED]):
        if name not in native or name not in _REVIEWED:
            continue
        g = native[name]
        if g.when and g.when[0] not in _REVIEWED:
            raise ValueError(f"Unregistered dependency: {name}")
        _checked(g, g.default)
        result[name] = g
    return result


def retired() -> dict:
    """Fields recorded campaigns searched that are frozen now, with today's config value.

    A record naming one is still readable: at today's value it is dropped, a move is refused."""
    from tuning import constants as tc
    from tuning.genetic.ladder import FIELDS
    from util import CANDIDATE_SELECTION_PARAMS, EXIT_DECISION_PARAMS

    frozen = tc.one_sided_frozen_paths()
    today = {
        f"{section}.{key}": value
        for section, settings in (
            ("candidate_selection", CANDIDATE_SELECTION_PARAMS),
            ("exit_decision", EXIT_DECISION_PARAMS),
        )
        for key, value in settings.items()
    }
    return {
        name: today[name]
        for name in dict.fromkeys([*FIELDS, *_REVIEWED, *tc._ONE_SIDED_SETTINGS])
        if name in frozen
    }


def split_retired(genes: dict, project=True) -> tuple[dict, list[str]]:
    """(genes without the retired fields, retired fields that differ from today's value).

    Without `project` a field that differs raises."""
    now = retired()
    from tuning.genetic.domains import CONDITIONS

    def same(name, value):
        if value is None and name in CONDITIONS:  # recorded as inactive
            parent, needed = CONDITIONS[name]
            return genes.get(parent, now.get(parent)) != needed
        return isinstance(value, bool) == isinstance(now[name], bool) and value == now[name]

    moved = [k for k, v in genes.items() if k in now and not same(k, v)]
    if moved and not project:
        raise ValueError(
            f"{moved} frozen: no effect in live, and the record differs from today's "
            f"config ({', '.join(f'{k}={now[k]}' for k in moved)})"
        )
    return {k: v for k, v in genes.items() if k not in now}, moved


def registry() -> list[dict]:
    from tuning.genetic.ladder import FIELDS

    space = _space()
    return [
        dict(
            asdict(g),
            group=name.rsplit(".", 1)[0],
            description=_REVIEWED[name],
            live=name not in _SIM_ONLY,
            sim=True,
            incumbent=g.default,
            active=not g.when or space[g.when[0]].default == g.when[1],
            evolve=name in FIELDS,
            when=list(g.when) if g.when else None,
            choices=list(g.choices),
        )
        for name, g in space.items()
    ]


class Space:
    """Compile one search policy. Full identity always includes frozen fields."""

    def __init__(self, options: dict):
        from tuning.genetic.ladder import FIELDS

        if not isinstance(options, dict):
            raise ValueError("Expected an options mapping")
        self.space = _space()
        fields = options.get("fields", {})
        if not isinstance(fields, dict):
            raise ValueError("fields must map registered names to search controls")
        unknown = fields.keys() - self.space.keys()
        if gone := sorted(unknown & retired().keys()):
            raise ValueError(f"{gone} frozen: no effect in live")
        if unknown:
            raise ValueError(f"Unknown or operator-frozen fields: {sorted(map(str, unknown))}")
        self.genes: dict[str, Gene] = {}
        self.pins = {}
        for name, g in self.space.items():
            rule = fields.get(name, "evolve" if name in FIELDS else "freeze")
            if rule == "freeze":
                self.pins[name] = g.default
            elif rule == "evolve":
                self.genes[name] = g
            elif isinstance(rule, list):
                if len(rule) != 2 or g.kind not in ("int", "float"):
                    raise ValueError(f"Expected a numeric [low, high] range for {name}")
                low, high = (_checked(g, v) for v in rule)
                if name in (
                    "candidate_selection.min_momentum_score",
                    "candidate_selection.min_quality_score",
                ):
                    low = max(low, 0.0)
                if low >= high:
                    raise ValueError(f"Invalid range for {name}; use a scalar to pin")
                start = min(high, max(low, g.default))
                self.genes[name] = replace(g, low=low, high=high, default=start)
            else:
                self.pins[name] = _checked(g, rule)

        for name, g in self.space.items():
            if not g.when or g.when[0] not in self.pins:
                continue
            parent, expected = g.when
            if self.pins[parent] != expected:
                if name in fields and fields[name] != "freeze":
                    raise ValueError(f"{name} inactive; evolve or pin {parent}={expected}")
                self.genes.pop(name, None)
            elif name in self.genes:
                self.genes[name] = replace(self.genes[name], when=None)

    def effective(self, genes: dict, *, original=False, project=False):
        """Return full, sparse, ID. Original bypasses search controls, not native validation."""
        from research.v4_base import token

        if not isinstance(genes, dict):
            raise ValueError("Expected a mapping of genes")
        genes, _ = split_retired(genes, project=False)
        if genes.keys() - self.space.keys():
            raise ValueError("Unknown or operator-frozen gene in candidate")
        full = {}
        for name, g in self.space.items():
            value = genes.get(name, g.default)
            if value is None:
                if not g.when:
                    raise ValueError(f"Invalid null for {name}")
                # Crossover/mutation may have reactivated a masked allele.
                value = g.default
            value = _checked(g, value)
            if not original:
                if name in self.pins:
                    value = self.pins[name]
                elif name in self.genes:
                    search = self.genes[name]
                    if genes.get(name) is None:
                        value = search.default
                    elif project and g.kind in ("int", "float"):
                        value = min(search.high, max(search.low, value))
                    value = _checked(search, value)
            # Both lower bounds are disabled at zero in select_candidates.
            # Historical raw inputs remain in their own source-domain record.
            if (
                name
                in (
                    "candidate_selection.min_momentum_score",
                    "candidate_selection.min_quality_score",
                )
                and value <= 0
            ):
                value = 0.0
            full[name] = value
        for name, g in self.space.items():
            if g.when and full[g.when[0]] != g.when[1]:
                full[name] = None
        sparse = {k: v for k, v in full.items() if v is not None and v != self.space[k].default}
        return full, sparse, token(full)


def domain(options: dict) -> dict[str, Gene]:
    return Space(options).genes


def canonical(genes: dict, options: dict) -> tuple[dict, dict, str]:
    return Space(options).effective(genes)
