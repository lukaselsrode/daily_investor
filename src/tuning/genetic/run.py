"""Bounded ask/tell loop. Only training scores enter evolution; lock before judging."""

from __future__ import annotations

import json
import math
import random
from dataclasses import replace

from .types import Candidate, Gene


def key(c):
    return json.dumps(c, sort_keys=True, allow_nan=False, separators=(",", ":"))


def distinct(points):
    return list({key(p.candidate): p for p in points}.values())


def shortlist(points, size):
    from .evolution import select

    # Select Pareto extremes first, then crowding; never substitute the reference.
    pool = distinct(p for p in points if p.candidate)
    return select(pool, min(size, len(pool))) if pool and size else []


def restore_rng(state):
    rng = random.Random()
    rng.setstate((state[0], tuple(state[1]), state[2]))
    return rng


def _check(gene, value):
    if gene.kind == "bool":
        ok = type(value) is bool
    elif gene.kind == "choice":
        ok = any(type(value) is type(x) and x == value for x in gene.choices)
    else:
        types = (int,) if gene.kind == "int" else (float, int)
        ok = type(value) in types and math.isfinite(value) and gene.low <= value <= gene.high
    if not ok:
        raise ValueError(f"Invalid {gene.kind} value {value!r} for {gene.name}")


class Policy:
    """Pins constrain challengers only; omitting a field inherits the frozen baseline."""

    def __init__(self, space: dict[str, Gene], names: list[str], pins: Candidate):
        unknown = (set(names) | pins.keys()) - space.keys()
        if unknown or set(names) & pins.keys() or len(set(names)) != len(names):
            raise ValueError(
                f"Unknown/frozen, repeated or both pinned and searched: {unknown or names}"
            )
        self.space = space
        self.pins = dict(pins)
        for name, value in pins.items():
            _check(space[name], value)
        self.genes = {name: space[name] for name in names}
        for name in [*names, *pins]:
            condition = space[name].when
            if condition:
                parent, value = condition
                if parent not in self.genes and pins.get(parent, space[parent].default) != value:
                    raise ValueError(f"{name} inactive: search or pin {parent}={value}")
                if parent not in self.genes and name in self.genes:
                    self.genes[name] = replace(space[name], when=None)

    def effective(self, proposal):
        values = {**proposal, **self.pins}
        result = {}
        for name, value in values.items():
            gene = self.space[name]
            _check(gene, value)
            if gene.when:
                parent, required = gene.when
                if values.get(parent, self.space[parent].default) != required:
                    continue
            if value != gene.default:
                result[name] = float(value) if gene.kind == "float" else value
        return result

    def genotype(self, candidate):
        return {k: candidate.get(k, g.default) for k, g in self.genes.items()}
