"""Retrospective training diagnostics. No simulator, selection or validation calls."""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import combinations

from .types import Candidate, Gene, Pair, Scalar


def _pair(values) -> Pair:
    x, y = values
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError("Expected a finite objective pair")
    return float(x), float(y)


def _front(points: list[Pair]) -> list[Pair]:
    # Rightmost first; for equal x only the highest y survives. Equal objective
    # pairs count once even when they come from different effective candidates.
    result: list[Pair] = []
    for x, y in sorted(points, reverse=True):
        if not result or y > result[-1][1]:
            result.append((x, y))
    return result


def _area(front: list[Pair], reference: Pair) -> float:
    # The skyline has decreasing widths and increasing heights. Only the new
    # horizontal strip above the previous rectangle contributes to the union.
    left, bottom = reference
    strips = []
    for x, y in front:
        if x > left and y > bottom:
            strips.append((x - left) * (y - bottom))
            bottom = y
    area = math.fsum(strips)
    if not math.isfinite(area):
        raise ValueError("Non-finite hypervolume")
    return area


def _active(candidate: Candidate, space: dict[str, Gene]) -> Candidate:
    values = {name: candidate.get(name, gene.default) for name, gene in space.items()}
    return {
        name: values[name]
        for name, gene in space.items()
        if not gene.when or values[gene.when[0]] == gene.when[1]
    }


def _difference(gene: Gene, a: Scalar, b: Scalar) -> float:
    if gene.kind in ("bool", "choice"):
        return float(a != b)
    return abs(float(a) - float(b)) / (gene.high - gene.low)


def _diversity(samples: list[Candidate], space: dict[str, Gene]) -> float | None:
    """Equal weight per sample pair, then per jointly active field (Gower distance)."""
    if len(samples) < 2 or not space:
        return None

    def distance(a, b):
        common = a.keys() & b.keys()
        return math.fsum(_difference(space[k], a[k], b[k]) for k in common) / len(common)

    pairs = combinations(samples, 2)
    return math.fsum(distance(a, b) for a, b in pairs) / math.comb(len(samples), 2)


def diagnostics(
    rows: Sequence[dict], space: dict[str, Gene], *, reference: Pair = (-10.0, -10.0)
) -> dict:
    """Summarize one ordered run's training rows, starting with the incumbent.

    Feasibility and progress use unique non-incumbent trials. Diversity and
    uniqueness describe the rows actually supplied, not unrecorded proposals.
    Only feasible penalized fitness enters the maximizing archive.
    """
    from .run import Policy, key

    if not rows or rows[0]["candidate"] != {}:
        raise ValueError("First training row must be the incumbent")
    reference = _pair(reference)
    policy = Policy(space, list(space), {})
    seen: dict[str, Pair | None] = {}
    samples: list[Candidate] = []
    generations: dict[int, list[Candidate]] = {}
    front: list[Pair] = []
    convergence = []
    incumbent_hypervolume = 0.0
    feasible = failed = 0
    for i, row in enumerate(rows):
        if row.get("phase", "training") != "training" or "verdict" in row:
            raise ValueError("Expected training rows only")
        if type(row["feasible"]) is not bool or (row["feasible"] and row.get("failed")):
            raise ValueError("Invalid training feasibility flag")
        candidate = policy.effective(row["candidate"])
        if i:
            sample = _active(candidate, space)
            samples.append(sample)
            generation = row.get("generation")
            if generation is not None:
                generations.setdefault(generation, []).append(sample)

        token = key(candidate)
        fitness = _pair(row["fitness"]) if row["feasible"] else None
        if token in seen:
            if seen[token] != fitness:
                raise ValueError("Conflicting results for the same effective candidate")
            continue
        seen[token] = fitness
        if fitness is not None:
            front = _front([*front, fitness])
        area = _area(front, reference)
        if not i:
            incumbent_hypervolume = area
        else:
            feasible += int(fitness is not None)
            failed += int(row.get("failed", False))
        convergence.append(
            dict(
                unique_trials=len(seen) - 1,
                feasible_trials=feasible,
                pareto_size=len(front),
                hypervolume=area,
                hypervolume_delta=area - incumbent_hypervolume,
            )
        )

    last = max(generations, default=None)
    batch = generations[last] if last is not None else []
    unique = len(seen) - 1
    return dict(
        **convergence[-1],
        reference=list(reference),
        incumbent_hypervolume=incumbent_hypervolume,
        convergence=convergence,
        trial_rows=len(samples),
        effective_uniqueness=unique / len(samples) if samples else None,
        feasible_rate=feasible / unique if unique else None,
        failed_trials=failed,
        diversity=_diversity(samples, space),
        last_generation=last,
        last_generation_size=len(batch),
        last_generation_diversity=_diversity(batch, space),
    )
