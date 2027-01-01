"""Score-blind composition and placement for generation zero."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from fractions import Fraction

_SOURCES = ("incumbent", "manual", "archive", "variant", "random", "broad")


def allocation_preset(name, slots, manual=0, archive=0, incumbent=True):
    """Editable counts. Historical membership is chosen upstream, never ranked here."""
    free = slots - manual - archive
    if free < 0:
        raise ValueError(
            "Selected founders exceed capacity; enlarge the population or remove selections"
        )
    if name == "cold":
        if manual or archive:
            raise ValueError("Cold start cannot discard selected founders")
        return {"broad": slots}
    if name in ("survivor", "pareto") and not archive:
        raise ValueError(f"Select archived {name} founders first")
    if name == "manual" and not (manual or archive):
        raise ValueError("Select YAML or archive founders for a manual tournament")
    if name not in ("incumbent", "manual", "survivor", "pareto", "hybrid", "custom"):
        raise ValueError(f"Unknown population preset: {name}")
    include = int(bool(incumbent and free and name in ("incumbent", "hybrid", "custom")))
    free -= include
    parents = manual + archive + include
    variants = 0
    if parents and name not in ("survivor", "pareto"):
        variants = free if name == "manual" else min(free, max(1, slots // 5))
    exploration = free - variants
    random = 0
    if name in ("survivor", "pareto"):
        random = exploration
    elif name == "hybrid":
        random = exploration // 2
    return dict(
        incumbent=include,
        manual=manual,
        archive=archive,
        variant=variants,
        random=random,
        broad=exploration - random,
    )


def counts(options, slots, manual, archive, incumbent):
    """Reserve exact counts first, then apportion remaining seats by largest remainder.

    Explicit selections are mandatory even when omitted from the mix. An omitted
    broad count absorbs any remainder. Ties break in fixed source order, not JSON order.
    """
    allocation = options.get("allocation", {})
    if allocation == {}:
        allocation = {"manual": "manual", "continuity": "hybrid", "experimental": "hybrid"}.get(
            options.get("preset"), "incumbent"
        )
    if isinstance(allocation, str):
        allocation = allocation_preset(allocation, slots, manual, archive, incumbent)
    if not isinstance(allocation, dict) or allocation.keys() - set(_SOURCES):
        raise ValueError(f"Expected allocation counts or percentages for {_SOURCES}")
    mix = {"manual": manual, "archive": archive, **allocation}
    result = dict.fromkeys(_SOURCES, 0)
    percentages = {}
    for source, value in mix.items():
        if type(value) is int and value >= 0:
            result[source] = value
        elif isinstance(value, str) and re.fullmatch(r"\d+(?:\.\d+)?%", value):
            percentages[source] = Fraction(value[:-1])
        else:
            raise ValueError(f"Invalid {source} allocation: use a count or percentage")
    left = slots - sum(result.values())
    remaining = 100 - sum(percentages.values())
    if left < 0 or remaining < 0:
        raise ValueError("Founder allocation exceeds capacity or 100%")
    if left and remaining:
        if "broad" in mix:
            raise ValueError("Incomplete allocation: fill remaining seats or omit broad")
        percentages["broad"] = remaining
    quotas = {k: left * Fraction(percentages[k], 100) for k in _SOURCES if k in percentages}
    for k, q in quotas.items():
        result[k] = int(q)
    order = sorted(quotas, key=lambda k: quotas[k] - result[k], reverse=True)
    for k in order[: slots - sum(result.values())]:
        result[k] += 1
    if result["manual"] != manual or result["archive"] != archive:
        raise ValueError(
            f"Allocation must retain all selected founders: manual={manual}, archive={archive}"
        )
    if result["incumbent"] > 1:
        raise ValueError("Use at most one incumbent; allocate nearby variants instead")
    if result["variant"] and not (manual or archive or result["incumbent"]):
        raise ValueError("Variants require an original incumbent, manual or archived founder")
    return result


def assign(rows, options, seed):
    from research.v4_base import stream

    mode = options.get("assignment", "balanced")
    if mode not in ("manual", "balanced", "random", "source", "lineage"):
        raise ValueError(f"Unknown assignment: {mode}")
    placements = options.get("placements", {})
    if not isinstance(placements, dict) or not all(isinstance(k, str) for k in placements):
        raise ValueError("placements must map founder names to island indices")
    if placements and mode != "manual":
        raise ValueError("Select manual assignment to use placements")
    capacity = options["capacity"]
    islands = [[] for _ in range(options["islands"])]
    rng = stream(seed, "v5-placement", mode)
    pending = list(rows)
    for name, island in sorted(placements.items()):
        if type(island) is not int or not 0 <= island < len(islands):
            raise ValueError(f"Invalid island for {name}")
        matches = [r for r in pending if name in (r["name"], r["key"], r["sourceUid"])]
        if len(matches) != 1:
            raise ValueError(f"Unknown or ambiguous founder {name}; use a unique founder key")
        if len(islands[island]) >= capacity:
            raise ValueError(f"Manual placements exceed capacity of island {island}")
        islands[island].append(matches[0])
        pending.remove(matches[0])
    rng.shuffle(pending)
    if mode == "random":
        for i, row in enumerate(pending):
            islands[i // capacity].append(row)
    elif mode in ("lineage", "source"):
        groups = defaultdict(list)
        for row in pending:
            group = tuple(row["lineage"]) if mode == "lineage" else row["source"]
            groups[group].append(row)
        for group in sorted(groups.values(), key=len, reverse=True):
            # Pack a family together if possible; spill only beyond free capacity.
            while group:
                target = min(islands, key=len)
                n = min(len(group), capacity - len(target))
                target.extend(group[:n])
                del group[:n]
    else:
        pending.sort(key=lambda row: row["source"])
        by_source = [Counter(r["source"] for r in group) for group in islands]
        for row in pending:
            candidates = [i for i, group in enumerate(islands) if len(group) < capacity]
            rng.shuffle(candidates)
            source = row["source"]
            i = min(candidates, key=lambda i: (by_source[i][source], len(islands[i])))
            by_source[i][source] += 1
            islands[i].append(row)
    return [
        row | dict(island=i, slot=j)
        for i, group in enumerate(islands)
        for j, row in enumerate(group)
    ]
