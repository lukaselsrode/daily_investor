"""Opt-in training protocol. The timeline is the checkpoint; no mutable global RNG."""

from itertools import combinations
from statistics import mean

from research.v4_engine import select_local
from tuning.genetic.diagnostics import _area, _front
from tuning.genetic.ladder import REFERENCE


def jaccard(a, b):
    same = len(a & b)
    den = len(a) + len(b) - same
    return same / den if den else 1.0


def holdings(result):
    return {(s, i) for s, a, b in result["heldRuns"] for i in range(a, b)}


def skyline(ids, c):
    scores = [tuple(c[i]["fitness"]) for i in ids if c[i]["feasible"]]
    front = _front(scores)
    return [i for i in ids if c[i]["feasible"] and tuple(c[i]["fitness"]) in front], _area(
        front, REFERENCE
    )


def snapshot(run, g, phase, members, moves, decisions, sets):
    candidates = run["candidates"]
    slots = [(i, x) for i, group in enumerate(members) for x in group]
    within = []
    between = []
    for (i, x), (k, y) in combinations(slots, 2):
        (within if i == k else between).append(1 - jaccard(sets[x], sets[y]))
    distance = mean(within + between)
    residents = [x for _, x in slots]
    ordered = sorted(
        (c for c in candidates.values() if c["born"] <= g),
        key=lambda c: (c["born"], c["origin"], c["slot"]),
    )
    frontier, hv = skyline([c["id"] for c in ordered], candidates)
    archives = []
    for i in range(len(members)):
        local = [c["id"] for c in ordered if c["origin"] == i]
        local += [
            m["id"]
            for f in run["frames"]
            if f["generation"] <= g
            for m in f["moves"]
            if m["to"] == i and m["status"] == "accepted"
        ]
        local += [m["id"] for m in moves if m["to"] == i and m["status"] == "accepted"]
        archives.append(skyline(list(dict.fromkeys(local)), candidates)[0])
    patterns = len({candidates[x]["pattern"] for x in residents})
    last = run["frames"][-1] if run["frames"] else None
    summary = f"{len(set(residents))} distinct residents, {patterns} holdings patterns."
    if last:
        retained = sum(len(set(a) & set(b)) for a, b in zip(last["members"], members, strict=True))
        summary += f" {len(residents) - retained} replacements. Holdings distance {distance - last['distance']:+.3f}."
    return dict(
        generation=g,
        phase=phase,
        members=members,
        moves=moves,
        decisions=decisions,
        distance=distance,
        within=mean(within) if within else None,
        between=mean(between) if between else None,
        frontier=frontier,
        archives=archives,
        slots=len(ordered),
        calls=sum(not c["cache"] for c in ordered),
        standalone=len({c["configId"] for c in ordered}),
        hv=hv,
        summary=summary,
    )


def survival(run, members, g):
    c = run["candidates"]
    after = []
    decisions = []
    for island, group in enumerate(members):
        births = sorted(
            (x for x in c.values() if x["born"] == g and x["origin"] == island),
            key=lambda x: x["slot"],
        )
        result, detail = select_local(group + [x["id"] for x in births], c, len(group), island)
        after.append(result)
        decisions.extend(detail)
    return after, decisions
