"""Pure V4 population transitions within one run and evaluation context.

Members are ordered lists of birth IDs. Only the caller schedules exchange rounds;
no transition consults the pooled archive, evaluation cache or worker state.
"""

from math import inf
from string import ascii_uppercase

from tuning.genetic.evolution import _crowding, _ranks
from tuning.genetic.types import Point


def _local(ids, candidates):
    """V2 priorities (lower wins) for the first feasible copy of each setting."""
    representatives = {}
    duplicates = {}
    for name in ids:
        row = candidates[name]
        if row["feasible"]:
            first = representatives.setdefault(row["configId"], name)
            if first != name:
                duplicates[name] = first
    unique = list(representatives.values())
    points = [Point({}, tuple(candidates[name]["fitness"])) for name in unique]
    priority = {}
    for rank, layer in enumerate(_ranks(points, (1, 1))):
        for index, distance in _crowding(points, layer).items():
            priority[unique[index]] = (rank, -distance)
    return priority, duplicates


def select_local(ids, candidates, capacity, island):
    """Residents first, then offers. Fill only vacant slots, in proposal order."""
    if capacity < 0 or len(set(ids)) != len(ids):
        raise ValueError("Expected nonnegative capacity and distinct local birth IDs")
    priority, duplicates = _local(ids, candidates)
    # Neither extra copies nor infeasible fillers can perturb a feasible front.
    unique = sorted((name for name in ids if name in priority), key=priority.get)
    copies = sorted(duplicates, key=lambda name: priority[duplicates[name]])
    infeasible = [name for name in ids if not candidates[name]["feasible"]]
    kept = set((unique + copies + infeasible)[:capacity])
    arrivals = iter(name for name in ids[capacity:] if name in kept)
    result = [name if name in kept else next(arrivals) for name in ids[:capacity]]

    decisions = []
    last_rank = max((rank for rank, _ in priority.values()), default=-1) + 1
    for name in ids:
        representative = duplicates.get(name, name)
        rank, negative_distance = priority.get(representative, (last_rank, 0.0))
        if name in duplicates:
            reason = "duplicate setting"
        elif name not in priority:
            reason = "infeasible"
        else:
            reason = "local rank and crowding"
        decisions.append(
            dict(
                id=name,
                island=island,
                rank=rank,
                crowding=None if negative_distance == -inf else abs(negative_distance),
                kept=name in kept,
                reason=reason,
            )
        )
    return result, decisions


def migrate(members, candidates, *, count=1, topology="ring", selection="crowding"):
    """Copy from a frozen ring. Birth IDs link moves to origin and parents in the run.

    Break equal crowding by birth ID in the pilot, or by resident slot with crowdingSlot.
    """
    if count < 0 or topology not in ("ring", "disabled", "none"):
        raise ValueError("Expected nonnegative migrant count and ring or disabled topology")
    if selection not in ("crowding", "crowdingSlot"):
        raise ValueError("Unknown migrant selection policy")
    after = [list(group) for group in members]
    if not count or topology != "ring" or len(members) < 2:
        return after, [], []

    moves = []
    incoming = [[] for _ in members]
    for sender, group in enumerate(members):
        receiver = (sender + 1) % len(members)
        present = {candidates[name]["configId"] for name in members[receiver]}
        priority, _ = _local(group, candidates)
        eligible = [
            name
            for name, (rank, _) in priority.items()
            if rank == 0 and candidates[name]["configId"] not in present
        ]
        if selection == "crowding":
            eligible.sort()
        eligible.sort(key=priority.get)
        for slot in range(count):
            name = eligible[slot] if slot < len(eligible) else None
            move = {"from": sender, "to": receiver, "id": name, "status": "skipped", "out": None}
            moves.append(move)
            if name is not None:
                incoming[receiver].append(move)

    decisions = []
    for island, residents in enumerate(members):
        offers = incoming[island]
        combined = [*residents, *(move["id"] for move in offers)]
        survivors, local = select_local(combined, candidates, len(residents), island)
        after[island] = survivors
        decisions.extend(local)
        for move in offers:
            name = move["id"]
            if name in survivors:
                move["status"] = "accepted"
                move["out"] = residents[survivors.index(name)]
            else:
                move["status"] = "rejected"
    return after, moves, decisions


def _cross(group, candidates, priority, genes, rng):
    # V2 binary tournaments with replacement. If the whole island is infeasible,
    # draw tied local fillers rather than importing a parent or losing a slot.
    pool = [name for name in group if name in priority] or group

    def mate():
        return min(rng.choices(pool, k=2), key=lambda name: priority.get(name, (0, 0)))

    pair = (mate(), mate())
    inheritance = {}
    crossed = {}
    for field in genes:
        source = rng.choice(pair)
        value = candidates[source]["genes"][field]
        inheritance[field] = source if value is not None else "default"
        crossed[field] = value
    return list(dict.fromkeys(pair)), inheritance, crossed


def reproduce(members, candidates, seed, generation, arm, roles, *, batch=12):
    """Create unscored island-major births. Arm affects only operator assignment."""
    from research.v4_base import effective, policy, stream
    from research.v4_mutation import mutate, schedule

    islands = len(members)
    if not 1 <= islands <= len(ascii_uppercase) or len(roles) != islands or not all(members):
        raise ValueError("Expected one role per nonempty birth island")
    if generation < 1 or batch < 0:
        raise ValueError("Expected positive generation and nonnegative batch")
    p = policy()
    operators = schedule(seed, generation, arm, roles, batch=batch)
    if len(operators) != batch:
        raise ValueError("Operator schedule does not match birth slots")
    children = []
    per_island, extra = divmod(batch, islands)
    for island, group in enumerate(members):
        priority, _ = _local(group, candidates)
        # Match schedule(): lower island indices receive any remainder.
        width = per_island + (island < extra)
        for slot in range(width):
            number = len(group) + (generation - 1) * width + slot + 1
            name = f"{ascii_uppercase[island]}{number:02}"
            parents, inheritance, crossed = _cross(
                group,
                candidates,
                priority,
                p.genes,
                stream(seed, "mating", generation, island, slot),
            )
            operator = operators[len(children)]
            genes, changes, mutation = mutate(
                p, crossed, operator, stream(seed, "mutation", generation, island, slot)
            )
            full, _, config_id = effective(p, genes)
            children.append(
                dict(
                    id=name,
                    origin=island,
                    born=generation,
                    slot=slot,
                    parents=parents,
                    changes=changes,
                    genes=full,
                    configId=config_id,
                    operator=operator,
                    inheritance=inheritance,
                    mutation=mutation,
                    parentIsland=island,
                    role=roles[island],
                )
            )
    return children
