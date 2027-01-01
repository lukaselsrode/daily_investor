"""Pure V5 birth transitions. Survival and ring exchange stay in the V4 scheduler path.

All streams are indexed by seed and generation, never by arm or completion order.
A role controls the mutation kernel, not the pool of eligible parents. Only Mixed
slots share the weighted schedule; specialists explicitly override the weights.
"""

from math import floor, isfinite
from string import ascii_uppercase

_SPECIALISTS = {"Refine": "small", "Combine": "joint", "Explore": "large"}
_ROLES = (*_SPECIALISTS, "Standard", "Mixed")


def roles(options: dict, arm: str, seed: int) -> list[str]:
    """Resolve title-case roles, retaining the matched V4 specialist rotations."""
    from research.v4_base import SEEDS, stream
    from research.v4_mutation import roles_for

    n = options.get("islands")
    if type(n) is not int or not 1 <= n <= len(ascii_uppercase):
        raise ValueError("Expected 1 to 26 islands")
    if arm not in tuple("ABCDEFGH") or type(seed) is not int:
        raise ValueError("Expected an arm A-H and an integer seed")
    if arm in ("A", "B") and n != 1:
        raise ValueError("Single-population controls A/B require one island")
    custom = options.get("roles", [])
    if not isinstance(custom, list) or (custom and len(custom) != n):
        raise ValueError("Provide one role per island or an empty list for arm defaults")
    if custom:
        if any(not isinstance(r, str) or r.title() not in _ROLES for r in custom):
            raise ValueError(f"Unknown island role; choose from {', '.join(_ROLES)}")
        return [r.title() for r in custom]
    if arm not in ("G", "H"):
        return [roles_for(arm, seed)[0].title()] * n
    if seed in SEEDS:
        ring = [r.title() for r in roles_for(arm, seed)]
    else:
        ring = list(_SPECIALISTS)
        stream(seed, "specialists").shuffle(ring)
    return [ring[i % len(ring)] for i in range(n)]


def validate(options: dict) -> None:
    """Check the resolved design before any evaluation or worker setup."""
    from . import seeding

    for key in ("arms", "seeds"):
        values = options.get(key)
        if not isinstance(values, list) or not values:
            raise ValueError(f"Expected a nonempty list of {key}")
    for arm in options["arms"]:
        roles(options, arm, options["seeds"][0])
    if any(type(s) is not int for s in options["seeds"]):
        raise ValueError("Expected integer seeds")
    if options.get("selection") not in ("crowding", "crowdingSlot"):
        raise ValueError("Unknown migrant selection: choose crowding or crowdingSlot")
    if options.get("cross_mode") not in ("uniform", "block"):
        raise ValueError("cross_mode must be uniform or block")
    for key in ("capacity", "batch", "rounds", "integer", "tournament", "interval"):
        if type(options.get(key)) is not int or options[key] < 1:
            raise ValueError(f"Expected a positive integer for {key}")
    for key in ("isolation", "migrants"):
        if type(options.get(key)) is not int or options[key] < 0:
            raise ValueError(f"Expected a nonnegative integer for {key}")
    if options["migrants"] > options["capacity"]:
        raise ValueError("Migrants cannot exceed island capacity")
    for key in ("mutation", "boolean", "crossover", "immigrants"):
        if type(options.get(key)) not in (int, float) or not 0 <= options[key] <= 1:
            raise ValueError(f"Expected a probability in [0,1] for {key}")
    weights = options.get("weights")
    if not isinstance(weights, list) or len(weights) != 3:
        raise ValueError("Expected three mutation weights: small, joint, large")
    for x in [*weights, options.get("magnitude")]:
        if type(x) not in (int, float) or not isfinite(x) or x < 0:
            raise ValueError("Mutation weights and magnitude must be finite and nonnegative")
    if not any(weights):
        raise ValueError("At least one mutation weight must be positive")
    if not seeding.domain(options):
        raise ValueError("No evolvable fields; unfreeze at least one parameter")


def _mixed(seed, generation, count, weights):
    """Stratified weighted counts (rounding error < 1 slot) in seeded order."""
    from research.v4_base import stream
    from research.v4_mutation import schedule

    if len(set(weights)) == 1:
        return schedule(seed, generation, "B", ["mixed"], batch=count)
    rng = stream(seed, "mutationSchedule", generation)
    small, joint, large = (w / max(weights) for w in weights)
    total = small + joint + large
    offset = rng.random()
    a = floor(count * small / total + offset)
    b = floor(count * (small + joint) / total + offset)
    events = ["small"] * a + ["joint"] * (b - a) + ["large"] * (count - b)
    rng.shuffle(events)
    return events


def _schedule(seed, generation, roles, options):
    from research.v4_base import stream

    batch = options["batch"]
    width, extra = divmod(batch, len(roles))
    slots = [(i, slot) for i in range(len(roles)) for slot in range(width + (i < extra))]
    # A seeded fractional carry avoids rounding small immigrant shares to zero
    # forever. The exact slot set is recoverable without replaying earlier rounds.
    share = batch * options["immigrants"]
    offset = stream(seed, "immigrantRounding").random()
    count = floor(generation * share + offset) - floor((generation - 1) * share + offset)
    immigrants = set(stream(seed, "immigrants", generation).sample(slots, count))
    events = {}
    for i, slot in slots:
        if (i, slot) in immigrants:
            op = "immigrant"
        elif stream(seed, "mutateGate", generation, i, slot).random() >= options["mutation"]:
            op = "none"
        else:
            op = _SPECIALISTS.get(roles[i], roles[i].lower())
        events[i, slot] = op
    mixed = iter(_mixed(seed, generation, list(events.values()).count("mixed"), options["weights"]))
    for (i, slot), op in events.items():
        yield i, slot, width + (i < extra), next(mixed) if op == "mixed" else op


def _blocks(domain):
    """Keep switches and dependents together, using the owning YAML section."""
    blocks = {}
    for name, gene in domain.items():
        owner = gene.when[0] if gene.when else name
        blocks.setdefault(owner.rpartition(".")[0], []).append(name)
    return blocks


def _cross(pool, priority, candidates, domain, blocks, options, rng, mode):
    def mate():
        draws = rng.choices(pool, k=options["tournament"])
        return min(draws, key=lambda name: priority.get(name, (0, 0)))

    parents = [mate()]
    if mode != "none":
        parents.append(mate())
    if mode == "block":
        sources = {}
        for names in blocks.values():
            sources.update(dict.fromkeys(names, rng.choice(parents)))
    else:
        sources = {k: rng.choice(parents) for k in domain}
    crossed = {k: candidates[source]["genes"][k] for k, source in sources.items()}
    inheritance = {
        k: source if crossed[k] is not None else "default" for k, source in sources.items()
    }
    return list(dict.fromkeys(parents)), inheritance, crossed


def _targets(domain, blocks, before, op, rng):
    from research.v4_mutation import _targets as v4_targets

    if op in ("none", "immigrant"):
        return [], None
    if op == "standard":
        # V2 single vs multi-field proposal, including masked attempts.
        n = 1 if rng.random() < 0.6 else rng.randint(2, min(5, max(2, len(domain))))
        return rng.sample(list(domain), min(n, len(domain))), None
    if op in ("joint", "large") and rng.random() < 0.25:
        # Occasionally target a whole active logical block of the intended size.
        groups = {b: [k for k in names if before[k] is not None] for b, names in blocks.items()}
        eligible = [
            b
            for b, names in groups.items()
            if (2 <= len(names) <= 3 if op == "joint" else len(names) >= 4)
        ]
        if eligible:
            block = rng.choice(eligible)
            return groups[block], block
    return v4_targets(domain, before, op, rng), None


def _move(g, start, op, options, rng):
    from tuning.genetic.evolution import _draw, _mutate

    if g.kind == "bool":
        return not start if rng.random() < options["boolean"] else start
    if g.kind == "choice":
        return _mutate(g, start, rng)
    span = g.high - g.low
    if op == "large" or (op == "standard" and rng.random() < 0.25):
        # Broad moves resample the domain, not an extrapolated local step.
        value = _draw(g, rng)
        return value if value != start else (g.high if start == g.low else g.low)
    if g.kind == "int":
        ticks = max(1, round(rng.uniform(0.01, 0.2) * span)) if op == "joint" else 1
        step = ticks * options["integer"]
    else:
        # At magnitude .1 retain V4's 1-5% small and 1-20% joint steps.
        scale = (
            abs(rng.gauss(0, 1.5))
            if op == "standard"
            else rng.uniform(0.1, 0.5 if op == "small" else 2)
        )
        step = span * options["magnitude"] * scale
    step *= rng.choice((-1, 1))
    if not g.low <= start + step <= g.high:
        step = -step
    return min(g.high, max(g.low, start + step))


def _mutate(domain, blocks, crossed, op, options, rng):
    from .seeding import canonical

    before, _, cid = canonical(crossed, options)
    # A latent inherited allele can be reactivated within this same event.
    baseline = {k: g.default if crossed[k] is None else crossed[k] for k, g in domain.items()}
    attempted, block = _targets(domain, blocks, before, op, rng)
    proposed = {k: _move(domain[k], baseline[k], op, options, rng) for k in attempted}
    if op == "standard":
        # As in V2, explore the dependent when its non-default switch is on.
        for k, g in domain.items():
            if g.when and k not in proposed and baseline[k] == g.default:
                switch, expected = g.when
                if (
                    domain[switch].default != expected
                    and proposed.get(switch, baseline[switch]) == expected
                ):
                    attempted.append(k)
                    proposed[k] = _move(g, baseline[k], op, options, rng)
    after = before
    if attempted:
        after, _, cid = canonical(baseline | proposed, options)
    changes = [k for k in before if before[k] != after[k]]
    active = [k for k in changes if k in domain and after[k] is not None]
    edits = sum(after[k] != baseline[k] for k in active)
    deactivated = [k for k in changes if after[k] is None]
    trace = dict(
        intended=op,
        realized=("none", "small", "joint", "joint", "large")[min(edits, 4)],
        before=before,
        block=block,
        attempted=attempted,
        proposed=proposed,
        attemptedSteps={
            k: proposed[k] - baseline[k] for k in attempted if domain[k].kind in ("float", "int")
        },
        effective=changes,
        steps={k: after[k] - baseline[k] for k in active if domain[k].kind in ("float", "int")},
        booleans={
            k: {"from": baseline[k], "to": after[k]} for k in active if domain[k].kind == "bool"
        },
        activated=[k for k in changes if before[k] is None],
        deactivated=deactivated,
        repairs=[
            k
            for k in before
            if (k in crossed and crossed[k] != before[k])
            or k in deactivated
            or (k in proposed and proposed[k] != after[k])
        ],
        noOp=not changes,
    )
    return after, cid, trace


def reproduce(members, candidates, seed, generation, arm, roles, options) -> list[dict]:
    """Build one unscored, island-major V4-compatible batch without mutating inputs."""
    from research.v4_base import stream
    from research.v4_engine import _local
    from tuning.genetic.evolution import _draw

    from . import seeding

    if (
        type(generation) is not int
        or generation < 1
        or type(seed) is not int
        or arm not in tuple("ABCDEFGH")
    ):
        raise ValueError("Expected positive generation, integer seed and arm A-H")
    if (
        len(members) != options["islands"]
        or len(roles) != len(members)
        or any(r not in _ROLES for r in roles)
    ):
        raise ValueError("Expected one resolved role per island")
    domain = seeding.domain(options)
    blocks = _blocks(domain)
    pools = []
    for group in members:
        if (
            len(group) != options["capacity"]
            or len(set(group)) != len(group)
            or any(name not in candidates for name in group)
        ):
            raise ValueError("Expected a full island with distinct known resident IDs")
        priority, _ = _local(group, candidates)
        # Feasible unique representatives only; tied local fillers if all failed.
        pools.append(([name for name in group if name in priority] or group, priority))
    births = []
    for island, slot, width, op in _schedule(seed, generation, roles, options):
        number = options["capacity"] + (generation - 1) * width + slot + 1
        name = f"{ascii_uppercase[island]}{number:02}"
        if name in candidates:
            raise ValueError(f"Duplicate birth ID: {name}")
        if op == "immigrant":
            rng = stream(seed, "immigrant", generation, island, slot)
            crossed = {k: _draw(g, rng) for k, g in domain.items()}
            parents, inheritance, mode = [], {}, "none"
        else:
            gate = stream(seed, "crossoverGate", generation, island, slot)
            mode = options["cross_mode"] if gate.random() < options["crossover"] else "none"
            parents, inheritance, crossed = _cross(
                *pools[island],
                candidates,
                domain,
                blocks,
                options,
                stream(seed, "mating", generation, island, slot),
                mode,
            )
        full, cid, trace = _mutate(
            domain, blocks, crossed, op, options, stream(seed, "mutation", generation, island, slot)
        )
        births.append(
            dict(
                id=name,
                origin=island,
                born=generation,
                slot=slot,
                parents=parents,
                parentIsland=island if parents else None,
                role=roles[island],
                operator=op,
                crossover=mode,
                inheritance=inheritance,
                mutation=trace,
                changes=trace["effective"],
                genes=full,
                configId=cid,
                status="queued",
                mask={k: v is not None for k, v in full.items()},
            )
        )
    return births
