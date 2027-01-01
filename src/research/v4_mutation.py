"""V4's frozen, score-independent mutation schedules and per-event audit.

One event per child. Mixed arms use equal counts of small, joint and large
moves (1/3 each); specialists only reroute those same events. No retries for
no-ops. The caller owns crossover and any subsequent behavior comparisons.
"""

from research.v4_base import effective, stream
from tuning.genetic.evolution import _draw, _mutate

_SPECIALTIES = {"refine": "small", "combine": "joint", "explore": "large"}
_SCALES = tuple(_SPECIALTIES.values())
# Two forward and two reversed rings. Incumbent homes 0,1,2,0 see R,E,C,E.
_ROLES = {
    42: ("refine", "combine", "explore"),
    7: ("combine", "explore", "refine"),
    21: ("refine", "explore", "combine"),
    99: ("explore", "combine", "refine"),
}


def roles_for(arm, seed):
    if arm in ("G", "H"):
        return list(_ROLES[seed])
    if arm not in ("A", "B", "C", "D", "E", "F"):
        raise ValueError(f"Unknown arm: {arm}")
    role = "standard" if arm in ("A", "C", "E") else "mixed"
    return [role] * (1 if arm in ("A", "B") else 3)


def schedule(seed, generation, arm, roles, batch=12):
    """Flat island-major slots. Extra capacity goes to lower island indices."""
    if batch < 0 or list(roles) != roles_for(arm, seed):
        raise ValueError("Invalid mutation batch or role assignment")
    if roles[0] == "standard":
        return ["standard"] * batch
    rng = stream(seed, "mutationSchedule", generation)
    count, remainder = divmod(batch, len(_SCALES))
    events = list(_SCALES) * count + rng.sample(_SCALES, remainder)
    rng.shuffle(events)
    if roles[0] == "mixed":
        return events

    # Reserve every possible specialist match before filling overflow slots
    # in seeded event order. At pilot capacity there is no overflow.
    slots = [
        _SPECIALTIES[role] for i, role in enumerate(roles) for _ in range(count + (i < remainder))
    ]
    unfilled = []
    for i, scale in enumerate(slots):
        if scale in events:
            events.remove(scale)
        else:
            unfilled.append(i)
    for i, scale in zip(unfilled, events, strict=True):
        slots[i] = scale
    return slots


def _standard(genes, values, rng):
    """Post-crossover branch of V2 evolution.propose, including its extra draws."""
    names = list(genes)
    count = 1 if rng.random() < 0.6 else rng.randint(2, min(5, max(2, len(names))))
    attempted = rng.sample(names, min(count, len(names)))
    for name in attempted:
        values[name] = _mutate(genes[name], values[name], rng)
    for name, g in genes.items():
        if g.when:
            parent, expected = g.when
            # Inactive values are masked by effective(), not silently lost
            # here: retain their attempted values for the audit.
            if (
                values[parent] == expected
                and genes[parent].default != expected
                and values[name] == g.default
            ):
                values[name] = _mutate(g, g.default, rng)
                attempted.append(name)
    return attempted


def _targets(genes, before, operator, rng):
    active = [k for k in genes if before[k] is not None]
    if operator == "small":
        return rng.sample(active, min(1, len(active)))
    if operator == "joint":
        size = rng.randint(2, 3)
        # Half of eligible joint moves force an activation and a real edit
        # of the newly available parameter. Otherwise sample across domains.
        pairs = [(g.when[0], k) for k, g in genes.items() if g.when and before[k] is None]
        if pairs and rng.random() < 0.5:
            switch, dependent = rng.choice(pairs)
            active.remove(switch)
            return [switch, dependent, *rng.sample(active, min(size - 2, len(active)))]
    elif operator == "large":
        size = rng.randint(4, max(4, len(active)))
    else:
        raise ValueError(f"Unknown mutation operator: {operator}")
    # Never spend a targeted edit on a dependent being switched off.
    selected = []
    for name in rng.sample(active, len(active)):
        if any(genes[k].when and genes[k].when[0] == name for k in selected):
            continue
        if genes[name].when and genes[name].when[0] in selected:
            continue
        selected.append(name)
        if len(selected) == size:
            break
    return selected


def _move(g, start, operator, rng):
    if g.kind in ("bool", "choice"):
        return _mutate(g, start, rng)
    if operator == "large":
        value = _draw(g, rng)
        if value != start:
            return value
        return g.high if start == g.low else g.low
    # Small: one integer tick or up to 5% of the domain. Joint: up to 20%.
    fraction = 0.05 if operator == "small" else 0.2
    step = rng.uniform(0.01, fraction) * (g.high - g.low)
    if g.kind == "int":
        step = 1 if operator == "small" else max(1, round(step))
    step *= rng.choice((-1, 1))
    if not g.low <= start + step <= g.high:
        step = -step
    return start + step


def mutate(policy, crossed, operator, rng):
    """Return masked genes, ordered crossover-relative diff and JSON audit.

    Realized scale counts actual value edits, not automatic mask transitions.
    For newly active settings, measure from the inherited allele (V2 default
    if absent). An inactive, unedited allele never enters the final identity.
    """
    before, _, _ = effective(policy, crossed)
    genes = policy.genes
    # Use identical V2 crossover inputs for both mutation arms. An inherited
    # value masked at crossover may become active during this same event.
    baseline = {k: g.default if crossed.get(k) is None else crossed[k] for k, g in genes.items()}
    baseline.update(policy.pins)
    values = baseline.copy()
    if operator == "standard":
        attempted = _standard(genes, values, rng)
    else:
        attempted = _targets(genes, before, operator, rng)
        for k in attempted:
            values[k] = _move(genes[k], baseline[k], operator, rng)

    after, _, _ = effective(policy, values)
    changes = [k for k in before if before[k] != after[k]]
    activated = [k for k in changes if before[k] is None]
    deactivated = [k for k in changes if after[k] is None]
    steps = {}
    booleans = {}
    edits = 0
    for k in changes:
        if after[k] is None:
            continue
        g = policy.space[k]
        start = baseline[k]
        edits += start != after[k]
        if g.kind in ("float", "int"):
            steps[k] = after[k] - start
        elif g.kind == "bool":
            booleans[k] = {"from": start, "to": after[k]}
    realized = ("none", "small", "joint", "joint", "large")[min(edits, 4)]
    trace = {
        "intended": operator,
        "realized": realized,
        "before": before,
        "attempted": attempted,
        "proposed": {k: values[k] for k in attempted},
        "attemptedSteps": {
            k: values[k] - baseline[k] for k in attempted if genes[k].kind in ("float", "int")
        },
        "effective": changes,
        "steps": steps,
        "booleans": booleans,
        "activated": activated,
        "deactivated": deactivated,
        "repairs": [
            k
            for k in before
            if crossed.get(k) != before[k]
            or k in deactivated
            or (k in attempted and values[k] != after[k])
        ],
        "noOp": not changes,
    }
    return after, changes, trace
