"""Score-blind founding populations, domain identity and counter-based random streams."""

import hashlib
import random
from dataclasses import asdict

from research.v3_records import SCOPE
from tuning.constants import one_sided_frozen_paths
from tuning.genetic.domains import genes
from tuning.genetic.ladder import FIELDS
from tuning.genetic.run import Policy, key

SEEDS = (42, 7, 21, 99)
VERSION = "founders-v4.1"


def token(data):
    return hashlib.sha256(key(data).encode()).hexdigest()


def stream(seed, *parts):
    return random.Random(int(token([VERSION, seed, *parts]), 16))


def policy():
    frozen = one_sided_frozen_paths()
    return Policy(genes(SCOPE), [f for f in FIELDS if f not in frozen], {})


def effective(p, genes):
    names = [*p.genes, *p.pins]
    if set(genes) - set(names):
        raise ValueError("outside study")
    sparse = p.effective({k: x for k, x in genes.items() if x is not None})
    full = {k: sparse.get(k, p.space[k].default) for k in names}
    for k in names:
        cond = p.space[k].when
        if cond and full.get(cond[0], p.space[cond[0]].default) != cond[1]:
            full[k] = None
    return full, sparse, token(sparse)


def _strata(g, n, r):
    if g.kind in ("bool", "choice"):
        opts = [True, False] if g.kind == "bool" else list(g.choices)
        result = [opts[i % len(opts)] for i in range(n)]
    else:
        unit = [(i + r.random()) / n for i in range(n)]
        if g.kind == "int":
            result = [int(g.low + int(x * (g.high - g.low + 1))) for x in unit]
        else:
            result = [float(g.low + x * (g.high - g.low)) for x in unit]
    r.shuffle(result)
    return result


def _broad(p, r):
    samples = [dict(p.pins) for _ in range(18)]
    for name, g in sorted(p.genes.items(), key=lambda pair: bool(pair[1].when)):
        active = [
            s
            for s in samples
            if not g.when or s.get(g.when[0], p.space[g.when[0]].default) == g.when[1]
        ]
        for s, x in zip(active, _strata(g, len(active), r), strict=True):
            s[name] = x
    return samples


def _near(p, base, r, first):
    active = [k for k in p.genes if base[k] is not None]
    if not active:
        raise ValueError("no active tunables")
    switches = [k for k in active if p.genes[k].kind == "bool"]
    keys = (
        [r.choice(switches)]
        if switches and first
        else r.sample(active, r.randint(1, min(2, len(active))))
    )
    change = {}
    for k in keys:
        g = p.genes[k]
        x = base[k]
        if g.kind == "bool":
            y = not x
        elif g.kind == "choice":
            y = r.choice([a for a in g.choices if a != x] or [x])
        else:
            amount = r.uniform(0.01, 0.06) * (g.high - g.low)
            if g.kind == "int":
                amount = max(1, round(amount))
            y = max(g.low, min(g.high, x + r.choice([-1, 1]) * amount))
        change[k] = y
    return change


def founders(seed, p=None, *, cap=256):
    p = p or policy()
    base, sparse, identity = effective(p, {})
    home = SEEDS.index(seed) % 3 if seed in SEEDS else seed % 3
    seen = set()
    small = []
    redraws = 0
    if not sparse:
        small.append(("incumbent", base, identity))
        seen.add(identity)
    near = stream(seed, "near")
    broad = stream(seed, "broad")
    shuffle = stream(seed, "partition")
    while len(small) < 6:
        row, _, cid = effective(p, _near(p, base, near, len(small) <= int(not sparse)))
        if cid in seen:
            redraws += 1
            if redraws >= cap:
                raise ValueError("nearby space exhausted")
            continue
        small.append(("nearby", row, cid))
        seen.add(cid)
    for _ in range(cap):
        wide = [("broad", row, cid) for row, _, cid in (effective(p, s) for s in _broad(p, broad))]
        if len(seen | {c for _, _, c in wide}) == 24:
            break
        redraws += 1
    else:
        raise ValueError("stratified space exhausted")
    head = small.pop(0)
    shuffle.shuffle(small)
    small.insert(home * 2, head)
    shuffle.shuffle(wide)
    records = []
    for island in range(3):
        group = small[2 * island : 2 * island + 2] + wide[island * 6 : island * 6 + 6]
        shuffle.shuffle(group)
        for slot, (source, row, cid) in enumerate(group):
            records.append(
                dict(
                    key=f"{seed}:{len(records) + 1:02}",
                    source=source,
                    island=island,
                    slot=slot,
                    genes=row,
                    mask={k: x is not None for k, x in row.items()},
                    configId=cid,
                    diff={k: x for k, x in row.items() if x != base[k]},
                    activated=[k for k, x in row.items() if x is not None and base[k] is None],
                    manifest=f"founders-{seed}.json",
                )
            )
    return dict(
        generator=VERSION,
        seed=seed,
        streams="MT19937 seeded with integer SHA256(canonical JSON [version,seed,purpose,...]); near, broad, partition",
        incumbent=base,
        incumbentId=identity,
        domain={k: asdict(g) for k, g in p.genes.items()},
        pins=p.pins,
        redraws=redraws,
        founders=records,
    )
