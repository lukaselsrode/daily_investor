"""Small-population NSGA-II with native mixed decision types. No scalarization."""

import math


def _ranks(points, directions):
    if len(directions) != 2 or any(x not in (-1, 1) for x in directions):
        raise ValueError("Directions must be +1 or -1")
    scores = [tuple(a * d for a, d in zip(p.fitness, directions, strict=True)) for p in points]
    if not all(math.isfinite(v) for row in scores for v in row):
        raise ValueError("Non-finite fitness")
    dominated = [[] for _ in scores]
    count = [0] * len(scores)
    for i, (x, y) in enumerate(scores):
        for j in range(i):
            a, b = scores[j]
            if (x, y) == (a, b):
                continue
            if x >= a and y >= b:
                win, lose = i, j
            elif x <= a and y <= b:
                win, lose = j, i
            else:
                continue
            dominated[win].append(lose)
            count[lose] += 1
    layer = [i for i, n in enumerate(count) if n == 0]
    while layer:
        yield layer
        following = []
        for i in layer:
            for j in dominated[i]:
                count[j] -= 1
                if not count[j]:
                    following.append(j)
        layer = following


def _crowding(points, layer):
    distance = dict.fromkeys(layer, 0.0)
    for axis in (0, 1):

        def value(i, axis=axis):
            return points[i].fitness[axis]

        indices = sorted(layer, key=value)
        span = value(indices[-1]) - value(indices[0])
        if not span:
            continue
        distance[indices[0]] = distance[indices[-1]] = math.inf
        for j, i in enumerate(indices[1:-1], 1):
            distance[i] += (value(indices[j + 1]) - value(indices[j - 1])) / span
    return distance


def frontier(points, directions=(1, 1)):
    return [points[i] for i in next(_ranks(points, directions), [])]


def select(points, size, directions=(1, 1)):
    if size <= 0:
        return []
    chosen = []
    for layer in _ranks(points, directions):
        distances = _crowding(points, layer)
        chosen.extend(points[i] for i in sorted(layer, key=distances.get, reverse=True))
        if len(chosen) >= size:
            break
    return chosen[:size]


def _draw(g, rng):
    if g.kind == "bool":
        return bool(rng.getrandbits(1))
    if g.kind == "choice":
        return rng.choice(g.choices)
    if g.kind == "int":
        return rng.randint(g.low, g.high)
    return rng.uniform(g.low, g.high)


def _mutate(g, x, rng):
    if g.kind == "bool":
        return not x
    if g.kind == "choice":
        return rng.choice([a for a in g.choices if a != x] or [x])
    if rng.random() < 0.25:
        return _draw(g, rng)
    y = min(g.high, max(g.low, x + rng.gauss(0, 0.15 * (g.high - g.low))))
    if g.kind == "int":
        return round(y) if round(y) != x else x + (1 if x < g.high else -1)
    return float(y)


def propose(genes, parents, size, rng, *, uniform=False):
    """The runner evaluates the incumbent once outside the proposal budget."""
    if not genes:
        return [{}] if size else []
    base = {n: g.default for n, g in genes.items()}
    flags = [n for n, g in genes.items() if g.kind == "bool"]
    names = list(genes)
    priority = {}
    if not uniform:
        for rank, layer in enumerate(_ranks(parents, (1, 1))):
            for i, d in _crowding(parents, layer).items():
                priority[i] = (rank, -d)

    def mate():
        a, b = rng.choices(range(len(parents)), k=2)
        return parents[min((a, b), key=priority.get)].candidate

    batch = []
    for idx in range(size):
        if (
            uniform
            or (not parents and idx >= max(1, size // 2))
            or (parents and (rng.random() < 0.15 or (size > 2 and idx == size - 1)))
        ):
            child = {n: _draw(g, rng) for n, g in genes.items()}
            if not uniform and not parents and idx == max(1, size // 2):
                for n in flags:
                    child[n] = not base[n]
        else:
            if parents:
                a, b = mate(), mate()
                child = {
                    n: rng.choice((a.get(n, g.default), b.get(n, g.default)))
                    for n, g in genes.items()
                }
            else:
                child = base.copy()
            count = 1 if rng.random() < 0.6 else rng.randint(2, min(5, max(2, len(names))))
            changes = rng.sample(names, min(count, len(names)))
            if not parents and idx < len(flags):
                changes[0] = flags[idx]
            for n in dict.fromkeys(changes):
                child[n] = _mutate(genes[n], child[n], rng)
        for n, g in genes.items():
            if g.when:
                parent, expected = g.when
                if child[parent] != expected:
                    child[n] = g.default
                elif not uniform and base[parent] != expected and child[n] == g.default:
                    child[n] = _mutate(g, g.default, rng)
        batch.append(child)
    return batch
