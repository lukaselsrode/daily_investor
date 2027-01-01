"""Bounded two-arm SciPy differential evolution comparator, not the promotion CLI."""

from math import ceil

from scipy.optimize import differential_evolution


def _decode(g, x):
    if g.kind == "choice":
        return g.choices[round(x)]
    if g.kind == "bool":
        return bool(round(x))
    return round(x) if g.kind == "int" else float(x)


def run_de(genes, evaluate, *, seed, budget, population, spent=None):
    if budget < 1 or not genes:
        return
    bounds = [
        (0, len(g.choices) - 1) if g.kind == "choice" else (g.low, g.high) for g in genes.values()
    ]
    # Same starting population across arms as _run_single. Split novel calls;
    # allow the second arm to spend unused duplicate allowance.
    used = 0
    popsize = max(1, population // len(bounds))

    class Limit(Exception):
        pass

    def objective(values):
        nonlocal used
        if (spent() if spent is not None else used) >= limit:
            raise Limit
        c = {n: _decode(g, x) for (n, g), x in zip(genes.items(), values, strict=True)}
        result = evaluate(c)
        used += 1
        return 10.0 if result is None else -result[axis]

    for axis, limit in enumerate((ceil(budget / 2), budget)):  # noqa: B007 - captured by objective
        try:
            differential_evolution(
                objective,
                bounds,
                seed=seed,
                popsize=popsize,
                maxiter=2 + ceil(2 * budget / max(5, popsize * len(bounds))),
                tol=0.02,
                polish=False,
                workers=1,
            )
        except Limit:
            continue
