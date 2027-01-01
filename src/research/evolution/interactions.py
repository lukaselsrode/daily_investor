"""Retrospective contrasts on two full, masked genomes. No simulator or archive writes."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Iterator
from itertools import combinations, islice

_OBJECTIVES = ("penalizedSharpe", "penalizedCalmar")
_METRICS = (
    "portfolio",
    "active",
    "sharpe",
    "calmar",
    "drawdown",
    "turnover",
    "exposure",
    "cash",
    "trades",
    "entries",
    "exits",
    "concentration",
)
_NOTICE = "Retrospective training only; insufficient evidence for validation or promotion."


def interventions(genes: dict, baseline: dict) -> dict[str, dict]:
    """A switch and any fields it masks/unmasks are one indivisible intervention."""
    from tuning.genetic.domains import CONDITIONS

    if (
        not isinstance(genes, dict)
        or not isinstance(baseline, dict)
        or genes.keys() != baseline.keys()
    ):
        raise ValueError("Expected two full genomes with matching fields")
    for genome in (baseline, genes):
        for k, v in genome.items():
            if not isinstance(k, str) or (v is not None and type(v) not in (int, bool, float, str)):
                raise ValueError("Expected named scalar genes")
            if isinstance(v, float) and not math.isfinite(v):
                raise ValueError(f"Nonfinite gene: {k}")
            if k in CONDITIONS:
                parent, expected = CONDITIONS[k]
                if parent in genome and (genome[parent] == expected) != (v is not None):
                    raise ValueError(f"Invalid conditional mask: {k}")
    groups = {}
    for k in sorted(genes):
        if genes[k] == baseline[k]:
            continue
        name = k
        if genes[k] is None or baseline[k] is None:
            parent = CONDITIONS.get(k, (None,))[0]
            if parent not in genes or genes[parent] == baseline[parent]:
                raise ValueError(f"Missing dependency for mask change: {k}")
            name = parent
        groups.setdefault(name, {})[k] = genes[k]
    return dict(sorted(groups.items()))


def subsets(changes: dict, baseline: dict) -> Iterator[tuple[tuple, dict]]:
    """Deterministic, score-blind prefix; never construct an exponential plan in memory."""
    names = tuple(changes)
    n = len(names)
    # Keep both endpoints, main effects and leave-one-out contrasts even in large designs.
    for size in dict.fromkeys([0, n, 1, n - 1, *range(2, n - 1)]):
        if not 0 <= size <= n:
            continue
        for subset in combinations(names, size):
            proposal = baseline.copy()
            for name in subset:
                proposal.update(changes[name])
            yield subset, proposal


def _metrics(result, reference):
    values = {k: result[k] for k in _METRICS if result.get(k) is not None}
    for key, names in (("raw", ("sharpe", "calmar")), ("fitness", _OBJECTIVES)):
        if key in result:
            pair = result[key]
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                raise ValueError(f"Invalid {key} pair")
            values.update(zip(names, pair, strict=True))
    if not values or any(
        type(v) not in (int, float) or not math.isfinite(v) for v in values.values()
    ):
        raise ValueError("Expected finite worker metrics")
    if "portfolio" in values and "portfolio" in reference:
        values["bp"] = 10000 * (values["portfolio"] - reference["portfolio"])
    return values


def _linked_book(result):
    """V4 details are optional. Session IDs suffice for issuer links; no calendar claims."""
    from research.v4_pairs import _path

    book = result["book"]
    path = _path(book, [str(i) for i in range(len(book))])
    if not math.isclose(path.total, result["portfolio"], rel_tol=1e-11, abs_tol=1e-11):
        raise ValueError("Issuer book does not reconcile to portfolio return")
    return path


def _behavior(result, ref, base_held, base_book):
    from research.v4_campaign import holdings, jaccard

    def changed(key):
        if result.get(key) is not None and ref.get(key) is not None:
            return result[key] != ref[key]
        return None

    behavior = dict(
        tradeChanged=changed("tradePattern"),
        holdingsChanged=changed("pattern"),
        issuerAttribution=None,
    )
    if base_book is not None and result.get("book"):
        from research.v4_pairs import _attribute

        if [r["deposit"] for r in result["book"]] != [r["deposit"] for r in ref["book"]]:
            raise ValueError("Unmatched issuer book funding or length")
        links = _attribute(_linked_book(result), base_book)
        top = links["topIssuers"]
        behavior["issuerAttribution"] = dict(
            topIssuers=top,
            etfBp=links["etfBp"],
            residualBp=links["residualBp"],
            oneIssuerCoversDelta=top["top1"]["share"] >= 1 - 1e-10 if top else None,
        )
    if result.get("heldRuns") is not None and base_held is not None:
        held = holdings(result)
        days = Counter(s for s, _ in held ^ base_held)
        total = sum(days.values())
        behavior.update(
            overlap=jaccard(held, base_held),
            holdingsChanged=held != base_held,
            changedIssuerCount=len(days),
            changedStockDays=total,
            singleIssuerChange=len(days) == 1 if total else None,
            topChangedIssuer=min(days, key=lambda s: (-days[s], s)) if total else None,
            topChangedShare=max(days.values()) / total if total else None,
        )
    shares = result.get("issuerShare")
    if shares:
        behavior["topBuyIssuer"] = min(shares, key=lambda s: (-shares[s], s))
    return behavior


def _delta(a, b):
    return {k: v - b[k] for k, v in a.items() if k in b}


def _contrast(subset, metrics):
    """Exact inclusion-exclusion. A missing corner is unknown, never an implicit zero."""
    n = len(subset)
    if n < 2 or 2**n > len(metrics):
        return None
    corners = []
    for size in range(n + 1):
        sign = (-1) ** (n - size)
        for part in combinations(subset, size):
            if part not in metrics:
                return None
            corners.append((sign, metrics[part]))
    return {
        k: math.fsum(sign * row[k] for sign, row in corners)
        for k in metrics[subset]
        if all(k in row for _, row in corners)
    }


def summarize(changes: dict, observations: dict[tuple, dict]) -> dict:
    """Summarize measured corners only, including non-prefix sets from a historical ledger."""
    from research.v4_campaign import holdings

    names = tuple(changes)
    ref = observations[()]
    base_held = holdings(ref) if ref.get("heldRuns") is not None else None
    base_book = _linked_book(ref) if ref.get("book") else None
    metrics = {s: _metrics(r, ref) for s, r in observations.items()}
    rows = {}
    for s, result in observations.items():
        delta = _delta(metrics[s], metrics[()])
        rows[s] = dict(
            subset=list(s),
            metrics=metrics[s],
            delta=delta,
            interaction=_contrast(s, metrics),
            feasible=result.get("feasible"),
            bothImproved=all(delta[k] > 0 for k in _OBJECTIVES)
            if all(k in delta for k in _OBJECTIVES)
            else None,
            behavior=_behavior(result, ref, base_held, base_book),
        )
    full = rows.get(names)
    combined = full["delta"] if full else None
    best = incremental = non_additive = None
    if names and all((name,) in rows for name in names):
        singles = [rows[(name,)]["delta"] for name in names]
        best = {}
        non_additive = {}
        for k in metrics[()]:
            if not all(k in d for d in singles):
                continue
            if combined and k in combined:
                non_additive[k] = combined[k] - math.fsum(d[k] for d in singles)
            # Drawdown is signed (negative). Activity and allocation have no preferred direction.
            if k not in ("entries", "exits", "trades", "exposure", "cash"):
                choose = min if k in ("turnover", "concentration") else max
                best[k] = choose(d[k] for d in singles)
        incremental = _delta(combined, best) if combined is not None else None
    leave_out = {}
    for i, name in enumerate(names):
        rest = names[:i] + names[i + 1 :]
        leave_out[name] = (
            _delta(metrics[names], metrics[rest]) if full and rest in metrics else None
        )
    return dict(
        measured=len(rows),
        complete=len(rows) == 2 ** len(changes),
        combined=combined,
        bestIndividual=best,
        incremental=incremental,
        interaction=full["interaction"] if full else None,
        nonAdditive=non_additive,
        bothImproved=full["bothImproved"] if full else None,
        feasible=full["feasible"] if full else None,
        behavior=full["behavior"] if full else None,
        issuerCaveat="Stock-days and buy concentration are proxies. Only paired books support issuer P&L attribution; accounting links are not removal simulations.",
        leaveOneOut=leave_out,
        rows=list(rows.values()),
    )


def analyze(
    genes: dict, baseline: dict, measure: Callable[[dict], dict] | None, budget: int
) -> dict:
    """Measure distinct full genomes, reference first. Zero budget returns only a costed design.

    All deltas are signed differences. `interaction` is the pure highest-order term;
    `nonAdditive` also includes lower-order interactions. Leave-one-out is full minus
    the corresponding omission. Both objectives means penalized active Sharpe AND Calmar.
    """
    from research.v4_base import token

    if type(budget) is not int or budget < 0 or (budget and not callable(measure)):
        raise ValueError(
            "Expected a nonnegative integer budget and a measurement callback when funded"
        )
    changes = interventions(genes, baseline)
    total = 2 ** len(changes)
    report = dict(
        kind="retrospective",
        validation=_NOTICE,
        genome=token(genes),
        reference=token(baseline),
        interventions=changes,
        total=total,
        order="incumbent, full, singles, leave-one-out, pairs, higher orders; deduplicated",
        budget=budget,
        calls=0,
        planOnly=not budget,
        complete=False,
    )
    if not budget or measure is None:
        return report
    observations = {}
    identities = {}
    for subset, proposal in islice(subsets(changes, baseline), min(total, budget)):
        identities[subset] = token(proposal)
        try:
            result = measure(proposal)
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Measurement failed for {identities[subset]}") from exc
        if not isinstance(result, dict):
            raise ValueError("Expected a worker result")
        _metrics(result, observations.get((), result))
        observations[subset] = result
    report.update(summarize(changes, observations), calls=len(observations))
    for row in report["rows"]:
        row["configId"] = identities[tuple(row["subset"])]
    return report
