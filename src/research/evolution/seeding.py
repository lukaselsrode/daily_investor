"""Deterministic V5 generation-zero preview, independent of scores and campaign arms.

Rows describe a plan, NOT evaluations. The runner must finish the originals
before dispatching any variantOf row. Only archive originals carry sourceUid.
"""

from __future__ import annotations

from collections import Counter

from .seed_domain import Space, canonical, domain, registry, retired, split_retired
from .seed_imports import manual
from .seed_layout import allocation_preset, assign, counts

__all__ = ["allocation_preset", "canonical", "domain", "founders", "registry", "summary"]


def _archive(row):
    if not isinstance(row, dict) or not isinstance(row.get("genes"), dict):
        raise ValueError("Expected an archive row with genes")
    uid = row.get("uid")
    if not isinstance(uid, str) or not uid:
        raise ValueError("Archive founder requires its historical uid")
    roots = row.get("lineage") or row.get("sourceUid") or row.get("parents") or uid
    if isinstance(roots, str):
        roots = [roots]
    if not isinstance(roots, list) or not all(isinstance(r, str) for r in roots):
        raise ValueError(f"Invalid archive lineage for {uid}")
    # Whitelist provenance, never old fitness, rank, validation or evaluation results.
    return dict(
        source="archive",
        name=row.get("name") or uid,
        sourceUid=uid,
        genes=row["genes"],
        tags=row.get("tags") or [],
        lineage=sorted(set(roots)),
        knownThrough=row.get("knownThrough"),
    )


def _original(space, item, project):
    name = item["name"]
    try:
        genes, moved = split_retired(item["genes"], project)
        original, _, original_id = space.effective(genes, original=True)
        if any(value is None and original[k] is not None for k, value in genes.items()):
            raise ValueError("Active gene cannot be null")
        full, _, _ = space.effective(genes, project=True)
    except ValueError as exc:
        raise ValueError(f"{name}: {exc}") from exc
    changed = [k for k in original if full[k] != original[k]]
    outside = [*item.get("outside", []), *moved]
    if (changed or outside) and not project:
        raise ValueError(
            f"{name}: outside search space or incompatible with pins, freeze or range: "
            f"{', '.join([*changed, *outside])}. Expand fields, explicitly project, "
            "or run a separate compatible experiment."
        )
    return item | dict(
        genes=full,
        originalId=original_id,
        projected=[*changed, *outside],
        projectedFrom={k: original[k] for k in changed},
    )


def _stratified(space, n, rng):
    from research.v4_base import _strata

    samples = [{} for _ in range(n)]
    for name, g in sorted(space.genes.items(), key=lambda pair: bool(pair[1].when)):
        active = [s for s in samples if not g.when or s[g.when[0]] == g.when[1]]
        for sample, value in zip(active, _strata(g, len(active), rng), strict=True):
            sample[name] = value
    return samples


def founders(options: dict, seed: int, sources: list[dict]) -> list[dict]:
    """Materialize all selected individuals, then fill unique generated seats."""
    from research.v4_base import _near, stream, token
    from tuning.genetic.evolution import _draw

    if not isinstance(options, dict):
        raise ValueError("Expected an options mapping")
    for key in ("islands", "capacity"):
        if type(options.get(key)) is not int or options[key] <= 0:
            raise ValueError(f"Expected positive integer {key}")
    if type(seed) is not int or not isinstance(sources, list):
        raise ValueError("Expected an integer random seed and a list of archive founders")
    project = options.get("project", False)
    if type(project) is not bool:
        raise ValueError("project must be a boolean")
    slots = options["islands"] * options["capacity"]
    space = Space(options)
    base, _, base_id = space.effective({}, original=True)
    start, _, _ = space.effective({})
    files = manual(options.get("files", []), space.space.keys() | retired().keys())
    explicit = [_original(space, row, project) for row in [*files, *map(_archive, sources)]]
    preset = options.get("allocation")
    if preset in ("survivor", "pareto"):
        if any(row.get(preset) is not True for row in sources):
            raise ValueError(
                f"Warm start requires verified {preset} membership for each archive selection"
            )
        for row in explicit:
            if row["source"] == "archive":
                row["criterion"] = preset
    include = start == base and all(row["genes"] != base for row in explicit)
    mix = counts(options, slots, len(files), len(sources), include)
    if mix["incumbent"]:
        explicit.append(
            _original(space, dict(source="incumbent", name="incumbent", genes={}), project)
        )

    rows = []
    seen = {}

    def append(item):
        genes = item["genes"]
        cid = token(genes)
        key = f"{seed}:{len(rows) + 1:02}"
        row = dict(sourceUid=None, tags=[], lineage=[key], projected=[]) | item
        row.update(
            key=key,
            configId=cid,
            duplicate=cid in seen,
            duplicateOf=seen.get(cid),
            valid=True,
            mask={k: v is not None for k, v in genes.items()},
            diff={k: v for k, v in genes.items() if v != base[k]},
            activated=[k for k, v in genes.items() if v is not None and base[k] is None],
        )
        seen.setdefault(cid, key)
        rows.append(row)

    for item in explicit:
        append(item)
    originals = rows.copy()
    # Keep every explicit duplicate as a distinct individual. Generated duplicates
    # are redrawn, including accidental copies of the independent reference.
    for source in ("variant", "broad", "random"):
        n = mix[source]
        if not n:
            continue
        if not space.genes:
            raise ValueError("No evolvable fields for generated founders")
        rng = stream(seed, "v5-founders", source)
        strata = _stratified(space, n, rng) if source == "broad" else []
        for i in range(n):
            extra = {}
            for attempt in range(256):
                if source == "variant":
                    parent = originals[i % len(originals)]
                    values = parent["genes"]
                    change = _near(space, values, rng, first=attempt == 0 and i == 0)
                    if attempt >= 32:
                        # Integer-only neighborhoods can exhaust their one-tick
                        # moves. Widen the step, still editing only 1-2 alleles.
                        change = {k: _draw(space.genes[k], rng) for k in change}
                    proposal = values | change
                    extra = dict(variantOf=parent["key"], lineage=parent["lineage"])
                elif source == "broad" and not attempt:
                    proposal = strata[i]
                else:
                    proposal = {k: _draw(g, rng) for k, g in space.genes.items()}
                full, _, cid = space.effective(proposal)
                if cid not in seen and cid != base_id:
                    append(dict(name=f"{source}-{i + 1:02}", source=source, genes=full, **extra))
                    break
            else:
                raise ValueError(
                    f"Unique {source} space exhausted; widen fields or reduce allocation"
                )
    if len(rows) != slots:
        raise ValueError("Founder allocation must fill all islands")
    return assign(rows, options, seed)


def summary(rows: list[dict]) -> dict:
    """Realized composition, not a claim of behavioral or fitness diversity."""
    distinct = len({row["configId"] for row in rows})
    by_source = Counter(row["source"] for row in rows)
    return dict(
        allocated=len(rows),
        distinct=distinct,
        duplicates=len(rows) - distinct,
        inherited=len({root for row in rows if row.get("sourceUid") for root in row["lineage"]}),
        counts=dict(by_source),
        islands=dict(Counter(str(row["island"]) for row in rows)),
        explorationPct=100 * (by_source["random"] + by_source["broad"]) / max(1, len(rows)),
    )
