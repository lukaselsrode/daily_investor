"""Lossless individual projection, selection provenance and trace retention rules."""

import json
import re
from datetime import date
from graphlib import TopologicalSorter

DEFAULT_RETENTION = ("survivor", "pareto", "imported", "champion", "distinct")
RETENTION = (
    *DEFAULT_RETENTION,
    "all",
    "favorite",
    "incumbent",
    "sharpe",
    "calmar",
    "portfolio",
    "extinct",
    "founder",
)


def encode(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))


def component(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_][\w.:-]*", value):
        raise ValueError("Invalid individual identity component")
    return value


def _period(manifest, run):
    ctx = manifest.get("context", {})
    opts = manifest.get("options", {})
    span = (
        run.get("training") or manifest.get("training") or ctx.get("training") or ctx.get("dates")
    )
    panel = ctx.get("panel", {})
    start = panel.get("start") or ctx.get("start") or opts.get("start") or None
    end = panel.get("end") or ctx.get("end") or opts.get("end") or None
    if isinstance(span, (list, tuple)) and len(span) >= 2:
        start, end = span[0], span[-1] if isinstance(span[-1], str) else span[1]
    if isinstance(span, dict):
        start, end = span.get("start", start), span.get("end", end)
    return start, end


def _best(ids, rows, metric, n=1):
    valid = [
        i
        for i in ids
        if rows[i].get(metric) is not None
        and rows[i].get("feasible") is not False
        and not rows[i].get("failed")
    ]
    ordered = sorted(valid, key=lambda i: (-rows[i][metric], i))
    unique = {}
    for i in ordered:
        unique.setdefault(rows[i]["configId"], i)
    return list(unique.values())[:n]


def _history(rows, frames):
    """A migrant is a copy of a birth, not a new individual or an ancestry edge."""
    previous = set()
    for frame in frames:
        g = frame["generation"]
        when = dict(generation=g, phase=frame.get("phase"))
        current = set()
        for island, group in enumerate(frame["members"]):
            if len(group) != len(set(group)):
                raise ValueError("Duplicate resident on one island")
            for i in group:
                if rows[i]["born"] > g:
                    raise ValueError("Resident precedes birth")
                current.add(i)
                rows[i]["membership"].append(dict(when, island=island))
            for metric in ("sharpe", "calmar", "portfolio"):
                for i in _best(group, rows, metric):
                    rows[i]["championships"].append(dict(when, island=island, metric=metric))
        for move in frame.get("moves", []):
            for i in (move.get("id"), move.get("out")):
                if i is not None:
                    rows[i]["moves"].append(move | when)
        for d in frame.get("decisions", []):
            rows[d["id"]]["decisions"].append(d | when)
        for i in frame.get("frontier", []):
            rows[i]["frontiers"].append(when)
        for i in previous - current:
            rows[i]["removed"] = g
        previous = current
    if not frames:
        return
    final = frames[-1]
    for i, row in rows.items():
        row["islands"] = [j for j, group in enumerate(final["members"]) if i in group]
        row["survivor"] = bool(row["islands"])
        if "frontier" in final:
            row["pareto"] = i in final["frontier"]
        if row["survivor"]:
            row["removed"] = None
        elif not row["membership"]:
            row["removed"] = row["born"]


def _retain(rows, options):
    rules = set(options.get("retention", DEFAULT_RETENTION))
    if unknown := rules - set(RETENTION):
        raise ValueError(f"Unknown retention policy: {sorted(unknown)}")
    top = options.get("finalists", 5)
    best = {k: set(_best(rows, rows, k, top)) for k in ("sharpe", "calmar", "portfolio")}
    # One deterministic representative per distinct close-to-close holdings
    # history, including economically unusual unsuccessful proposals.
    seen = set()
    for i in sorted(rows, key=lambda i: (not rows[i]["survivor"], not rows[i]["pareto"], i)):
        r = rows[i]
        pattern = r.get("pattern") or r.get("tradePattern")
        r.update(
            champion=bool(r["championships"]),
            distinct=bool(pattern and pattern not in seen),
            imported=bool(
                r["sourceUid"] or r.get("source") in ("archive", "manual", "yaml", "imported")
            ),
            incumbent=r.get("source") == "incumbent",
            extinct=r["survivor"] is False,
            cluster=pattern,
        )
        seen.add(pattern)
        selected = sorted(
            k for k in rules if (i in best[k] if k in best else k == "all" or r.get(k))
        )
        r.update(retention=selected, retained=bool(selected or r["preserve"] or r["favorite"]))


def _latest(*values):
    # Never allow an earlier training cutoff to erase selection knowledge.
    return max((date.fromisoformat(v).isoformat() for v in values if v), default=None)


def records(db, manifest, run, version):
    from research.v4_base import token

    campaign, arm, seed = component(manifest["id"]), component(run["arm"]), run["seed"]
    if type(seed) is not int and not (version in ("v2", "v3") and seed is None):
        raise ValueError("Invalid seed")
    prefix = f"{campaign}/{arm}/{seed if seed is not None else 'unknown'}/"
    ctx = manifest["context"]
    start, end = _period(manifest, run)
    options = manifest.get("options", {})
    founders = {f["id"]: f for f in run.get("founders", [])}
    by_key = {f["key"]: f["id"] for f in founders.values() if "key" in f}
    rows = {}
    graph = {}
    links = []
    for i, c in run["candidates"].items():
        uid = prefix + component(i)
        f = founders.get(i, {})
        if (
            i != c["id"]
            or not isinstance(c["genes"], dict)
            or ("genes" in f and encode(f["genes"]) != encode(c["genes"]))
        ):
            raise ValueError(f"Inconsistent candidate: {uid}")
        genome = token(c["genes"])
        if version == "v5" and genome != c["configId"]:
            raise ValueError(f"Genome identity mismatch: {uid}")
        if version in ("v4", "v5"):
            if c.get("status", "complete") not in ("cached", "complete"):
                raise ValueError(f"Unfinished candidate: {uid}")
            if "mask" in c and encode(c["mask"]) != encode(
                {k: v is not None for k, v in c["genes"].items()}
            ):
                raise ValueError(f"Activity mask mismatch: {uid}")
        parent_ids = list(dict.fromkeys(c.get("parents", [])))
        variant = c.get("variantOf") or f.get("variantOf")
        if variant:
            origin = by_key[variant]
            if origin not in parent_ids:
                parent_ids.append(origin)
        source = c.get("sourceUid") or f.get("sourceUid")
        if variant and source:
            # The original local birth, not its imported copy, is the parent.
            if source != founders[by_key[variant]].get("sourceUid"):
                raise ValueError("Variant source mismatch")
            source = None
        graph[i] = parent_ids
        parents = [prefix + component(p) for p in parent_ids]
        for parent in parents:
            links.append((parent, uid, "variant" if variant else "parent"))
        if source:
            if c.get("born") != 0 or source.split("/")[0] == campaign:
                raise ValueError("Expected an immediate historical founder source")
            links.append((source, uid, "import"))
        r = f | c
        r.update(
            uid=uid,
            campaign=campaign,
            arm=arm,
            seed=seed,
            version=version,
            genome=genome,
            sourceUid=source,
            parents=parents,
            born=c.get("born"),
            origin=c.get("origin"),
            founder=c.get("born") == 0 if c.get("born") is not None else None,
            removed=None,
            optimizer=run.get("optimizer", arm),
            context=run["context"] if version == "v2" else ctx["digest"],
            start=start,
            end=end,
            validation=c.get("validation", "retrospective" if version == "v5" else "unknown"),
            name=r.get("name") or i,
            tags=r.get("tags") or [],
            notes=r.get("notes", ""),
            favorite=bool(r.get("favorite")),
            preserve=bool(r.get("preserve")),
            survivor=c.get("survivor"),
            pareto=c.get("pareto"),
            membership=[],
            moves=[],
            decisions=[],
            championships=[],
            frontiers=[],
            islands=[],
        )
        for field in (
            "bp",
            "portfolio",
            "sharpe",
            "calmar",
            "fitness",
            "raw",
            "turnover",
            "exposure",
            "entries",
            "pattern",
            "tradePattern",
            "drawdown",
            "mask",
        ):
            r.setdefault(field, None)
        rows[i] = r
    _history(rows, run.get("frames", []))
    _retain(rows, options)
    for i in TopologicalSorter(graph).static_order():
        if i not in rows:
            raise ValueError(f"Unknown parent: {prefix}{i}")
        r = rows[i]
        ancestors = [rows[p] for p in graph[i]]
        if ancestors and not r.get("variantOf") and any(p["born"] >= r["born"] for p in ancestors):
            raise ValueError("Parent must precede child")
        if source := r["sourceUid"]:
            entry = db.execute("select body from individuals where uid=?", (source,)).fetchone()
            if not entry:
                raise ValueError(f"Unknown historical source: {source}")
            previous = json.loads(entry[0])
            ancestors.append(previous)
            # The planner resolves CLI campaign selectors into concrete UIDs
            # and retains the selection annotation in the frozen description.
            selectors = re.findall(
                r"\[selected (survivors|pareto|champions|distinct) of ([^\]]+)\]",
                options.get("description", ""),
            )
            criterion = next(
                (
                    criterion
                    for criterion, campaign_id in selectors
                    if campaign_id == previous["campaign"]
                ),
                None,
            )
            r["selection"] = dict(
                source=source,
                criterion=r.get("criterion")
                or options.get("source")
                or criterion
                or "explicit archive selection",
                context=previous["context"],
                start=previous["start"],
                end=previous["end"],
                knownThrough=previous["knownThrough"],
            )
        r["lineage"] = (
            sorted({x for p in ancestors for x in p["lineage"]}) if ancestors else [r["uid"]]
        )
        r["knownThrough"] = _latest(
            end,
            ctx.get("knownThrough"),
            manifest.get("knownThrough"),
            r.get("knownThrough"),
            *(p["knownThrough"] for p in ancestors),
        )
        r["retrospective"] = True
        r["knowledgeIncomplete"] = bool(
            not end
            or r.get("source") in ("manual", "yaml")
            or any(p.get("knowledgeIncomplete") or not p["knownThrough"] for p in ancestors)
        )
        r["futureKnowledge"] = bool(end and r["knownThrough"] and r["knownThrough"] > end)
    return rows.values(), links
