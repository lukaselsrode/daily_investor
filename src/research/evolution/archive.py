"""Durable evolutionary evidence. Only exact-context V5 worker traces are reusable.

A campaign commit is atomic, idempotent across a final-checkpoint crash and
independent of future edits to annotations. The scheduler supplies the frozen
context digest; neither projected fitness nor historical imports seed the cache.
"""

import json
from pathlib import Path

from .archive_query import annotate, basket, inspect, lineage, list_rows
from .archive_records import RETENTION, encode, records
from .archive_store import backup, database, public, restore

__all__ = [
    "RETENTION",
    "annotate",
    "backup",
    "basket",
    "cleanup",
    "import_history",
    "ingest",
    "inspect",
    "lineage",
    "list_rows",
    "lookup",
    "restore",
    "storage",
]

_LARGE = {"heldRuns", "transactions", "book"}


def _evaluation(db, context, genome, result, reusable):
    from research.v4_base import token

    if not isinstance(result.get("heldRuns"), list) or result.get("failed"):
        raise ValueError("Incomplete worker result")
    if "pattern" in result and token(result["heldRuns"]) != result["pattern"]:
        raise ValueError("Corrupt holdings pattern")
    # Runtime varies on a deliberate remeasurement. Preserve the original cache
    # record; per-birth seconds and attempt information live with each individual.
    frozen = db.execute(
        "select checksum,reusable,summary from evaluations where context=? and genome=?",
        (context, genome),
    ).fetchone()
    if frozen is not None:
        summary = json.loads(frozen[2])
        result = {k: v for k, v in result.items() if k != "seconds"}
        if "seconds" in summary:
            result["seconds"] = summary["seconds"]
    checksum = token([context, genome, result])
    if frozen is not None:
        if frozen[:2] != (checksum, reusable):
            raise ValueError("Conflicting immutable evaluation for identical context and genome")
    else:
        summary = {k: v for k, v in result.items() if k not in _LARGE}
        db.execute(
            "insert into evaluations values(?,?,?,?,?)",
            (context, genome, encode(summary), checksum, reusable),
        )
    trace = {k: v for k, v in result.items() if k in _LARGE}
    db.execute(
        "insert into traces values(?,?,?) on conflict do nothing", (context, genome, encode(trace))
    )


@public
def lookup(home, context, configId):
    """Miss on absent archive, different digest, historical evidence or pruned trace."""
    with database(home) as db:
        if db is None:
            return None
        row = db.execute(
            """select summary,body,checksum from evaluations join traces using(context,genome)
                           where reusable=1 and context=? and genome=?""",
            (context, configId),
        ).fetchone()
        if row is None:
            return None
        from research.v4_base import token

        result = json.loads(row[0]) | json.loads(row[1])
        if token([context, configId, result]) != row[2]:
            raise ValueError("Corrupt archive cache entry")
        return result


def _commit(home, manifest, bundle, results, version):
    from research.v4_base import token

    campaign = manifest["id"]
    ctx = manifest["context"]["digest"]
    if not isinstance(ctx, str) or not ctx.strip() or campaign != bundle.get("campaign", campaign):
        raise ValueError("Missing context or inconsistent campaign identity")
    if version == "v5":
        descriptor = {k: v for k, v in manifest["context"].items() if k != "digest"}
        if (manifest.get("version") == 5 or "panel" in descriptor) and token(descriptor) != ctx:
            raise ValueError("Stale evaluation context digest")
        if bundle.get("status") in ("failed", "interrupted", "waiting"):
            raise ValueError("Incomplete campaign")
        if "slots" in manifest.get("forecast", {}) and manifest["forecast"]["slots"] != sum(
            len(run["candidates"]) for run in bundle["runs"]
        ):
            raise ValueError("Incomplete proposal evidence")
    # Operational stats and terminal status can change between archive commit
    # and journal completion. Births, frames, immutable results and plan cannot.
    seal = token([version, manifest, bundle["runs"], results])
    with database(home, write=True) as db:
        existing = db.execute("select seal from campaigns where id=?", (campaign,)).fetchone()
        if existing and existing != (seal,):
            raise ValueError("Immutable campaign conflict: " + campaign)
        if not existing:
            db.execute(
                "insert into campaigns values(?,?,?,?)", (campaign, version, encode(manifest), seal)
            )
            identities = {}
            for run in bundle["runs"]:
                items, links = records(db, manifest, run, version)
                for row in items:
                    genome = row["genome"]
                    cid = row["configId"]
                    genes = row.pop("genes")
                    if version in ("v4", "v5") and identities.setdefault(cid, genome) != genome:
                        raise ValueError("Configuration identity conflict")
                    db.execute(
                        "insert into genomes values(?,?) on conflict do nothing",
                        (genome, encode(genes)),
                    )
                    db.execute(
                        "insert into individuals values(?,?,?,?)",
                        (row["uid"], campaign, genome, encode(row)),
                    )
                    if cid in results:
                        for field in (results[cid].keys() & row.keys()) - _LARGE - {"seconds"}:
                            if row[field] is not None and encode(row[field]) != encode(
                                results[cid][field]
                            ):
                                raise ValueError(f"Worker evidence mismatch: {field}")
                db.executemany("insert into edges values(?,?,?)", links)
            if version == "v5" and (ref := manifest.get("reference")):
                genome = token(ref["genes"])
                if genome != ref["configId"]:
                    raise ValueError("Reference identity mismatch")
                identities[genome] = genome
                db.execute(
                    "insert into genomes values(?,?) on conflict do nothing",
                    (genome, encode(ref["genes"])),
                )
            if (
                version == "v5"
                and manifest.get("version") == 5
                and results.keys() != identities.keys()
            ):
                raise ValueError("Incomplete V5 worker evidence")
            for cid, result in results.items():
                if cid not in identities:
                    raise ValueError("Unexpected worker result: " + cid)
                _evaluation(db, ctx, identities[cid], result, version == "v5")
        n, genomes, survivors, pareto, retained = db.execute(
            """select count(*),count(distinct genome),sum(json_extract(body,'$.survivor')),
             sum(json_extract(body,'$.pareto')),sum(json_extract(body,'$.retained')) from individuals where campaign=?""",
            (campaign,),
        ).fetchone()
        if not n or n != sum(len(r["candidates"]) for r in bundle["runs"]):
            raise ValueError("Archive evidence count mismatch")
        return dict(
            campaign=campaign,
            version=version,
            individuals=n,
            added=0 if existing else n,
            genomes=genomes,
            survivors=survivors,
            pareto=pareto,
            retained=retained,
            runs=len(bundle["runs"]),
            verified=True,
        )


@public
def ingest(home, manifest, bundle, results):
    return _commit(home, manifest, bundle, results, "v5")


@public
def import_history(home, path, version="v4"):
    """Read original evidence only. A changed source never replaces a prior import."""
    from .archive_history import extract

    version = version.lower()
    manifest, bundle, results = extract(Path(path).expanduser(), version)
    return _commit(home, manifest, bundle, results, version)


@public
def storage(home):
    stats = {}
    with database(home) as db:
        for table in (
            "campaigns",
            "genomes",
            "individuals",
            "edges",
            "evaluations",
            "traces",
            "basket",
        ):
            stats[table] = db.execute(f"select count(*) from {table}").fetchone()[0] if db else 0
        stats["bytes"] = (Path(home) / "archive.sqlite").stat().st_size if db else 0
        # Earlier trials are immutable individual observations, not worker
        # payloads. No original simulator traces can be inferred from them.
        stats["legacyObservations"] = (
            db.execute(
                "select count(*) from individuals i join campaigns c on i.campaign=c.id where c.version in ('v2','v3')"
            ).fetchone()[0]
            if db
            else 0
        )
        stats["traceBytes"] = (
            db.execute("select coalesce(sum(length(body)),0) from traces").fetchone()[0]
            if db
            else 0
        )
        stats["freeBytes"] = (
            db.execute("pragma freelist_count").fetchone()[0]
            * db.execute("pragma page_size").fetchone()[0]
            if db
            else 0
        )
    return stats


@public
def cleanup(home, apply=False):
    """Prune only disposable traces; no campaign, evaluation, graph or user data.

    Protection follows ancestry and shared trace keys. Freed pages are reused by
    SQLite; a backup gives an independent consistent snapshot, not a campaign dump.
    """
    if type(apply) is not bool:
        raise ValueError("apply must be a boolean")
    report = dict(applied=apply, affected=[], protected=[], bytes=0, removed=0)
    if not (Path(home) / "archive.sqlite").exists():
        return report
    with database(home, write=apply) as db:
        query = """with recursive keep(uid) as (
            select i.uid from individuals i left join annotations a using(uid) left join basket b using(uid)
            where b.uid is not null or json_extract(i.body,'$.retained')
            or json_extract(a.edits,'$.favorite') or json_extract(a.edits,'$.preserve')
            union select e.source from edges e join keep on e.target=keep.uid
        ), pins as (
            select distinct i.genome,json_extract(i.body,'$.context') context from individuals i join keep using(uid)
            union select json_extract(manifest,'$.reference.configId'),json_extract(manifest,'$.context.digest')
            from campaigns where exists(select 1 from json_each(manifest,'$.options.retention') where value in ('incumbent','all'))
        ) select t.context,t.genome,length(t.body),p.genome is not null
          from traces t left join pins p using(context,genome) order by t.context,t.genome"""
        for ctx, genome, size, protected in db.execute(query):
            item = dict(context=ctx, genome=genome, bytes=size)
            if protected:
                report["protected"].append(item)
            else:
                report["affected"].append(item)
                report["bytes"] += size
        if apply:
            report["removed"] = db.executemany(
                "delete from traces where context=:context and genome=:genome", report["affected"]
            ).rowcount
    return report
