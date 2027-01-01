"""Read-only archive views and two small, explicitly mutable user overlays."""

import json

from .archive_records import encode
from .archive_store import database, public

_FIELDS = set(
    """uid campaign genome arm seed id version born removed origin role source sourceUid founder founderKey
    survivor pareto name notes tags favorite preserve retained imported incumbent champion distinct extinct optimizer
    validation context knownThrough start end pattern tradePattern cluster feasible status operator
    bp sharpe calmar portfolio exposure drawdown trades turnover entries active cash concentration
    futureKnowledge knowledgeIncomplete retrospective configId lineage""".split()
)
_ALIAS = dict(
    generation="born",
    island="origin",
    date="end",
    tag="tags",
    method="optimizer",
    search="q",
    query="q",
    survivors="survivor",
    behavior="cluster",
    preserved="preserve",
)
_OVERLAY = {"favorite", "name", "tags", "preserve", "notes"}
_JOIN = " from individuals i left join annotations a using(uid) "
_SELECT = "select i.uid,i.body,a.edits,g.genes " + _JOIN + " join genomes g using(genome) "


def _uid(db, identity):
    if db is not None and isinstance(identity, str):
        # Ambiguous genome IDs resolve to the most recently archived instance,
        # never to a winner selected across incompatible evaluation contexts.
        row = db.execute(
            "select uid from individuals where uid=? or genome=? order by rowid desc limit 1",
            (identity, identity),
        ).fetchone()
        if row:
            return row[0]
    raise ValueError(f"Unknown archive individual or genome: {identity}")


def _row(entry):
    uid, body, edits, genes = entry
    r = json.loads(body)
    if edits:
        r.update(json.loads(edits))
    r["genes"] = json.loads(genes)
    r["retained"] = r["retained"] or r["favorite"] or r["preserve"]
    return r


def _column(field):
    if field not in _FIELDS:
        raise ValueError(f"Unsupported archive field: {field}")
    if field in ("uid", "campaign", "genome"):
        return "i." + field
    col = f"json_extract(i.body,'$.{field}')"
    if field in _OVERLAY:
        return f"coalesce(json_extract(a.edits,'$.{field}'),{col})"
    if field == "retained":
        return f"({col} or {_column('favorite')} or {_column('preserve')})"
    return col


def _filters(filters):
    clauses = []
    params = []
    for field, value in (filters or {}).items():
        if value is None or value == "":
            continue
        field = _ALIAS.get(field, field)
        if field == "q":
            fields = ("uid", "genome", "name", "tags", "notes", "source", "founderKey", "lineage")
            columns = [_column(k) for k in fields]
            clauses.append("(" + " or ".join(f"instr(lower({c}),lower(?))" for c in columns) + ")")
            params.extend([value] * len(columns))
        elif field in ("lineage", "tags") or (
            field == "founder" and isinstance(value, str) and value.lower() not in ("true", "false")
        ):
            if field == "tags":
                col = _column(field)
                clauses.append(
                    f"exists(select 1 from json_each({col}) where value=? collate nocase)"
                )
                params.append(value)
            else:
                clauses.append(
                    "(json_extract(i.body,'$.founderKey')=? or exists(select 1 from json_each(i.body,'$.lineage') where value=?))"
                )
                params.extend([value, value])
        else:
            col = _column(field)
            if field in ("seed", "born", "origin", "removed"):
                value = int(value)
            elif field in (
                "survivor",
                "pareto",
                "retained",
                "favorite",
                "founder",
                "imported",
                "champion",
                "distinct",
                "preserve",
                "incumbent",
                "extinct",
                "feasible",
            ) and isinstance(value, str):
                value = {"true": 1, "false": 0, "1": 1, "0": 0}[value.lower()]
            clauses.append(f"{col}=?")
            params.append(value)
    return (" where " + " and ".join(clauses) if clauses else ""), params


def _counts(db, items):
    # UNION eliminates every duplicate path through a crossover diamond.
    query = """with recursive below(id) as (
        select target from edges where source=? union select e.target from edges e join below on below.id=e.source
    ) select count(*),count(distinct case when i.campaign!=? then i.campaign end),
        count(distinct case when json_extract(i.body,'$.survivor') then i.campaign end)
        from below join individuals i on i.uid=below.id"""
    for r in items:
        r["descendants"], r["reused"], r["survivingCampaigns"] = db.execute(
            query, (r["uid"], r["campaign"])
        ).fetchone()
    return items


@public
def list_rows(home, filters=None, limit=100, offset=0, sort="uid"):
    if type(limit) is not int or type(offset) is not int or min(limit, offset) < 0:
        raise ValueError("Pagination requires nonnegative integers")
    where, params = _filters(filters)
    field = sort.removeprefix("-")
    order = " desc" if sort.startswith("-") else " asc"
    field = _ALIAS.get(field, field)
    with database(home) as db:
        if field in ("descendants", "reused", "survivingCampaigns"):
            if not db:
                return []
            items = _counts(
                db, [_row(r) for r in db.execute(_SELECT + where + " order by i.uid", params)]
            )
            items.sort(key=lambda r: r[field], reverse=sort.startswith("-"))
            return items[offset : offset + limit]
        sql = (
            _SELECT
            + where
            + " order by "
            + _column(field)
            + order
            + " nulls last, i.uid limit ? offset ?"
        )
        if db is None:
            return []
        return _counts(db, [_row(r) for r in db.execute(sql, (*params, limit, offset))])


def _inspect(db, uid):
    from research.v4_base import token

    r = _row(db.execute(_SELECT + " where i.uid=?", (uid,)).fetchone())
    if token(r["genes"]) != r["genome"]:
        raise ValueError("Corrupt genome in archive")
    _counts(db, [r])
    manifest = json.loads(
        db.execute("select manifest from campaigns where id=?", (r["campaign"],)).fetchone()[0]
    )
    context = manifest["context"]
    r["evaluationContext"] = context["tracks"][r["context"]] if r["version"] == "v2" else context
    # Same-context copies are observations of the same measurement. Preserve
    # the individual IDs without presenting them as independent discoveries.
    history = {}
    fields = (
        "uid",
        "context",
        "start",
        "end",
        "sharpe",
        "calmar",
        "portfolio",
        "bp",
        "fitness",
        "validation",
    )
    for (body,) in db.execute(
        "select body from individuals where genome=? order by rowid", (r["genome"],)
    ):
        instance = json.loads(body)
        key = instance["uid"] if instance["version"] in ("v2", "v3") else instance["context"]
        if key not in history:
            history[key] = {k: instance.get(k) for k in fields} | {"instances": []}
        history[key]["instances"].append(instance["uid"])
    r["evaluationHistory"] = list(history.values())
    return r


@public
def inspect(home, uid):
    with database(home) as db:
        return _inspect(db, _uid(db, uid))


@public
def lineage(home, uid):
    """Full ancestors and descendants plus co-parent ancestry, not unrelated siblings."""
    with database(home) as db:
        identity = _uid(db, uid)
        tree = """with recursive below(id) as (
            select ? union select target from edges join below on source=below.id
        ), family(id) as (
            select id from below union select source from edges join family on target=family.id
        ) """
        nodes = [
            _row(r)
            for r in db.execute(
                tree + _SELECT + " where i.uid in family order by i.rowid", (identity,)
            )
        ]
        edges = [
            dict(source=s, target=t, kind=k)
            for s, t, k in db.execute(
                tree
                + "select source,target,kind from edges where target in family order by target,source",
                (identity,),
            )
        ]
        return dict(nodes=nodes, edges=edges)


@public
def annotate(home, uid, **edits):
    if "preserved" in edits:
        edits["preserve"] = edits.pop("preserved")
    if not edits or edits.keys() - _OVERLAY:
        raise ValueError("Only name, tags, favorite, notes and preserve are editable")
    for k, v in edits.items():
        if k == "tags":
            if not isinstance(v, list) or not all(isinstance(t, str) and t.strip() for t in v):
                raise ValueError("Expected a list of nonempty tags")
            edits[k] = list(dict.fromkeys(t.strip() for t in v))
        elif (k in ("favorite", "preserve") and type(v) is not bool) or (
            k in ("name", "notes") and not isinstance(v, str)
        ):
            raise ValueError(f"Invalid {k}")
    with database(home, write=True) as db:
        identity = _uid(db, uid)
        prior = db.execute("select edits from annotations where uid=?", (identity,)).fetchone()
        updated = (json.loads(prior[0]) if prior else {}) | edits
        db.execute(
            "insert into annotations values(?,?) on conflict(uid) do update set edits=excluded.edits",
            (identity, encode(updated)),
        )
        return _inspect(db, identity)


@public
def basket(home, ids=None):
    if ids is not None and not isinstance(ids, list):
        raise ValueError("Expected a list of IDs")
    with database(home, write=ids is not None) as db:
        if db is None:
            return []
        if ids is not None:
            selected = list(dict.fromkeys(_uid(db, i) for i in ids))
            db.execute("delete from basket")
            db.executemany("insert into basket values(?,?)", enumerate(selected))
        return [r[0] for r in db.execute("select uid from basket order by position")]
