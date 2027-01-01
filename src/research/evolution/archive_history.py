"""Import only recorded V2/V3/V4 evidence, never simulate or load today's defaults."""

import csv
import hashlib
import json
from collections import defaultdict

from .archive_records import encode
from .archive_store import sealed


def _require(condition, label):
    if not condition:
        raise ValueError("Historical evidence mismatch: " + label)


def _policy(schema):
    from tuning.genetic.run import Policy
    from tuning.genetic.types import Gene

    space = {k: Gene(**v) for k, v in schema.items()}
    return Policy(space, list(space), {})


def _v4(path):
    from research.v4_base import effective, token
    from research.v4_store import project

    _require(
        path.is_dir() or (path.is_file() and path.name in ("ledger.sqlite", "manifest.json")),
        "expected V4 campaign directory or ledger",
    )
    directory = path if path.is_dir() else path.parent
    m = json.loads((directory / "manifest.json").read_bytes())
    campaign = m["id"]
    policies = {}
    frozen = {}
    for name, sha in m.get("files", {}).items():
        file = directory / name
        _require(file.name == name and not file.is_symlink(), "unsafe evidence path")
        data = file.read_bytes()
        _require(hashlib.sha256(data).hexdigest() == sha, name)
        if name.startswith("founders-"):
            src = json.loads(data)
            _require(token(src["domain"]) == src["domainId"], "domain")
            policies[src["seed"]] = _policy(src["domain"])
            frozen[src["seed"]] = src["founders"]
    results = {}
    attempts = {}
    with sealed(directory / "ledger.sqlite") as db:
        _require(db.execute("select context from meta").fetchall() == [(token(m),)], "manifest")
        events = []
        for seq, body in db.execute("select seq,body from events order by seq"):
            e = json.loads(body)
            _require(
                seq == len(events) + 1 == e["seq"] and e["campaign"] == campaign, "event sequence"
            )
            events.append(e)
        bundle = project(dict(campaign=campaign, seq=len(events), events=events))
        _require(
            bundle["status"] == "completed" and bundle["kind"] == m["kind"],
            "incomplete V4 campaign",
        )
        if "calls" in bundle["stats"]:
            _require(
                db.execute("select count(*) from attempts").fetchone()[0]
                == bundle["stats"]["calls"],
                "attempt count",
            )
        query = """select r.identity,r.body,r.checksum,r.attempt,a.identity,a.status from results r
            left join attempts a on r.attempt=a.id where r.identity not like 'book:%' and r.identity!='smoke'"""
        for cid, body, checksum, num, owner, status in db.execute(query):
            result = json.loads(body)
            _require(
                token(result) == checksum and cid == owner and status == "complete",
                "trial checksum or charge",
            )
            results[cid] = result
            attempts[cid] = num
    runs = bundle["runs"]
    plans = m.get("runs", [])
    if plans:
        _require(
            [p["runId"] for p in plans] == [r["runId"] for r in runs], "trajectory order/count"
        )
    ids = set()
    for idx, run in enumerate(runs):
        plan = plans[idx] if plans else {}
        rows = run["candidates"]
        final = run["frames"][-1]
        seed = run["seed"]
        _require(
            all(row["status"] in ("cached", "complete") for row in rows.values()),
            "unfinished individual",
        )
        if plan:
            _require((plan["seed"], plan["arm"]) == (seed, run["arm"]), "arm/seed")
            _require(
                final["generation"] == plan["rounds"]
                and len(rows) == len(run["founders"]) + plan["rounds"] * plan["batch"],
                "trajectory length",
            )
        _require(final.get("slots", len(rows)) == len(rows), "proposal count")
        if seed in frozen:
            for f, orig in zip(run["founders"], frozen[seed], strict=True):
                _require(
                    (f["key"], f["configId"]) == (orig["key"], orig["configId"])
                    and rows[f["id"]]["configId"] == orig["configId"]
                    and encode(f["genes"]) == encode(orig["genes"]),
                    "founder identity",
                )
        for row in rows.values():
            genes = row["genes"]
            cid = row["configId"]
            if seed in policies:
                full, _, identity = effective(policies[seed], genes)
                _require(identity == cid and encode(full) == encode(genes), "effective configId")
            else:
                # Small standalone journals may not have a frozen domain. Verify
                # the original sparse ID using only the recorded incumbent.
                base = next(c["genes"] for c in rows.values() if c.get("source") == "incumbent")
                _require(
                    token({k: v for k, v in genes.items() if v is not None and v != base[k]})
                    == cid,
                    "sparse configId",
                )
            ids.add(cid)
            _require(row["attemptId"] == attempts[cid], "candidate charge")
            result = results[cid]
            _require(
                all(
                    encode(row.get(k)) == encode(v)
                    for k, v in result.items()
                    if k not in ("heldRuns", "book", "transactions")
                ),
                "candidate metrics",
            )
            _require(
                row["bp"] == 10000 * (result["portfolio"] - results[token({})]["portfolio"]),
                "relative return",
            )
    _require(ids == results.keys(), "unique configurations")
    if "finished" in bundle["stats"]:
        _require(
            bundle["stats"]["finished"] == sum(len(r["candidates"]) for r in runs),
            "completed slots",
        )
    context = {
        k: m[k]
        for k in (
            "training",
            "trainDigest",
            "metrics",
            "env",
            "scenario",
            "scope",
            "sources",
            "commit",
            "kind",
        )
        if k in m
    }
    context["digest"] = "v4:" + token(m)
    return m | dict(context=context, options={"retention": ["all"]}), bundle, results


def _legacy(campaign, context, runs):
    manifest = dict(
        id=campaign, context=context, kind="retrospective", options={"retention": ["all"]}
    )
    return manifest, dict(campaign=campaign, runs=runs), {}


def _v2(path):
    from research.v4_base import token
    from tuning.genetic.ledger import _features

    file = path / "experiments.sqlite" if path.is_dir() else path
    plan = file.parent / "plan.json"
    campaign = json.loads(plan.read_bytes())["id"] if plan.is_file() else file.parent.name
    runs = []
    contexts = {}
    with sealed(file) as db:
        tables = {r[0] for r in db.execute("select name from sqlite_schema where type='table'")}
        for name, identity, space in db.execute(
            "select run_id,identity,space from runs order by run_id"
        ):
            info = json.loads(identity)
            settings = info["settings"]
            schema = json.loads(space)
            fields = set(info.get("fields", schema)) | set(info.get("pins", {}))
            policy = _policy(schema)
            digest = "v2:" + token(info)
            contexts[digest] = dict(identity=info, space=schema)
            checks = defaultdict(list)
            if "checks" in tables:
                for (payload,) in db.execute(
                    "select payload from checks where run_id=? order by ordinal", (name,)
                ):
                    check = json.loads(payload)
                    checks[token(check["candidate"])].append(check)
            front = None
            if "snapshots" in tables:
                snap = db.execute(
                    "select summary from snapshots where run_id=? order by trial_count desc,check_count desc,rowid desc limit 1",
                    (name,),
                ).fetchone()
                if snap:
                    summary = json.loads(snap[0])
                    if "frontier" in summary and summary.get("phase") == "finished":
                        front = {token(p["candidate"]) for p in summary["frontier"]}
            rows = {}
            query = "select ordinal,payload,effective,active from trials where run_id=? order by ordinal"
            for j, payload, full, active in db.execute(query, (name,)):
                trial = json.loads(payload)
                sparse = trial["candidate"]
                _require(j == len(rows) and set(sparse) <= fields, "trial ordinal or fields")
                _require(
                    encode(policy.effective(sparse)) == encode(sparse), "noncanonical V2 candidate"
                )
                _require(
                    _features(policy, sparse)
                    == (encode(json.loads(full)), encode(json.loads(active))),
                    "V2 effective genes or mask",
                )
                values = json.loads(full)
                mask = json.loads(active)
                genes = {k: values[k] if mask[k] else None for k in fields}
                cid = token(sparse)
                raw = trial.get("raw") or [None, None]
                validations = checks.get(cid, [])
                label = str(j)
                rows[label] = trial | dict(
                    id=label,
                    runId=name,
                    configId=cid,
                    genes=genes,
                    mask={k: mask[k] for k in fields},
                    source="incumbent" if not sparse and j == 0 else "v2",
                    born=trial.get("generation"),
                    sharpe=raw[0],
                    calmar=raw[1],
                    portfolio=trial.get("total_return"),
                    pareto=cid in front if front is not None else None,
                    ancestryKnown=False,
                    validationHistory=validations,
                    validation="retrospective" if validations else "unknown",
                    knownThrough=info.get("last_date") if checks else info.get("train_end"),
                )
            _require(checks.keys() <= {c["configId"] for c in rows.values()}, "orphaned checks")
            runs.append(
                dict(
                    arm=settings["method"],
                    seed=settings["seed"],
                    optimizer=settings["method"],
                    context=digest,
                    training=[info.get("train_start"), info.get("train_end")],
                    candidates=rows,
                )
            )
        _require(
            sum(len(r["candidates"]) for r in runs)
            == db.execute("select count(*) from trials").fetchone()[0],
            "V2 trial count",
        )
    return _legacy(campaign, dict(digest="v2:" + token(sorted(contexts)), tracks=contexts), runs)


def _v3(path):
    from research.v4_base import effective, token

    file = path / "audit.csv" if path.is_dir() else path
    folder = file.parent
    verified = folder / "verified.json"
    frozen = json.loads(verified.read_bytes()) if verified.exists() else None
    schema = {k: v["domain"] for k, v in frozen["varied"].items()} if frozen else {}
    policy = _policy(schema) if schema else None
    lock = folder / "genetic-v3-manifest.json"
    protocol = json.loads(lock.read_bytes()) if lock.exists() else {}
    dates = protocol.get("existing_records_only")
    rows = {}
    with file.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, strict=True):
            label = row["candidate_id"]
            sparse = json.loads(label)
            _require(
                isinstance(sparse, dict)
                and bool(sparse)
                and all(isinstance(v, (bool, float, int, str)) for v in sparse.values()),
                "V3 candidate",
            )
            cid = token(sparse)
            _require(cid not in rows, "duplicate V3 audit row")
            _require(
                any(
                    row.get(k)
                    for k in ("train_sharpe_fitness", "train_portfolio_bp", "total_return")
                ),
                "missing V3 training evidence",
            )
            raw = [None, None]
            fitness = (
                [float(row[k]) for k in ("train_sharpe_fitness", "train_calmar_fitness")]
                if row.get("train_sharpe_fitness") and row.get("train_calmar_fitness")
                else None
            )
            if frozen:
                record = frozen["finalists"][label]["record"]
                _require(
                    encode(record["candidate"]) == encode(sparse) and fitness == record["fitness"],
                    "V3 audit join",
                )
                raw = record["raw"]
            genes = sparse
            if policy:
                genes, _, identity = effective(policy, sparse)
                _require(identity == cid, "V3 sparse identity")
            metrics = {
                k: float(row[v]) if row.get(v) else None
                for k, v in dict(
                    portfolio="total_return",
                    bp="train_portfolio_bp",
                    turnover="turnover",
                    exposure="mean_stock_weight",
                    active="active_total_return",
                    trades="trades",
                ).items()
            }
            rows[cid] = dict(
                id=cid,
                genes=genes,
                configId=cid,
                source="v3",
                mask={k: v is not None for k, v in genes.items()} if policy else None,
                sparseOnly=not policy,
                ancestryKnown=False,
                validation="retrospective"
                if any(
                    row.get(k)
                    for k in ("window", "relative", "later_sharpe_delta", "later_calmar_delta")
                )
                else "unknown",
                validationHistory=[row],
                sharpe=raw[0],
                calmar=raw[1],
                fitness=fitness,
                **metrics,
            )
    if frozen:
        _require(len(rows) == len(frozen["finalists"]), "V3 finalist count")
    context = dict(
        digest="v3:" + token([protocol, schema, sorted(rows)]),
        training=protocol.get("train"),
        knownThrough=dates[-1] if dates else None,
        retrospectiveDates=dates,
        engine=frozen.get("engine") if frozen else None,
        domain=schema,
    )
    return _legacy("finalist-audit-v3", context, [dict(arm="audit", seed=None, candidates=rows)])


def extract(path, version):
    loader = {"v2": _v2, "v3": _v3, "v4": _v4}.get(version)
    if not loader:
        raise ValueError("Expected v2, v3 or v4")
    try:
        return loader(path)
    except (csv.Error, StopIteration) as exc:
        raise ValueError("Incomplete historical evidence") from exc
