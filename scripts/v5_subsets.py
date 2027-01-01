"""Audit V4 training subsets, never resume or modify the original campaign.

PYTHONPATH=src .venv/bin/python scripts/v5_subsets.py PATH --plan
PYTHONPATH=src .venv/bin/python scripts/v5_subsets.py PATH --execute --budget N --output NEW_DIR

PATH is the closed V4 campaign or its ledger.sqlite. Only --execute may start
an isolated historical worker. The separate call cap includes failed attempts.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import research

# For an optional rescore, start with PYTHONPATH=/trusted/frozen-v4/src:src.
# Keep the pinned historical simulator first, but use the V5 ledger reader.
if __name__ in {"__main__", "__mp_main__"}:
    research.__path__.append(str(Path(__file__).resolve().parents[1] / "src/research"))

from research.evolution.interactions import interventions, subsets, summarize

_F = ("F/42/B27", "F/7/B23", "F/21/C39", "F/99/B39")
_CONTROL = "E/7/C25"
_CAP = "candidate_selection.max_candidates"
_MOMENTUM = "candidate_selection.min_momentum_score"


def _reference_book(directory, ref):
    """Reuse the separate V4 accounting probe if present, never charge for a replay."""
    from research.evolution.archive_store import sealed
    from research.v4_base import token

    with sealed(directory / "ledger.sqlite") as db:
        record = db.execute(
            """select r.body, r.checksum, a.identity, a.status from results r
               left join attempts a on a.id=r.attempt where r.identity='book:incumbent'"""
        ).fetchone()
    if not record:
        return None
    body, checksum, identity, status = record
    probe = json.loads(body)
    if (identity, status, checksum) != ("book:incumbent", "complete", token(probe)) or any(
        probe[k] != ref[k] for k in ("portfolio", "raw", "fitness", "turnover", "tradePattern")
    ):
        raise ValueError("Invalid V4 reference book or charge")
    return probe["book"]


def _read(directory):
    from research.evolution.archive_history import extract
    from research.v3_records import SCOPE, locked
    from research.v4_base import effective, token
    from tuning.genetic.ladder import FIELDS
    from tuning.genetic.run import Policy
    from tuning.genetic.types import Gene

    # Use the sealed, immutable journal reader, not an imported archive or replay.
    m, bundle, results = extract(directory, "v4")
    lock = locked()
    if (m["kind"], m["scope"], m["training"], m["trainDigest"]) != (
        "training",
        SCOPE,
        lock["train"],
        lock["train_digest"],
    ):
        raise ValueError("Expected the pinned V4 training prefix")
    schema = None
    for seed in m["seeds"]:
        name = f"founders-{seed}.json"
        if type(seed) is not int or name not in m["files"]:
            raise ValueError("Missing frozen V4 domain")
        source = json.loads((directory / name).read_bytes())
        if schema is None:
            schema = source["domain"]
        if source["pins"] or token(schema) != source["domainId"] or source["domain"] != schema:
            raise ValueError("Inconsistent frozen V4 domain")
    if not schema or set(schema) != set(FIELDS):
        raise ValueError("Expected V4's restricted domain")
    domain = {k: Gene(**v) for k, v in schema.items()}
    policy = Policy(domain, list(domain), {})
    baseline, _, ref_id = effective(policy, {})
    if not results[ref_id]["feasible"]:
        raise ValueError("Infeasible reference")
    results[ref_id]["book"] = _reference_book(directory, results[ref_id])
    candidates = {
        f"{run['arm']}/{run['seed']}/{name}": c
        for run in bundle["runs"]
        for name, c in run["candidates"].items()
    }
    designs, settings = {}, {}
    for name in (*_F, _CONTROL):
        if name not in candidates:
            raise ValueError(f"Missing V4 target: {name}")
        target = candidates[name]
        genes = target["genes"]
        if name == _CONTROL and genes != baseline | {_CAP: 11, _MOMENTUM: 0.1349831834102038}:
            raise ValueError("E/7/C25 regression genome drift")
        changes = interventions(genes, baseline)
        corners = {}
        for subset, proposed in subsets(changes, baseline):
            full, sparse, cid = effective(policy, proposed)
            if token(full) != token(proposed):
                raise ValueError(f"Invalid subset mask for {name}")
            corners[subset] = cid
            settings[cid] = sparse
        if corners[tuple(changes)] != target["configId"] or len(set(corners.values())) != len(
            corners
        ):
            raise ValueError(f"V4 subset identity mismatch for {name}")
        designs[name] = changes, corners
    return m, baseline, designs, settings, {cid: results[cid] for cid in settings if cid in results}


def _counts(ids, cached):
    return dict(
        distinct=len(ids), measured=len(ids & cached.keys()), missing=len(ids - cached.keys())
    )


def _worker(m):
    from research import v4_worker

    if not hasattr(v4_worker, "initialize"):
        raise ValueError("Historical worker drift: use frozen V4 sources before src in PYTHONPATH")
    from research.v3_records import SCOPE, _env
    from research.v4_campaign import sources
    from tuning.genetic import scoring

    # Check actual engine bytes under the recorded revision, just as in V3's
    # evidence audit. The independent worker still checks its own current HEAD.
    if m["sources"] != sources() or _env(m["commit"]) != m["env"]:
        raise ValueError("Historical V4 worker, simulator, config or runtime drift")
    v4_worker.initialize(scoring.environment(SCOPE))


def _execute(m, output, plan, settings, anchor):
    from research import v4_worker

    if not hasattr(v4_worker, "evaluate"):
        raise ValueError("Use frozen V4 sources before src in PYTHONPATH")
    evaluate = v4_worker.evaluate
    from tuning.genetic.run import key

    output.mkdir(parents=True, exist_ok=False)
    (output / "plan.json").write_text(key(plan))
    charged = plan["scheduled"]
    if not charged:
        return {}
    fresh = {}
    with ProcessPoolExecutor(
        1, mp_context=mp.get_context("spawn"), initializer=_worker, initargs=(m,)
    ) as pool:
        for i, cid in enumerate(charged, 1):
            task = dict(candidate=settings[cid], anchor=anchor, details=plan["pairedBooks"])
            with (output / f"{cid}.task.json").open("x") as f:
                f.write(key(dict(ordinal=i, configId=cid, task=task)))
            try:
                result = pool.submit(evaluate, task).result()
            except Exception as exc:
                raise ValueError(
                    f"Historical worker failed on attempt {i}; no retry: {exc}"
                ) from exc
            (output / f"{cid}.json").write_text(key(result))
            fresh[cid] = result
    return fresh


def _reports(m, designs, cached, fresh):
    results = cached | fresh
    reports = {}
    for name, (changes, corners) in designs.items():
        measured = {s: results[cid] for s, cid in corners.items() if cid in results}
        report = summarize(changes, measured)
        for row in report["rows"]:
            cid = corners[tuple(row["subset"])]
            row.update(configId=cid, source="ledger" if cid in cached else "diagnostic")
        reports[name] = dict(
            uid=f"{m['id']}/{name}", interventions=changes, total=len(corners), **report
        )
    return reports


def _regression(report):
    observed = {tuple(row["subset"]): row["metrics"]["bp"] for row in report["rows"]}
    actual = dict(
        incumbent=observed[()],
        cap=observed.get((_CAP,)),
        momentum=observed.get((_MOMENTUM,)),
        combined=report["combined"]["bp"],
        interaction=report["interaction"]["bp"] if report["interaction"] else None,
    )
    expected = dict(incumbent=0, cap=93.33, momentum=3.84, combined=114.33, interaction=17.16)
    complete = all(x is not None for x in actual.values())
    matches = all(abs(actual[k] - v) <= 0.02 for k, v in expected.items()) if complete else None
    return dict(observedBp=actual, approximateReferenceBp=expected, within002Bp=matches)


def diagnose(path: Path, *, execute=False, budget=0, output: Path | None = None) -> dict:
    """Bound only new measurements, not distinct previously charged V4 cache hits."""
    from research.v4_base import token
    from tuning.genetic.run import key

    if type(budget) is not int or (execute and (budget <= 0 or not output)):
        raise ValueError("Execution requires positive --budget and a new --output directory")
    if not execute and (budget or output):
        raise ValueError("--plan is read-only; --budget and --output require --execute")
    path = path.resolve()
    if not path.is_dir() and path.name != "ledger.sqlite":
        raise ValueError("Expected a V4 campaign directory or ledger.sqlite")
    directory = path if path.is_dir() else path.parent
    if output:
        output = output.resolve()
        if output.is_relative_to(directory) or output.exists():
            raise ValueError("Output must be a new directory outside the V4 campaign")
    try:
        m, baseline, designs, settings, cached = _read(directory)
        f_ids = {cid for name in _F for cid in designs[name][1].values()}
        counts = _counts(f_ids, cached)
        combined = _counts(set(settings), cached)
        expected = dict(distinct=40, measured=11, missing=29)
        missing = [cid for cid in settings if cid not in cached]
        plan = dict(
            kind="retrospective",
            validation="Training only; insufficient evidence for promotion",
            campaign=m["id"],
            context=m["context"],
            baseline=baseline,
            pairedBooks=bool(cached[token({})].get("book")),
            counts=counts,
            includingRegression=combined,
            previousClaim=expected,
            matchesPrevious=counts == expected,
            matchesIncludingRegression=combined == expected,
            budget=budget,
            scheduled=missing[:budget],
            missing=missing,
            settings=settings,
            targets={
                name: [dict(subset=list(s), configId=cid) for s, cid in corners.items()]
                for name, (_, corners) in designs.items()
            },
        )
        fresh = {}
        if execute:
            print(
                f"Separate V4 training diagnostic: {len(plan['scheduled'])} calls; cap {budget}",
                flush=True,
            )
            fresh = _execute(m, output, plan, settings, cached[token({})]["turnover"])
        reports = _reports(m, designs, cached, fresh)
        report = dict(
            **plan,
            calls=len(fresh),
            remaining=len(missing) - len(fresh),
            reports=reports,
            regression=_regression(reports[_CONTROL]),
        )
        if execute:
            (output / "analysis.json").write_text(key(report))
        return report
    except (OSError, sqlite3.Error, TypeError, KeyError, IndexError) as exc:
        raise ValueError(f"V4 diagnostic failed: {exc}") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--execute", action="store_true")
    parser.add_argument("--budget", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        report = diagnose(args.path, execute=args.execute, budget=args.budget, output=args.output)
    except ValueError as exc:
        parser.error(str(exc))
    summary = {
        k: report[k]
        for k in (
            "campaign",
            "validation",
            "counts",
            "includingRegression",
            "previousClaim",
            "matchesPrevious",
            "matchesIncludingRegression",
            "calls",
            "remaining",
            "regression",
        )
    }
    summary["byTarget"] = {
        name: {k: r[k] for k in ("total", "measured", "combined", "interaction")}
        for name, r in report["reports"].items()
    }
    if args.execute:
        summary["path"] = str(args.output.resolve() / "analysis.json")
    else:
        summary["missing"] = report["missing"]
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
