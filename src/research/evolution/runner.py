"""Single-writer V5 training scheduler. Only the parent touches campaign storage.

The frozen manifest, counter-based engine streams, committed births and frames are
our checkpoint. Worker completion order affects progress, never selection. Failed
or unacknowledged reservations consume both the call and per-genome retry budgets.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import time
from collections import defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import closing, contextmanager
from pathlib import Path
from threading import Thread

from research.v4_base import token
from research.v4_store import Journal, events, project
from tuning.genetic.run import key

_FINISHED = ("cached", "complete")


class _Journal(Journal):
    """V4 transactions, checksums and writer lock, with V5 live counters."""

    def restore(self):
        self.home = self.path.parent.parent
        self.options = self.manifest["options"]
        self.ref_id = self.manifest["reference"]["configId"]
        self.attempts = dict(
            self.db.execute("select identity,count(*) from attempts group by identity")
        )
        self.db.execute("create table if not exists submissions(attempt integer primary key)")
        self.submitted = self.db.execute("select count(*) from submissions").fetchone()[0]
        self.completed_calls = self.db.execute(
            "select count(*) from attempts where status='complete'"
        ).fetchone()[0]
        self.archive_hits = self.db.execute(
            "select count(*) from results where attempt is null"
        ).fetchone()[0]
        # Journal reclassifies lost reservations as failures. As in V2, charge
        # the gap for unverified work, but not for idle time between frames.
        if self.state["status"] == "running" and self.failures > self.state["stats"]["failures"]:
            (body,) = self.db.execute(
                "select body from events order by seq desc limit 1"
            ).fetchone()
            self.previous += max(0.0, time.time() - json.loads(body)["ts"])

    def remaining_time(self):
        left = self.options["seconds"] - self.previous - (time.monotonic() - self.start)
        if left <= 0:
            raise ValueError("campaign wall-time limit reached")
        return left

    def emit(self, typ, run=None, g=0, phase="evaluation", **extra):
        # Keep the V4 project()/events() contract: counters belong to the same
        # committed record as the transition, not a second mutable status file.
        stats = dict(
            elapsed=time.monotonic() - self.start + self.previous,
            calls=self.calls,
            reserved=self.calls,
            submitted=self.submitted,
            completedCalls=self.completed_calls,
            unconfirmed=self.calls - self.completed_calls,
            hits=self.hits,
            failures=self.failures,
            finished=self.finished,
            workers=self.busy,
            maxWorkers=self.options["workers"],
            remaining=self.limit - self.calls,
            referenceCalls=self.attempts.get(self.ref_id, 0),
            retries=self.calls - len(self.attempts),
            archiveHits=self.archive_hits,
        )
        if typ == "run":
            extra["run"] = extra.pop("payload")
        record = dict(
            type=typ,
            kind=self.manifest["kind"],
            campaign=self.path.name,
            seq=self.seq + 1,
            ts=time.time(),
            generation=g,
            phase=phase,
            stats=stats,
            **{k: (run or {}).get(k) for k in ("arm", "seed", "experiment", "runId")},
            **extra,
        )
        with self.db:
            self.db.execute("insert into events values(?,?)", (record["seq"], key(record)))
        self.seq += 1

    def cached(self, cid):
        """Persist exact external hits locally before acknowledging any birth."""
        result = self.get(cid)
        if result is None and self.options["cache"]:
            from . import archive

            result = archive.lookup(self.home, self.manifest["context"]["digest"], cid)
            if result is not None:
                _check_result(result)
                with self.db:
                    self.db.execute(
                        "insert into results values(?,?,?,NULL)", (cid, key(result), token(result))
                    )
                self.archive_hits += 1
        return result

    def interrupt(self):
        with self.db:
            cur = self.db.execute("update attempts set status='interrupted' where status='running'")
        self.failures += cur.rowcount
        self.busy = 0
        # An interrupt can land between preparing an event and committing it.
        # Only committed acknowledgements count as completed proposal slots.
        self.finished, self.hits = self.db.execute(
            """select count(*), count(*) filter (where json_extract(body,'$.status')='cached')
               from events where json_extract(body,'$.type')='progress'
               and json_extract(body,'$.status') in ('complete','cached')"""
        ).fetchone()


def _check_result(result):
    key(result)  # reject NaNs and non-JSON worker payloads before committing
    if (
        not isinstance(result, dict)
        or not {
            "fitness",
            "feasible",
            "pattern",
            "tradePattern",
            "heldRuns",
            "portfolio",
            "turnover",
            "sharpe",
            "calmar",
        }
        <= result.keys()
        or result.get("failed")
        or not isinstance(result["fitness"], (list, tuple))
        or len(result["fitness"]) != 2
        or not isinstance(result["heldRuns"], list)
        or token(result["heldRuns"]) != result["pattern"]
        or {"id", "genes", "configId", "parents", "sourceUid", "status"} & result.keys()
    ):
        raise ValueError("incomplete evaluation result")


def _backend():
    from . import worker

    return worker.initialize, worker.evaluate


def _start_worker(initialize, context):
    # A killed scheduler cannot shut down its pool. A spawned worker owns no
    # journal or archive handles and must not outlive that scheduler on resume.
    parent = mp.parent_process()

    def watch_writer():
        parent.join()
        os._exit(1)

    if parent is not None:
        Thread(target=watch_writer, daemon=True).start()
    initialize(context)


@contextmanager
def _workers(j):
    initialize, evaluate = _backend()
    # ProcessPoolExecutor starts processes only on submit (not for cache hits).
    pool = ProcessPoolExecutor(
        max_workers=j.options["workers"],
        mp_context=mp.get_context("spawn"),
        initializer=_start_worker,
        initargs=(initialize, j.manifest["context"]),
    )
    try:
        yield pool, evaluate
    except BaseException:
        if hasattr(pool, "kill_workers"):
            pool.kill_workers()
        else:  # Python 3.10-3.13, as in tuning.genetic.scheduler
            for worker in list(pool._processes.values()):
                worker.kill()
            pool.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        pool.shutdown()


def _progress(j, run, g, name, status, attempt, **extra):
    if run is None:
        j.emit(
            "status", status="running", phase="reference", referenceStatus=status, attempt=attempt
        )
        return
    c = run["candidates"][name]
    j.emit(
        "progress",
        run,
        g,
        id=name,
        status=status,
        attempt=attempt,
        island=c["origin"],
        slot=c["slot"],
        parents=c["parents"],
        **extra,
    )


def _dispatch(j, workers, queue, run, g, finish):
    """Bound submitted work as well as process count. Drain the last paid wave."""
    pool, evaluate = workers
    pending = {}
    while queue or pending:
        while queue and len(pending) < j.options["workers"] and j.calls < j.limit:
            j.remaining_time()
            cid, name, task = queue.popleft()
            attempt = j.attempts.get(cid, 0) + 1
            if attempt > 1 + j.options["retries"]:
                raise ValueError(f"retry limit reached for {name}")
            num = j.reserve(cid, run["runId"] if run else "audit", name)
            j.attempts[cid] = attempt
            _progress(j, run, g, name, "retrying" if attempt > 1 else "running", attempt)
            j.remaining_time()
            pending[pool.submit(evaluate, task)] = (num, cid, name, task, attempt)
            with j.db:
                j.db.execute("insert into submissions values(?)", (num,))
            j.submitted += 1
        if not pending:
            raise ValueError("call ceiling reached")
        done, _ = wait(pending, timeout=j.remaining_time(), return_when=FIRST_COMPLETED)
        if not done:
            raise ValueError("campaign wall-time limit reached")
        for future in sorted(done, key=lambda f: pending[f][0]):
            num, cid, name, task, attempt = pending.pop(future)
            try:
                result = future.result()
                _check_result(result)
            except Exception as exc:
                # Never write exception payloads (e.g. paths/credentials) to the timeline.
                j.done(num, cid, error=type(exc).__name__)
                _progress(j, run, g, name, "failed", attempt)
                if isinstance(exc, BrokenProcessPool):
                    # A dead pool cannot accept a retry. Preserve any remaining
                    # attempts for an explicit resume with a fresh pool.
                    raise ValueError("worker process lost; resume with a fresh pool") from exc
                if attempt > j.options["retries"]:
                    raise ValueError(f"evaluation failed for {name}: {type(exc).__name__}") from exc
                queue.appendleft((cid, name, task))
                continue
            j.done(num, cid, result)
            j.completed_calls += 1
            finish(cid, result, name, num)


def _reference(j, workers):
    ref = j.cached(j.ref_id)
    if ref is None:
        tasks = deque([(j.ref_id, "reference", dict(candidate={}, anchor=None))])
        _dispatch(j, workers, tasks, None, 0, lambda *_: None)
        ref = j.get(j.ref_id)
    _check_result(ref)
    (attempt,) = j.db.execute(
        "select attempt from results where identity=?", (j.ref_id,)
    ).fetchone()
    _progress(
        j,
        None,
        0,
        "reference",
        "complete" if attempt is not None else "cached",
        j.attempts.get(j.ref_id, 0),
    )
    return ref


def _initial(manifest, arm, seed):
    from . import engine

    options = manifest["options"]
    roles = engine.roles(options, arm, seed)
    experiment = 2 if arm in ("G", "H") else 1
    run = dict(
        arm=arm,
        seed=seed,
        experiment=experiment,
        roles=roles,
        candidates={},
        frames=[],
        founders=[],
        runId=f"{manifest['id']}-E{experiment}-{arm}-{seed}",
    )
    rows = manifest["founders"][str(seed)]
    if len(rows) != options["capacity"] * len(roles):
        raise ValueError("founders do not fill islands")
    originals = {}
    for i, row in enumerate(rows):
        island, slot = divmod(i, options["capacity"])
        if (row["island"], row["slot"]) != (island, slot):
            raise ValueError("founder placement changed")
        name = f"{chr(65 + island)}{slot + 1:02}"
        run["founders"].append(row | dict(id=name))
        if not row.get("variantOf"):
            originals[row["key"]] = name
    for row in run["founders"]:
        name, island = row["id"], row["island"]
        variant = row.get("variantOf")
        if (variant or row["source"] == "variant") and variant not in originals:
            raise ValueError("variant requires an original founder")
        run["candidates"][name] = dict(
            id=name,
            origin=island,
            born=0,
            slot=row["slot"],
            parents=[originals[variant]] if variant else [],
            genes=row["genes"],
            configId=row["configId"],
            source=row["source"],
            founderKey=row["key"],
            role=roles[island],
            operator="founder",
            changes=list(row["diff"]),
            inheritance=row.get("inheritance", {}),
            mutation=row.get("mutation", {}),
            status="queued",
            mask=row["mask"],
            name=row["name"],
            sourceUid=row.get("sourceUid"),
            variantOf=variant,
        )
    return run


def _score(j, workers, run, g, births, ref, sets):
    from research.v4_campaign import holdings, jaccard

    from . import seeding

    groups = defaultdict(list)
    tasks = {}
    for c in births:
        if c["status"] in _FINISHED:
            continue
        full, sparse, cid = seeding.canonical(c["genes"], j.options)
        if (
            cid != c["configId"]
            or token(c["genes"]) != cid
            or full != c["genes"]
            or c["mask"] != {k: v is not None for k, v in full.items()}
        ):
            raise ValueError("candidate identity changed")
        groups[cid].append(c)
        tasks[cid] = dict(candidate=sparse, anchor=ref["turnover"])

    def finish(cid, result, owner, num):
        held = holdings(result)
        for c in groups[cid]:
            name = c["id"]
            sets[name] = held
            parent = run["candidates"][c["parents"][0]] if c["parents"] else None
            cached = owner != name
            data = {
                k: v for k, v in result.items() if k not in ("heldRuns", "book", "transactions")
            }
            data.update(
                bp=10000 * (result["portfolio"] - ref["portfolio"]),
                cache=cached,
                attemptId=num,
                overlap=jaccard(held, sets[parent["id"]]) if parent else None,
                tradeChanged=result["tradePattern"] != parent["tradePattern"] if parent else None,
                holdingsChanged=held != sets[parent["id"]] if parent else None,
            )
            c.update(data, status="cached" if cached else "complete")
            j.hits += int(cached)
            j.finished += 1
            _progress(j, run, g, name, c["status"], num, result=data)

    queue = deque()
    for cid, group in groups.items():
        j.remaining_time()
        result = j.cached(cid)
        if result is None:
            queue.append((cid, group[0]["id"], tasks[cid]))
        else:
            # A crash between done() and progress must still credit the original
            # birth, not count a cache hit or rerun the simulator.
            row = j.db.execute(
                "select id,run,birth from attempts where identity=? and status='complete'", (cid,)
            ).fetchone()
            finish(
                cid,
                result,
                row[2] if row and row[1] == run["runId"] else None,
                row[0] if row else None,
            )
    _dispatch(j, workers, queue, run, g, finish)


def _exchange(options, arm, g):
    return (
        arm in ("E", "F", "H")
        and options["islands"] > 1
        and options["migrants"] > 0
        and options["isolation"] < g < options["rounds"]
        and options["interval"] > 0
        and g % options["interval"] == 0
    )


def _trajectory(j, workers, run, ref):
    from research.v4_campaign import holdings, snapshot, survival
    from research.v4_engine import migrate

    from . import engine

    options = j.options
    frames, candidates = run["frames"], run["candidates"]
    # Only current residents and an in-progress generation need expanded
    # stock-session sets. Older observations remain checksummed in results.
    residents = {name for group in frames[-1]["members"] for name in group} if frames else set()
    sets = {
        c["id"]: holdings(j.get(c["configId"]))
        for c in candidates.values()
        if c["status"] in _FINISHED
        and (not frames or c["id"] in residents or c["born"] > frames[-1]["generation"])
    }
    while (
        not frames
        or frames[-1]["generation"] < options["rounds"]
        or frames[-1]["phase"] == "before"
    ):
        j.remaining_time()
        prev = frames[-1] if frames else None
        moves, decisions = [], []
        if prev and prev["phase"] == "before":
            g = prev["generation"]
            phase = "after"
            members, moves, decisions = migrate(
                prev["members"],
                candidates,
                count=options["migrants"],
                selection=options["selection"],
            )
        else:
            g = prev["generation"] + 1 if prev else 0
            births = [c for c in candidates.values() if c["born"] == g]
            if g and not births:
                births = engine.reproduce(
                    prev["members"], candidates, run["seed"], g, run["arm"], run["roles"], options
                )
                new = {c["id"]: c for c in births}
                if (
                    len(new) != len(births)
                    or len(new) != options["batch"]
                    or new.keys() & candidates.keys()
                ):
                    raise ValueError("invalid birth IDs or batch size")
                j.emit("births", run, g, children=births)
                candidates.update(new)
            births.sort(key=lambda c: (c["origin"], c["slot"]))
            if g:
                _score(j, workers, run, g, births, ref, sets)
                members, decisions = survival(run, prev["members"], g)
                phase = "before" if _exchange(options, run["arm"], g) else "selected"
            else:
                # Two barriers even when a variant occupies an earlier island/slot.
                for variant in (False, True):
                    stage = [c for c in births if bool(c.get("variantOf")) == variant]
                    _score(j, workers, run, g, stage, ref, sets)
                members = [
                    [x["id"] for x in run["founders"] if x["island"] == i]
                    for i in range(len(run["roles"]))
                ]
                phase = "initial"
        frame = snapshot(run, g, phase, members, moves, decisions, sets)
        j.emit("frame", run, g, phase, frame=frame)
        frames.append(frame)
        sets = {name: sets[name] for group in members for name in group}


def _train(j):
    from . import archive

    runs = {(r["arm"], r["seed"]): r for r in j.state["runs"]}
    j.emit("status", status="running")
    j.remaining_time()
    with _workers(j) as workers:
        ref = _reference(j, workers)
        for arm in j.options["arms"]:
            for seed in j.options["seeds"]:
                run = runs.get((arm, seed))
                if run is None:
                    run = _initial(j.manifest, arm, seed)
                    j.emit("run", run, phase="initial", payload=run)
                _trajectory(j, workers, run, ref)
    j.remaining_time()
    j.emit("status", status="running", phase="archive")
    bundle = project(events(j.path))
    results = {cid: j.get(cid) for (cid,) in j.db.execute("select identity from results")}
    if {c["configId"] for r in bundle["runs"] for c in r["candidates"].values()} - results.keys():
        raise ValueError("missing evaluation evidence")
    archive.ingest(j.home, j.manifest, bundle, results)
    j.emit("status", status="completed")
    # Avoid decoding the full campaign again just to apply the terminal event.
    terminal = events(j.path, after=bundle["seq"])["events"][-1]
    return bundle | {k: terminal[k] for k in ("status", "stats", "seq")}


def execute(path: Path, resume=False) -> dict:
    """Run or explicitly resume a frozen training directory; never start observers."""
    try:
        manifest = json.loads((path / "manifest.json").read_text())
        options = manifest["options"]
        context = manifest["context"]
        if (
            manifest["id"] != path.name
            or manifest["kind"] != "training"
            or not isinstance(context["digest"], str)
            or not context["digest"].strip()
        ):
            raise ValueError("invalid campaign or evaluation context")
        # The service validates the full plan and dataset. Bind cache lookups
        # to the exact evaluation inputs read here, even on a zero-call run.
        if manifest.get("version") == 5 and (
            token({k: v for k, v in context.items() if k != "digest"}) != context["digest"]
            or token(context["baseline"]) != manifest["reference"]["configId"]
            or token(context["controls"]) != token(options["fields"])
        ):
            raise ValueError("evaluation context changed")
        if token(manifest["reference"]["genes"]) != manifest["reference"]["configId"]:
            raise ValueError("reference identity changed")
        if (
            type(manifest["limit"]) is not int
            or manifest["limit"] < 0
            or type(options["workers"]) is not int
            or options["workers"] < 1
            or type(options["retries"]) is not int
            or options["retries"] < 0
            or not math.isfinite(options["seconds"])
            or options["seconds"] <= 0
        ):
            raise ValueError("invalid campaign budget")
        with closing(_Journal(path, manifest, resume=resume)) as j:
            if j.state["status"] == "completed":
                return j.state
            j.restore()
            try:
                return _train(j)
            except BaseException as exc:
                j.interrupt()
                j.emit(
                    "status",
                    status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                )
                raise
    except BlockingIOError as exc:
        raise ValueError("campaign already has a writer") from exc
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"campaign execution failed: {type(exc).__name__}") from exc
