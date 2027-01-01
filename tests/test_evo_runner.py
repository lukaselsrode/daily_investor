"""Fixture-only V5 scheduler tests. No panel, simulator or live archive."""

import json
import multiprocessing as mp
import os
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from types import SimpleNamespace

import pytest

from research import evolution
from research.evolution import runner
from research.v4_base import stream, token
from research.v4_store import Journal, events, project
from research.v4_worker import fixture

FIELD = "candidate_selection.min_momentum_score"


def _genome(z, pin=True):
    genes = {FIELD: z, "pin": pin, "inactive": None}
    return dict(
        genes=genes, configId=token(genes), mask={k: v is not None for k, v in genes.items()}
    )


def _canonical(genes, options):
    full = genes | options["fields"]
    return full, {k: v for k, v in full.items() if v is not None}, token(full)


def _campaign(home, name="fixture", *, digest="panel-A", **overrides):
    path = home / "campaigns" / name
    path.mkdir(parents=True)
    options = (
        dict(
            arms=["F"],
            seeds=[17],
            islands=2,
            capacity=2,
            rounds=3,
            batch=2,
            interval=1,
            isolation=1,
            migrants=1,
            selection="crowdingSlot",
            fields={"pin": True},
            cache=True,
            workers=2,
            retries=1,
            limit=20,
            seconds=60,
        )
        | overrides
    )
    rows = [
        dict(
            _genome(z),
            island=i // 2,
            slot=i % 2,
            source=source,
            key=f"k{i}",
            name=f"founder{i}",
            diff=[FIELD],
        )
        for i, (z, source) in enumerate(
            [(0.15, "variant"), (0.3, "manual"), (0.3, "random"), (-0.1, "archive")]
        )
    ]
    rows[0]["variantOf"] = "k3"
    rows[3]["sourceUid"] = "old/F/42/B27"
    manifest = dict(
        id=name,
        kind="training",
        options=options,
        limit=options["limit"],
        founders={str(seed): rows for seed in options["seeds"]},
        reference=_genome(0.1, False),
        context=dict(digest=digest, baseline="fixture"),
    )
    (path / "manifest.json").write_text(json.dumps(manifest))
    return path


def _reproduce(members, candidates, seed, generation, arm, roles, options):
    return [
        dict(
            _genome(stream(seed, "test", generation, i).random()),
            id=f"{chr(65 + i)}{2 + generation:02}",
            born=generation,
            slot=0,
            origin=i,
            role=roles[i],
            operator="small",
            mutation={},
            changes=[FIELD],
            inheritance={},
            parents=[group[0]],
            status="queued",
        )
        for i, group in enumerate(members)
    ]


def _initialize(context):
    assert context["baseline"] == "fixture"


def _evaluate(task):
    if task["anchor"] is None:
        assert task == {"candidate": {}, "anchor": None}
    else:
        assert task["anchor"] == 0.5 and task["candidate"]["pin"] is True
        assert "inactive" not in task["candidate"]
    return fixture(task)


def _slow(task):
    time.sleep(60)
    return _evaluate(task)


@contextmanager
def _threads(j):
    initialize, evaluate = runner._backend()
    with ThreadPoolExecutor(
        max_workers=j.options["workers"], initializer=initialize, initargs=(j.manifest["context"],)
    ) as pool:
        yield pool, evaluate


@pytest.fixture
def lab(tmp_path, monkeypatch):
    cache, ingested, lookups = {}, [], []

    def ingest(home, manifest, bundle, results):
        assert home == tmp_path
        path = home / "campaigns" / manifest["id"]
        assert project(events(path))["status"] == "running"
        assert all("heldRuns" in value for value in results.values())
        assert manifest["reference"]["configId"] in results
        ingested.append((bundle, results))
        for cid, value in results.items():
            cache[manifest["context"]["digest"], cid] = value

    def lookup(home, digest, cid):
        assert home == tmp_path
        lookups.append((digest, cid))
        return cache.get((digest, cid))

    archive = SimpleNamespace(lookup=lookup, ingest=ingest)
    engine = SimpleNamespace(
        roles=lambda options, arm, seed: ["Mixed"] * options["islands"], reproduce=_reproduce
    )
    for name, module in [
        ("archive", archive),
        ("engine", engine),
        ("seeding", SimpleNamespace(canonical=_canonical)),
    ]:
        monkeypatch.setattr(evolution, name, module, raising=False)
    monkeypatch.setattr(runner, "_backend", lambda: (_initialize, _evaluate))
    return SimpleNamespace(home=tmp_path, archive=archive, lookups=lookups, ingested=ingested)


@pytest.fixture
def fast(lab, monkeypatch):
    monkeypatch.setattr(runner, "_workers", _threads)
    return lab


def test_spawn_bounded_barrier_reuse_and_observation(lab):
    path = _campaign(lab.home, arms=["D", "F"], seeds=[17, 44])
    result = runner.execute(path)
    history = events(path)
    assert result == project(history) == runner.execute(path, resume=True)
    assert events(path)["seq"] == result["seq"]
    assert result["status"] == "completed" and len(lab.ingested) == 1
    stats = result["stats"]
    assert stats["finished"] == 40 and stats["calls"] == 16 and stats["hits"] == 25
    assert stats["referenceCalls"] == 1 and stats["remaining"] == 4 and stats["workers"] == 0
    assert max(e["stats"]["workers"] for e in history["events"]) == 2
    assert not any(k in json.dumps(history) for k in ("heldRuns", "transactions"))
    d, _, f, _ = result["runs"]
    assert d["founders"] == f["founders"]
    assert all(frame["phase"] not in ("before", "after") for frame in d["frames"])
    assert [(frame["generation"], frame["phase"]) for frame in f["frames"]] == [
        (0, "initial"),
        (1, "selected"),
        (2, "before"),
        (2, "after"),
        (3, "selected"),
    ]
    assert d["candidates"]["B02"]["sourceUid"] == "old/F/42/B27"
    assert d["candidates"]["A01"]["parents"] == ["B02"]
    assert (
        d["candidates"]["B01"]["cache"]
        and d["candidates"]["B01"]["attemptId"] == d["candidates"]["A02"]["attemptId"]
    )
    starts = [
        (e["id"], e["status"])
        for e in history["events"]
        if e["type"] == "progress" and not e["generation"]
    ]
    assert starts.index(("B02", "complete")) < starts.index(("A01", "running"))
    assert starts.index(("A02", "complete")) < starts.index(("A01", "running"))
    assert d["candidates"]["A01"]["bp"] == pytest.approx(
        10000
        * (
            _evaluate({"candidate": {FIELD: 0.15, "pin": True}, "anchor": 0.5})["portfolio"]
            - fixture({"candidate": {}})["portfolio"]
        )
    )


def test_context_exact_hits_and_disable(fast):
    first = runner.execute(_campaign(fast.home))
    warm = runner.execute(_campaign(fast.home, "warm", limit=0))
    assert warm["stats"]["calls"] == warm["stats"]["referenceCalls"] == 0
    assert warm["stats"]["finished"] == warm["stats"]["hits"] == warm["stats"]["archiveHits"] == 10
    assert fast.ingested[0][1] == fast.ingested[1][1]
    assert all(c["attemptId"] is None for c in warm["runs"][0]["candidates"].values())
    other = runner.execute(_campaign(fast.home, "new-data", digest="panel-B"))
    assert first["stats"]["calls"] == other["stats"]["calls"] == 10
    assert {digest for digest, _ in fast.lookups} == {"panel-A", "panel-B"}
    fast.lookups.clear()
    uncached = runner.execute(_campaign(fast.home, "no-cache", cache=False))
    assert not fast.lookups and uncached["stats"]["calls"] == 10


@pytest.mark.parametrize("point", ["before", "after", "births", "done", "archive"])
def test_interrupt_and_resume_identical_selection(fast, monkeypatch, point):
    base = runner.execute(_campaign(fast.home, "clean", cache=False))
    path = _campaign(fast.home, cache=False)
    emit = runner._Journal.emit

    def stop(j, typ, *args, **kwargs):
        if (
            point == "done"
            and typ == "progress"
            and kwargs["status"] == "complete"
            and kwargs["id"] == "A01"
        ):
            raise KeyboardInterrupt  # committed result but no acknowledgement
        emit(j, typ, *args, **kwargs)
        if (
            (typ == "frame" and kwargs["frame"]["phase"] == point)
            or typ == point
            or (point == "archive" and kwargs.get("phase") == point)
        ):
            raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(runner._Journal, "emit", stop)
        with pytest.raises(KeyboardInterrupt):
            runner.execute(path)
    assert project(events(path))["status"] == "interrupted"
    resumed = runner.execute(path, resume=True)
    assert resumed["runs"][0]["frames"] == base["runs"][0]["frames"]
    assert resumed["runs"][0]["candidates"] == base["runs"][0]["candidates"]
    assert resumed["stats"]["calls"] == base["stats"]["calls"] == 10
    assert resumed["stats"]["finished"] == 10 and resumed["stats"]["hits"] == 1


def _stalled_worker(pipe):
    runner._start_worker(_initialize, {"baseline": "fixture"})
    pipe.send("ready")
    time.sleep(15)
    pipe.send("orphan")


def _crash(path, pipe):
    manifest = json.loads((path / "manifest.json").read_text())
    j = runner._Journal(path, manifest)
    j.restore()
    j.emit("status", status="running")
    j.reserve(j.ref_id, "audit", "reference")
    mp.get_context("spawn").Process(target=_stalled_worker, args=(pipe,)).start()
    if pipe.poll(30):
        pipe.recv()
    os._exit(23)  # no Python cleanup, no progress event, no refund


def test_dead_writer_and_charged_retry(fast):
    path = _campaign(fast.home)
    monitor, pipe = mp.Pipe()
    child = mp.get_context("spawn").Process(target=_crash, args=(path, pipe))
    child.start()
    pipe.close()
    assert monitor.poll(30) and monitor.recv() == "ready"
    monitor.send("crash")
    child.join(timeout=30)
    assert child.exitcode == 23
    assert monitor.poll(5)
    with pytest.raises(EOFError):  # the stalled worker also exited
        monitor.recv()
    monitor.close()
    stats = runner.execute(path, resume=True)["stats"]
    assert stats["calls"] == 11 and stats["referenceCalls"] == 2
    assert stats["failures"] == stats["retries"] == 1
    with closing(sqlite3.connect(path / "ledger.sqlite")) as db:
        assert db.execute("select status from attempts where id=1").fetchone() == ("interrupted",)


def test_lock_manifest_and_corrupt_cache(fast):
    path = _campaign(fast.home)
    file = path / "manifest.json"
    manifest = json.loads(file.read_text())
    with closing(Journal(path, manifest)) as j:
        with pytest.raises(ValueError, match="writer"):
            runner.execute(path, resume=True)
        j.done(
            j.reserve(manifest["reference"]["configId"], "audit", "reference"),
            manifest["reference"]["configId"],
            fixture({"candidate": {}}),
        )
        with j.db:
            j.db.execute("update results set checksum='bad'")
    with pytest.raises(ValueError, match="resume"):
        runner.execute(path)
    file.write_text(json.dumps(manifest | {"limit": 300}))
    with pytest.raises(ValueError, match="changed protocol"):
        runner.execute(path, resume=True)
    file.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="corrupt cache"):
        runner.execute(path, resume=True)
    assert not fast.ingested


def test_no_partial_generation_or_cap_reset(fast):
    path = _campaign(fast.home, limit=3)
    for resume in (False, True):
        with pytest.raises(ValueError, match="call ceiling"):
            runner.execute(path, resume=resume)
        bundle = project(events(path))
        assert bundle["status"] == "failed" and bundle["stats"]["calls"] == 3
        assert bundle["stats"]["finished"] == 3 and bundle["stats"]["workers"] == 0
        assert not bundle["runs"][0]["frames"] and not fast.ingested


def test_retry_bound_and_no_bad_results(fast, monkeypatch):
    path = _campaign(fast.home)
    monkeypatch.setattr(
        runner, "_backend", lambda: (_initialize, lambda task: {"portfolio": float("nan")})
    )
    for resume in (False, True):
        with pytest.raises(ValueError, match=r"evaluation failed|retry limit"):
            runner.execute(path, resume=resume)
        stats = project(events(path))["stats"]
        assert stats["failures"] == stats["calls"] == 2 and stats["retries"] == 1
        assert not fast.ingested and not stats["finished"]


def test_deadline_kills_spawn_and_no_reset(lab, monkeypatch):
    path = _campaign(lab.home, seconds=0.5)
    monkeypatch.setattr(runner, "_backend", lambda: (_initialize, _slow))
    started = time.monotonic()
    for resume in (False, True):
        with pytest.raises(ValueError, match="wall-time"):
            runner.execute(path, resume=resume)
        stats = project(events(path))["stats"]
        assert stats["calls"] == stats["failures"] == 1 and stats["workers"] == 0
    assert time.monotonic() - started < 15 and not lab.ingested


def test_archive_retry_no_retraining(fast, monkeypatch):
    path = _campaign(fast.home)
    with monkeypatch.context() as m:

        def fail(*args):
            raise ValueError("archive unavailable")

        m.setattr(fast.archive, "ingest", fail)
        with pytest.raises(ValueError, match="archive unavailable"):
            runner.execute(path)
    before = project(events(path))
    assert before["status"] == "failed" and not fast.ingested
    after = runner.execute(path, resume=True)
    assert after["status"] == "completed" and len(fast.ingested) == 1
    assert before["runs"] == after["runs"] and before["stats"]["calls"] == after["stats"]["calls"]


def test_archive_commit_gap_and_exact_reuse(tmp_path, monkeypatch):
    """Use the real temp SQLite archive, seeder and frozen context; fixture scores only."""
    from research.evolution import archive, planning

    def clones(members, candidates, seed, generation, arm, roles, options):
        return [
            {k: candidates[group[0]][k] for k in ("genes", "mask", "configId")}
            | dict(
                id=f"{chr(65 + i)}03",
                born=1,
                slot=0,
                origin=i,
                role=roles[i],
                operator="clone",
                mutation={},
                changes=[],
                inheritance={},
                parents=[group[0]],
                status="queued",
            )
            for i, group in enumerate(members)
        ]

    engine = SimpleNamespace(
        validate=lambda options: None, roles=lambda *_: ["Mixed", "Mixed"], reproduce=clones
    )
    monkeypatch.setattr(evolution, "engine", engine, raising=False)
    monkeypatch.setattr(
        planning.worker,
        "describe",
        lambda *_: dict(dataset="fixture", start="2022-01-03", end="2024-01-02"),
    )
    monkeypatch.setattr(planning.worker, "environment", lambda: {"fixture": True})
    monkeypatch.setattr(runner, "_workers", _threads)
    monkeypatch.setattr(runner, "_backend", lambda: (None, fixture))

    def plan(name, **overrides):
        opts = dict(
            id=name,
            islands=2,
            capacity=2,
            rounds=1,
            batch=2,
            finalists=2,
            limit=4,
            allocation=dict(incumbent=1, variant=1, broad=2),
        )
        manifest = planning.plan(tmp_path, opts | overrides)
        path = tmp_path / "campaigns" / name
        path.mkdir(parents=True)
        (path / "manifest.json").write_text(json.dumps(manifest))
        return path

    first = plan("first")
    ingest = archive.ingest

    def stop(*args):
        ingest(*args)
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(archive, "ingest", stop)
        with pytest.raises(KeyboardInterrupt):
            runner.execute(first)
    assert archive.storage(tmp_path)["individuals"] == 6
    assert project(events(first))["status"] == "interrupted"
    resumed = runner.execute(first, resume=True)
    assert resumed["status"] == "completed" and resumed["stats"]["calls"] == 4
    assert archive.storage(tmp_path)["individuals"] == 6
    warm = runner.execute(plan("warm", limit=1))
    assert warm["stats"]["calls"] == 0 and warm["stats"]["archiveHits"] == 4
    assert archive.storage(tmp_path)["individuals"] == 12

    invalid = plan("invalid")
    file = invalid / "manifest.json"
    manifest = json.loads(file.read_text())
    manifest["context"]["panel"]["dataset"] = "different-data"
    file.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="evaluation context"):
        runner.execute(invalid)
    assert not (invalid / "ledger.sqlite").exists()
