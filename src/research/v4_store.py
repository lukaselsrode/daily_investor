"""Transactional campaign journal. Public timeline contains no raw books or worker inputs."""

import fcntl
import json
import sqlite3
import time
from contextlib import closing

from research.v4_base import token
from tuning.genetic.run import key


def events(directory, after=0):
    uri = (directory / "ledger.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=2)) as db:
        rows = [
            json.loads(x)
            for (x,) in db.execute("select body from events where seq>? order by seq", (after,))
        ]
    return dict(campaign=directory.name, seq=rows[-1]["seq"] if rows else after, events=rows)


def project(history):
    runs = {}
    status = "waiting"
    kind = "training"
    stats = {}
    for e in history["events"]:
        name = e["runId"]
        typ = e["type"]
        stats = e["stats"]
        kind = e["kind"]
        if typ == "run":
            runs[name] = e["run"]
        elif typ == "births":
            runs[name]["candidates"].update({c["id"]: c for c in e["children"]})
        elif typ == "frame":
            runs[name]["frames"].append(e["frame"])
        elif typ == "progress":
            runs[name]["candidates"][e["id"]].update(e.get("result", {}), status=e["status"])
        elif typ == "status":
            status = e["status"]
    return dict(
        version=1,
        kind=kind,
        campaign=history["campaign"],
        seq=history["seq"],
        runs=list(runs.values()),
        status=status,
        stats=stats,
    )


class Journal:
    def __init__(self, path, manifest, *, resume=False):
        self.path = path
        self.manifest = manifest
        self.limit = manifest["limit"]
        self.context = token(manifest)
        self.lock = (path / ".writer").open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            self.lock.close()
            raise
        try:
            db = path / "ledger.sqlite"
            if db.exists() != resume:
                raise ValueError("Explicit resume required for existing ledger")
            self.db = sqlite3.connect(db)
            self.db.execute("pragma journal_mode=WAL")
            self.db.execute("pragma synchronous=FULL")
            if not resume:
                self.db.executescript("""create table meta(context text); create table events(seq integer primary key,body text not null);
                create table attempts(id integer primary key, identity text, run text, birth text, status text, started real, elapsed real, problem text);
                create table results(identity text primary key, body text, checksum text, attempt integer);
                create index jobs on attempts(identity);""")
                self.db.execute("insert into meta values(?)", (self.context,))
                self.db.commit()
            if self.db.execute("select context from meta").fetchone() != (self.context,):
                raise ValueError("changed protocol")
            saved = events(path)
            self.seq = saved["seq"]
            self.state = project(saved)
            self.start = time.monotonic()
            self.previous = self.state["stats"].get("elapsed", 0.0)
            self.calls = self.db.execute("select count(*) from attempts").fetchone()[0]
            self.busy = 0
            self.hits = sum(e.get("status") == "cached" for e in saved["events"])
            self.finished = sum(
                e.get("status") in ("cached", "complete")
                for e in saved["events"]
                if e["type"] == "progress"
            )
            with self.db:
                self.db.execute("update attempts set status='interrupted' where status='running'")
            self.failures = self.db.execute(
                "select count(*) from attempts where status!='complete'"
            ).fetchone()[0]
        except BaseException:
            self.lock.close()
            raise

    def close(self):
        self.db.close()
        self.lock.close()

    def emit(self, typ, run=None, g=0, phase="evaluation", **extra):
        r = run or {}
        self.seq += 1
        stats = dict(
            calls=self.calls,
            hits=self.hits,
            failures=self.failures,
            elapsed=time.monotonic() - self.start + self.previous,
            finished=self.finished,
            workers=self.busy,
        )
        rec = dict(
            type=typ,
            kind=self.manifest["kind"],
            campaign=self.path.name,
            seq=self.seq,
            ts=time.time(),
            arm=r.get("arm"),
            seed=r.get("seed"),
            runId=r.get("runId"),
            experiment=r.get("experiment"),
            generation=g,
            phase=phase,
            stats=stats,
            **extra,
        )
        if typ == "run":
            rec["run"] = rec.pop("payload")
        with self.db:
            self.db.execute("insert into events values(?,?)", (self.seq, key(rec)))

    def get(self, cid):
        row = self.db.execute(
            "select body,checksum from results where identity=?", (cid,)
        ).fetchone()
        if not row:
            return None
        result = json.loads(row[0])
        if token(result) != row[1]:
            raise ValueError("corrupt cache")
        return result

    def reserve(self, cid, run, birth):
        if self.calls >= self.limit:
            raise ValueError("call ceiling reached")
        with self.db:
            cur = self.db.execute(
                "insert into attempts(identity,run,birth,status,started) values(?,?,?,'running',?)",
                (cid, run, birth, time.time()),
            )
        self.calls += 1
        self.busy += 1
        return cur.lastrowid

    def done(self, attempt, cid, result=None, error=None):
        with self.db:
            if result is not None:
                self.db.execute(
                    "insert into results values(?,?,?,?)",
                    (cid, key(result), token(result), attempt),
                )
            else:
                self.failures += 1
            self.db.execute(
                "update attempts set status=?,elapsed=?-started, problem=? where id=?",
                ("failed" if error else "complete", time.time(), error, attempt),
            )
        self.busy -= 1
