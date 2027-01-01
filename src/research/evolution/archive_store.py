"""SQLite boundary. Readers never bootstrap an archive, migrate it, or take a writer lock."""

import json
import os
import sqlite3
import tempfile
from contextlib import closing, contextmanager
from functools import wraps
from pathlib import Path

_SCHEMA = {
    "campaigns": "id TEXT PRIMARY KEY, version TEXT NOT NULL, manifest TEXT NOT NULL, seal TEXT NOT NULL",
    "genomes": "genome TEXT PRIMARY KEY, genes TEXT NOT NULL",
    "individuals": """uid TEXT PRIMARY KEY, campaign TEXT NOT NULL REFERENCES campaigns(id),
        genome TEXT NOT NULL REFERENCES genomes(genome), body TEXT NOT NULL""",
    "edges": """source TEXT NOT NULL REFERENCES individuals(uid), target TEXT NOT NULL REFERENCES individuals(uid),
        kind TEXT NOT NULL, PRIMARY KEY(source,target,kind)""",
    "annotations": "uid TEXT PRIMARY KEY REFERENCES individuals(uid), edits TEXT NOT NULL",
    "basket": "position INTEGER PRIMARY KEY, uid TEXT UNIQUE NOT NULL REFERENCES individuals(uid)",
    # Immutable summaries survive eviction of large, reproducible worker payloads.
    "evaluations": """context TEXT NOT NULL, genome TEXT NOT NULL REFERENCES genomes(genome),
        summary TEXT NOT NULL, checksum TEXT NOT NULL, reusable INTEGER NOT NULL, PRIMARY KEY(context,genome)""",
    "traces": """context TEXT NOT NULL, genome TEXT NOT NULL, body TEXT NOT NULL,
        PRIMARY KEY(context,genome), FOREIGN KEY(context,genome) REFERENCES evaluations(context,genome)""",
}
_VERSION = 1
_APP = 0x45564F35


def public(fn):
    """Expose one input/error contract to the CLI, scheduler and terminal UI."""

    @wraps(fn)
    def call(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (
            sqlite3.Error,
            OSError,
            KeyError,
            TypeError,
            IndexError,
            AttributeError,
            OverflowError,
        ) as exc:
            raise ValueError(f"{fn.__name__}: {exc}") from exc

    return call


def _check_evidence(db):
    from research.v4_base import token

    for genome, genes in db.execute("select genome,genes from genomes"):
        if token(json.loads(genes)) != genome:
            raise ValueError("Corrupt genome in archive")
    for (
        context,
        genome,
        summary,
        body,
        checksum,
    ) in db.execute("""select context,genome,summary,body,checksum
        from evaluations join traces using(context,genome)"""):
        result = json.loads(summary) | json.loads(body)
        if token([context, genome, result]) != checksum:
            raise ValueError("Corrupt evaluation in archive")


def _validate(db, *, full=False):
    if (
        db.execute("pragma application_id").fetchone()[0] != _APP
        or db.execute("pragma user_version").fetchone()[0] != _VERSION
    ):
        raise ValueError("Not a supported evolution archive; restore a compatible backup")
    if full:
        if (
            db.execute("pragma integrity_check").fetchall() != [("ok",)]
            or db.execute("pragma foreign_key_check").fetchone()
        ):
            raise ValueError("Archive integrity check failed")
        schema = dict(db.execute("select name, sql from sqlite_schema where type='table'"))
        if (
            schema
            != {name: f"CREATE TABLE {name} ({columns})" for name, columns in _SCHEMA.items()}
            or db.execute("select 1 from sqlite_schema where type in ('trigger','view')").fetchone()
        ):
            raise ValueError("Unexpected archive schema")
        _check_evidence(db)


@contextmanager
def database(home, *, write=False):
    path = Path(home) / "archive.sqlite"
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
    elif not path.exists():
        yield None
        return
    if path.is_symlink():
        raise ValueError("Archive file must not be a symlink")
    uri = path.resolve().as_uri() + ("?mode=rwc" if write else "?mode=ro")
    with closing(sqlite3.connect(uri, uri=True, timeout=30)) as db, db:
        db.execute("pragma foreign_keys=on")
        db.execute("pragma trusted_schema=off")
        db.execute("begin immediate" if write else "begin")
        if (
            write
            and not db.execute("select 1 from sqlite_schema").fetchone()
            and db.execute("pragma user_version").fetchone() == (0,)
            and db.execute("pragma application_id").fetchone() == (0,)
        ):
            for name, columns in _SCHEMA.items():
                db.execute(f"CREATE TABLE {name} ({columns})")
            db.execute("create index by_genome on individuals(genome)")
            db.execute("create index by_campaign on individuals(campaign)")
            db.execute("create index by_child on edges(target)")
            db.execute(f"pragma application_id={_APP}")
            db.execute(f"pragma user_version={_VERSION}")
            # A rejected first import must leave a valid (empty) archive,
            # not a zero-byte file which would poison every later read.
            db.commit()
            db.execute("begin immediate")
        _validate(db)
        yield db


@contextmanager
def sealed(path):
    """Immutable reads never create sidecars. Never ignore uncheckpointed evidence."""
    path = path.resolve(strict=True)
    for suffix in ("-wal", "-journal"):
        sidecar = path.with_name(path.name + suffix)
        if sidecar.exists() and sidecar.stat().st_size:
            raise ValueError("Unsealed SQLite evidence; supply a completed, checkpointed copy")
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("pragma trusted_schema=off")
        if (
            db.execute("pragma quick_check").fetchall() != [("ok",)]
            or db.execute("pragma foreign_key_check").fetchone()
        ):
            raise ValueError("Invalid SQLite evidence")
        yield db


def _snapshot(source, dest):
    # Publish a fully validated SQLite snapshot without an overwrite race. Restore
    # into a fresh home, never replace a live DB or discard more recent evidence.
    if dest.exists() or any(Path(str(dest) + ext).exists() for ext in ("-journal", "-wal", "-shm")):
        raise ValueError("Destination exists; use a new backup path or a fresh archive home")
    _validate(source, full=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as folder:
        tmp = Path(folder) / "copy.sqlite"
        with closing(sqlite3.connect(tmp)) as target:
            source.backup(target)
            _validate(target, full=True)
        tmp.chmod(0o600)
        os.link(tmp, dest)
    return {"path": str(dest), "bytes": dest.stat().st_size, "version": _VERSION}


@public
def backup(home, path):
    with database(home) as db:
        if db is None:
            raise ValueError("No archive to back up")
        return _snapshot(db, Path(path).expanduser())


@public
def restore(home, path):
    with sealed(Path(path).expanduser()) as db:
        return _snapshot(db, Path(home) / "archive.sqlite")
