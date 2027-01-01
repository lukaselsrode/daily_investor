"""Append-only, offline research dataset. Not a resume cache or a promotion path."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

from .types import Gene

# Take the writer lock before comparing prefixes. DDL is part of the same transaction.
_SCHEMA = """
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY NOT NULL,
    identity TEXT NOT NULL,
    space TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS trials (
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    ordinal INTEGER NOT NULL,
    payload TEXT NOT NULL,
    effective TEXT NOT NULL,
    active TEXT NOT NULL,
    PRIMARY KEY (run_id, ordinal)
);
CREATE TABLE IF NOT EXISTS checks (
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    ordinal INTEGER NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (run_id, ordinal)
);
CREATE TABLE IF NOT EXISTS snapshots (
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    trial_count INTEGER NOT NULL,
    check_count INTEGER NOT NULL,
    summary TEXT NOT NULL,
    UNIQUE (run_id, trial_count, check_count, summary)
);
"""


def _json(value) -> str:
    # Comparing Python values directly would silently equate False, 0 and 0.0.
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _suffix(conn, table, run_id, rows):
    # Only internal table names. Ordinals, not candidates, identify observations:
    # repeated attempts and failed attempts must not collapse into a single row.
    stored = conn.execute(
        f"SELECT ordinal, payload FROM {table} WHERE run_id = ? ORDER BY ordinal", (run_id,)
    )
    start = 0
    for i, payload in stored:
        if i >= len(rows) or i != start or _json(rows[i]) != payload:
            raise ValueError(f"Ledger conflict for {run_id}: {table}[{i}] changed or missing")
        start += 1
    return range(start, len(rows))


def _features(policy, candidate):
    # The sparse report already includes applicable pins. Reapplying them would
    # silently turn the unpinned incumbent into a challenger.
    space = policy.space
    if not isinstance(candidate, dict) or not candidate.keys() <= space.keys():
        raise ValueError("Expected a candidate with known genes only")
    edits = policy.effective(candidate)
    effective = {name: edits.get(name, gene.default) for name, gene in space.items()}
    active = {
        name: gene.when is None or effective[gene.when[0]] == gene.when[1]
        for name, gene in space.items()
    }
    return _json(effective), _json(active)


def ingest(db: Path, run_id: str, report: dict, space: dict[str, Gene]) -> None:
    """Atomically ingest a cumulative run._report with the full original gene space."""
    from .run import Policy

    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("Expected a nonempty run ID")
    context = report["identity"]
    required = set(context.get("fields", ())) | set(context.get("pins", {}))
    for name, gene in space.items():
        if name != gene.name:
            raise ValueError(f"Mismatched gene name: {name}")
        if gene.when:
            required.add(gene.when[0])
    if missing := required - space.keys():
        raise ValueError(f"Missing genes from run space: {sorted(missing)}")
    policy = Policy(space, list(space), {})
    identity = _json(context)
    schema = _json({name: asdict(gene) for name, gene in space.items()})
    trials, checks = report["trials"], report["checks"]
    summary = _json({k: v for k, v in report.items() if k not in ("identity", "trials", "checks")})
    db.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.executescript(_SCHEMA)
        prior = conn.execute(
            "SELECT identity, space FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        if prior is None:
            conn.execute("INSERT INTO runs VALUES (?, ?, ?)", (run_id, identity, schema))
        elif prior != (identity, schema):
            raise ValueError(f"Ledger conflict for {run_id}: identity or gene space changed")

        for i in _suffix(conn, "trials", run_id, trials):
            row = trials[i]
            if row.get("phase", "training") != "training" or {"verdict", "confirmed"} & row.keys():
                raise ValueError(f"Non-training record in trials[{i}]")
            if type(row.get("feasible")) is not bool:
                raise ValueError(f"Expected Boolean feasibility in trials[{i}]")
            effective, active = _features(policy, row["candidate"])
            conn.execute(
                "INSERT INTO trials VALUES (?, ?, ?, ?, ?)",
                (run_id, i, _json(row), effective, active),
            )
        for i in _suffix(conn, "checks", run_id, checks):
            conn.execute("INSERT INTO checks VALUES (?, ?, ?)", (run_id, i, _json(checks[i])))
        # Elapsed time, counters, frontier and selection can evolve on resume.
        # Keep each distinct snapshot rather than overwriting prior accounting.
        conn.execute(
            "INSERT INTO snapshots VALUES (?, ?, ?, ?) ON CONFLICT DO NOTHING",
            (run_id, len(trials), len(checks), summary),
        )


def read_training(db: Path) -> list[dict]:
    """Return only observed training data, including infeasible and failed attempts."""
    query = """
        SELECT run_id, ordinal, identity, effective, active, payload
        FROM trials JOIN runs USING (run_id) ORDER BY run_id, ordinal
    """
    rows = []
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        for run_id, ordinal, identity, effective, active, payload in conn.execute(query):
            trial = json.loads(payload)
            # Explicit projection: no checks, run-level outcomes, predictions, or
            # arbitrary metadata that might contain labels from another phase.
            rows.append(
                dict(
                    run_id=run_id,
                    ordinal=ordinal,
                    identity=json.loads(identity),
                    effective=json.loads(effective),
                    active=json.loads(active),
                    candidate=trial["candidate"],
                    raw=trial.get("raw"),
                    fitness=trial.get("fitness"),
                    feasible=trial["feasible"],
                    failed=trial.get("failed", False),
                    generation=trial.get("generation"),
                    calls=trial.get("calls"),
                    cost=trial.get("cost"),
                    compute_seconds=trial.get("compute_seconds"),
                    trades=trial.get("trades"),
                    turnover=trial.get("turnover"),
                )
            )
    return rows
