"""Exercise the original writers with deterministic fixtures, not market simulations."""

import csv
import json
import sqlite3
from contextlib import closing
from dataclasses import asdict

import pytest

from research.evolution import archive
from research.v4_base import token
from tuning.genetic.run import key
from tuning.genetic.types import Gene


def _demo(directory):
    """A closed synthetic demo from 610dfa9's original writer, not market data."""
    import gzip
    from pathlib import Path

    directory.mkdir()
    for name in ("manifest.json", "founders-42.json", "ledger.sqlite"):
        src = Path(__file__).parent / "fixtures/evolution" / (name + ".gz")
        (directory / name).write_bytes(gzip.decompress(src.read_bytes()))


def test_v4_real_journal_read_only_idempotent_and_nonreusable(tmp_path):
    from research.v4_store import events, project

    path, home = tmp_path / "fixture-v4", tmp_path / "home"
    _demo(path)
    run = project(events(path))["runs"][0]
    ledger = path / "ledger.sqlite"
    before = ledger.read_bytes()
    files = set(path.iterdir())
    stats = archive.import_history(home, path)
    assert stats["individuals"] == stats["added"] == 60
    assert stats["genomes"] == len({c["configId"] for c in run["candidates"].values()})
    assert archive.import_history(home, ledger)["added"] == 0
    assert before == ledger.read_bytes() and files == set(path.iterdir())
    rows = archive.list_rows(home)
    assert len(rows) == 60
    final = run["frames"][-1]
    assert {r["id"] for r in rows if r["survivor"]} == {
        x for group in final["members"] for x in group
    }
    assert {r["id"] for r in rows if r["pareto"]} == set(final["frontier"])
    assert sum(r["founder"] for r in rows) == 24
    for r in rows:
        c = run["candidates"][r["id"]]
        assert r["genome"] == token(c["genes"]) and r["configId"] == c["configId"]
        assert r["bp"] == c["bp"] and r["fitness"] == c["fitness"]
        assert r["parents"] == ["fixture-v4/F/42/" + x for x in c["parents"]]
        assert r["knownThrough"] == "2025-06-04"
    assert archive.lookup(home, rows[0]["context"], rows[0]["genome"]) is None
    assert archive.cleanup(home)["affected"] == []
    with closing(sqlite3.connect(ledger)) as db, db:
        db.execute("update results set checksum='bad'")
    with pytest.raises(ValueError, match="checksum"):
        archive.import_history(home, path)
    assert archive.storage(home)["individuals"] == 60


def test_v2_native_ledger_conditional_mask_checks_and_unknowns(tmp_path):
    from tuning.genetic.ledger import ingest

    file = tmp_path / "sweep-ladder-v2" / "experiments.sqlite"
    space = {
        "flag": Gene("flag", "bool", False),
        "x": Gene("x", "int", 3, 1, 9, when=("flag", True)),
        "outside": Gene("outside", "int", 1),
    }
    sparse = {"flag": True, "x": 7}
    info = dict(
        settings=dict(method="genetic", seed=7),
        fields=["flag", "x"],
        train_end="2025-06-04",
        last_date="2026-12-23",
    )
    trial = dict(candidate=sparse, raw=[2, 1], fitness=[1.5, 0.9], feasible=True, trades=11)
    report = dict(
        identity=info,
        phase="finished",
        frontier=[dict(candidate=sparse)],
        trials=[dict(candidate={}, feasible=True, raw=[1, 0]), trial],
        checks=[dict(candidate=sparse, verdict="FAIL")],
    )
    ingest(file, "genetic-7", report, space)
    before = file.read_bytes()
    home = tmp_path / "home"
    assert archive.import_history(home, file, "v2")["added"] == 2
    assert archive.import_history(home, file.parent, "v2")["added"] == 0
    assert before == file.read_bytes()
    control, other = archive.list_rows(home)
    assert control["genes"] == {"flag": False, "x": None}
    assert other["genes"] == sparse and other["genome"] == token(sparse)
    assert other["pareto"] and other["knownThrough"] == "2026-12-23"
    assert other["validationHistory"][0]["verdict"] == "FAIL"
    assert other["portfolio"] is other["survivor"] is other["origin"] is None
    assert other["sharpe"] == 2 and not other["ancestryKnown"]
    with closing(sqlite3.connect(file)) as db, db:
        db.execute("update trials set active='{}' where ordinal=1")
    with pytest.raises(ValueError, match="mask"):
        archive.import_history(home, file, "v2")


def test_v3_audit_file_and_frozen_sidecars(tmp_path):
    candidate = {"x": 2}
    label = key(candidate)
    folder = tmp_path / "finalist-audit"
    folder.mkdir()
    file = folder / "audit.csv"
    row = dict(
        candidate_id=label,
        train_sharpe_delta=3,
        train_calmar_delta=1,
        train_portfolio_bp=32,
        train_sharpe_fitness=4,
        train_calmar_fitness=5,
        total_return=0.2,
        mean_stock_weight=0.3,
        nominations="genetic-7:24;random-42:12",
        later_portfolio_bp="",
    )
    with file.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=row.keys())
        writer.writeheader()
        writer.writerow(row)
    home = tmp_path / "home"
    assert archive.import_history(home, file, "v3")["added"] == 1
    r = archive.list_rows(home)[0]
    assert r["sparseOnly"] and r["mask"] is None
    assert r["sharpe"] is r["calmar"] is r["born"] is r["seed"] is r["knownThrough"] is None
    assert r["fitness"] == [4, 5] and r["bp"] == 32 and r["portfolio"] == 0.2
    assert archive.import_history(home, folder, "v3")["added"] == 0
    lock = {
        "train": ["2021-10-20", "2025-06-04", 909],
        "existing_records_only": ["2025-06-05", "2026-12-23"],
    }
    (folder / "genetic-v3-manifest.json").write_text(json.dumps(lock))
    verified = dict(
        varied={
            g.name: {"domain": asdict(g)}
            for g in (Gene("x", "int", 1, 1, 3), Gene("y", "bool", False))
        },
        finalists={label: dict(record=dict(candidate=candidate, raw=[8, 9], fitness=[4, 5]))},
    )
    (folder / "verified.json").write_text(key(verified))
    full = tmp_path / "full"
    archive.import_history(full, folder, "v3")
    r = archive.list_rows(full)[0]
    assert r["knownThrough"] == "2026-12-23" and r["futureKnowledge"]
    assert r["genes"] == {"x": 2, "y": False} and r["sharpe"] == 8 and r["calmar"] == 9
    with pytest.raises(ValueError):
        archive.import_history(home, folder, "v3")
    with pytest.raises(ValueError):
        archive.import_history(home, folder, "v1")
