"""Offline archive fixtures. No market data, real simulator or production writes."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from research.evolution import archive
from research.v4_base import token


def _birth(label, x, parents=(), born=0, **extra):
    genes = {"x": x, "off": None}
    return dict(
        id=label,
        origin=0,
        born=born,
        genes=genes,
        configId=token(genes),
        parents=list(parents),
        status="complete",
        **extra,
    )


def _pack(name="alpha", end="2025-06-04", source=None, retention=()):
    ctx = dict(panel=dict(start="2020-01-01", end=end), baseline={"x": 0}, objectives=["a", "b"])
    ctx["digest"] = token(ctx)
    manifest = dict(id=name, context=ctx, options=dict(retention=list(retention), finalists=1))
    rows = [
        _birth("A01", 1, sourceUid=source, source="archive" if source else "manual"),
        _birth("A02", 2, source="incumbent"),
        _birth("A03", 3, ["A01", "A02"], 1),
        _birth("A04", 4, ["A01"], 1),
        _birth("A05", 5, ["A03", "A04"], 2),
        _birth("A06", 6, ["A03"], 2),
    ]
    results = {}
    for r in rows:
        x = r["genes"]["x"]
        path = [["X", 0, x]]
        result = dict(
            sharpe=x, calmar=-x, portfolio=x / 10, pattern=token(path), feasible=True, seconds=0.1
        )
        r.update(result)
        results[r["configId"]] = result | dict(heldRuns=path)
    frames = [
        dict(generation=0, members=[["A01", "A02"]], frontier=["A01"]),
        dict(generation=1, members=[["A03", "A04"]], frontier=["A03"]),
        dict(
            generation=2,
            members=[["A05", "A04"], ["A05"]],
            frontier=["A04", "A03"],
            moves=[{"id": "A05", "from": 0, "to": 1, "status": "accepted"}],
        ),
    ]
    run = dict(arm="F", seed=42, candidates={r["id"]: r for r in rows}, frames=frames)
    return manifest, dict(campaign=name, runs=[run]), results


def test_read_only_browsing_missing_and_present(tmp_path):
    home = tmp_path / "new"
    assert archive.list_rows(home) == archive.basket(home) == []
    assert archive.storage(home)["genomes"] == 0
    assert archive.lookup(home, "ctx", "cid") is None
    assert not archive.cleanup(home)["affected"]
    with pytest.raises(ValueError):
        archive.inspect(home, "gone")
    assert not home.exists()
    pack = _pack()
    with ThreadPoolExecutor(max_workers=2) as pool:
        added = sorted(pool.map(lambda _: archive.ingest(home, *pack)["added"], range(2)))
    assert added == [0, 6]
    path = home / "archive.sqlite"
    initial = path.read_bytes()
    assert len(archive.list_rows(home, dict(survivor=True))) == 2
    assert archive.inspect(home, "alpha/F/42/A05")["islands"] == [0, 1]
    assert archive.inspect(home, "alpha/F/42/A01")["removed"] == 1
    assert archive.inspect(home, "alpha/F/42/A06")["removed"] == 2
    assert archive.inspect(home, "alpha/F/42/A05")["moves"][0]["generation"] == 2
    assert path.read_bytes() == initial


def test_overlays_basket_sort_filters_and_identity(tmp_path):
    archive.ingest(tmp_path, *_pack())
    first, second = archive.list_rows(tmp_path, limit=2)
    uid = first["uid"]
    edits = dict(name="Scout", notes="Needs more tests", tags=["a", "b", "a"], favorite=True)
    archive.annotate(tmp_path, uid, **edits)
    archive.annotate(tmp_path, uid, notes="Retest")
    assert archive.inspect(tmp_path, first["genome"])["notes"] == "Retest"
    assert archive.list_rows(tmp_path, dict(favorite=True, tag="B", q="scout", seed="42"))[0][
        "tags"
    ] == ["a", "b"]
    assert (
        archive.list_rows(tmp_path, dict(lineage=uid), sort="-sharpe", offset=1, limit=1)[0]["id"]
        == "A05"
    )
    assert archive.list_rows(tmp_path, dict(pareto=True, survivor=False))[0]["id"] == "A03"
    for key in ("genes", "validation", "knownThrough", "sharpe", "parents"):
        with pytest.raises(ValueError):
            archive.annotate(tmp_path, uid, **{key: True})
    for kw in (
        dict(sort="uid;drop table campaigns"),
        dict(filters={"unknown": 1}),
        dict(offset=-1),
    ):
        with pytest.raises(ValueError):
            archive.list_rows(tmp_path, **kw)
    selected = [second["uid"], uid]
    assert archive.basket(tmp_path, [*selected, first["genome"]]) == selected
    with pytest.raises(ValueError):
        archive.basket(tmp_path, [uid, "absent"])
    assert archive.basket(tmp_path) == selected
    archive.ingest(tmp_path, *_pack())
    assert archive.inspect(tmp_path, uid)["name"] == "Scout"
    assert archive.basket(tmp_path, []) == []


def test_three_campaigns_diamond_and_future_knowledge(tmp_path):
    uid = "alpha/F/42/A01"
    archive.ingest(tmp_path, *_pack())
    assert archive.inspect(tmp_path, uid)["descendants"] == 4
    archive.ingest(tmp_path, *_pack("beta", "2024-01-01", "alpha/F/42/A05"))
    archive.ingest(tmp_path, *_pack("gamma", "2023-01-01", "beta/F/42/A05"))
    record = archive.inspect(tmp_path, "gamma/F/42/A05")
    assert (
        record["knownThrough"] == "2025-06-04"
        and record["futureKnowledge"]
        and record["retrospective"]
    )
    assert len(record["evaluationHistory"]) == 3
    assert uid in record["lineage"]
    assert record["parents"] == ["gamma/F/42/A03", "gamma/F/42/A04"]
    assert archive.inspect(tmp_path, uid)["reused"] == 2
    assert archive.storage(tmp_path)["genomes"] == 6
    assert archive.storage(tmp_path)["evaluations"] == 18
    family = archive.lineage(tmp_path, "beta/F/42/A05")
    assert {e["source"] for e in family["edges"] if e["kind"] == "import"} == {
        "alpha/F/42/A05",
        "beta/F/42/A05",
    }
    assert {uid, record["uid"]} <= {n["uid"] for n in family["nodes"]}
    assert len({n["uid"] for n in family["nodes"]}) == len(family["nodes"])


def test_atomic_checksums_and_exact_cache(tmp_path):
    manifest, bundle, results = _pack()
    archive.ingest(tmp_path, manifest, bundle, results)
    ctx = manifest["context"]["digest"]
    cid = next(iter(results))
    assert archive.lookup(tmp_path, ctx, cid) == results[cid]
    assert archive.lookup(tmp_path, "other", cid) is None
    archive.ingest(tmp_path, *_pack("repeat"))
    assert archive.storage(tmp_path)["evaluations"] == 6
    for broken in (
        "unknown source",
        "missing parent",
        "cycle",
        "bad genome",
        "changed result",
        "mask",
    ):
        m, b, res = _pack("broken")
        c = b["runs"][0]["candidates"]["A01"]
        if broken == "unknown source":
            c["sourceUid"] = "ghost/F/42/A01"
        if broken == "missing parent":
            c["parents"] = ["X"]
        if broken == "cycle":
            c["parents"] = ["A05"]
        if broken == "bad genome":
            c["genes"]["x"] = True
        if broken == "changed result":
            c["sharpe"] = res[cid]["sharpe"] = 100
        if broken == "mask":
            c["mask"] = {"x": True, "off": True}
        with pytest.raises(ValueError):
            archive.ingest(tmp_path, m, b, res)
        assert archive.storage(tmp_path)["campaigns"] == 2
    with pytest.raises(ValueError, match="conflict"):
        archive.ingest(tmp_path, *_pack(end="2025-06-01"))
    with closing(sqlite3.connect(tmp_path / "archive.sqlite")) as db, db:
        db.execute("update traces set body='{}'")
    with pytest.raises(ValueError, match="Corrupt"):
        archive.lookup(tmp_path, ctx, cid)


def test_invalid_first_commit_and_stale_context(tmp_path):
    m, b, res = _pack(source="gone/F/42/A05")
    with pytest.raises(ValueError, match="Unknown historical"):
        archive.ingest(tmp_path, m, b, res)
    assert archive.storage(tmp_path)["campaigns"] == 0 and archive.list_rows(tmp_path) == []
    m, b, res = _pack()
    m["context"]["panel"]["end"] = "2025-02-01"
    with pytest.raises(ValueError, match="context digest"):
        archive.ingest(tmp_path, m, b, res)
    m, b, res = _pack()
    m["version"] = 5
    with pytest.raises(ValueError, match="Incomplete V5"):
        archive.ingest(tmp_path, m, b, {})
    archive.ingest(tmp_path, m, b, res)
    snap = tmp_path / "corrupt.sqlite"
    archive.backup(tmp_path, snap)
    with closing(sqlite3.connect(snap)) as db, db:
        db.execute("update genomes set genes='{}'")
    with pytest.raises(ValueError, match="Corrupt genome"):
        archive.restore(tmp_path / "second", snap)
    assert not (tmp_path / "second" / "archive.sqlite").exists()


def test_reference_only_and_variant_provenance(tmp_path):
    archive.ingest(tmp_path, *_pack())
    m, b, res = _pack("warm", source="alpha/F/42/A01", retention=["incumbent"])
    m["version"] = 5
    m["options"]["description"] = "[selected survivors of alpha]"
    reference = {"x": 0, "off": None}
    cid = token(reference)
    m["reference"] = dict(genes=reference, configId=cid)
    res[cid] = dict(heldRuns=[], pattern=token([]), portfolio=0.1)
    run = b["runs"][0]
    first = run["candidates"]["A01"]
    second = run["candidates"]["A02"]
    second.update(source="variant", variantOf="42:01", parents=["A01"])
    run["founders"] = [dict(first, key="42:01"), dict(second, key="42:02")]
    for result in res.values():
        result["seconds"] = 0.5
    archive.ingest(tmp_path, m, b, res)
    original = archive.inspect(tmp_path, "warm/F/42/A01")
    assert (
        original["selection"]["criterion"] == "explicit archive selection"
    )  # ignore editable description
    assert original["knowledgeIncomplete"]
    assert len(original["evaluationHistory"]) == 1
    assert len(original["evaluationHistory"][0]["instances"]) == 2
    variant = archive.inspect(tmp_path, "warm/F/42/A02")
    assert variant["parents"] == [original["uid"]] and variant["sourceUid"] is None
    assert variant["lineage"] == ["alpha/F/42/A01"]
    assert {e["kind"] for e in archive.lineage(tmp_path, variant["uid"])["edges"]} == {
        "import",
        "parent",
        "variant",
    }
    archive.cleanup(tmp_path, apply=True)
    assert archive.lookup(tmp_path, m["context"]["digest"], cid) == res[cid]


@pytest.mark.parametrize(
    ("rule", "expected"),
    [
        ("survivor", 2),
        ("pareto", 2),
        ("all", 6),
        ("distinct", 6),
        ("sharpe", 1),
        ("calmar", 1),
        ("portfolio", 1),
        ("extinct", 4),
        ("founder", 2),
        ("imported", 1),
        ("incumbent", 1),
        ("champion", 5),
    ],
)
def test_retention(tmp_path, rule, expected):
    archive.ingest(tmp_path, *_pack(retention=[rule]))
    assert len(archive.list_rows(tmp_path, dict(retained=True))) == expected


def test_protection_cleanup_and_verified_backup(tmp_path):
    home = tmp_path / "a"
    m, b, res = _pack()
    archive.ingest(home, m, b, res)
    archive.annotate(home, "alpha/F/42/A03", favorite=True)
    archive.annotate(home, "alpha/F/42/A04", preserve=True)
    archive.basket(home, ["alpha/F/42/A05"])
    preview = archive.cleanup(home)
    assert len(preview["affected"]) == 1 and len(preview["protected"]) == 5
    assert archive.storage(home)["traces"] == 6
    backup = tmp_path / "snapshot.sqlite"
    archive.backup(home, backup)
    with pytest.raises(ValueError):
        archive.backup(home, backup)
    assert archive.cleanup(home, apply=True)["removed"] == 1
    assert archive.storage(home)["traces"] == 5
    assert archive.storage(home)["evaluations"] == 6
    rec = archive.inspect(home, "alpha/F/42/A06")
    assert rec["sharpe"] == 6 and archive.lookup(home, rec["context"], rec["genome"]) is None
    assert archive.lineage(home, rec["uid"])["edges"]
    dest = tmp_path / "fresh"
    archive.restore(dest, backup)
    assert archive.lookup(dest, rec["context"], rec["genome"]) == res[rec["genome"]]
    assert archive.basket(dest) == archive.basket(home)
    with pytest.raises(ValueError):
        archive.restore(home, backup)
    backup.write_bytes(b"not sqlite")
    with pytest.raises(ValueError):
        archive.restore(tmp_path / "invalid", backup)
    assert not (tmp_path / "invalid" / "archive.sqlite").exists()
