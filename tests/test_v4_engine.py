"""Small, deterministic island fixtures. No evaluator or worker pool."""

import json
from copy import deepcopy

import pytest

from research.v4_engine import migrate, reproduce, select_local


def resident(name, x, y, *, config=None, feasible=True):
    return {
        "id": name,
        "origin": ord(name[0]) - ord("A"),
        "parents": [],
        "fitness": [x, y] if feasible else None,
        "feasible": feasible,
        "configId": config or name,
    }


def pool(*rows):
    return {row["id"]: row for row in rows}


def test_unique_feasible_then_duplicates_then_infeasible_in_stable_slots():
    rows = pool(
        resident("A01", 9, 9, feasible=False),
        resident("A02", 2, 2),
        resident("A03", 2, 2, config="A02"),
        resident("A04", 1, 1),
    )
    ids = list(rows)
    kept, decisions = select_local(ids, rows, 2, 1)
    assert kept == ["A04", "A02"]
    assert [d["id"] for d in decisions] == ids
    assert all(d["island"] == 1 for d in decisions)
    assert [d["kept"] for d in decisions] == [False, True, False, True]
    assert "infeasible" in decisions[0]["reason"]
    assert "duplicate" in decisions[2]["reason"]
    assert decisions[1]["rank"] < decisions[3]["rank"]
    assert select_local(ids, rows, 3, 1)[0] == ["A04", "A02", "A03"]
    assert select_local(ids, rows, 4, 1)[0] == ids


def test_crowding_preserves_endpoints_and_never_serializes_infinity():
    rows = pool(*(resident(f"A0{i}", i, 5 - i) for i in range(1, 5)))
    kept, decisions = select_local(list(rows), rows, 2, 0)
    assert kept == ["A01", "A04"]
    assert [d["crowding"] for d in decisions] == [None, 4 / 3, 4 / 3, None]
    assert json.loads(json.dumps(decisions, allow_nan=False)) == decisions
    assert select_local(list(rows), rows, 3, 0)[0] == ["A01", "A02", "A04"]


def test_synchronous_ring_logs_rejection_and_displacement_without_forwarding():
    rows = pool(resident("A01", 4, 4), resident("B01", 2, 2), resident("C01", 1, 1))
    members = [["A01"], ["B01"], ["C01"]]
    snapshot = deepcopy((members, rows))
    after, moves, decisions = migrate(members, rows)
    assert (members, rows) == snapshot
    assert after == [["A01"], ["A01"], ["B01"]]
    assert [(m["from"], m["to"], m["id"], m["status"], m["out"]) for m in moves] == [
        (0, 1, "A01", "accepted", "B01"),
        (1, 2, "B01", "accepted", "C01"),
        (2, 0, "C01", "rejected", None),
    ]
    assert len(decisions) == 6
    assert {(d["island"], d["id"]) for d in decisions if d["kept"]} == {
        (i, group[0]) for i, group in enumerate(after)
    }


def test_migrate_only_nondominated_novel_settings_preferring_crowded_front_extremes():
    rows = pool(
        resident("A01", 2, 2),
        resident("A02", 1, 3),
        resident("A03", 3, 1),
        resident("A04", 0, 0),
        resident("B01", 1, 3, config="A02"),
        resident("B02", 0, 0, feasible=False),
        resident("B03", 0, 0, feasible=False),
    )
    members = [["A01", "A02", "A03", "A04"], ["B01", "B02", "B03"]]
    after, moves, _ = migrate(members, rows, count=3)
    assert after[1] == ["B01", "A03", "A01"]
    assert [(m["id"], m["out"]) for m in moves[:2]] == [("A03", "B02"), ("A01", "B03")]
    assert len(moves) == 6
    for move in moves[2:]:
        assert move["status"] == "skipped"
        assert move["id"] is move["out"] is None


def test_migrant_crowding_tie_uses_birth_id_or_configured_slot_order():
    rows = pool(resident("A01", 1, 3), resident("A02", 3, 1), resident("B01", 0, 0))
    members = [["A02", "A01"], ["B01"]]
    assert migrate(members, rows)[1][0]["id"] == "A01"
    assert migrate(members, rows, selection="crowdingSlot")[1][0]["id"] == "A02"
    with pytest.raises(ValueError):
        migrate(members, rows, selection="unknown")


def test_no_transfer_if_infeasible_or_disabled():
    rows = pool(resident("A01", 0, 0, feasible=False), resident("B01", 0, 0, feasible=False))
    members = [["A01"], ["B01"]]
    assert [m["status"] for m in migrate(members, rows)[1]] == ["skipped", "skipped"]
    assert migrate(members, rows, count=0) == (members, [], [])
    assert migrate(members, rows, topology="disabled") == (members, [], [])
    assert migrate(members[:1], rows) == (members[:1], [], [])
    with pytest.raises(ValueError):
        migrate(members, rows, topology="unrecognized")


def fixture_members(islands, size, seed=42):
    from research.v4_base import founders

    records = iter(founders(seed)["founders"])
    members = [[f"{letter}{i + 1:02}" for i in range(size)] for letter in "ABC"[:islands]]
    rows = {}
    for group in members:
        for i, name in enumerate(group):
            record = next(records)
            rows[name] = dict(
                resident(name, i, -i, config=record["configId"]), genes=record["genes"]
            )
    return members, rows


def test_matched_local_reproduction_is_replayable_and_ignores_foreign_candidates():
    from research.v4_base import effective, policy

    members, rows = fixture_members(3, 8)
    roles = ["standard"] * 3
    children = reproduce(members, rows, 42, 1, "C", roles)
    assert children == reproduce(members, rows, 42, 1, "E", roles)
    assert [c["id"] for c in children] == [
        f"{letter}{j:02}" for letter in "ABC" for j in range(9, 13)
    ]
    p = policy()
    for j, child in enumerate(children):
        island = j // 4
        assert child["parentIsland"] == child["origin"] == island
        assert child["born"] == 1 and child["slot"] == j % 4
        assert 1 <= len(child["parents"]) <= 2
        assert set(child["parents"]) <= set(members[island])
        assert list(child["inheritance"]) == list(p.genes)
        assert set(child["inheritance"].values()) <= {*child["parents"], "default"}
        crossed = {
            k: rows[source]["genes"][k] if source != "default" else None
            for k, source in child["inheritance"].items()
        }
        assert effective(p, crossed)[0] == child["mutation"]["before"]
        genes, _, config = effective(p, child["genes"])
        assert (genes, config) == (child["genes"], child["configId"])
        assert "fitness" not in child
    assert json.loads(json.dumps(children, allow_nan=False)) == children
    rows["foreign"] = {}
    for name in members[1]:
        rows[name].update(feasible=False, fitness=None)
    replay = reproduce(members, rows, 42, 1, "C", roles)
    assert children[:4] == replay[:4] and children[8:] == replay[8:]


def test_migrant_mates_at_destination_and_inherits_receiving_role():
    from research.v4_mutation import roles_for, schedule

    members, rows = fixture_members(3, 1)
    members[1] = ["A01"]
    roles = roles_for("H", 42)
    children = reproduce(members, rows, 42, 3, "H", roles)
    assert [c["operator"] for c in children] == schedule(42, 3, "H", roles)
    for child in children[4:8]:
        assert child["parents"] == ["A01"]
        assert child["role"] == roles[1]
        assert child["parentIsland"] == child["origin"] == 1
        assert child["id"].startswith("B")


def test_control_batch_ids_and_eligible_parents():
    members, rows = fixture_members(1, 24, 7)
    for name in members[0][1:]:
        rows[name].update(feasible=False, fitness=None)
    children = reproduce(members, rows, 7, 8, "A", ["standard"])
    assert [c["id"] for c in children] == [f"A{i}" for i in range(109, 121)]
    assert all(c["parents"] == ["A01"] for c in children)


def test_partial_batch_uses_same_island_boundaries_as_scale_schedule():
    from research.v4_mutation import roles_for

    members, rows = fixture_members(3, 8)
    roles = roles_for("G", 42)
    children = reproduce(members, rows, 42, 2, "G", roles, batch=4)
    assert [c["id"] for c in children] == ["A11", "A12", "B10", "C10"]
    assert [c["role"] for c in children] == [roles[0], *roles]
