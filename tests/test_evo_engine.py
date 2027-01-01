"""V5 proposals against deterministic resident fixtures. No panel or simulator."""

import json
from collections import Counter
from copy import deepcopy
from string import ascii_uppercase

import pytest

from research import v4_engine, v4_mutation
from research.evolution import engine, seeding
from research.evolution.planning import defaults
from research.v4_base import SEEDS, token
from research.v4_campaign import survival
from tuning.genetic.ladder import FIELDS

pytestmark = pytest.mark.usefixtures("recorded_domain")
SWITCH, FLOOR, QUALITY, MOMENTUM, EXIT, CAP = FIELDS
MODE = "candidate_selection.mode"
TOP = "candidate_selection.top_percentile"


def population(options, *settings):
    """Slot zero dominates slot one by default. No historical scores or context."""
    base = settings or ({SWITCH: True, FLOOR: 0.7, CAP: 17}, {EXIT: False, QUALITY: 0.3})
    genomes = [seeding.canonical(g, options) for g in base]
    members, rows = [], {}
    for i in range(options["islands"]):
        group = []
        for slot in range(options["capacity"]):
            name = f"{ascii_uppercase[i]}{slot + 1:02}"
            genes, _, cid = genomes[slot % len(base)]
            group.append(name)
            rows[name] = dict(
                id=name,
                origin=i,
                born=0,
                slot=slot,
                genes=genes,
                configId=cid,
                feasible=True,
                fitness=[-slot, -slot],
            )
        members.append(group)
    return members, rows


def births(o, residents=None, *, seed=42, generation=1, arm="F"):
    members, rows = residents or population(o)
    return engine.reproduce(members, rows, seed, generation, arm, engine.roles(o, arm, seed), o)


def one_field(name, **changes):
    fields = dict.fromkeys(FIELDS, "freeze") | {name: "evolve"}
    return (
        defaults() | dict(islands=1, capacity=2, batch=4, roles=["Refine"], fields=fields) | changes
    )


@pytest.mark.parametrize("arm", list("ABCDEFGH"))
def test_v4_role_defaults_and_specialist_rotations(arm):
    opts = defaults() | dict(arms=[arm], islands=1 if arm in "AB" else 3)
    engine.validate(opts)
    for seed in SEEDS:
        assert engine.roles(opts, arm, seed) == [
            r.title() for r in v4_mutation.roles_for(arm, seed)
        ]
    if arm in "GH":
        o = opts | dict(islands=6)
        r = engine.roles(o, arm, -159)
        assert r == engine.roles(o, "H", -159) == engine.roles(o, "G", -159)
        assert r[:3] == r[3:] and set(r) == {"Refine", "Combine", "Explore"}


@pytest.mark.parametrize(
    "bad",
    [
        dict(roles=["Mixed"]),
        dict(roles=["Mixed", "Combine", "Alien"]),
        dict(roles="abc"),
        dict(arms=["A"]),
        dict(arms=["ZZ"]),
        dict(islands=27),
        dict(seeds=[True]),
        dict(tournament=0),
        dict(integer=0),
        dict(interval=0),
        dict(isolation=-1),
        dict(migrants=9),
        dict(selection="largest"),
        dict(cross_mode="unsupported"),
        dict(crossover=-1),
        dict(immigrants=1.1),
        dict(boolean=True),
        dict(mutation=float("nan")),
        dict(magnitude=float("inf")),
        dict(weights=[1, 2]),
        dict(weights=[0, 0, 0]),
        dict(weights=[1, -1, 2]),
        dict(fields=dict.fromkeys(FIELDS, "freeze")),
    ],
)
def test_bad_design_rejected_before_reproduction(bad):
    with pytest.raises(ValueError):
        engine.validate(defaults() | bad)


def test_replay_matched_arms_v4_mating_schedule_and_wire_schema():
    opts = defaults() | dict(crossover=1)
    members, rows = population(opts)
    original = deepcopy((opts, members, rows))
    batch = births(opts, (members, rows))
    assert (opts, members, rows) == original
    assert batch == json.loads(json.dumps(batch, allow_nan=False))
    assert batch == births(opts, (members, rows), arm="D")
    assert batch != births(opts, (members, rows), seed=9001)
    control = v4_engine.reproduce(members, rows, 42, 1, "F", ["mixed"] * 3)
    for c, v4 in zip(batch, control, strict=True):
        for key in (
            "id",
            "origin",
            "slot",
            "born",
            "parentIsland",
            "parents",
            "operator",
            "inheritance",
        ):
            assert c[key] == v4[key]
        assert c["role"] == "Mixed" and c["status"] == "queued" and "fitness" not in c
        assert c["configId"] == token(c["genes"])
        assert c["mask"] == {k: x is not None for k, x in c["genes"].items()}
        crossed = {
            k: None if s == "default" else rows[s]["genes"][k] for k, s in c["inheritance"].items()
        }
        trace = c["mutation"]
        assert trace["before"] == seeding.canonical(crossed, opts)[0]
        assert (
            trace["effective"]
            == c["changes"]
            == [k for k, x in c["genes"].items() if x != trace["before"][k]]
        )
        assert trace["noOp"] == (not c["changes"])
    # Dict order after journal replay and non-resident scores must not perturb RNG.
    replay = json.loads(json.dumps(rows | {"foreign": {}}, sort_keys=True))
    assert batch == births(opts, (members, replay))


def test_dynamic_ids_weights_and_receiving_roles():
    o = defaults() | dict(
        islands=5,
        capacity=2,
        rounds=30,
        batch=20,
        roles=["Refine", "Combine", "Explore", "Mixed", "Standard"],
        weights=[1, 3, 0],
    )
    engine.validate(o)
    batch = births(o, generation=26)
    assert [c["id"] for c in batch] == [
        f"{letter}{n}" for letter in "ABCDE" for n in range(103, 107)
    ]
    assert [c["operator"] for c in batch[:12]] == [
        op for op in ("small", "joint", "large") for _ in range(4)
    ]
    assert Counter(c["operator"] for c in batch[12:16]) == {"small": 1, "joint": 3}
    assert all(c["operator"] == "standard" for c in batch[16:])
    assert all(c["role"] == o["roles"][c["origin"]] for c in batch)


def test_nsga_tournament_filters_copies_and_infeasible_then_falls_back_locally():
    o = defaults() | dict(capacity=4, batch=24, crossover=0, mutation=0, tournament=1)
    members, rows = population(o)
    for name in members[1]:
        rows[name].update(feasible=False, fitness=None)
    rows["C02"].update(feasible=False, fitness=None)
    rows["C04"].update(feasible=False, fitness=None)
    batch = births(o, (members, rows))
    assert {c["parents"][0] for c in batch[:8]} == {"A01", "A02"}
    assert all(c["parents"][0] in members[1] for c in batch[8:16])
    assert all(c["parents"] == ["C01"] for c in batch[16:])
    for c in batch:
        assert len(c["parents"]) == 1 and c["operator"] == c["crossover"] == "none"
        assert c["genes"] == rows[c["parents"][0]]["genes"]
        assert not c["changes"] and not c["mutation"]["attempted"]
    stronger = births(o | dict(tournament=64), (members, rows))
    assert all(c["parents"] == ["A01"] for c in stronger[:8])


def test_v4_ring_and_survival_use_current_island_not_birthplace():
    opts = defaults() | dict(islands=2, capacity=2, batch=4, roles=["Refine", "Explore"])
    members, rows = population(opts)
    for name in members[1]:
        rows[name].update(feasible=False, fitness=None, configId="other")
    moved, events, _ = v4_engine.migrate(members, rows, selection="crowdingSlot")
    assert events[0]["status"] == "accepted" and "A01" in moved[1]
    batch = births(opts, (moved, rows))
    for c in batch[2:]:
        assert c["parents"] == ["A01"] and c["parentIsland"] == 1
        assert c["operator"] == "large" and c["role"] == "Explore"
    for c in batch:
        rows[c["id"]] = c | dict(feasible=True, fitness=[10, 10])
    after, decisions = survival({"candidates": rows}, moved, 1)
    assert len(decisions) == 8 and all(len(group) == 2 for group in after)
    assert any(c["id"] in after[1] for c in batch[2:])


def test_block_crossover_uses_whole_sections_while_uniform_can_split_them():
    o = defaults() | dict(islands=1, capacity=2, batch=32, tournament=1, crossover=1, mutation=0)
    residents = population(o, {SWITCH: True, CAP: 17}, {SWITCH: True, FLOOR: 1.1, EXIT: False})
    block = births(o | dict(cross_mode="block"), residents)
    uniform = births(o, residents)
    assert [c["parents"] for c in block] == [c["parents"] for c in uniform]
    assert any(c["inheritance"][SWITCH] != c["inheritance"][EXIT] for c in block)
    assert any(c["inheritance"][SWITCH] != c["inheritance"][FLOOR] for c in uniform)
    for c in block:
        assert c["crossover"] == "block"
        for k, source in c["inheritance"].items():
            if k != EXIT:
                assert source == c["inheritance"][SWITCH]
            assert c["genes"][k] == residents[1][source]["genes"][k]


def test_joint_attempts_masking_reactivation_and_pins():
    o = one_field(SWITCH, roles=["Combine"], boolean=0, batch=16)
    o["fields"][FLOOR] = [0.6, 0.7]
    residents = population(o, {SWITCH: False})
    blocked = births(o, residents)
    flips = births(o | dict(boolean=1), residents)
    assert any(FLOOR in c["mutation"]["attempted"] for c in blocked)
    for a, b in zip(blocked, flips, strict=True):
        trace = a["mutation"]
        assert trace["noOp"] and trace["realized"] == "none" and not a["changes"]
        if FLOOR in trace["attempted"]:
            assert FLOOR in trace["repairs"] and FLOOR in trace["attemptedSteps"]
            assert FLOOR not in trace["steps"]
        assert a["genes"][FLOOR] is None and not a["mask"][FLOOR]
        assert b["mutation"]["activated"] == [FLOOR] and b["mask"][FLOOR]
        assert 0.6 <= b["genes"][FLOOR] <= 0.7
    pinned = one_field(SWITCH, boolean=1)
    pinned["fields"][FLOOR] = 0.86
    for enabled in (True, False):
        c = births(pinned, population(pinned, {SWITCH: enabled}))[0]
        assert c["genes"][FLOOR] == (None if enabled else 0.86)
        assert c["mutation"]["attempted"] == [SWITCH] and c["mutation"]["realized"] == "small"
        assert c["mutation"]["deactivated" if enabled else "activated"] == [FLOOR]


def test_typed_local_steps_and_categorical_switch():
    o = one_field(CAP, integer=3)
    for c in births(o, population(o, {CAP: 50})):
        assert type(c["genes"][CAP]) is int and c["genes"][CAP] == 47
        assert c["mutation"]["steps"] == {CAP: -3}
    o = one_field(QUALITY, magnitude=0.1)
    residents = population(o, {QUALITY: 0.35})
    a, b = births(o, residents), births(o | dict(magnitude=0.2), residents)
    for left, right in zip(a, b, strict=True):
        step = left["mutation"]["steps"][QUALITY]
        assert 0 < abs(step) <= 0.035
        assert right["mutation"]["steps"][QUALITY] == pytest.approx(2 * step)
    o = one_field(MODE)
    c = births(o, population(o, {}))[0]
    assert c["genes"][MODE] == "absolute" and c["genes"][TOP] is None
    assert c["mutation"]["deactivated"] == [TOP]


def test_large_block_and_immigrant_carry_preserve_domain_and_identity():
    o = defaults() | dict(islands=1, capacity=2, batch=32, roles=["Explore"], boolean=1)
    batch = births(o)
    assert any(c["mutation"]["block"] == "candidate_selection" for c in batch)
    o.update(batch=2, immigrants=0.1, fields={SWITCH: False, EXIT: False, CAP: [9, 13]})
    residents = population(o, {CAP: 12})
    attempts = [c for g in range(1, 11) for c in births(o, residents, generation=g)]
    immigrants = [c for c in attempts if c["operator"] == "immigrant"]
    assert len(immigrants) == 2
    for c in attempts:
        assert 9 <= c["genes"][CAP] <= 13 and c["genes"][EXIT] is False
        assert c["genes"][FLOOR] is None and c["configId"] == token(c["genes"])
    for c in immigrants + births(o | dict(immigrants=1), residents):
        assert not c["parents"] and not c["inheritance"] and c["parentIsland"] is None
        assert not c["mutation"]["attempted"] and c["crossover"] == "none"
        assert c["operator"] == "immigrant"


def test_invalid_state_and_id_collision_are_not_silently_repaired():
    o = defaults()
    members, rows = population(o)
    with pytest.raises(ValueError, match="generation"):
        births(o, (members, rows), generation=0)
    with pytest.raises(ValueError, match="birth ID"):
        births(o, (members, rows | {"A09": {}}))
    members[0][0] = members[0][1]
    with pytest.raises(ValueError, match="resident IDs"):
        births(o, (members, rows))
