"""Unscored fixtures for V4 proposals only: no worker, panel or simulator."""

import json
import random
from collections import Counter

import pytest

from research.v4_base import effective, policy
from research.v4_mutation import mutate, roles_for, schedule
from tuning.genetic.evolution import propose
from tuning.genetic.ladder import FIELDS
from tuning.genetic.run import Policy
from tuning.genetic.types import Point

pytestmark = pytest.mark.usefixtures("recorded_domain")
SWITCH, FLOOR, QUALITY, MOMENTUM, EXIT, CAP = FIELDS
SEEDS = (42, 7, 21, 99)
SCALES = {"refine": "small", "combine": "joint", "explore": "large"}


def test_matched_schedules_and_location_roles():
    incumbent = set()
    ring = list(SCALES)
    forward = 0
    assignments = set()
    for i, seed in enumerate(SEEDS):
        roles = roles_for("G", seed)
        assert sorted(roles) == sorted(ring)
        assert roles == roles_for("H", seed)
        assignments.add(tuple(roles))
        incumbent.add(roles[i % 3])
        forward += roles[1] == ring[(ring.index(roles[0]) + 1) % 3]
        for arm in "ACE":
            assert roles_for(arm, seed) == ["standard"] * (1 if arm == "A" else 3)
            assert schedule(seed, 1, arm, roles_for(arm, seed)) == ["standard"] * 12
        mixed = set()
        for generation in range(1, 9):
            control = schedule(seed, generation, "D", roles_for("D", seed))
            mixed.add(tuple(control))
            assert Counter(control) == {scale: 4 for scale in SCALES.values()}
            for arm in "BDF":
                assert roles_for(arm, seed) == ["mixed"] * (1 if arm == "B" else 3)
                assert schedule(seed, generation, arm, roles_for(arm, seed)) == control
            for arm in "GH":
                assert schedule(seed, generation, arm, roles) == [
                    SCALES[role] for role in roles for _ in range(4)
                ]
        assert len(mixed) > 1
    assert len(assignments) == 4 and forward == 2 and incumbent == set(ring)


@pytest.mark.parametrize("batch", [0, 1, 4, 8, 11, 24])
def test_nonpilot_capacity_and_deterministic_overflow(batch):
    mixed = schedule(7, 2, "F", roles_for("F", 7), batch)
    roles = roles_for("H", 7)
    routed = schedule(7, 2, "H", roles, batch)
    assert routed == schedule(7, 2, "G", roles, batch)
    assert len(routed) == batch and Counter(routed) == Counter(mixed)
    offset = 0
    for i, role in enumerate(roles):
        capacity = batch // 3 + (i < batch % 3)
        assert routed[offset : offset + capacity].count(SCALES[role]) == min(
            capacity, mixed.count(SCALES[role])
        )
        offset += capacity


@pytest.mark.parametrize("enabled", [False, True])
def test_standard_replays_nonimmigrant_v2_proposals_and_rng(enabled):
    p = policy()
    crossed = effective(p, {SWITCH: enabled})[0]
    parent = Point(p.genotype(p.effective({SWITCH: enabled})), (0, 0))
    saw_noop = False
    for seed in range(100):
        rng = random.Random(seed)
        if rng.random() < 0.15:  # Exclude the V2 immigrant branch, not a mutation.
            continue
        rng.choices(range(1), k=2)
        rng.choices(range(1), k=2)
        for value in parent.candidate.values():
            rng.choice((value, value))
        reference = random.Random(seed)
        expected = propose(p.genes, [parent], 1, reference)[0]
        child, changes, trace = mutate(p, crossed, "standard", rng)
        assert child == effective(p, expected)[0]
        assert reference.getstate() == rng.getstate()
        assert trace["attempted"] and trace["noOp"] == (not changes)
        if FLOOR in trace["attempted"] and not child[SWITCH] and not enabled:
            assert FLOOR not in changes and FLOOR in trace["repairs"]
            assert (
                trace["attemptedSteps"][FLOOR] == trace["proposed"][FLOOR] - p.genes[FLOOR].default
            )
            assert FLOOR not in trace["steps"]
            saw_noop |= not changes
        if not enabled and not child[SWITCH] and FLOOR not in trace["attempted"]:
            assert trace["repairs"] == []  # An untouched masked default isn't a repair.
    if not enabled:
        assert saw_noop


@pytest.mark.parametrize("operator", ["small", "joint", "large"])
def test_typed_masked_mutation_audit(operator):
    p = policy()
    seen = set()
    joint_activation = cross_subsystem = False
    for seed in range(100):
        crossed = effective(p, {SWITCH: bool(seed % 2), QUALITY: 0.0, CAP: 50})[0]
        original = crossed.copy()
        result = mutate(p, crossed, operator, random.Random(seed))
        assert result == mutate(p, crossed, operator, random.Random(seed))
        child, changes, trace = result
        assert crossed == original == trace["before"]
        assert list(child) == FIELDS and child == effective(p, child)[0]
        assert json.loads(json.dumps(trace, allow_nan=False)) == trace
        assert trace["effective"] == changes == [k for k in FIELDS if child[k] != original[k]]
        assert trace["intended"] == operator and not trace["noOp"]
        assert trace["activated"] == ([FLOOR] if child[SWITCH] and not original[SWITCH] else [])
        assert trace["deactivated"] == ([FLOOR] if original[SWITCH] and not child[SWITCH] else [])
        assert child[SWITCH] == (child[FLOOR] is not None)
        assert type(child[CAP]) is int
        attempted = trace["attempted"]
        seen.update(attempted)
        assert len(attempted) == len(set(attempted))
        assert len(attempted) in {"small": (1,), "joint": (2, 3), "large": (4, 5, 6)}[operator]
        for field in (SWITCH, EXIT):
            if field in attempted:
                assert trace["booleans"][field] == {"from": original[field], "to": child[field]}
                assert child[field] is not original[field]
        for field in (FLOOR, QUALITY, MOMENTUM, CAP):
            if field not in changes or child[field] is None:
                continue
            g = p.genes[field]
            start = original[field] if original[field] is not None else g.default
            assert trace["steps"][field] == pytest.approx(child[field] - start)
            if operator == "small":
                assert abs(trace["steps"][field]) <= (
                    1 if field == CAP else 0.05 * (g.high - g.low)
                )
        if FLOOR in attempted and original[FLOOR] is None:
            assert SWITCH in attempted and child[FLOOR] != p.genes[FLOOR].default
            joint_activation = True
        cross_subsystem |= EXIT in attempted and len(attempted) > 1
    assert seen == set(FIELDS)
    if operator == "joint":
        assert joint_activation and cross_subsystem


@pytest.mark.parametrize("operator", ["standard", "small", "joint", "large"])
def test_crossover_holes_and_pins(operator):
    p = policy()
    pinned = Policy(p.space, [k for k in FIELDS if k != EXIT], {EXIT: False})
    crossed = effective(p, {})[0]
    crossed[SWITCH] = True  # Switch and missing dependent came from different parents.
    child, _, trace = mutate(pinned, crossed, operator, random.Random(42))
    assert trace["before"][FLOOR] == p.space[FLOOR].default
    assert EXIT not in trace["attempted"] and child[EXIT] is False
    assert child[SWITCH] == (child[FLOOR] is not None)
    assert FLOOR in trace["repairs"]


@pytest.mark.parametrize("operator", ["standard", "small", "joint", "large"])
def test_crossover_allele_is_retained_if_switch_reopens(operator):
    p = policy()
    crossed = effective(p, {})[0]
    crossed[FLOOR] = 0.25  # Inherited from a parent with the switch on.
    for seed in range(100):
        child, _, trace = mutate(p, crossed, operator, random.Random(seed))
        assert trace["before"][FLOOR] is None
        if child[SWITCH] and FLOOR not in trace["attempted"]:
            assert child[FLOOR] == crossed[FLOOR]
            break
    else:
        pytest.fail("No untargeted activation")


def test_pinned_switch_disables_dependent_and_shortens_large_move():
    p = policy()
    pinned = Policy(p.space, [QUALITY, EXIT], {SWITCH: False, CAP: 12, MOMENTUM: 0.1})
    child, changes, trace = mutate(pinned, effective(pinned, {})[0], "large", random.Random(7))
    assert child[SWITCH] is False
    assert changes == [QUALITY, EXIT] and trace["realized"] == "joint"
    assert trace["intended"] == "large"


def test_switch_activation_does_not_count_a_pin_as_an_edit():
    p = policy()
    pinned = Policy(p.space, [SWITCH], {FLOOR: 0.25})
    child, changes, trace = mutate(pinned, effective(pinned, {})[0], "small", random.Random(7))
    assert child[FLOOR] == 0.25 and changes == [SWITCH, FLOOR]
    assert trace["attempted"] == [SWITCH] and trace["activated"] == [FLOOR]
    assert trace["realized"] == "small" and trace["steps"][FLOOR] == 0
