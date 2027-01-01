import random
from itertools import product

from tuning.genetic.evolution import frontier, propose, select
from tuning.genetic.legacy import run_de
from tuning.genetic.types import Gene, Point


def test_exhaustive_directions_and_crowding():
    points = [Point({"a": a, "b": b}, (a + b, a * a + b)) for a, b in product(range(4), repeat=2)]
    for d in product((1, -1), repeat=2):

        def dominates(p, q, d=d):
            diff = [s * (x - y) for s, x, y in zip(d, p.fitness, q.fitness, strict=True)]
            return min(diff) >= 0 and max(diff) > 0

        expected = [p for p in points if not any(dominates(q, p) for q in points)]
        assert frontier(points, d) == expected
    line = [Point({"i": i}, (i, 5 - i)) for i in range(6)]
    assert select(line, 2) == [line[0], line[-1]]


def test_joint_flip_and_typed_proposals():
    g = {"flag": Gene("flag", "bool", False), "x": Gene("x", "int", 0, 0, 3)}

    def reward(c):
        if c["flag"] and c["x"] == 3:
            return 5
        return -int(c["flag"]) - c["x"]

    assert reward({"flag": False, "x": 3}) < 0 and reward({"flag": True, "x": 0}) < 0
    rng = random.Random(42)
    parents = []
    for _ in range(6):
        children = propose(g, parents, 8, rng)
        parents = select(parents + [Point(c, (reward(c),) * 2) for c in children], 8)
    assert parents[0].fitness == (5, 5)
    g["x"] = Gene("x", "int", 0, 0, 3, when=("flag", True))
    batch = propose(g, [], 10, random.Random(7))
    assert any(c["flag"] and c["x"] > 0 for c in batch)
    assert all(c["x"] == 0 for c in batch if not c["flag"])


def test_bounded_de_repeatable():
    g = {"flag": Gene("flag", "bool", True), "x": Gene("x", "float", 0.5)}

    def sample():
        rows = []

        def evaluate(c):
            rows.append(c)
            return c["x"], -c["x"]

        run_de(g, evaluate, seed=7, budget=15, population=6)
        return rows

    a = sample()
    assert a == sample() and len(a) == 15 and {c["flag"] for c in a} == {True, False}
