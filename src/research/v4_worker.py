"""Test-only behavioral fixture, never used for research scoring."""

import time

from research.v4_base import token


def fixture(task):
    # Separate two-trade-optima landscape, never substituted for training.
    time.sleep(task.get("delay", 0))
    z = task["candidate"].get("candidate_selection.min_momentum_score", 0.1)
    runs = [["LEFT" if z < 0.05 else "RIGHT", 0, 3]]
    a = 1 - (z + 0.2) ** 2
    b = 1 - (z - 0.3) ** 2
    return dict(
        sharpe=a,
        calmar=b,
        raw=[a, b],
        fitness=[a, b],
        portfolio=a / 10,
        feasible=True,
        exposure=0.5,
        cash=0.05,
        trades=25,
        turnover=0.5,
        entries=25,
        exits=24,
        pattern=token(runs),
        tradePattern=token(runs),
        heldRuns=runs,
        seconds=0.0,
    )
