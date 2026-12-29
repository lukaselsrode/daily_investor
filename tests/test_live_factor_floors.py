"""Live factor-floor gate (_apply_factor_floors) mirrors the simulator's semantics.

The simulator gates candidates with `score >= floor` and NaN fails closed
(backtesting/simulator.py). These tests pin the live helper to the same
semantics so the sim-validated entry floors behave identically in live buying.
"""

import math

import pandas as pd

from portfolio.manager import _apply_factor_floors
from util import CANDIDATE_SELECTION_PARAMS


def _frame(**cols):
    n = max(len(v) for v in cols.values())
    data = {"symbol": [f"SYM{i}" for i in range(n)]}
    data.update(cols)
    return pd.DataFrame(data)


def test_floor_is_inclusive_geq():
    """Exactly-at-floor names pass; below-floor names are excluded (sim parity)."""
    df = _frame(momentum_score=[0.09, 0.10, 0.11], quality_score=[1.0, 1.0, 1.0])
    out, excluded = _apply_factor_floors(
        df, {"min_momentum_score": 0.10, "min_quality_score": 0.0}
    )
    assert out["symbol"].tolist() == ["SYM1", "SYM2"]
    assert excluded == {"min_momentum_score": ["SYM0"]}


def test_nan_fails_closed():
    """NaN factor scores are excluded, matching numpy NaN-comparison behavior in the sim."""
    df = _frame(momentum_score=[math.nan, 0.5], quality_score=[1.0, 1.0])
    out, excluded = _apply_factor_floors(
        df, {"min_momentum_score": 0.10, "min_quality_score": 0.0}
    )
    assert out["symbol"].tolist() == ["SYM1"]
    assert excluded["min_momentum_score"] == ["SYM0"]


def test_zero_floor_and_missing_column_skip_gate():
    """floor <= 0 or an absent column leaves the frame untouched (dollar-volume convention)."""
    df = _frame(momentum_score=[0.01, 0.02])  # no quality_score column
    out, excluded = _apply_factor_floors(
        df, {"min_momentum_score": 0.0, "min_quality_score": 0.5}
    )
    assert out["symbol"].tolist() == ["SYM0", "SYM1"]
    assert excluded == {}


def test_both_floors_apply_and_report_separately():
    df = _frame(
        quality_score=[0.0, 0.9, 0.9],
        momentum_score=[0.9, -0.5, 0.9],
    )
    out, excluded = _apply_factor_floors(
        df, {"min_quality_score": 0.5, "min_momentum_score": 0.1}
    )
    assert out["symbol"].tolist() == ["SYM2"]
    assert excluded == {
        "min_quality_score": ["SYM0"],
        "min_momentum_score": ["SYM1"],
    }


def test_live_config_floors_are_enforced_by_default():
    """The gate defaults to the live config's candidate_selection floors.

    Uses the live constants (not hardcoded values): a name epsilon below each
    configured floor must be excluded, a name at the floor must pass.
    """
    q_floor = float(CANDIDATE_SELECTION_PARAMS["min_quality_score"])
    m_floor = float(CANDIDATE_SELECTION_PARAMS["min_momentum_score"])
    assert m_floor > 0.0, "campaign-adopted momentum floor should be active in config"
    df = _frame(
        quality_score=[q_floor, max(q_floor, 0.01) - 1e-6, q_floor],
        momentum_score=[m_floor, m_floor, m_floor - 1e-6],
    )
    out, excluded = _apply_factor_floors(df)
    assert out["symbol"].tolist() == ["SYM0"]
    expected_gated = {"SYM2": "min_momentum_score"}
    if q_floor > 0.0:
        expected_gated["SYM1"] = "min_quality_score"
    for sym, key in expected_gated.items():
        assert sym in excluded.get(key, []), (sym, key, excluded)
