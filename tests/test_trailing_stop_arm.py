"""
tests/test_trailing_stop_arm.py — profit-armed trailing stop ("hold like Buffett").

The trailing stop only goes live once a position's peak has cleared
cost * (1 + sell_rules.trailing_stop_arm_gain). All thresholds come from the
live config so the tests track whatever is actually deployed.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd
import pytest

import portfolio.sell_engine as se
from portfolio.position_archetypes import get_archetype_policy
from portfolio.sell_engine import SellDecisionEngine, trailing_stop_armed
from util import ARCHETYPE_PARAMS, SELL_RULES

ARM = float(SELL_RULES["trailing_stop_arm_gain"])
COST = 100.0


def _holding(price: float, avg: float = COST) -> dict:
    return {
        "price": str(price),
        "average_buy_price": str(avg),
        "quantity": "1.0",
        "percent_change": str((price / avg - 1.0) * 100.0),
    }


def _metrics() -> pd.Series:
    # Healthy fundamentals: no thesis / quality / yield-trap exit can fire.
    return pd.Series({"value_metric": 1.0, "quality_score": 0.9, "yield_trap_flag": False})


def _policy(trail: float):
    return get_archetype_policy(
        "core_default", {"enabled": True, "core_default": {"trailing_stop_pct": trail}},
    )


@pytest.fixture
def arch_on(monkeypatch):
    monkeypatch.setattr(se, "ARCHETYPE_PARAMS", {"enabled": True})


def test_live_config_arms_the_trail():
    assert ARM > 0, "sell_rules.trailing_stop_arm_gain must be > 0 for the Buffett hold"


def test_armed_trail_can_never_realise_a_loss():
    """(1 + arm) * (1 + trail) >= 1 for every archetype: an armed trail exits above cost."""
    for arch, entry in ARCHETYPE_PARAMS.items():
        if not isinstance(entry, dict) or "trailing_stop_pct" not in entry:
            continue
        floor = (1.0 + ARM) * (1.0 + float(entry["trailing_stop_pct"]))
        assert floor >= 1.0, (
            f"{arch}: arm {ARM:+.0%} x trail {entry['trailing_stop_pct']:+.0%} "
            f"exits at {floor - 1:+.1%} of cost — the trail could sell at a loss"
        )
    global_floor = (1.0 + ARM) * (1.0 + float(SELL_RULES["trailing_stop_pct"]))
    assert global_floor >= 0.0  # global fallback is looser by design; must stay sane


class TestArmingPredicate:

    def test_below_arm_gain_is_disarmed(self):
        assert not trailing_stop_armed(COST * (1 + ARM) * 0.999, COST, ARM)

    def test_at_arm_gain_is_armed(self):
        assert trailing_stop_armed(COST * (1 + ARM), COST, ARM)

    def test_unknown_cost_is_disarmed(self):
        assert not trailing_stop_armed(500.0, None, ARM)
        assert not trailing_stop_armed(500.0, 0.0, ARM)

    def test_zero_arm_gain_is_legacy_always_armed(self):
        assert trailing_stop_armed(COST, COST, 0.0)
        assert trailing_stop_armed(None, None, 0.0)


class TestEngine:

    def test_unarmed_position_is_not_sold_on_drawdown_from_peak(self, arch_on):
        """Peak just under the arm gain, price well below the trail width: HOLD."""
        trail = -0.20
        peak = COST * (1 + ARM) * 0.99
        price = peak * (1 + trail - 0.05)        # -25% from peak, still above stop_loss
        assert price / COST - 1 > SELL_RULES["stop_loss_pct"]
        d = SellDecisionEngine().evaluate(
            "X", _holding(price), _metrics(), peak_price=peak, archetype_policy=_policy(trail),
        )
        assert not d.should_sell, d.reason

    def test_armed_position_is_sold_on_drawdown_from_peak(self, arch_on):
        trail = -0.20
        peak = COST * (1 + ARM) * 1.01
        price = peak * (1 + trail - 0.01)
        d = SellDecisionEngine().evaluate(
            "X", _holding(price), _metrics(), peak_price=peak, archetype_policy=_policy(trail),
        )
        assert d.should_sell and d.severity == "hard" and "trailing stop" in d.reason
        assert d.percent_change is not None and d.percent_change > 0, "armed trail exits in profit"

    def test_loser_below_cost_is_left_to_stop_loss(self, arch_on):
        """The 2026-09-09 NOMD/FDS shape: never above cost, -10% from peak → HOLD."""
        peak = COST
        price = COST * 0.90
        d = SellDecisionEngine().evaluate(
            "NOMD", _holding(price), _metrics(), peak_price=peak, archetype_policy=_policy(-0.07),
        )
        assert not d.should_sell, d.reason

    def test_catastrophic_stop_loss_still_fires_when_disarmed(self, arch_on):
        price = COST * (1 + SELL_RULES["stop_loss_pct"] - 0.01)
        d = SellDecisionEngine().evaluate(
            "X", _holding(price), _metrics(), peak_price=COST, archetype_policy=_policy(-0.20),
        )
        assert d.should_sell and "stop loss" in d.reason

    def test_legacy_behaviour_when_arm_gain_is_zero(self, arch_on, monkeypatch):
        monkeypatch.setattr(se, "_TRAIL_ARM_GAIN", 0.0)
        d = SellDecisionEngine().evaluate(
            "X", _holding(COST * 0.90), _metrics(), peak_price=COST, archetype_policy=_policy(-0.07),
        )
        assert d.should_sell and "trailing stop" in d.reason


def test_simulator_reads_the_same_knob():
    from backtesting import simulator
    assert simulator._TRAIL_ARM_GAIN == pytest.approx(ARM)
