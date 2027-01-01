"""
core/types.py — Canonical domain types shared across all modules.

These are the single source of truth for shared data shapes. No business logic lives here.

NOTE: The backtest-specific SimResult and BacktestReport are defined in
backtesting/types.py (canonical, extended schema). Import them from there.
core/types.py owns TradeRecord and SellDecision.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

# ---------------------------------------------------------------------------
# Trade records
# ---------------------------------------------------------------------------


@dataclass
class TradeRecord:
    """Single trade event, used for attribution and reporting."""

    date: str
    symbol: str
    side: Literal["buy", "sell"]
    quantity: float
    price: float
    amount: float
    reason: str = ""
    exit_type: Literal[
        "stop_loss",
        "trailing_stop",
        "take_profit",
        "weak_value",
        "yield_trap",
        "quality_floor",
        "harvest_exit",
        "trim_exit",
        "opportunity_cost",
        "delisted_or_acquired",  # simulator only: the price series ended (D11)
        "regime",
        "",
    ] = ""
    pnl: float = 0.0
    hold_days: int = 0
    is_partial: bool = False
    archetype: str = ""  # populated when archetype_aware=True
    archetype_at_entry: str = ""  # archetype assigned at buy time
    archetype_at_exit: str = ""  # archetype classification at sell time
    decision_source: str = ""  # "global_rule" | "archetype_rule" | "both" | ""
    # Cluster concentration metadata (populated when concentration cap is enforced).
    cluster_id: str = ""
    cluster_decision: str = ""  # "allowed" | "downsized" | "blocked" | ""
    cluster_block_reason: str = ""


# ---------------------------------------------------------------------------
# Sell decisions
# ---------------------------------------------------------------------------


@dataclass
class SellDecision:
    """
    Output of SellDecisionEngine.evaluate().
    Previously returned as a plain dict from evaluate_sell_candidate() in main.py.
    """

    symbol: str
    should_sell: bool
    reason: str
    severity: Literal["hard", "soft"] | None
    exit_type: (
        Literal["failure_exit", "harvest_exit", "trim_exit", "thesis_exit", "opportunity_cost"]
        | None
    )
    percent_change: float | None
    value_metric: float | None
    quality_score: float | None
    yield_trap_flag: bool | None
    trim_fraction: float | None = None
    decision_source: str = ""  # "global_rule" | "archetype_rule" | "both" | ""
    # Updated consecutive-weak-evaluation streak to persist, for the archetype
    # `thesis_exit_requires_confirmation` switch. None → the position is not in a weak
    # streak (caller resets to 0); an int → the new streak count to store.
    weak_streak_next: int | None = None
