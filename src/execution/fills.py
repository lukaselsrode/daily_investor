"""
execution/fills.py — Canonical broker-fill record.

`BrokerFill` is the normalized representation of one executed (or partially
executed) broker order, produced by `BrokerAdapter.get_order_history()`
implementations and by cross-broker import adapters, and consumed by
`portfolio.manual_actions` for bot-vs-manual attribution.

It lives in `execution/` (not `portfolio/`) because execution is a bottom
layer forbidden from depending on the portfolio layer — see
`[tool.importlinter]` in pyproject.toml. `portfolio.manual_actions`
re-exports it, so importing BrokerFill from either module names the
same class; execution modules import only from `execution.fills`.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BrokerFill:
    """One executed broker fill, normalized across brokers.

    order_id    — unique per fill source; the idempotency key for backfills
    symbol      — broker spelling (e.g. "BRK.B"); never re-spelled
    side        — "buy" | "sell"
    quantity    — shares executed (> 0)
    price       — average execution price (> 0)
    amount      — executed notional (quantity * price when the broker omits it)
    executed_at — ISO-8601 UTC timestamp of execution
    source      — "robinhood" | "csv:<basename>" | "<broker-name>"
    """

    order_id: str
    symbol: str
    side: str
    quantity: float
    price: float
    amount: float
    executed_at: str
    source: str
