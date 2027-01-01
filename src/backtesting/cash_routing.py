"""
backtesting/cash_routing.py — how the simulator routes cash between the ETF core and
the stock sleeve at a rebalance (tickets D02 and D12).

Two policies:

``live_resplit`` (default for ``overall_strategy`` and ``etf_allocation``)
    Mirrors the live run (``portfolio/manager.py``): cash carried in from earlier runs
    is NOT tagged as sleeve cash. At the next run it is split together with the new
    contribution by the deficit-aware rule of ``_compute_contribution_split``; only cash
    raised by a full exit earlier in the same run is recycled whole into the stock
    budget; and after the stock buys an end-of-run sweep fills the ETF shortfall against
    ``index_pct`` of portfolio value (``_compute_etf_sweep_amount``).

``hold_in_sleeve`` (the only policy of ``active_sleeve_compounding``; selectable for the
    other two scopes as the "before" arm: pre-D02 ``overall_strategy``, pre-D12
    ``etf_allocation``)
    ETFs receive ``index_pct`` of each contribution and nothing else; unspent cash stays
    in the sleeve and all of it is the stock budget of every later rebalance.

``etf_allocation`` is the same whole portfolio as ``overall_strategy``, scored for its ETF
leg (ETF weights from the vector's slots), so it follows the same rule. Consequence: the
split reads the ETF sleeve's value, so two ETF candidates no longer hold identical stock
books; the stock PARAMETERS are still frozen and identical.

``active_sleeve_compounding`` keeps its own cash ON PURPOSE: it measures the stock
picker as an isolated compounding book, so cash it could not deploy must stay inside it
and drag on it. A cash balance, cash drag or idle-cash figure is therefore NOT comparable
between that scope and the other two, and the re-split is refused there rather than
silently mixed.

The arithmetic below is a re-statement of the live rule on plain numbers. Parity with
the live methods is pinned by ``tests/test_sim_cash_routing.py``; live code is not
imported here and is not changed by this module.
"""

from __future__ import annotations

ROUTING_RESPLIT = "live_resplit"
ROUTING_SLEEVE = "hold_in_sleeve"
CASH_ROUTING_POLICIES = (ROUTING_RESPLIT, ROUTING_SLEEVE)
_RESPLIT_SCOPES = ("overall_strategy", "etf_allocation")


def resolve_cash_routing(scope: str, requested: str | None = None) -> str:
    """The routing policy a run uses. ``None`` = the scope's default."""
    if requested is None:
        return ROUTING_RESPLIT if scope in _RESPLIT_SCOPES else ROUTING_SLEEVE
    if requested not in CASH_ROUTING_POLICIES:
        raise ValueError(
            f"unknown carried_cash_routing {requested!r}; expected one of {CASH_ROUTING_POLICIES}"
        )
    if requested == ROUTING_RESPLIT and scope not in _RESPLIT_SCOPES:
        raise ValueError(
            f"carried_cash_routing={ROUTING_RESPLIT!r} is defined for {_RESPLIT_SCOPES} only: "
            f"scope {scope!r} keeps unspent cash in its own book by design, so its cash "
            "figures are not comparable with the whole-portfolio scopes"
        )
    return requested


def split_new_cash(
    total_cash: float,
    portfolio_equity: float,
    etf_equity: float,
    index_pct: float,
    *,
    deficit_routing: bool,
    drift_tolerance: float,
) -> tuple[float, float]:
    """(etf_amount, stock_amount) for cash that is not same-run exit proceeds.

    Mirror of ``PortfolioManager._compute_contribution_split``: ETF share of portfolio
    value above target + tolerance → all to stocks; below target − tolerance → fill the
    ETF shortfall first; otherwise the proportional ``index_pct`` split.
    """
    if deficit_routing and portfolio_equity > 0:
        drift = etf_equity / portfolio_equity - index_pct
        if drift > drift_tolerance:
            return 0.0, total_cash
        if drift < -drift_tolerance:
            deficit = max(0.0, portfolio_equity * index_pct - etf_equity)
            etf_amount = min(total_cash, deficit)
            return etf_amount, total_cash - etf_amount
    etf_amount = total_cash * index_pct
    return etf_amount, total_cash - etf_amount


def sweep_amount(
    remaining_cash: float, portfolio_equity: float, etf_equity: float, index_pct: float
) -> float:
    """End-of-run ETF sweep: the ETF shortfall against target, capped by the cash left.

    Mirror of ``PortfolioManager._compute_etf_sweep_amount``.
    """
    if remaining_cash <= 0:
        return 0.0
    if portfolio_equity <= 0:
        return remaining_cash * index_pct
    return min(remaining_cash, max(0.0, portfolio_equity * index_pct - etf_equity))
