"""
execution/base.py — BrokerAdapter protocol.

Every broker implementation (Robinhood, Paper, future Alpaca/IBKR) must satisfy
this interface. PortfolioManager and TradeExecutor depend only on this protocol,
never on robin_stocks directly.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from execution.fills import BrokerFill


@dataclass
class OrderResult:
    """`success` means placed. It is also True for state "unknown": the broker's answer was lost
    and the order could not be found. Callers then treat it as placed (money spent, name sold),
    because a second order is the worse mistake."""

    symbol: str
    side: Literal["buy", "sell"]
    amount: float
    quantity: float
    success: bool
    order_id: str | None
    state: str
    detail: str = ""


class ShortHoldings(dict):
    """Holdings that lack at least one open position, or could not be checked for that.

    `missing` maps each lacking symbol to its quantity, average_buy_price and the reason; it is
    empty when the check itself failed."""

    def __init__(self, holdings: dict, missing: dict[str, dict]) -> None:
        super().__init__(holdings)
        self.missing = missing


class BrokerAdapter(ABC):
    """Minimal broker interface needed by PortfolioManager."""

    is_live: bool = True  # False for PaperBroker — skips side-effects like CSV saves

    # Fraction of cash a buy must leave uncommitted for the order to be accepted.
    # Robinhood pays fractional orders from cash only and validates the rounded
    # share quantity at the live ask, so a $40.00 order into $40.00 of cash is
    # rejected ("You can only purchase N shares"). Sizing code divides available
    # cash by (1 + buffer) before capping an order; 0.0 means "spend to the cent".
    buy_cash_buffer_pct: float = 0.0

    @abstractmethod
    def buy_fractional(self, symbol: str, amount: float) -> OrderResult:
        """Place a fractional dollar-amount buy order."""

    @abstractmethod
    def buy_whole(self, symbol: str, quantity: int) -> OrderResult:
        """Place a whole-share market buy order."""

    @abstractmethod
    def sell(self, symbol: str, quantity: float) -> OrderResult:
        """Sell an entire position (fractional or whole shares)."""

    @abstractmethod
    def get_holdings(self) -> dict:
        """Return {symbol: holding_data} for all open positions.

        A broker that cannot vouch for the list returns `ShortHoldings`."""

    @abstractmethod
    def get_cash(self) -> float:
        """Return available cash balance."""

    @abstractmethod
    def get_portfolio_value(self) -> float:
        """Return total portfolio equity."""

    @abstractmethod
    def get_open_orders(self) -> list[dict]:
        """Return all open (not filled) orders."""

    def get_order_history(self, since: str | None = None) -> list[BrokerFill]:
        """Return executed fills (`execution.fills.BrokerFill`) from the broker's
        order history, newest-last. `since` is an ISO date/datetime lower bound.

        Default: [] — paper/sim brokers have no out-of-band order history
        (every order they know about was placed by the bot)."""
        return []

    def enrich_holdings_created_at(self, holdings: dict) -> None:  # noqa: B027
        """Backfill initiation dates from order history (no-op for non-live brokers)."""

    def clear_orders_cache(self) -> None:  # noqa: B027
        """Clear any cached order data (no-op for non-live brokers)."""


class UnknownCash(float):
    """The cash balance could not be read. Counts as 0 in sums, so nothing is spent on it, but it
    is not an empty account: make no deposit because of it."""

    def __format__(self, spec: str) -> str:
        return "unknown"
