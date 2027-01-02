"""Held positions the broker has given no price for over several weekly runs, such as delisted ones.

A name missing from the holdings list stops all purchases, because weights and caps cannot be
known. For a name that will never have a price again that would be for good, so after RUNS runs
the rest goes on without it. The numbers were fixed before any result was seen:

RUNS = 3      A failed request or an outage lasts minutes to a day. Three runs in a row, each with
              three tries, is no accident. The cost is two weeks of deposits waiting in cash.
MIN_DAYS = 5  Runs closer together than that count once: three attempts on one bad day are one
              observation, and a weekly run a day or two early still counts.

Only the reason "no price" qualifies, the same each time, and never one of the core funds: the
split of new money between funds and stocks rests on their value.
"""

from __future__ import annotations

import datetime
import json
import logging
import math
import os

from core.paths import DATA_DIRECTORY, atomic_write_text
from core.utils import safe_float

logger = logging.getLogger("investment_bot")

RUNS = 3
MIN_DAYS = 5
NO_PRICE = "no price"

_STORE = os.path.join(DATA_DIRECTORY, "unpriced_positions.json")


def _usable(row, today: datetime.date) -> bool:
    """All fields there, of the right kind, and not from the future."""
    try:
        price, runs = row["last_price"], row["runs"]
        since, last = (datetime.date.fromisoformat(row[k]) for k in ("since", "last_counted"))
        return (
            isinstance(row["reason"], str)
            and type(runs) is int
            and runs >= 1
            and since <= last <= today
            and (price is None or (type(price) in (int, float) and 0 <= price < math.inf))
        )
    except (KeyError, TypeError, ValueError):
        return False


def _load(today: datetime.date) -> tuple[dict[str, dict], bool]:
    """(the usable rows, whether that is all of the file). A name whose row is not usable starts
    counting again: purchases stay blocked for longer, not less."""
    try:
        with open(_STORE) as fh:
            store = json.load(fh)
        good = {symbol: row for symbol, row in store.items() if _usable(row, today)}
    except FileNotFoundError:
        return {}, True
    except Exception as exc:
        logger.warning(f"Could not read {os.path.basename(_STORE)}, counting starts again: {exc}")
        return {}, False
    if bad := sorted(store.keys() - good.keys()):
        logger.warning(f"{os.path.basename(_STORE)}: counting starts again for {', '.join(bad)}")
    return good, not bad


def note(missing: dict[str, dict], last_prices, funds, today: datetime.date) -> dict[str, dict]:
    """Count this run for every missing position and return the holdings rows of those that no
    longer stop purchases. `missing`: {symbol: {quantity, average_buy_price, reason}} from a
    readable positions list, empty when the list is whole. `last_prices`: callable, {symbol: price}
    as last saved."""
    (before, whole), store, rows = _load(today), {}, {}
    for symbol, position in missing.items():
        row = before.get(symbol)
        if row is None or row["reason"] != position["reason"]:
            price = safe_float(last_prices().get(symbol))
            if price is not None and not 0 <= price < math.inf:
                price = None
            row = dict(reason=position["reason"], since=str(today), runs=0, last_price=price)
        last = row.get("last_counted")
        if last is None or (today - datetime.date.fromisoformat(last)).days >= MIN_DAYS:
            row = {**row, "runs": row["runs"] + 1, "last_counted": str(today)}
        store[symbol] = row
        if row["runs"] < RUNS or row["reason"] != NO_PRICE:
            continue
        if symbol in funds:
            logger.error(
                f"{symbol}: CORE ETF WITHOUT A PRICE since {row['since']}. It stops ALL purchases "
                f"until you act. By hand: take {symbol} out of `etfs` and `harvest_etfs` in the "
                "config, and sell it in the app or ask Robinhood support to remove it."
            )
            continue
        quantity = safe_float(position["quantity"], 0.0) or 0.0
        cost = safe_float(position["average_buy_price"], 0.0) or 0.0
        # The higher of the two: a value too high leaves less room under the caps.
        value = quantity * max(cost, row["last_price"] or 0.0)
        rows[symbol] = dict(
            quantity=str(quantity),
            average_buy_price=str(cost),
            equity=f"{value:.2f}",
            unpriced=True,
        )
        logger.error(
            f"{symbol}: HELD WITHOUT A PRICE since {row['since']} ({row['runs']} weekly runs). "
            f"It no longer stops purchases and counts as ${value:,.2f}. No stop-loss can work for "
            "it. By hand: sell it in the app, or ask Robinhood support to remove it."
        )
    if store != before or not whole:
        atomic_write_text(_STORE, json.dumps(store, indent=1))
    return rows
