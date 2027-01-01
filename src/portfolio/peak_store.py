"""
portfolio/peak_store.py — the stored trailing peak, kept in the units of today's shares.

`peak_prices.csv` holds the highest price a run has seen for each holding. A stock split changes
the unit of the price, so each row also keeps the share count, average cost and price of the run
that wrote it. `settle` compares them with the holding of today:

  split      Count, average cost and price all moved by one plain ratio and the money paid is
             the same: the peak is divided by the ratio.
  unclear    A split and a trade between two runs, cash for part of a share, or a broker that has
             updated some fields only. The row, with the old peak, stays as it was for MAX_WAIT.
             Meanwhile the trailing stop is judged on a floor: the old peak divided by the largest
             ratio that fits. If no ratio fits either, it is not judged at all.
  otherwise  The peak is raised to today's price, as it always was.

An unclear row that turns out to be no split goes on with the old peak. One that is still unclear
after MAX_WAIT goes on from the floor (without one: afresh, as for a name seen the first time).
Files and rows without the extra columns load as they are; a split before the first run that
writes them cannot be seen.
"""

from __future__ import annotations

import datetime
import logging
from dataclasses import dataclass, replace

import pandas as pd

from core.paths import atomic_write_text
from core.utils import safe_float

logger = logging.getLogger(__name__)

# New shares per old share; each also as its inverse, a reverse split.
_RATIOS = (*range(2, 101), 3 / 2, 4 / 3, 5 / 4, 5 / 2, 6 / 5)
# Broker rounding of the count (6 decimals) and the average cost (4).
_TOLERANCE = 0.002
# Prices at which a trade between two runs can have been made, around the prices of those runs.
_LOWEST_FILL, _HIGHEST_FILL = 0.7, 1.4
# At or above this part of the lower price a purchase is one, whatever the price did since.
_LOWEST_PURCHASE = 0.9
# A sale and a purchase between two runs: the average cost cannot fall under the price paid.
_LOWEST_COST = 0.9
# If trades explain the week, a split is suspected only when the price fell by most of its ratio.
# Lower: fewer missed splits, more false alarms when a holding is sold and bought in one week.
_FALL = 0.75
MAX_WAIT = datetime.timedelta(days=5)


@dataclass(frozen=True)
class PeakRow:
    peak: float
    quantity: float | None = None
    cost: float | None = None
    price: float | None = None
    unclear_since: str | None = None


def _positive(value) -> float | None:
    number = safe_float(value)
    return number if number and number > 0 else None


def _plain(ratio: float) -> float | None:
    known = (k for r in _RATIOS for k in (r, 1 / r))
    return next((k for k in known if abs(ratio / k - 1) <= _TOLERANCE), None)


def _split(row: PeakRow, quantity: float, cost: float, price: float) -> tuple[float, bool]:
    """(new shares per old one, whether that is certain). (1, True): no split; (1, False): unclear
    and no ratio fits."""
    if not (row.quantity and row.cost and row.price):
        return 1.0, True
    money, added = quantity * cost - row.quantity * row.cost, quantity - row.quantity
    low, moved = min(row.price, price), row.price / price
    by_cost, by_count = _plain(row.cost / cost), _plain(quantity / row.quantity)
    if by_cost and abs(money) <= _TOLERANCE * row.quantity * row.cost:
        # The price must be nearer to the split than to the old price: one that is not updated
        # yet would be stored as the new peak.
        if by_cost > 1:
            return by_cost, moved > by_cost**0.5
        return (by_cost, True) if moved < by_cost**0.5 else (1.0, False)
    elif abs(cost / row.cost - 1) <= 1e-6:
        # Count and price of a split without its cost: the price would look like a crash.
        lagging = by_count and by_count > 1 and moved > by_count**0.5
        return (by_count, False) if lagging else (1.0, True)
    elif cost > row.cost and added <= 0:
        return 1.0, True  # after a reverse split the peak is too low and is raised to the price
    paid = money / added if added > 0 else 0.0
    if paid >= _LOWEST_PURCHASE * low:
        return 1.0, True

    def fits(ratio: float) -> bool:
        if moved < ratio**_FALL and (cost >= _LOWEST_COST * low or paid >= _LOWEST_FILL * low):
            return False  # trades explain it, and the price is not that of a split
        bought = quantity / row.quantity - ratio
        if bought <= _TOLERANCE * ratio:  # some sold or paid in cash, or the count lags
            return ratio == by_cost
        market = (row.price / ratio, price if moved > ratio**0.5 else price / ratio)
        price_paid = (quantity * cost / row.quantity - row.cost) / bought
        return _LOWEST_FILL * min(market) <= price_paid <= _HIGHEST_FILL * max(market)

    fitting = [r for r in _RATIOS if fits(r)]
    if fitting:
        return max(fitting), False
    smallest = min(_RATIOS)
    no_split = quantity < smallest * row.quantity and row.cost < smallest * cost
    return 1.0, no_split or cost >= _LOWEST_COST * low or paid >= _LOWEST_FILL * low


def _unclear_since(row: PeakRow, today: datetime.date) -> datetime.date:
    # A date in the future is a wrong clock or a damaged row.
    return min(datetime.date.fromisoformat(row.unclear_since or today.isoformat()), today)


def _note(row: PeakRow, ratio: float, since: datetime.date) -> str:
    if ratio > 1:
        rule = f"on a peak of ${row.peak / ratio:.2f} instead of ${row.peak:.2f}"
        return f"Possible stock split, unclear since {since}: trailing stop judged {rule}."
    return f"Possible stock split, unclear since {since}: trailing stop paused, stop-loss active."


def settle(
    symbol: str, row: PeakRow | None, holding: dict, price: float, today: datetime.date
) -> tuple[PeakRow, float | None]:
    """(row to store, peak to judge the trailing stop on today or None)."""
    quantity, cost = (_positive(holding.get(k)) for k in ("quantity", "average_buy_price"))
    fresh = PeakRow(max(cost or 0.0, price), quantity, cost, price)
    if row is None or row.peak <= 0:
        return fresh, fresh.peak
    if not (quantity and cost):  # nothing to compare: keep what the next run needs for it
        row = replace(row, peak=max(row.peak, price))
        return row, row.peak
    ratio, certain = _split(row, quantity, cost, price)
    if certain:
        if ratio != 1:
            logger.warning(
                "%s: split, %g new shares per old one; peak $%.2f is now $%.2f",
                symbol,
                ratio,
                row.peak,
                row.peak / ratio,
            )
        peak = max(row.peak / ratio, price)
        return replace(fresh, peak=peak), peak
    floor = max(row.peak / ratio, price) if ratio > 1 else None
    since = _unclear_since(row, today)
    over = today - since >= MAX_WAIT
    logger.warning(
        "%s: now %g shares at $%.4f, before %g at $%.4f. %s%s",
        symbol,
        quantity,
        cost,
        row.quantity,
        row.cost,
        _note(row, ratio, since),
        " From today this is the stored peak." if floor and over else "",
    )
    if over:
        return replace(fresh, peak=floor or fresh.peak), floor or fresh.peak
    return replace(row, unclear_since=since.isoformat()), floor


def load(path) -> dict[str, PeakRow]:
    """Rows of the file. Raises what pandas raises when there is no readable file."""
    df = pd.read_csv(path)
    if not {"symbol", "peak_price"} <= set(df.columns):
        return {}
    rows = {}
    for row in df.to_dict("records"):
        try:
            since = datetime.date.fromisoformat(str(row.get("unclear_since"))).isoformat()
        except ValueError:
            since = None
        rows[row["symbol"]] = PeakRow(
            float(row["peak_price"]),
            *(_positive(row.get(k)) for k in ("quantity", "average_buy_price", "price")),
            since,
        )
    return rows


def save(path, rows: dict[str, PeakRow]) -> None:
    table = pd.DataFrame(
        [
            {
                "symbol": symbol,
                "peak_price": row.peak,
                "quantity": row.quantity,
                "average_buy_price": row.cost,
                "price": row.price,
                "unclear_since": row.unclear_since,
            }
            for symbol, row in rows.items()
        ]
    )
    atomic_write_text(path, table.to_csv(index=False))


def for_display(path, holdings: dict[str, dict]) -> tuple[dict[str, float], dict[str, str]]:
    """(peaks the next sell cycle would judge these holdings on, a note per unclear holding)."""
    from portfolio.exit_levels import live_price

    peaks, notes, today = {}, {}, datetime.date.today()
    for symbol, row in load(path).items():
        holding = holdings.get(symbol, {})
        price, peak = live_price(holding), row.peak
        if price:
            _, peak = settle(symbol, row, holding, price, today)
            quantity, cost = (_positive(holding.get(k)) for k in ("quantity", "average_buy_price"))
            if quantity and cost:
                ratio, certain = _split(row, quantity, cost, price)
                if not certain:
                    notes[symbol] = _note(row, ratio, _unclear_since(row, today))
        if peak:
            peaks[symbol] = peak
    return peaks, notes
