"""Strict, offline import of executed equity orders from a normalized CSV export."""

from __future__ import annotations

import csv
import hashlib
import math
import re
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path

from execution.fills import BrokerFill

_REQUIRED = {"symbol", "side", "quantity", "price", "executed_at"}
_OPTIONAL = {"amount", "order_id"}


def _positive(raw: str, field: str) -> Decimal:
    try:
        value = Decimal(raw)
    except InvalidOperation:
        value = Decimal(0)
    if "_" in raw or not value.is_finite() or not 0 < float(value) < math.inf:
        raise ValueError(f"{field} must be a positive, finite number")
    return value


def _utc(raw: str) -> str:
    # datetime.fromisoformat accepts arbitrary separators and truncates sub-microseconds.
    if not re.fullmatch(
        r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,6})?)?(?:Z|[+-](?:[01]\d|2[0-3]):[0-5]\d)?)?",
        raw,
    ):
        raise ValueError("executed_at must be an ISO date or timestamp with an optional UTC offset")
    try:
        when = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        when = when.astimezone(timezone.utc)
    except (ValueError, OverflowError) as exc:
        raise ValueError("invalid executed_at date or time") from exc
    if when > datetime.now(timezone.utc):
        raise ValueError("executed_at is in the future; import completed trades only")
    return when.isoformat()


def _fill(row: dict[str, str], source: str, broker: str) -> BrokerFill:
    symbol = row["symbol"].upper()
    if not re.fullmatch(r"[A-Z][A-Z0-9]*(?:[./-][A-Z0-9]+)*", symbol):
        raise ValueError("expected an equity ticker in symbol")
    side = row["side"].lower()
    if side not in {"buy", "sell"}:
        raise ValueError("side must be buy or sell")
    when = _utc(row["executed_at"])
    quantity = _positive(row["quantity"], "quantity")
    price = _positive(row["price"], "price")
    gross = quantity * price
    amount = _positive(row.get("amount") or str(gross), "amount")
    if abs(amount - gross) > Decimal("0.01"):
        raise ValueError("amount must equal quantity × price to within one cent (before fees)")
    order_id = row.get("order_id", "")
    if order_id:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:/-]*", order_id):
            raise ValueError("invalid order_id")
        # The ledger keys by ID alone. Preserve exact Robinhood IDs for registry matches.
        if broker and broker != "robinhood":
            order_id = f"broker:{broker}:{order_id}"
    else:
        # Identity must survive renames, reordering, overlapping exports and equivalent
        # decimal/timezone spellings. A row number can silently hide a different fill.
        parts = [broker, symbol, side, when, str(quantity.normalize()), str(price.normalize())]
        order_id = "csv:" + hashlib.sha256("|".join(parts).encode()).hexdigest()
    return BrokerFill(
        order_id=order_id,
        symbol=symbol,
        side=side,
        quantity=float(quantity),
        price=float(price),
        amount=float(amount),
        executed_at=when,
        source=source,
    )


def load_fills_from_csv(path: str | Path, *, broker: str | None = None) -> list[BrokerFill]:
    """All or nothing. Read UTF-8 spreadsheet exports, never contact a broker or change history."""
    file = Path(path).expanduser()
    label = (broker or "").strip().lower()
    if broker is not None and not re.fullmatch(r"[a-z0-9][a-z0-9_. -]{0,63}", label):
        raise ValueError("broker must be a short, nonempty source label")
    source = label or f"csv:{file.name}"
    fills, errors = [], []
    seen: dict[str, int] = {}
    identities: dict[tuple, tuple[int, bool]] = {}
    with file.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        try:
            fields = [f.strip().lower() for f in next(reader, [])]
            missing = _REQUIRED.difference(fields)
            unknown = set(fields) - _REQUIRED - _OPTIONAL
            if missing:
                raise ValueError("Missing CSV columns: " + ", ".join(sorted(missing)))
            if unknown or len(set(fields)) != len(fields):
                raise ValueError(
                    "Unexpected or duplicate CSV columns. Use docs/manual_fills_template.csv"
                )
            for values in reader:
                if not values:
                    continue
                number = reader.line_num
                try:
                    if len(values) != len(fields):
                        raise ValueError(f"expected {len(fields)} columns, got {len(values)}")
                    row = dict(zip(fields, (v.strip() for v in values), strict=True))
                    fill = _fill(row, source, label)
                    if fill.order_id in seen:
                        raise ValueError(
                            f"duplicate of row {seen[fill.order_id]}; supply distinct order_id values for separate fills"
                        )
                    fingerprint = (
                        fill.symbol,
                        fill.side,
                        fill.executed_at,
                        fill.quantity,
                        fill.price,
                    )
                    explicit = bool(row.get("order_id"))
                    if fingerprint in identities:
                        prior, had_id = identities[fingerprint]
                        if not (had_id and explicit):
                            raise ValueError(
                                f"ambiguous match to row {prior}; check both order IDs"
                            )
                    identities[fingerprint] = number, explicit
                    seen[fill.order_id] = number
                    fills.append(fill)
                except ValueError as exc:
                    errors.append(f"Row {number}: {exc}")
        except (csv.Error, UnicodeDecodeError) as exc:
            raise ValueError(
                f"Invalid UTF-8 CSV near row {max(reader.line_num, 1)}: {exc}"
            ) from exc
    if errors:
        raise ValueError("Invalid CSV; no rows imported:\n" + "\n".join(errors))
    if not fills:
        raise ValueError("No executions found. Add at least one buy or sell to the template.")
    return fills
