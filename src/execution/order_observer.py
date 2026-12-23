"""Run-local broker evidence. Never submit, retry or cancel an order here."""

import math

from core import progress

_STATES = {
    "filled": "filled",
    "partially_filled": "partial",
    "partial": "partial",
    "cancelled": "cancelled",
    "canceled": "cancelled",
    "voided": "cancelled",
    "expired": "cancelled",
    "rejected": "failed",
    "denied": "failed",
    "failed": "failed",
    "queued": "pending",
    "confirmed": "pending",
    "unconfirmed": "pending",
    "pending": "pending",
}


def _positive(value):
    try:
        n = float(value)
        return n if math.isfinite(n) and n > 0 else None
    except (ValueError, TypeError, OverflowError):
        return None


class OrderObserver:
    def __init__(self, scope):
        self.scope = scope
        self.open = {}

    def submitted(self, symbol, side, response, amount=None, quantity=None):
        info = response if isinstance(response, dict) else {}
        key = info.get("id")
        row = dict(
            symbol=symbol,
            side=side,
            order_id=key,
            requested_quantity=quantity,
            requested_amount=amount,
        )
        if not key:
            rejected = (
                info.get("state") in ("rejected", "failed", "denied")
                or str(info.get("detail", "")).strip().lower() == "rejected"
            )
            progress.observe("order", **row, state="failed" if rejected else "unknown")
            return
        self.open[key] = row
        progress.observe("order", **row, state="submitted")
        self.update(key, info)

    def update(self, key, info):
        row = self.open.get(key)
        if not row or not info or not isinstance(info, dict) or info.get("id", key) != key:
            return
        if any(info.get(k, row[k]) != row[k] for k in ("symbol", "side")):
            return
        raw = str(info.get("state") or "unknown").lower()
        state = _STATES.get(raw, "unknown")
        qty = _positive(info.get("cumulative_quantity"))
        amount = info.get("executed_notional")
        amount = _positive(amount.get("amount") if isinstance(amount, dict) else amount)
        avg = _positive(info.get("average_price"))
        if not amount and avg and qty:
            amount = avg * qty
        if (qty or amount) and state in ("pending", "unknown"):
            state = "partial"
        progress.observe(
            "order", **row, broker_state=raw, state=state, filled_quantity=qty, filled_amount=amount
        )
        if state in ("cancelled", "failed") or (state == "filled" and amount):
            del self.open[key]

    def reconcile(self, poll):
        """One final read for outstanding IDs only; failures leave evidence intact."""
        for key in list(self.open):
            try:
                self.update(key, poll(key))
            except Exception:
                progress.observe(
                    "outcome", status="COMPLETED WITH WARNINGS", reason="Order readback unavailable"
                )
