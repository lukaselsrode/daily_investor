"""
portfolio/funding.py — weekly deposit planning.

Pure decision logic for "how much to pull from the bank this run". The broker
adapter moves the money; main.py owns the prompt / auto-approve gate. Keeping
the plan pure makes the guards testable without a broker:

* nothing to do when cash already covers the weekly target;
* at most one deposit per calendar day (a re-run after a crash, or a second
  `make run` the same afternoon, must never pull the week's money twice);
* every request capped at ``max_deposit`` — the contribution-timing ceiling —
  so a bad target can never drain a bank account.

A tiny JSON marker in data/ remembers the last request; it is written only
after the broker accepted the transfer.
"""

from __future__ import annotations

import datetime as _dt
import json
import logging
import os
from dataclasses import dataclass

logger = logging.getLogger(__name__)

DEPOSIT_MARKER_FILENAME = "last_deposit.json"


@dataclass(frozen=True)
class DepositPlan:
    amount: float  # 0.0 → no transfer this run
    reason: str

    @property
    def needed(self) -> bool:
        return self.amount > 0.0


def plan_deposit(
    available_cash: float,
    target: float,
    *,
    max_deposit: float,
    last_deposit_date: _dt.date | None,
    today: _dt.date,
    min_deposit: float = 1.0,
) -> DepositPlan:
    """Decide the transfer amount for this run (0 when none should be made)."""
    available = max(0.0, float(available_cash))
    target = float(target)
    if target <= 0:
        return DepositPlan(0.0, "no weekly target configured")
    if available >= target:
        return DepositPlan(
            0.0, f"sufficient cash (${available:,.2f} ≥ ${target:,.2f}) — no deposit needed"
        )
    if last_deposit_date is not None and last_deposit_date >= today:
        return DepositPlan(
            0.0,
            f"a deposit was already requested today ({last_deposit_date.isoformat()}) — "
            f"not pulling again (cash ${available:,.2f} < target ${target:,.2f})",
        )
    needed = round(target - available, 2)
    if needed < min_deposit:
        return DepositPlan(
            0.0, f"shortfall ${needed:,.2f} below the ${min_deposit:,.2f} minimum transfer"
        )
    if max_deposit > 0 and needed > max_deposit:
        return DepositPlan(
            round(float(max_deposit), 2),
            f"cash ${available:,.2f} < target ${target:,.2f}; shortfall ${needed:,.2f} "
            f"capped at max deposit ${max_deposit:,.2f}",
        )
    return DepositPlan(needed, f"cash ${available:,.2f} < target ${target:,.2f}")


def deposit_marker_path(data_dir: str) -> str:
    return os.path.join(data_dir, DEPOSIT_MARKER_FILENAME)


def read_last_deposit_date(path: str) -> _dt.date | None:
    """Date of the last accepted deposit request, or None (missing/corrupt marker)."""
    try:
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
        return _dt.date.fromisoformat(str(payload["date"]))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def record_deposit(path: str, when: _dt.date, amount: float, state: str | None) -> None:
    """Persist the accepted request (atomic rename so a crash never leaves a torn file)."""
    payload = {"date": when.isoformat(), "amount": round(float(amount), 2), "state": state or ""}
    tmp = f"{path}.tmp"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    os.replace(tmp, path)
