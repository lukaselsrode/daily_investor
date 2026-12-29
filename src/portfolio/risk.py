"""
portfolio/risk.py — RiskManager.

All risk checks are centralized here:
  - liquidity gate (min_volume)
  - order size cap (max_order_pct_of_cash; never below min_order when cash covers one)
  - single-position cap (max_single_position_pct)
  - sector cap (max_sector_pct)
  - minimum order amount gate
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import pandas as pd

from util import RISK_LIMITS, safe_float

logger = logging.getLogger(__name__)


@dataclass
class BuyDecision:
    approved: bool
    reason: str
    adjusted_allocation: float


def _position_value(symbol: str, holdings: dict) -> float:
    try:
        return float(holdings.get(symbol, {}).get("equity", 0) or 0)
    except Exception:
        return 0.0


class RiskManager:
    """
    Validates buy orders against configured risk limits.
    """

    def __init__(self, config=None) -> None:
        self._cfg = config

    def can_buy(
        self,
        symbol: str,
        allocation: float,
        holdings: dict,
        agg_df: pd.DataFrame | None,
        portfolio_value: float,
        available_cash: float,
        sector_exposure: dict | None = None,
        n_remaining_candidates: int | None = None,
        cash_buffer_pct: float = 0.0,
        *,
        preview: bool = False,
    ) -> BuyDecision:
        info = logger.debug if preview else logger.info
        max_single = RISK_LIMITS["max_single_position_pct"]
        max_sector = RISK_LIMITS["max_sector_pct"]
        max_order_pct = RISK_LIMITS["max_order_pct_of_cash"]
        min_order = RISK_LIMITS["min_order_amount"]
        min_volume = RISK_LIMITS["min_liquidity_volume"]

        # Liquidity gate: share ADV floor AND (when configured) dollar-volume floor.
        # Share counts alone are price-skewed — sub-$1 names pass 500k shares on
        # ~$1.6k/day of real turnover.
        if agg_df is not None and not agg_df.empty and "symbol" in agg_df.columns:
            row = agg_df[agg_df["symbol"] == symbol]
            if not row.empty:
                vol = safe_float(row.iloc[0].get("volume"), 0.0)
                if vol < min_volume:
                    return BuyDecision(
                        approved=False,
                        reason=f"volume {vol:,.0f} < min {min_volume:,.0f}",
                        adjusted_allocation=0.0,
                    )
                min_dollar = RISK_LIMITS.get("min_dollar_volume", 0.0)
                if min_dollar > 0 and "dollar_vol_21d" in row.columns:
                    dv = safe_float(row.iloc[0].get("dollar_vol_21d"), 0.0)
                    if dv < min_dollar:
                        return BuyDecision(
                            approved=False,
                            reason=f"dollar volume ${dv:,.0f}/day < min ${min_dollar:,.0f}",
                            adjusted_allocation=0.0,
                        )

        # Order size cap. The cap spreads one run's cash across several names; it is
        # relaxed (a) to 1/n_remaining when few candidates remain so the stock budget
        # is fully deployed rather than swept to ETFs by the end-of-run cash sweep, and
        # (b) to 1/affordable, where affordable = how many min_order orders the cash
        # can fund. A slice below min_order cannot be spread, only skipped: on
        # 2026-09-02 a $40 ladder budget was halved to $20 < $30 min_order and every
        # top-ranked name was skipped; only the last bench name (uncapped at n == 1)
        # ever bought. cash / floor(cash / min_order) >= min_order, so the cap alone
        # can never reject an order the cash could cover.
        effective_order_pct = max_order_pct
        if n_remaining_candidates and n_remaining_candidates > 0:
            effective_order_pct = max(effective_order_pct, 1.0 / n_remaining_candidates)
        affordable = int(available_cash // min_order) if min_order > 0 else 0
        if affordable >= 1:
            effective_order_pct = max(effective_order_pct, 1.0 / affordable)
        max_order = available_cash * effective_order_pct
        if allocation > max_order:
            _rem = f"{n_remaining_candidates} remaining" if n_remaining_candidates else "ladder"
            info(
                f"{symbol}: order ${allocation:.2f} capped to {effective_order_pct:.0%} of cash "
                f"(${available_cash:.2f}, {_rem}) = ${max_order:.2f}"
            )
            allocation = max_order

        # Broker cash buffer: the adapter declares how much of cash an order must
        # leave free to be accepted (Robinhood: fractional paid from cash only, share
        # quantity rounded and re-priced at the live ask). Spending to the cent is
        # rejected outright (2026-09-16: $40.00 into $40.00), so cap here and let
        # the min_order check below reject honestly when the buffered slice is too
        # small. Floored to the cent so the order never rounds back over the line.
        if cash_buffer_pct > 0:
            spendable = math.floor(available_cash / (1.0 + cash_buffer_pct) * 100.0) / 100.0
            if allocation > spendable:
                info(
                    f"{symbol}: order ${allocation:.2f} trimmed to ${spendable:.2f} "
                    f"(broker cash buffer {cash_buffer_pct:.0%} on ${available_cash:.2f})"
                )
                allocation = spendable

        # Single-position cap
        if portfolio_value > 0:
            current_pos = _position_value(symbol, holdings)
            max_allowed = portfolio_value * max_single
            room = max_allowed - current_pos
            if room <= 0:
                return BuyDecision(
                    approved=False,
                    reason=f"position cap reached (${current_pos:.2f} / ${max_allowed:.2f})",
                    adjusted_allocation=0.0,
                )
            if allocation > room:
                info(
                    f"{symbol}: buy reduced ${allocation:.2f} → ${room:.2f} "
                    f"(single-position cap {max_single:.0%} of ${portfolio_value:.2f})"
                )
                allocation = room

        # Sector cap
        if portfolio_value > 0 and agg_df is not None and not agg_df.empty:
            row = agg_df[agg_df["symbol"] == symbol]
            sector = str(row.iloc[0].get("sector") or "") if not row.empty else ""
            if sector:
                sector_exp = (
                    sector_exposure
                    if sector_exposure is not None
                    else self.get_sector_exposure(holdings, agg_df)
                )
                current_sector = sector_exp.get(sector, 0.0)
                max_sector_val = portfolio_value * max_sector
                room = max_sector_val - current_sector
                if room <= 0:
                    return BuyDecision(
                        approved=False,
                        reason=(
                            f"sector cap reached for {sector!r} "
                            f"(${current_sector:.2f} / ${max_sector_val:.2f})"
                        ),
                        adjusted_allocation=0.0,
                    )
                if allocation > room:
                    info(
                        f"{symbol}: buy reduced ${allocation:.2f} → ${room:.2f} "
                        f"(sector {sector!r} cap {max_sector:.0%})"
                    )
                    allocation = room

        # Final minimum check
        if allocation < min_order:
            return BuyDecision(
                approved=False,
                reason=f"allocation ${allocation:.2f} below min_order_amount ${min_order:.2f}",
                adjusted_allocation=0.0,
            )

        return BuyDecision(approved=True, reason="ok", adjusted_allocation=allocation)

    def get_sector_exposure(
        self,
        holdings: dict,
        agg_df: pd.DataFrame | None,
    ) -> dict[str, float]:
        totals: dict[str, float] = {}
        for symbol, data in holdings.items():
            equity = safe_float(data.get("equity")) or 0.0
            sector = "Unknown"
            if agg_df is not None and not agg_df.empty and "symbol" in agg_df.columns:
                row = agg_df[agg_df["symbol"] == symbol]
                if not row.empty:
                    sector = str(row.iloc[0].get("sector") or "Unknown")
            totals[sector] = totals.get(sector, 0.0) + equity
        return totals
