"""portfolio/exit_levels.py — what the bot will do with THIS holding, and why. Messages only.

The dashboard and the watch alerts must quote the levels SellDecisionEngine.evaluate()
applies: with archetype_management on, a stock takes its type's take-profit and trail, a
type may widen the stop, and a defensive regime tightens it. Nothing here places, sizes or
vetoes an order; tests/test_exit_levels.py pins these levels to the engine's own decisions.

sale_outlook() asks the live decision function itself, with the inputs the sell cycle gives
it, so the dashboard cannot drift from it. The saved holdings file lacks one of them: the
broker's purchase date. Where that date changes the answer, the outlook says so.

The weak-score veto (portfolio/exit_analysis.py) still weighs closeness to the GENERAL
trail in live, for every type, so the dashboard's exit analysis keeps reading that one.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from portfolio import sell_engine
from portfolio.position_archetypes import ArchetypePolicy, classify_archetype
from portfolio.sell_engine import (
    _DEEPER_DD_FACTOR,
    evaluate_sell_candidate,
    trailing_stop_armed,
)
from util import ARCHETYPE_PARAMS, ETFS, METRIC_THRESHOLD, REGIME_PARAMS, SELL_RULES, safe_float

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ExitLevels:
    stop_loss: float
    trailing_stop: float
    take_profit: float
    source: str  # the type whose levels these are, or "general"
    min_days_held: int  # before a weak score may sell
    weak_checks: int  # consecutive weak weekly checks before a weak score sells

    @property
    def label(self) -> str:
        return self.source.replace("_", " ")

    def trail_hit(
        self, price: float | None, peak: float | None, cost: float | None, gain: float | None
    ) -> float | None:
        """Fall from the peak when the armed trail would sell, else None."""
        if not price or price <= 0 or not peak or peak <= 0:
            return None
        if (not cost or cost <= 0) and gain is not None and gain > -1.0:
            cost = price / (1.0 + gain)
        fall = price / peak - 1.0
        return fall if trailing_stop_armed(peak, cost) and fall <= self.trailing_stop else None


def exit_levels(policy: ArchetypePolicy | None, regime: str | None = None) -> ExitLevels:
    """Levels for a holding of this type (None: the general ones, as in the engine)."""
    typed = policy if ARCHETYPE_PARAMS.get("enabled", False) else None
    stop = SELL_RULES["stop_loss_pct"]
    if typed is not None and typed.allow_deeper_drawdown:
        stop *= _DEEPER_DD_FACTOR
    if regime == "defensive":
        defensive = REGIME_PARAMS.get("defensive", {})
        stop += max(0.0, float(defensive.get("stop_loss_tighten", 0.0)))
    min_days = SELL_RULES["min_days_held_before_value_exit"]
    if typed is None:
        return ExitLevels(
            stop,
            SELL_RULES["trailing_stop_pct"],
            SELL_RULES["take_profit_pct"],
            "general",
            min_days,
            1,
        )
    return ExitLevels(
        stop,
        typed.trailing_stop_pct,
        typed.harvest_profit_threshold,
        typed.archetype,
        max(min_days, typed.minimum_hold_days),
        sell_engine._THESIS_CONFIRM_EVALS if typed.thesis_exit_requires_confirmation else 1,
    )


def never_sold_because(symbol: str) -> str | None:
    """Why no stock sell rule ever sells this holding, or None.

    The pins are the set SellDecisionEngine itself reads (its first rule); the sell cycle
    skips core ETFs before asking the engine.
    """
    if symbol in ETFS:
        return "core ETF, the stock sell rules do not apply"
    if symbol.upper() in sell_engine.CONVICTION_HOLDS:
        return "pinned in discretionary.conviction_holds, the bot will not sell it"
    return None


def holding_policy(symbol: str, metrics) -> ArchetypePolicy | None:
    """The type the live sell cycle gives this holding: same signals, same classifier."""
    if not ARCHETYPE_PARAMS.get("enabled", False):
        return None
    from data.market_structure import MARKET_STRUCTURE_DF_COLS
    from portfolio.manager import _archetype_signals

    try:
        signals = _archetype_signals(symbol, metrics, MARKET_STRUCTURE_DF_COLS)
        return classify_archetype(signals, ARCHETYPE_PARAMS).policy
    except Exception as exc:
        logger.warning("Archetype classification failed for %s: %s", symbol, exc)
        return None


def take_profit_floor() -> float:
    """At or above this score a holding past its take-profit level is kept (still cheap)."""
    return METRIC_THRESHOLD * SELL_RULES["take_profit_value_floor_multiplier"]


def kept_as_cheap(score) -> bool:
    value = safe_float(score)
    return value is not None and value >= take_profit_floor()


@dataclass(frozen=True)
class SaleOutlook:
    """The live decision for a holding, before the weak-score review and the news check."""

    decision: dict  # from the live function, with the purchase date as old as it can be
    certain: bool  # False: a purchase date the saved data cannot rule out changes it
    levels: ExitLevels
    price: float | None
    peak: float | None
    days_held: int | None  # since the recorded purchase; the broker date can be older
    never: str | None  # why no sell rule applies; `decision` is then only the signal


def live_price(holding: dict) -> float | None:
    """The broker price. The saved holdings file has no price, but has cost and gain."""
    for key in ("price", "current_price"):
        price = safe_float(holding.get(key))
        if price and price > 0:
            return price
    cost, gain = (safe_float(holding.get(k)) for k in ("average_buy_price", "percent_change"))
    if cost and cost > 0 and gain is not None:
        return cost * (1.0 + gain / 100.0)
    equity, quantity = (safe_float(holding.get(k)) for k in ("equity", "quantity"))
    return equity / quantity if equity and quantity and quantity > 0 else None


def live_peak(holding: dict, stored: float | None) -> float | None:
    """The peak the sell cycle will use: the stored one, raised to today's price."""
    price, stored = live_price(holding), safe_float(stored)
    if not price:
        return stored
    if not stored or stored <= 0:
        return max(safe_float(holding.get("average_buy_price")) or 0.0, price)
    return max(stored, price)


def _purchase_dates(
    symbol: str, holding: dict
) -> tuple[str | None, str | None, pd.Timestamp | None]:
    """(earliest, latest) purchase date the sell cycle can be counting from, and the recorded one.

    With the broker date in `holding`, both are the date the sell cycle's own rule gives.
    Without it: a name sold and bought back counts from the re-buy (same rule). Any other
    counts from the broker date, which is the first time the name was held: no later than
    the first recorded buy, and possibly long before it (None, which the engine treats as
    held long enough). An order can fill later on the recorded day, hence the extra day.
    """
    from portfolio.manager import PortfolioManager

    known = {
        k: v
        for k in ("created_at", "initiation_date")
        if isinstance(v := holding.get(k), str) and v
    }
    dated = {symbol: dict(known)}
    # No broker behind this instance: it can read the trade history and nothing else.
    object.__new__(PortfolioManager)._apply_local_open_dates(dated)
    applied = dated[symbol].get("created_at") or dated[symbol].get("initiation_date")
    recorded = pd.to_datetime(applied, utc=True, errors="coerce") if applied else None
    if known:
        return applied, applied, recorded

    if recorded is None:
        try:
            buys = pd.read_csv(PortfolioManager._BUY_HISTORY_CSV)
            dates = buys.loc[buys["symbol"] == symbol, "bought_date"]
            recorded = pd.to_datetime(dates, utc=True, errors="coerce").min()
        except (OSError, KeyError, ValueError):
            pass
    now = pd.Timestamp.now(tz="UTC")
    unknown = recorded is None or pd.isna(recorded)
    latest = now if unknown else min(now, recorded + pd.Timedelta(days=1))
    return applied, latest.isoformat(), None if unknown else recorded


def days_held(symbol: str, holding: dict) -> int | None:
    """Days since the purchase the bot counts from, as far as the saved data tell."""
    return _days_since(_purchase_dates(symbol, holding)[2])


def _days_since(day: pd.Timestamp | None) -> int | None:
    return None if day is None or pd.isna(day) else (pd.Timestamp.now(tz="UTC") - day).days


def sale_outlook(
    symbol: str,
    holding: dict,
    metrics,
    peak_price: float | None,
    regime: str | None = None,
    stall_days: int | None = None,
    weak_streak: int = 0,
) -> SaleOutlook:
    """Ask the live decision function about this holding. It is pure: nothing can trade here."""
    policy, never = holding_policy(symbol, metrics), never_sold_because(symbol)
    price, peak = live_price(holding), live_peak(holding, peak_price)
    earliest, latest, recorded = _purchase_dates(symbol, holding)

    def ask(created_at: str | None) -> dict:
        return evaluate_sell_candidate(
            # Without its name a pinned holding still shows the signal behind the pin.
            "" if never else symbol,
            {**holding, "price": price, "created_at": created_at, "initiation_date": None},
            metrics,
            peak_price=peak,
            archetype_policy=policy,
            stall_days=stall_days,
            weak_streak=weak_streak,
            regime=regime,
        )

    oldest, newest = ask(earliest), ask(latest)
    same = all(oldest[k] == newest[k] for k in ("should_sell", "exit_type"))
    return SaleOutlook(
        decision=oldest,
        certain=same,
        levels=exit_levels(policy, regime),
        price=price,
        peak=peak,
        days_held=_days_since(recorded),
        never=never,
    )
