"""
portfolio/sell_engine.py — SellDecisionEngine.

Decision hierarchy:
  HARD sells (execute immediately, sentiment cannot override):
    1. stop_loss_pct breached
    2. trailing_stop from peak — PROFIT-ARMED: only live once the position's peak
       has been >= cost * (1 + trailing_stop_arm_gain). Below that the trail is
       inert and stop_loss is the only price-based exit ("hold like Buffett":
       price alone never sells a name that hasn't first paid us; losses are
       realised only on thesis break or catastrophe).
    3. yield trap + weak value
    4. quality floor breached

  SOFT sells (sentiment can hold for one cycle):
    5. take_profit_pct reached (unless fundamentally cheap)
    6. value_metric below sell_weak_value_below (after min_days_held)
"""

from __future__ import annotations

import datetime
import logging
from typing import Any

import pandas as pd

from core.types import SellDecision
from portfolio.exit_analysis import is_progress
from portfolio.position_archetypes import ArchetypePolicy
from util import (
    ARCHETYPE_PARAMS,
    CONVICTION_HOLDS,
    EXIT_DECISION_PARAMS,
    METRIC_THRESHOLD,
    REGIME_PARAMS,
    SELL_RULES,
    safe_float,
)

logger = logging.getLogger(__name__)

# Archetype `allow_deeper_drawdown`: widen the catastrophic hard stop for flagged
# archetypes. Archetype `thesis_exit_requires_confirmation`: a soft thesis exit must
# persist this many consecutive sell-scans before it fires. Same keys/defaults as the
# simulator (backtesting.simulator), so live and backtest stay in lock-step.
_DEEPER_DD_FACTOR = float(SELL_RULES.get("allow_deeper_drawdown_factor", 1.5))
_THESIS_CONFIRM_EVALS = int(SELL_RULES.get("thesis_exit_confirm_evals", 2))
# Profit-armed trailing stop (sell_rules.trailing_stop_arm_gain). 0.0 = legacy
# (trail live from day one). Same key in the simulator — live and backtest agree.
_TRAIL_ARM_GAIN = float(SELL_RULES.get("trailing_stop_arm_gain", 0.0))


def trailing_stop_armed(
    peak_price: float | None, cost_basis: float | None, arm_gain: float | None = None
) -> bool:
    """True when the trailing stop may fire for this position.

    Armed once the peak has cleared cost * (1 + arm_gain). With arm_gain <= 0 the
    trail is always armed (legacy). When the cost basis is unknown the trail stays
    DISARMED — the hold-biased default: a missing number must never sell a name.
    arm_gain defaults to the live sell_rules.trailing_stop_arm_gain at call time.
    """
    if arm_gain is None:
        arm_gain = _TRAIL_ARM_GAIN
    if arm_gain <= 0:
        return True
    if peak_price is None or peak_price <= 0 or cost_basis is None or cost_basis <= 0:
        return False
    return peak_price >= cost_basis * (1.0 + arm_gain)


class SellDecisionEngine:
    """
    Evaluates each holding against sell rules and returns SellDecision objects.
    """

    def __init__(self, config=None) -> None:
        self._cfg = config

    def evaluate(
        self,
        symbol: str,
        holding: dict,
        metrics_row: pd.Series | None,
        peak_price: float | None = None,
        archetype_policy: ArchetypePolicy | None = None,
        stall_days: int | None = None,
        weak_streak: int = 0,
        regime: str | None = None,
    ) -> SellDecision:
        # Derive percent_change — Robinhood returns it as a percentage string e.g. "-15.3"
        percent_change: float | None = None
        pct_raw = safe_float(holding.get("percent_change"))
        if pct_raw is not None:
            percent_change = pct_raw / 100.0

        if percent_change is None:
            avg = safe_float(holding.get("average_buy_price"))
            price = safe_float(holding.get("price"))
            if avg and avg > 0 and price:
                percent_change = (price / avg) - 1.0

        value_metric: float | None = None
        quality_score: float | None = None
        yield_trap_flag: bool | None = None

        if metrics_row is not None:
            value_metric = safe_float(metrics_row.get("value_metric"))
            quality_score = safe_float(metrics_row.get("quality_score"))
            yt = metrics_row.get("yield_trap_flag")
            if yt is not None:
                try:
                    yield_trap_flag = bool(yt) if not pd.isna(yt) else None
                except Exception:
                    yield_trap_flag = None

        days_held: int | None = None
        try:
            created = holding.get("created_at") or holding.get("initiation_date")
            if created:
                created_dt = datetime.datetime.fromisoformat(created.replace("Z", "+00:00"))
                days_held = (datetime.datetime.now(datetime.timezone.utc) - created_dt).days
        except Exception:
            pass

        stop_loss = SELL_RULES["stop_loss_pct"]
        take_profit = SELL_RULES["take_profit_pct"]
        sell_weak = SELL_RULES["sell_weak_value_below"]
        sell_yt = SELL_RULES["sell_yield_trap"]
        sell_lq = SELL_RULES["sell_low_quality_below"]
        min_days = SELL_RULES["min_days_held_before_value_exit"]

        # Defensive-regime stop tightening (regime.defensive.stop_loss_tighten):
        # raise the stop floor by the configured amount in a defensive tape
        # (e.g. -0.30 → -0.25), cutting losers faster when the regime says
        # de-risk. This knob existed in config/UI but was never consumed.
        # Applied AFTER the archetype deeper-drawdown widening below, as the
        # simulator does (-0.30 * 1.5 + 0.05 = -0.40, not (-0.30 + 0.05) * 1.5).
        _tighten = 0.0
        if regime == "defensive":
            _tighten = max(
                0.0, float(REGIME_PARAMS.get("defensive", {}).get("stop_loss_tighten", 0.0))
            )

        # Archetype-aware overrides (position management only — hard sells are unchanged)
        _arch_enabled = ARCHETYPE_PARAMS.get("enabled", False)
        if _arch_enabled and archetype_policy is not None:
            take_profit = archetype_policy.harvest_profit_threshold
            min_days = max(min_days, archetype_policy.minimum_hold_days)

        base: Any = dict(
            percent_change=percent_change,
            value_metric=value_metric,
            quality_score=quality_score,
            yield_trap_flag=yield_trap_flag,
        )

        # ── Conviction hold (discretionary override) ────────────────────────
        # Symbols the human has pinned (config `discretionary.conviction_holds`) are NEVER auto-sold —
        # their forward thesis (turnaround, AI inflection, …) is something the momentum-based rules
        # below cannot see. This wins over every sell condition, including stop-loss.
        if symbol.upper() in CONVICTION_HOLDS:
            return SellDecision(
                symbol=symbol,
                should_sell=False,
                reason="conviction hold (discretionary.conviction_holds) — sell rules skipped",
                severity=None,
                exit_type=None,
                **base,
            )

        # ── Hard sells ──────────────────────────────────────────────────────

        _arch_active = _arch_enabled and archetype_policy is not None

        # Archetype allow_deeper_drawdown: widen the catastrophic hard stop for flagged
        # archetypes so high-conviction names get room before a failure exit.
        _eff_stop_loss = stop_loss
        _stop_source = "global_rule"
        if _arch_active and archetype_policy.allow_deeper_drawdown:
            _eff_stop_loss = stop_loss * _DEEPER_DD_FACTOR
            _stop_source = "archetype_rule"
        _eff_stop_loss = _eff_stop_loss + _tighten
        if percent_change is not None and percent_change <= _eff_stop_loss:
            return SellDecision(
                symbol=symbol,
                should_sell=True,
                reason=f"stop loss breached ({percent_change:.1%} ≤ {_eff_stop_loss:.1%})",
                severity="hard",
                exit_type="failure_exit",
                decision_source=_stop_source,
                **base,
            )

        trailing_stop = SELL_RULES["trailing_stop_pct"]
        _trail_source = "global_rule"
        if _arch_active:
            trailing_stop = archetype_policy.trailing_stop_pct
            _trail_source = "archetype_rule"
        if peak_price is not None and peak_price > 0:
            current_p = safe_float(holding.get("price"))
            # Cost basis for arming: broker average, else back out of percent_change.
            cost_basis = safe_float(holding.get("average_buy_price"))
            if (
                (not cost_basis or cost_basis <= 0)
                and current_p
                and percent_change is not None
                and percent_change > -1.0
            ):
                cost_basis = current_p / (1.0 + percent_change)
            _armed = trailing_stop_armed(peak_price, cost_basis)
            if current_p is not None and not _armed:
                logger.debug(
                    "%s: trailing stop disarmed — peak $%.2f < cost $%.2f x (1 + %.0f%%)",
                    symbol,
                    peak_price,
                    cost_basis or 0.0,
                    _TRAIL_ARM_GAIN * 100,
                )
            if current_p is not None and _armed:
                drawdown = (current_p / peak_price) - 1.0
                if drawdown <= trailing_stop:
                    return SellDecision(
                        symbol=symbol,
                        should_sell=True,
                        reason=f"trailing stop: {drawdown:.1%} from peak ${peak_price:.2f}",
                        severity="hard",
                        exit_type="failure_exit",
                        decision_source=_trail_source,
                        **base,
                    )

        if sell_yt and yield_trap_flag and value_metric is not None and value_metric < sell_weak:
            return SellDecision(
                symbol=symbol,
                should_sell=True,
                reason=f"yield trap with weak value_metric={value_metric:.3f} < {sell_weak}",
                severity="hard",
                exit_type="failure_exit",
                decision_source="global_rule",
                **base,
            )

        if quality_score is not None and quality_score < sell_lq:
            return SellDecision(
                symbol=symbol,
                should_sell=True,
                reason=f"quality_score {quality_score:.3f} below floor {sell_lq}",
                severity="hard",
                exit_type="failure_exit",
                decision_source="global_rule",
                **base,
            )

        # ── Soft sells ──────────────────────────────────────────────────────

        if percent_change is not None and percent_change >= take_profit:
            floor = SELL_RULES["take_profit_value_floor_multiplier"]
            if value_metric is not None and value_metric >= METRIC_THRESHOLD * floor:
                logger.info(
                    f"{symbol}: take-profit threshold hit ({percent_change:.1%}) "
                    f"but still fundamentally cheap (value_metric={value_metric:.3f}) — holding"
                )
            else:
                return SellDecision(
                    symbol=symbol,
                    should_sell=True,
                    reason=f"take profit triggered ({percent_change:.1%} ≥ {take_profit:.1%})",
                    severity="soft",
                    exit_type="harvest_exit",
                    decision_source=("archetype_rule" if _arch_active else "global_rule"),
                    **base,
                )

        # ── Trim (partial exit) ─────────────────────────────────────────────
        # Fires when: profitable + thesis weakening (score below buy threshold)
        # but not yet collapsed to thesis_exit territory.  Sells only trim_fraction.
        _trim = EXIT_DECISION_PARAMS
        if _trim.get("trim_enabled") and percent_change is not None:
            _trim_min_gain = (
                archetype_policy.trim_profit_threshold
                if _arch_active
                else _trim["trim_min_gain_pct"]
            )
            _trim_fraction = _trim["trim_fraction"]
            _trim_score_below = float(_trim["trim_score_below"])

            _profitable = percent_change >= _trim_min_gain
            _thesis_weakening = (
                value_metric is not None
                and value_metric >= sell_weak  # not yet thesis_exit territory
                and value_metric < _trim_score_below  # weakened enough → trim
            )

            if _profitable and _thesis_weakening:
                return SellDecision(
                    symbol=symbol,
                    should_sell=True,
                    reason=(
                        f"trim: profit {percent_change:.1%} ≥ {_trim_min_gain:.0%}, "
                        f"value_metric={value_metric:.3f} in trim zone "
                        f"[{sell_weak:.2f}, {_trim_score_below:.2f}) — partial exit"
                    ),
                    severity="soft",
                    exit_type="trim_exit",
                    trim_fraction=_trim_fraction,
                    decision_source=("archetype_rule" if _arch_active else "global_rule"),
                    **base,
                )

        if value_metric is not None and value_metric < sell_weak:
            if days_held is None or days_held >= min_days:
                days_str = f"{days_held}d" if days_held is not None else "unknown days"
                _new_streak = int(weak_streak or 0) + 1
                # Archetype thesis_exit_requires_confirmation: a flagged position must show
                # the weak signal for _THESIS_CONFIRM_EVALS consecutive sell-scans before it
                # exits — a single weak reading never dumps a compounder. Persist the streak.
                if (
                    _arch_active
                    and archetype_policy.thesis_exit_requires_confirmation
                    and _new_streak < _THESIS_CONFIRM_EVALS
                ):
                    return SellDecision(
                        symbol=symbol,
                        should_sell=False,
                        reason=(
                            f"thesis weakening (value_metric={value_metric:.3f} < {sell_weak}) "
                            f"— awaiting confirmation ({_new_streak}/{_THESIS_CONFIRM_EVALS})"
                        ),
                        severity=None,
                        exit_type=None,
                        decision_source="archetype_rule",
                        weak_streak_next=_new_streak,
                        **base,
                    )
                return SellDecision(
                    symbol=symbol,
                    should_sell=True,
                    reason=f"value_metric={value_metric:.3f} < {sell_weak} (held {days_str})",
                    severity="soft",
                    exit_type="thesis_exit",
                    decision_source=("archetype_rule" if _arch_active else "global_rule"),
                    weak_streak_next=_new_streak,
                    **base,
                )

        # ── Opportunity-cost exit (max hold WITHOUT progress) ────────────────
        # Cull a position that has made NO progress for stall_max_days, to recycle
        # active-sleeve capital. The stall clock (days since last progress) is
        # maintained by manager.py via portfolio.progress_tracker; we re-check
        # progress here so a name that is still working is never culled. Placed
        # AFTER thesis_exit so a weak-score name is labelled by its score reason —
        # mirrors the simulator's exit-type precedence.
        _oc = EXIT_DECISION_PARAMS.get("opportunity_cost", {}) or {}
        if _oc.get("enabled") and stall_days is not None:
            cur_price = safe_float(holding.get("price"))
            momentum = (
                safe_float(metrics_row.get("momentum_score")) if metrics_row is not None else None
            )
            progressing = is_progress(
                cur_price,
                peak_price,
                momentum,
                float(_oc.get("reclaim_band", 0.03)),
                float(_oc.get("progress_momentum_floor", 0.10)),
            )
            if (
                not progressing
                and stall_days >= int(_oc.get("stall_max_days", 120))
                and (days_held is None or days_held >= min_days)
            ):
                return SellDecision(
                    symbol=symbol,
                    should_sell=True,
                    reason=f"opportunity-cost: no progress for {stall_days}d — recycling capital",
                    severity="soft",
                    exit_type="opportunity_cost",
                    decision_source="global_rule",
                    **base,
                )

        return SellDecision(
            symbol=symbol,
            should_sell=False,
            reason="no sell condition met",
            severity=None,
            exit_type=None,
            **base,
        )

    def evaluate_holdings(
        self,
        holdings: dict,
        agg_df: pd.DataFrame | None,
        peak_prices: dict[str, float],
        etfs: set[str],
    ) -> tuple[dict[str, SellDecision], dict[str, SellDecision]]:
        """
        Evaluate all holdings. Return (hard_sells, soft_sells).
        ETF positions are excluded — handled by ETF MA filter separately.
        """
        hard: dict[str, SellDecision] = {}
        soft: dict[str, SellDecision] = {}

        for symbol, data in holdings.items():
            if symbol in etfs:
                continue
            if float(data.get("quantity", 0)) <= 0:
                continue

            metrics_row = None
            if agg_df is not None and not agg_df.empty and "symbol" in agg_df.columns:
                row = agg_df[agg_df["symbol"] == symbol]
                if not row.empty:
                    metrics_row = row.iloc[0]

            decision = self.evaluate(symbol, data, metrics_row, peak_prices.get(symbol))
            if not decision.should_sell:
                continue
            if decision.severity == "hard":
                hard[symbol] = decision
            else:
                soft[symbol] = decision

        return hard, soft


# ---------------------------------------------------------------------------
# Convenience wrapper — backward-compatible with main.py's dict-returning API
# ---------------------------------------------------------------------------

_engine = SellDecisionEngine()


def evaluate_sell_candidate(
    symbol: str,
    holding: dict,
    metrics_row: pd.Series | None,
    peak_price: float | None = None,
    archetype_policy: ArchetypePolicy | None = None,
    stall_days: int | None = None,
    weak_streak: int = 0,
    regime: str | None = None,
) -> dict:
    """
    Module-level wrapper around SellDecisionEngine.evaluate() that returns a
    plain dict. Keeps main.py callers working while the class-based API is
    the canonical interface going forward.
    """
    d = _engine.evaluate(
        symbol,
        holding,
        metrics_row,
        peak_price,
        archetype_policy,
        stall_days,
        weak_streak,
        regime=regime,
    )
    return {
        "should_sell": d.should_sell,
        "reason": d.reason,
        "severity": d.severity,
        "exit_type": d.exit_type,
        "trim_fraction": d.trim_fraction,
        "percent_change": d.percent_change,
        "value_metric": d.value_metric,
        "quality_score": d.quality_score,
        "yield_trap_flag": d.yield_trap_flag,
        "decision_source": d.decision_source,
        "weak_streak_next": d.weak_streak_next,
    }
