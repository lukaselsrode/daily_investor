"""
portfolio/position_rationale.py — Deterministic position rationale engine.

Produces:
  - PositionState: BUY / HOLD / WATCH / EXIT
  - PositionRationale: structured data + human-readable strings
  - ETF role classification
  - Factor decomposition per holding

All logic is deterministic — no LLM, no randomness.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pandas as pd

from portfolio.exit_analysis import _holding_pct_change, _safe_float

if TYPE_CHECKING:
    from portfolio.exit_levels import ExitLevels, SaleOutlook

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# ETF role map
# ---------------------------------------------------------------------------

ETF_ROLES: dict[str, str] = {
    "SPY": "Core broad-market ETF (S&P 500)",
    "VOO": "Core broad-market ETF — Vanguard S&P 500",
    "VTI": "Core total US stock market",
    "IVV": "Core broad-market ETF (iShares S&P 500)",
    "QQQ": "Growth / technology tilt (Nasdaq-100)",
    "SCHD": "Dividend-quality stabilizer",
    "SMH": "Semiconductor / AI infrastructure satellite",
    "SOXX": "Semiconductor sector satellite",
    "VXUS": "International diversification",
    "EFA": "Developed-market international exposure",
    "VEA": "Developed-market international — Vanguard",
    "VWO": "Emerging-market diversification",
    "VNQ": "Real estate / rate-sensitive diversifier",
    "SCHH": "Real estate satellite (REIT)",
    "IWM": "Small-cap / risk-on exposure",
    "IJR": "Small-cap exposure (iShares S&P 600)",
    "BND": "Investment-grade bond allocation",
    "AGG": "Core bond / duration exposure",
    "TLT": "Long-duration Treasury / rate hedge",
    "GLD": "Gold / inflation hedge",
    "IAU": "Gold allocation (iShares)",
    "DIA": "Large-cap Dow Jones blend",
    "XLK": "Technology sector tilt",
    "XLV": "Healthcare sector tilt",
    "XLE": "Energy sector tilt",
    "XLF": "Financial sector tilt",
}


def etf_role(symbol: str) -> str:
    return ETF_ROLES.get(symbol.upper(), f"ETF / index exposure ({symbol})")


# ---------------------------------------------------------------------------
# Dataclass outputs
# ---------------------------------------------------------------------------


@dataclass
class PositionRationale:
    symbol: str
    sleeve: str
    state: str  # BUY / HOLD / WATCH / REVIEW / EXIT
    state_reason: str  # one-liner explanation
    rationale: str  # full prose
    top_positive_factor: str
    top_negative_factor: str
    risk_flags: list[str]
    next_action: str
    exit_reason: str  # non-empty for EXIT/REVIEW
    factor_contributions: dict[str, float]  # {factor_name: contribution}
    thesis_intact: bool
    score_at_buy: float | None
    score_now: float | None
    score_delta: float | None
    rank_pct_at_buy: float | None
    rank_pct_now: float | None
    exit_analysis: object | None = None  # ExitAnalysis (populated for EXIT/WATCH/REVIEW)
    decision_output: object | None = None  # DecisionOutput from DecisionAdjustmentEngine


# ---------------------------------------------------------------------------
# Config access
# ---------------------------------------------------------------------------


def _pi_config() -> dict:
    try:
        from config.manager import ConfigManager

        raw = ConfigManager.get()._raw
        return raw.get("portfolio_intelligence", {})
    except Exception:
        pass
    try:
        from core.utils import load_config_raw

        return load_config_raw().get("portfolio_intelligence", {})
    except Exception:
        return {}


def _sell_rules() -> dict:
    try:
        from util import SELL_RULES

        return SELL_RULES
    except Exception:
        return {
            "stop_loss_pct": -0.20,
            "trailing_stop_pct": -0.08,
            "sell_weak_value_below": 0.45,
            "sell_low_quality_below": -0.25,
            "sell_yield_trap": True,
            "min_days_held_before_value_exit": 21,
        }


def _metric_threshold() -> float:
    try:
        from util import METRIC_THRESHOLD

        return METRIC_THRESHOLD
    except Exception:
        return 0.8


# ---------------------------------------------------------------------------
# State classifier
# ---------------------------------------------------------------------------


# Opens the reason of a signal the live sell path does not act on.
_NOT_SELLING = "The bot is not selling"
# Opens the reason when the saved data cannot settle what the bot will do.
_CANNOT_TELL = "Cannot tell if the bot will sell"
# Soft sells pass the news check before the order.
_NEWS_CHECK = "a bullish news check can still hold it"
_LOW_RELIABILITY = 0.6


def _sale_reason(outlook: SaleOutlook, trail: str) -> str:
    """The live rule behind a sale, with the level that decides for this type."""
    d, levels = outlook.decision, outlook.levels
    gain, score, quality = d["percent_change"], d["value_metric"], d["quality_score"]
    rule = d["reason"]
    if rule.startswith("stop loss"):
        return f"Stop loss: {gain:+.1%}, {levels.label} level {levels.stop_loss:+.1%}"
    if rule.startswith("trailing stop"):
        return f"Trailing stop: {trail}, {levels.label} level {levels.trailing_stop:+.1%}"
    if rule.startswith("yield trap"):
        return f"Yield trap + weak score ({score:.3f})"
    if rule.startswith("quality_score"):
        return f"Quality floor breached ({quality:.3f})"
    if d["exit_type"] == "harvest_exit":
        return (
            f"Take profit: {gain:+.1%}, {levels.label} level {levels.take_profit:+.1%}; "
            f"{_NEWS_CHECK}"
        )
    if d["exit_type"] == "thesis_exit":
        sell_below = float(_sell_rules()["sell_weak_value_below"])
        return f"Score below exit threshold ({score:.3f} < {sell_below}); {_NEWS_CHECK}"
    return f"{rule[:1].upper()}{rule[1:]}; {_NEWS_CHECK}"


def classify_state(
    outlook: SaleOutlook,
    metrics: pd.Series | None,
    buy_context: dict | None,
    universe_rank_pct: float | None = None,
) -> tuple[str, str]:
    """
    Returns (state, reason) where state ∈ {BUY, HOLD, WATCH, TRIM, EXIT}.
    Deterministic — no side effects.

    EXIT (TRIM for a part) means the live decision function sells this holding
    (portfolio.exit_levels.sale_outlook). A signal the bot does not act on is WATCH, with a
    reason starting with _NOT_SELLING. The weak-score review and an unknown purchase date
    are applied after this, in build_position_rationale.
    """
    decision, levels = outlook.decision, outlook.levels
    if decision["should_sell"]:
        trail = (
            f"{outlook.price / outlook.peak - 1.0:+.1%} from peak ${outlook.peak:.2f}"
            if outlook.price and outlook.peak
            else ""
        )
        reason = _sale_reason(outlook, trail)
        if outlook.never:
            return "WATCH", f"{_NOT_SELLING}: {outlook.never}. Signal: {reason}"
        reliability = _safe_float(metrics.get("reliability_score")) if metrics is not None else None
        if reliability is not None and reliability < _LOW_RELIABILITY:
            reason += f". Data reliability is low ({reliability:.2f}); the bot sells anyway"
        return ("TRIM" if decision["exit_type"] == "trim_exit" else "EXIT"), reason

    cfg = _pi_config()
    sell_below = float(_sell_rules()["sell_weak_value_below"])  # the live rule
    mth = _metric_threshold()

    watch_score_drop = float(cfg.get("watch_score_drop_pct", 0.25))
    watch_rank_drop = float(cfg.get("watch_rank_drop_pct", 0.30))
    review_below = float(cfg.get("exit_score_below", sell_below))  # dashboard only
    exit_rank_below = float(cfg.get("exit_rank_below_pct", 0.40))
    min_watch_days = int(cfg.get("min_holding_days_before_watch", 5))

    days_held = outlook.days_held
    value_metric = decision["value_metric"]
    momentum_score = _safe_float(metrics.get("momentum_score")) if metrics is not None else None
    reliability = _safe_float(metrics.get("reliability_score")) if metrics is not None else None
    score_at_buy = _safe_float(buy_context.get("composite_score_at_buy")) if buy_context else None
    rank_at_buy = _safe_float(buy_context.get("universe_rank_pct_at_buy")) if buy_context else None

    if value_metric is not None and value_metric < sell_below:
        if decision["weak_streak_next"]:
            return "WATCH", (
                f"{_NOT_SELLING}: weak score ({value_metric:.3f}), but a {levels.label} needs "
                f"{levels.weak_checks} weak weekly checks in a row "
                f"({decision['weak_streak_next'] - 1} so far)"
            )
        return "WATCH", (
            f"{_NOT_SELLING}: weak score ({value_metric:.3f}), but held "
            f"{days_held} of {levels.min_days_held} days"
        )

    if value_metric is not None and value_metric < review_below:
        return "WATCH", (
            f"{_NOT_SELLING}: score {value_metric:.3f} is under the review level {review_below}, "
            f"but the bot sells below {sell_below}"
        )

    if universe_rank_pct is not None and universe_rank_pct < exit_rank_below:
        if days_held is None or days_held >= min_watch_days:
            return "WATCH", (
                f"{_NOT_SELLING}: it has no rank rule. Ranks below "
                f"{100 * (1 - universe_rank_pct):.0f}% of the universe"
            )

    # ── WATCH checks ─────────────────────────────────────────────────────────

    watch_reasons: list[str] = []

    if score_at_buy is not None and value_metric is not None:
        if score_at_buy > 0:
            drop = (value_metric - score_at_buy) / abs(score_at_buy)
            if drop < -watch_score_drop:
                watch_reasons.append(f"Score dropped {drop:+.1%} since buy")

    if rank_at_buy is not None and universe_rank_pct is not None:
        drop = rank_at_buy - universe_rank_pct
        if drop > watch_rank_drop:
            watch_reasons.append(f"Rank dropped {drop:.0%} since buy")

    if momentum_score is not None and momentum_score < -0.15:
        watch_reasons.append("Momentum weakening")

    if reliability is not None and reliability < 0.6:
        watch_reasons.append(f"Low data reliability ({reliability:.2f})")

    if days_held is not None and days_held >= min_watch_days and watch_reasons:
        return "WATCH", "; ".join(watch_reasons)

    # ── BUY check ────────────────────────────────────────────────────────────

    if value_metric is not None and value_metric >= mth:
        if universe_rank_pct is None or universe_rank_pct >= 0.70:
            return "BUY", f"Model would re-buy today (score {value_metric:.3f})"

    # ── Default: HOLD ─────────────────────────────────────────────────────────

    return "HOLD", "Thesis intact — no buy or sell signal"


# ---------------------------------------------------------------------------
# Factor decomposition
# ---------------------------------------------------------------------------


def detect_regime_for_attribution() -> str | None:
    """Best-effort current regime for factor attribution. Resolve ONCE per render
    and pass into factor_contributions — detection may hit the network. None means
    regime-neutral attribution (no tilt)."""
    try:
        from strategy.regimes.detector import get_current_regime

        return get_current_regime()
    except Exception:
        return None


def factor_contributions(metrics: pd.Series | None, regime: str | None = None) -> dict[str, float]:
    """Return {factor_label: contribution} from current agg_data row.

    Decomposes with the SAME effective weights the composite used: live config
    SCORE_WEIGHTS plus the bull-regime momentum tilt when `regime` is bullish.
    """
    if metrics is None:
        return {}
    try:
        from strategy.scoring.composite import regime_tilted_weights
        from util import SCORE_WEIGHTS

        weights = regime_tilted_weights(SCORE_WEIGHTS, regime)
    except Exception:
        logger.warning(
            "factor_contributions: live score weights unavailable — "
            "falling back to equal weights (attribution approximate)"
        )
        weights = {"value": 0.25, "quality": 0.25, "income": 0.25, "momentum": 0.25}

    result: dict[str, float] = {}
    mapping = [
        ("Quality", "quality_score", weights.get("quality", 0.0)),
        ("Momentum", "momentum_score", weights.get("momentum", 0.0)),
        ("Value", "value_score", weights.get("value", 0.0)),
        ("Income", "income_score", weights.get("income", 0.0)),
    ]
    for label, col, weight in mapping:
        v = _safe_float(metrics.get(col))
        if v is not None:
            result[label] = round(weight * v, 4)
    return result


# ---------------------------------------------------------------------------
# Top factor helpers
# ---------------------------------------------------------------------------


def _top_positive(contribs: dict[str, float]) -> str:
    pos = {k: v for k, v in contribs.items() if v > 0}
    return max(pos, key=pos.__getitem__) if pos else "—"


def _top_negative(contribs: dict[str, float]) -> str:
    neg = {k: v for k, v in contribs.items() if v < 0}
    return min(neg, key=neg.__getitem__) if neg else "—"


# ---------------------------------------------------------------------------
# Risk flags
# ---------------------------------------------------------------------------


def build_risk_flags(
    metrics: pd.Series | None,
    holding: dict,
    pct_change: float | None,
    peak_price: float | None,
    levels: ExitLevels | None = None,
) -> list[str]:
    from portfolio.exit_levels import exit_levels

    flags: list[str] = []
    sr = _sell_rules()
    levels = levels or exit_levels(None)

    if metrics is not None:
        if bool(metrics.get("yield_trap_flag", False)):
            flags.append("⚠️ Yield trap")
        qs = _safe_float(metrics.get("quality_score"))
        if qs is not None and qs < 0:
            flags.append("⚠️ Negative quality")
        ms = _safe_float(metrics.get("momentum_score"))
        if ms is not None and ms < -0.3:
            flags.append("⚠️ Strong negative momentum")
        rel = _safe_float(metrics.get("reliability_score"))
        if rel is not None and rel < 0.6:
            flags.append(f"⚠️ Low reliability ({rel:.2f})")
        vm = _safe_float(metrics.get("value_metric"))
        if vm is not None:
            gap = sr["sell_weak_value_below"] - vm
            if 0 < gap < 0.1:
                flags.append(f"⚠️ Near sell threshold (score {vm:.3f})")

    if pct_change is not None:
        if pct_change < levels.stop_loss * 0.7:
            flags.append(
                f"⚠️ Approaching stop loss ({pct_change:+.1%}, level {levels.stop_loss:+.1%})"
            )
        elif pct_change > 0.40:
            flags.append(
                f"ℹ️ Large gain — monitor take-profit "
                f"({pct_change:+.1%}, level {levels.take_profit:+.1%})"
            )

    if peak_price is not None and peak_price > 0:
        cur = _safe_float(holding.get("current_price"))
        if cur is not None:
            dd = (cur / peak_price) - 1.0
            if dd < -0.05:
                flags.append(f"⚠️ {dd:+.1%} from peak ${peak_price:.2f}")

    return flags


# ---------------------------------------------------------------------------
# Prose rationale builder
# ---------------------------------------------------------------------------


def _build_prose(
    symbol: str,
    state: str,
    metrics: pd.Series | None,
    buy_context: dict | None,
    rank_pct: float | None,
    contribs: dict[str, float],
    risk_flags: list[str],
) -> str:
    parts: list[str] = []

    vm = _safe_float(metrics.get("value_metric")) if metrics is not None else None
    qs = _safe_float(metrics.get("quality_score")) if metrics is not None else None
    ms = _safe_float(metrics.get("momentum_score")) if metrics is not None else None

    if buy_context:
        bd = buy_context.get("buy_date", "")
        buy_vm = _safe_float(buy_context.get("composite_score_at_buy"))
        rank_b = _safe_float(buy_context.get("universe_rank_pct_at_buy"))
        if bd:
            parts.append(f"Purchased {bd}")
        if buy_vm is not None:
            parts.append(f"with a composite score of {buy_vm:.3f} at entry")
        if rank_b is not None:
            parts.append(f"(top {100 * (1 - rank_b):.0f}% of universe at buy)")
    else:
        parts.append("Purchase context unavailable")

    parts.append(".")

    if vm is not None:
        parts.append(f"Current score: {vm:.3f}")
    if rank_pct is not None:
        parts.append(f"(top {100 * (1 - rank_pct):.0f}% of universe today)")
    if qs is not None:
        q_desc = "strong" if qs >= 0.8 else ("moderate" if qs >= 0 else "weak")
        parts.append(f"Quality is {q_desc} ({qs:.3f})")
    if ms is not None:
        m_desc = "positive" if ms >= 0 else "negative"
        parts.append(f"Momentum is {m_desc} ({ms:.3f})")

    if contribs:
        top = max(contribs, key=lambda k: abs(contribs[k]))
        parts.append(f"Largest factor driver: {top} ({contribs[top]:+.3f} contribution)")

    if risk_flags:
        parts.append(
            "Flags: " + ", ".join(f.replace("⚠️ ", "").replace("ℹ️ ", "") for f in risk_flags)
        )

    return ". ".join(p.strip().rstrip(".") for p in parts if p.strip() not in (".", "")) + "."


# ---------------------------------------------------------------------------
# Next action strings
# ---------------------------------------------------------------------------

_NEXT_ACTION: dict[str, str] = {
    "EXIT": "Sell — exit condition met",
    "REVIEW": "Human review required — conflicting exit evidence",
    "TRIM": "Consider trimming — score weakening but gain + momentum intact",
    "HARVEST": "Harvest profits — large gain with weakening score",
    "WATCH": "Monitor closely — thesis weakening",
    "HOLD": "Hold — thesis intact",
    "BUY": "Could add — model would buy today",
}


# ---------------------------------------------------------------------------
# Main public function
# ---------------------------------------------------------------------------


def build_position_rationale(
    symbol: str,
    sleeve: str,
    holding: dict,
    metrics: pd.Series | None,
    buy_context: dict | None,
    peak_price: float | None,
    universe_rank_pct: float | None,
    stall_days: int | None = None,
    regime: str | None = None,
) -> PositionRationale:
    """
    Build a complete PositionRationale for one holding.

    Parameters
    ----------
    symbol          : ticker symbol
    sleeve          : "active" or "ETF/core"
    holding         : row dict from holdings CSV
    metrics         : row from latest agg_data CSV (or None)
    buy_context     : row dict from buy_context.csv (or None)
    peak_price      : from peak_prices.csv (or None)
    universe_rank_pct: 0–1 percentile of value_metric in today's universe
    all_scores      : full agg_data DataFrame (for universe comparisons)
    """
    from portfolio.exit_levels import sale_outlook
    from portfolio.thesis_confirm_tracker import load_weak_streak

    outlook = sale_outlook(
        symbol,
        holding,
        metrics,
        peak_price,
        regime,
        stall_days,
        weak_streak=load_weak_streak().get(symbol, 0),
    )
    decision, peak_price = outlook.decision, outlook.peak
    # As the sell cycle does before its own exit analysis: one price, the broker's.
    holding = {**holding, "price": outlook.price, "current_price": outlook.price}
    pct_change = _holding_pct_change(holding)
    state, state_reason = classify_state(outlook, metrics, buy_context, universe_rank_pct)

    contribs = factor_contributions(metrics, regime=regime)
    risk_flags = build_risk_flags(metrics, holding, pct_change, peak_price, outlook.levels)

    score_now = _safe_float(metrics.get("value_metric")) if metrics is not None else None
    score_at_buy = _safe_float(buy_context.get("composite_score_at_buy")) if buy_context else None
    score_delta = (
        (score_now - score_at_buy) if score_now is not None and score_at_buy is not None else None
    )

    rank_at_buy = _safe_float(buy_context.get("universe_rank_pct_at_buy")) if buy_context else None

    prose = _build_prose(
        symbol, state, metrics, buy_context, universe_rank_pct, contribs, risk_flags
    )

    # Exit analysis — computed for EXIT and WATCH; feeds the Decision Adjustment Engine.
    # It weighs the GENERAL levels on purpose: live's weak-score veto does the same.
    exit_analysis = None
    if state in ("EXIT", "WATCH"):
        try:
            from portfolio.exit_analysis import compute_exit_analysis

            exit_analysis = compute_exit_analysis(
                symbol=symbol,
                holding=holding,
                metrics=metrics,
                buy_context=buy_context,
                peak_price=peak_price,
                universe_rank_pct=universe_rank_pct,
            )
        except Exception:
            pass

    # Decision Adjustment Engine. In live it reviews one kind of sale, the weak-score exit,
    # and anything but EXIT keeps the holding; here it gets the same inputs. It also comments
    # on hard sells and on the dashboard's own warnings, never on a signal the bot does not
    # act on. It reads exit_analysis but NEVER writes factor scores.
    decision_output = None
    final_state = state
    final_reason = state_reason
    asked = (
        state != "TRIM"
        and decision["exit_type"] != "harvest_exit"
        and outlook.never is None
        and not state_reason.startswith(_NOT_SELLING)
        and not (state == "EXIT" and exit_analysis is None)  # as in live: no analysis, no veto
    )
    try:
        from portfolio.decision_adjustment_engine import (
            DecisionAdjustmentEngine,
            build_decision_input,
        )

        if asked:
            di = build_decision_input(
                raw_action=state,
                raw_reason=decision["reason"] if state == "EXIT" else state_reason,
                holding=holding,
                metrics=metrics,
                buy_context=buy_context,
                exit_analysis=exit_analysis,
                exit_severity=decision["severity"],
                exit_type=decision["exit_type"],
            )
            di.rank_pct_now = universe_rank_pct
            decision_output = DecisionAdjustmentEngine().adjust(di)
            final_state = decision_output.action
            if decision_output.adjustment_applied:
                final_reason = decision_output.adjustment_reason
    except Exception as exc:
        # As in live: a failing review never blocks a sale.
        logger.warning("Decision adjustment failed for %s: %s", symbol, exc)

    if final_state == "EXIT" and not outlook.certain:
        final_state, decision_output = "WATCH", None
        since = (
            "no purchase is recorded"
            if outlook.days_held is None
            else f"the first recorded purchase is {outlook.days_held} days old"
        )
        final_reason = (
            f"{_CANNOT_TELL}: {state_reason}. It sells only after "
            f"{outlook.levels.min_days_held} days, counted from a broker date that the saved "
            f"data lack; {since}"
        )

    return PositionRationale(
        symbol=symbol,
        sleeve=sleeve,
        state=final_state,
        state_reason=final_reason,
        rationale=prose,
        top_positive_factor=_top_positive(contribs),
        top_negative_factor=_top_negative(contribs),
        risk_flags=risk_flags,
        next_action=_NEXT_ACTION.get(final_state, "Review"),
        exit_reason=final_reason if final_state in ("EXIT", "REVIEW") else "",
        factor_contributions=contribs,
        thesis_intact=(final_state in ("BUY", "HOLD")),
        score_at_buy=score_at_buy,
        score_now=score_now,
        score_delta=score_delta,
        rank_pct_at_buy=rank_at_buy,
        rank_pct_now=universe_rank_pct,
        exit_analysis=exit_analysis,
        decision_output=decision_output,
    )
