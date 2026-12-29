"""Passive buy-ladder observations. Never call a broker or request another verdict."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from datetime import datetime, timezone

from core.progress import observation_scope, observe
from portfolio.risk import RiskManager
from util import CONCENTRATION_LIMIT_PARAMS, RISK_LIMITS, safe_float

logger = logging.getLogger(__name__)


def _fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _gate(verdict, queried, threshold, status):
    if not verdict:
        if not queried:
            return "not_requested"
        return "unavailable" if status == "unavailable" else "missing"
    from data.sentiment import NO_CLIENT_REASON

    # The no-key fallback must retain its four-field, non-sentinel contract.
    if verdict.get("reasoning") == NO_CLIENT_REASON or any(
        verdict.get(k) for k in ("api_error", "parse_error", "unavailable")
    ):
        return "unavailable"
    confidence = safe_float(verdict.get("confidence"))
    if (
        verdict.get("action") not in ("BUY", "HOLD", "SELL")
        or confidence is None
        or not math.isfinite(confidence)
    ):
        return "missing"
    return "passed" if verdict["action"] == "BUY" and confidence >= threshold else "declined"


def start(candidates, *, results, cached, requested, threshold, status, **meta):
    """Freeze the *actual* ordered bench including unvisited ranks and cached opinions."""
    declines = set()
    if observation_scope() is None:
        return declines
    try:
        import util

        model = prompt = None
        if requested or cached:
            from data import sentiment

            model = sentiment._CLAUDE_MODEL
            prompt = _fingerprint(
                (sentiment._BUY_SYSTEM, sentiment._REGIME_GUIDANCE, sentiment._SCORING_GUIDE)
            )
        queried = {item["symbol"] for item in requested}
        rows = []
        for rank, (_, item) in enumerate(candidates.iterrows(), 1):
            symbol = item["symbol"]
            result = results.get(symbol) or {}
            gate = _gate(result, symbol in queried, threshold, status)
            if gate == "declined":
                declines.add(rank)
            rows.append(
                dict(
                    rank=rank,
                    symbol=symbol,
                    score=item["value_metric"],
                    gate=gate,
                    action=result.get("action"),
                    confidence=result.get("confidence"),
                    origin="cache"
                    if symbol in cached
                    else "fresh"
                    if symbol in queried
                    else "none",
                    stage="not_reached",
                    risk_check_passed=None,
                    final_allocation=0.0,
                    alternative_rank=None,
                    shadow_check="unknown",
                    route="fractional",
                )
            )
        observe(
            "shadow_start",
            rows=rows,
            started=datetime.now(timezone.utc).isoformat(),
            threshold=threshold,
            status=status,
            model=model,
            prompt_version=prompt,
            config_hash=_fingerprint(util._app),
            snapshot_hash=_fingerprint(rows),
            **meta,
        )
        return declines
    except Exception:
        logger.debug("Buy shadow capture unavailable", exc_info=True)
        return set()


def preview(
    *,
    rank,
    symbol,
    row,
    size,
    cash,
    holdings,
    agg_df,
    portfolio_value,
    sector_exposure,
    remaining,
    buffer,
    cluster_report,
    check_wash,
):
    """Local capacity at the skipped rank, *not* an authoritative approval or fill."""
    try:
        if portfolio_value <= 0 or agg_df is None:
            return
        match = agg_df.loc[agg_df["symbol"] == symbol]
        if len(match) != 1:
            return
        data = match.iloc[0]
        required = ["volume"]
        if RISK_LIMITS.get("min_dollar_volume", 0) > 0:
            required.append("dollar_vol_21d")
        if any(not math.isfinite(float(data[k])) for k in required):
            return
        if str(data.get("sector")).strip().lower() in ("", "unknown", "none", "nan", "<na>"):
            return
        limits = CONCENTRATION_LIMIT_PARAMS
        if limits["enabled"] and not limits["warn_only"] and limits["apply_to"]["active_sleeve"]:
            if cluster_report is None or cluster_report.universe_cluster_lookup.get(symbol) is None:
                return
        capacity = 0.0
        if cash >= RISK_LIMITS["min_order_amount"]:
            proposed, block = size(symbol, row, cash, preview=True)
            if not block:
                decision = RiskManager().can_buy(
                    symbol,
                    proposed,
                    holdings,
                    agg_df,
                    portfolio_value,
                    cash,
                    sector_exposure,
                    n_remaining_candidates=remaining,
                    cash_buffer_pct=buffer,
                    preview=True,
                )
                if decision.approved and not (check_wash and check_wash(symbol)):
                    capacity = decision.adjusted_allocation
        if math.isfinite(capacity):
            observe(
                "shadow_step",
                rank=rank,
                symbol=symbol,
                shadow_capacity=capacity,
                shadow_check="pass" if capacity >= RISK_LIMITS["min_order_amount"] else "block",
            )
    except Exception:
        logger.debug("No shadow check for %s", symbol, exc_info=True)
