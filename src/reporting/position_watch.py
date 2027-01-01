"""
reporting/position_watch.py — daily intra-week watchtower for held positions.

Live buy/sell execution runs ONCE WEEKLY (mid-day Wednesday), but data is
fetched daily. Between executions the human is the only circuit breaker —
this module makes that workable: every fetch, it surfaces LOUD warnings for
state the bot cannot act on until Wednesday (stop breaches, near-stops, trailing
stops hit, take-profit/harvest levels reached, regime transitions) and appends them to a
small ledger so the pattern of intra-week events is trackable over time.

Read-only with respect to the portfolio: never places orders, never mutates
holdings. Writes only its own ledger/state files under the data directory.
"""

from __future__ import annotations

import csv
import datetime
import json
import logging
import os

from util import HARVEST_PARAMS, SELL_RULES, safe_float

logger = logging.getLogger(__name__)

_WATCH_CSV = "position_watch.csv"
_STATE_JSON = "position_watch_state.json"
_NEAR_BAND = 0.05  # warn within 5pp of the stop — "one bad day from a breach"


def _data_dir() -> str:
    import data.cache as _dc  # call-time attr so test data-dir redirects apply

    return str(_dc.DATA_DIRECTORY)


def _pnl(holding: dict) -> float | None:
    try:
        return float(holding.get("percent_change")) / 100.0
    except (TypeError, ValueError):
        return None


def _kept_as_cheap(score) -> bool:
    from portfolio.exit_levels import kept_as_cheap

    return kept_as_cheap(score)


def _deciding_inputs(holdings: dict, regime: str | None) -> tuple[dict, dict, dict, dict]:
    """(levels, peaks, scores, notes on an unclear split) per stock, read as the live sell cycle reads them.

    ETFs get no entry: the stock sell rules do not apply to them.
    """
    from portfolio import peak_store
    from portfolio.exit_levels import exit_levels, holding_policy, live_peak
    from portfolio.manager import PortfolioManager, _read_data_or_none, _symbol_row
    from util import ETFS

    agg = _read_data_or_none("agg_data")
    try:
        peaks, notes = peak_store.for_display(PortfolioManager._PEAK_PRICES_CSV, holdings)
    except (OSError, KeyError, ValueError):
        peaks, notes = {}, {}
    rows = {s: _symbol_row(agg, s) for s in holdings if s not in ETFS}
    peaks = {s: live_peak(holdings[s], peaks.get(s)) for s in rows}
    levels = {s: exit_levels(holding_policy(s, row), regime) for s, row in rows.items()}
    scores = {s: row.get("value_metric") for s, row in rows.items() if row is not None}
    return levels, peaks, scores, {s: n for s, n in notes.items() if s in rows}


def build_watch_events(
    holdings: dict,
    regime_today: str | None,
    regime_prev: str | None,
    sell_rules: dict | None = None,
    harvest_threshold: float | None = None,
    near_band: float = _NEAR_BAND,
    levels: dict | None = None,
    peaks: dict[str, float] | None = None,
    scores: dict[str, float] | None = None,
    notes: dict[str, str] | None = None,
) -> list[dict]:
    """Pure event builder — returns a list of {type, symbol, detail, value}.

    `levels` maps a symbol to the price levels that decide for its type
    (portfolio.exit_levels.ExitLevels); `peaks` and `scores` are what the bot would read.
    A symbol without an entry is described with the general config levels.
    """
    from portfolio.exit_levels import never_sold_because

    sr = sell_rules if sell_rules is not None else SELL_RULES
    general_stop = float(sr.get("stop_loss_pct", -0.30))
    general_tp = float(sr.get("take_profit_pct", 0.80))
    harvest = (
        float(harvest_threshold)
        if harvest_threshold is not None
        else float(HARVEST_PARAMS.get("harvest_profit_threshold", 0.50))
    )

    events: list[dict] = []
    if regime_today and regime_prev and regime_today != regime_prev:
        events.append(
            {
                "type": "regime_change",
                "symbol": "",
                "detail": f"regime {regime_prev} -> {regime_today}; sleeve sizing and "
                f"stops change at the next weekly run",
                "value": regime_today,
            }
        )

    for sym, h in (holdings or {}).items():
        if note := (notes or {}).get(sym):
            detail = f"{sym} {note}"
            events.append({"type": "split_unclear", "symbol": sym, "detail": detail, "value": ""})
        pnl = _pnl(h)
        if pnl is None:
            continue
        own = (levels or {}).get(sym)
        stop, tp = (own.stop_loss, own.take_profit) if own else (general_stop, general_tp)
        kind = f"{own.label} " if own else ""
        never = never_sold_because(sym)
        if pnl <= stop:
            events.append(
                {
                    "type": "stop_breach",
                    "symbol": sym,
                    "detail": f"{sym} {pnl:+.1%} is through the {stop:.0%} {kind}stop — "
                    + (never or "the bot cannot act until Wednesday; manual review warranted"),
                    "value": f"{pnl:.4f}",
                }
            )
        elif pnl <= stop + near_band:
            events.append(
                {
                    "type": "stop_near",
                    "symbol": sym,
                    "detail": f"{sym} {pnl:+.1%} is within {near_band:.0%} of the {stop:.0%} {kind}stop"
                    + (f" — {never}" if never else ""),
                    "value": f"{pnl:.4f}",
                }
            )
        fall = (
            own.trail_hit(
                safe_float(h.get("price")) or safe_float(h.get("current_price")),
                (peaks or {}).get(sym),
                safe_float(h.get("average_buy_price")),
                pnl,
            )
            if own and pnl > stop
            else None
        )
        if fall is not None:
            events.append(
                {
                    "type": "trailing_stop_breach",
                    "symbol": sym,
                    "detail": f"{sym} {fall:+.1%} from its peak is through the "
                    f"{own.trailing_stop:.0%} {kind}trailing stop — "
                    + (never or "the bot would sell at the next weekly run if this still holds"),
                    "value": f"{fall:.4f}",
                }
            )
        if pnl >= tp:
            note = never
            if not never and own and _kept_as_cheap((scores or {}).get(sym)):
                note = "the take-profit rule does not sell while its score stays high"
            events.append(
                {
                    "type": "take_profit_reached",
                    "symbol": sym,
                    "detail": f"{sym} {pnl:+.1%} is past the +{tp:.0%} {kind}full-exit level"
                    + (f" — {note}" if note else ""),
                    "value": f"{pnl:.4f}",
                }
            )
        elif pnl >= harvest:
            events.append(
                {
                    "type": "harvest_reached",
                    "symbol": sym,
                    "detail": f"{sym} {pnl:+.1%} is past the +{harvest:.0%} harvest level"
                    + (f" — {never}" if never else ""),
                    "value": f"{pnl:.4f}",
                }
            )
    return events


def _load_state() -> dict:
    path = os.path.join(_data_dir(), _STATE_JSON)
    try:
        with open(path) as fh:
            return json.load(fh)
    except Exception:
        return {}


def _save_state(state: dict) -> None:
    try:
        with open(os.path.join(_data_dir(), _STATE_JSON), "w") as fh:
            json.dump(state, fh)
    except Exception as exc:
        logger.debug("position-watch state save failed: %s", exc)


def _append_ledger(events: list[dict], today: str) -> None:
    if not events:
        return
    path = os.path.join(_data_dir(), _WATCH_CSV)
    is_new = not os.path.exists(path)
    try:
        with open(path, "a", newline="") as fh:
            w = csv.writer(fh)
            if is_new:
                w.writerow(["date", "type", "symbol", "detail", "value"])
            for e in events:
                w.writerow([today, e["type"], e["symbol"], e["detail"], e["value"]])
    except Exception as exc:
        logger.debug("position-watch ledger append failed: %s", exc)


def run_position_watch(holdings: dict) -> list[dict]:
    """Daily watch entry point (called from fetch-data). Never raises."""
    try:
        today = str(datetime.date.today())
        state = _load_state()

        regime_today: str | None = None
        try:
            from strategy.regimes.detector import get_current_regime

            regime_today = get_current_regime()
        except Exception as exc:
            logger.debug("position-watch regime unavailable: %s", exc)

        levels, peaks, scores, notes = {}, {}, {}, {}
        try:
            levels, peaks, scores, notes = _deciding_inputs(holdings or {}, regime_today)
        except Exception as exc:
            logger.warning("position-watch: per-type levels unavailable, using general: %s", exc)

        events = build_watch_events(
            holdings,
            regime_today,
            state.get("regime"),
            levels=levels,
            peaks=peaks,
            scores=scores,
            notes=notes,
        )
        for e in events:
            logger.warning("⚠ WATCH %s: %s", e["type"], e["detail"])
        if not events:
            logger.info(
                "Position watch: no intra-week warnings (%d holdings, regime=%s)",
                len(holdings or {}),
                regime_today or "n/a",
            )
        _append_ledger(events, today)
        _save_state({"date": today, "regime": regime_today or state.get("regime")})
        return events
    except Exception as exc:
        logger.warning("position watch failed (continuing): %s", exc)
        return []
