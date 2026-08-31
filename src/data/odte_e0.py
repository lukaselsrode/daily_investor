"""E0-15MIN first-break entry signal — the ONE shared implementation (2026-08-21).

Both market-snapshot producers emit this signal — the fast-lane tape engine
(execution/odte_tape.py) and the controller-lane snapshot builder (data/odte_snapshot_build.py).
Two lanes computing one concept separately is how `orb_state` vocabulary drifted across 46
recorded rows and how day_score/candidate_watch graded the same tape differently on 2026-08-07;
this module exists so the two snapshots CANNOT disagree about a fire.

FROZEN SPEC (data/odte/reports/early_entry_study_2026-08-21.md — the study that measured it):
  * 15-minute opening range per symbol: bars beginning inside [09:30, 09:45) ET, high/low,
    frozen thereafter. A partial range (fewer than three 5-minute bars) reads neutral.
  * Fire: the FIRST completed 5-minute bar at/after 09:45 ET where ANY of SPY/QQQ/IWM CLOSES
    beyond its own range with cumulative-session-VWAP agreement. At most one fire per
    direction per session; the earliest bar wins; within a bar, symbols scan in E0_SYMBOLS
    order.
  * Bar-close confirmation only — an intrabar wick through the level is not a signal.
  * Interpolated bars are synthesized gap-fill and never fire (nor feed range/VWAP).
  * `ref` — the raced entry reference — is E0_REF_SYMBOL's close of the signal bar, whichever
    symbol broke: every study race was measured on SPY. The raced adverse distance
    (E0_ADVERSE_PTS) hangs off `ref`; the measured 60.9% holdout win rate is conditional on
    BOTH, so none of these constants are config keys on purpose.
  * The spec assumes 5-minute bars (E0_BAR_MINUTES); both producers pull `5minute`.

Corpus replay: reproduces the study's 64 entries exactly, plus one 15:55 ET final-bar fire the
study excluded mechanically (its race needed a following bar) — un-enterable live behind the
late-day fences, so the TRADEABLE set is identical.

Leaf module: core/stdlib only, so every producer and test can import it without layering knots.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from datetime import time as dtime
from zoneinfo import ZoneInfo

_ET = ZoneInfo("America/New_York")

E0_SYMBOLS = ("SPY", "QQQ", "IWM")
E0_REF_SYMBOL = "SPY"
E0_RANGE_MINUTES = 15
E0_BAR_MINUTES = 5
E0_ADVERSE_PTS = 0.60
_SESSION_OPEN = dtime(9, 30)
_RANGE_BARS = E0_RANGE_MINUTES // E0_BAR_MINUTES


def _usable(bar: object) -> bool:
    if not isinstance(bar, dict) or bar.get("interpolated"):
        return False
    ts = bar.get("ts")
    if not isinstance(ts, datetime) or ts.tzinfo is None:
        return False
    session = bar.get("session")
    if session not in (None, "", "reg"):
        return False
    return all(isinstance(bar.get(k), (int, float)) for k in ("high", "low", "close"))


def e0_signals(bars_by_symbol: dict[str, list[dict]], now: datetime) -> dict[str, dict]:
    """PURE: the session's first-break fires, at most one per direction —
    {"bullish"|"bearish": {symbol, direction, bar_ts, fired_at, ref}}, {} when nothing fired.

    Bars are normalized dicts ({ts: tz-aware datetime, high/low/close/volume, optional
    session/interpolated}); this function owns EVERY filter (session date, RTH open, regular
    session, interpolated, bar-completed) so producers cannot drift on them. Bars only append
    within a session, so recomputing each tick always yields the same first fires."""
    et_now = now.astimezone(_ET)
    open_dt = datetime.combine(et_now.date(), _SESSION_OPEN, tzinfo=_ET)
    range_end = open_dt + timedelta(minutes=E0_RANGE_MINUTES)
    completed_cutoff = now - timedelta(minutes=E0_BAR_MINUTES)

    series: dict[str, list[dict]] = {}
    for sym in E0_SYMBOLS:
        rows = [b for b in (bars_by_symbol.get(sym) or []) if _usable(b)
                and open_dt <= b["ts"].astimezone(_ET)
                and b["ts"].astimezone(_ET).date() == et_now.date()
                and b["ts"] <= completed_cutoff]
        rows.sort(key=lambda b: b["ts"])
        series[sym] = rows

    orb: dict[str, tuple[float, float]] = {}
    for sym, rows in series.items():
        window = [b for b in rows if b["ts"].astimezone(_ET) < range_end]
        if len(window) < _RANGE_BARS:
            return {}                       # partial range reads neutral, never approximate
        orb[sym] = (max(b["high"] for b in window), min(b["low"] for b in window))

    # Cumulative session VWAP per symbol through each of its own bars, keyed by bar ts.
    vwap_at: dict[str, dict[datetime, float]] = {}
    for sym, rows in series.items():
        num = den = 0.0
        at: dict[datetime, float] = {}
        for b in rows:
            vol = float(b.get("volume") or 0.0)
            num += ((b["high"] + b["low"] + b["close"]) / 3.0) * vol
            den += vol
            if den > 0:
                at[b["ts"]] = num / den
        vwap_at[sym] = at

    bars_at = {sym: {b["ts"]: b for b in rows} for sym, rows in series.items()}
    ref_at = bars_at[E0_REF_SYMBOL]
    scan_ts = sorted(ts for ts in ref_at
                     if ts.astimezone(_ET) >= range_end)

    fires: dict[str, dict] = {}
    for ts in scan_ts:
        for sym in E0_SYMBOLS:
            bar = bars_at[sym].get(ts)
            vwap = vwap_at[sym].get(ts)
            if bar is None or vwap is None:
                continue
            hi, lo = orb[sym]
            direction = ("bullish" if bar["close"] > vwap and bar["close"] > hi
                         else "bearish" if bar["close"] < vwap and bar["close"] < lo else None)
            if direction and direction not in fires:
                fires[direction] = {
                    "symbol": sym, "direction": direction,
                    "bar_ts": ts.isoformat(timespec="seconds"),
                    "fired_at": (ts + timedelta(minutes=E0_BAR_MINUTES)).isoformat(
                        timespec="seconds"),
                    "ref": ref_at[ts]["close"],
                    # Every index's close at the signal bar: the raced stop geometry translates
                    # into whichever VEHICLE converts (percentage-preserving — see
                    # e0_vehicle_stop), so an affordable IWM/QQQ contract carries a frame-true
                    # stop instead of a SPY-points level pasted onto the wrong chart.
                    "refs": {s: bars_at[s][ts]["close"] for s in E0_SYMBOLS
                             if ts in bars_at[s]},
                }
        if len(fires) == 2:
            break
    return fires


# Vehicle preference for CONVERTING an E0 fire (2026-08-26 affordability autopsy). The signal is
# index-wide — the study raced SPY POINTS — but the traded contract need not be SPY: at $242
# buying power the b_plus rail caps the debit at ~$73 while morning near-money SPY 0DTE asks run
# $0.75-2.50, so Mon/Tue's perfectly-fresh confirms died in convert's budget_check by DOLLARS
# ($76 and $112 vs a $72.66 cap) and Wednesday could only buy the $0.60 wing the premium fence
# exists to discourage. Cheapest underlying first: IWM (~$230) near-money asks sit inside the
# [premium floor, tier cap] band; SPY stays last, not banned — the order re-sorts itself when
# the account grows. The incumbent alignment lane always traded the affordable leader; this
# restores that property as CODE (the vehicle scorer's "rotate toward" advice is a positive
# instruction the controller demonstrably does not follow).
E0_VEHICLE_PREFERENCE = ("IWM", "QQQ", "SPY")


# ── Regime gate (2026-08-26 week-one review) ───────────────────────────────────────────────────
# The first-break edge is regime-dependent: the same rule that held 60.9% on the study holdout
# went 2-for-10 in the five sessions after the freeze, and every confirmation-style filter
# tested on the corpus INVERTED (clean-tape fires lose to dissent-present ones — the fourth
# replication of confirmation = lateness). The one separation that survives walk-forward replay
# uses no market feature at all: the trailing record of the paper forward walk itself (corpus:
# taken fires 58% vs skipped 45%, robust across trailing 8/10/12). Regimes persist; trade only
# while the measured one is alive.
E0_REGIME_STALE_DAYS = 5          # a report this old is dead telemetry → PARKED, never armed
# Pre-registered family KILL (frozen 2026-08-21 with the forward walk, wired into the gate
# 2026-08-31 when the ledgers exposed the race): overall forward record < 45% (the placebo
# rate) once >= 20 entries have decided retires the FAMILY — and it OUTRANKS the trailing
# re-arm, else a hot streak inside a dead record could arm live money into a killed family.
E0_KILL_MIN_DECIDED = 20
E0_KILL_WINRATE = 0.45


def e0_regime_status(report: dict | None, trailing: int, min_winrate: float,
                     now: datetime | None = None) -> dict:
    """PURE: ARMED/PARKED from the forward-walk report's trailing decided record.

    `decided` = entries whose scalp race resolved (favorable/adverse; `neither` rows carry no
    information). Fewer than `trailing` decided entries = ARMED (unknown regime trades — the
    walk-forward replay was scored under exactly this convention). A missing report, an
    unreadable one, or one whose newest entry is older than E0_REGIME_STALE_DAYS calendar days
    is PARKED with the reason named — dead telemetry must never silently arm live entries."""
    if trailing <= 0:
        return {"armed": True, "reason": "gate_off", "decided": None, "wins": None,
                "win_rate": None}
    entries = (report or {}).get("entries")
    if not isinstance(entries, list) or not entries:
        return {"armed": False, "reason": "forward_walk_report_missing_or_empty",
                "decided": 0, "wins": 0, "win_rate": None}
    if now is not None:
        newest = None
        for e in entries:
            if not isinstance(e, dict):
                continue
            try:
                d = datetime.fromisoformat(str(e.get("date"))).date()
            except (TypeError, ValueError):
                continue
            newest = d if newest is None or d > newest else newest
        if newest is None or (now.astimezone(_ET).date() - newest).days > E0_REGIME_STALE_DAYS:
            return {"armed": False, "reason": "forward_walk_report_stale",
                    "decided": 0, "wins": 0, "win_rate": None,
                    "newest_entry": newest.isoformat() if newest else None}
    decided = [e for e in entries if isinstance(e, dict)
               and e.get("scalp") in ("favorable", "adverse")]
    # KILL outranks the trailing window: a family measured below placebo over the full
    # pre-registered sample is retired even while a hot trailing streak reads >= the floor.
    if len(decided) >= E0_KILL_MIN_DECIDED:
        overall_wins = sum(1 for e in decided if e["scalp"] == "favorable")
        overall = overall_wins / len(decided)
        if overall < E0_KILL_WINRATE:
            return {"armed": False, "reason": "e0_family_killed",
                    "decided": len(decided), "wins": overall_wins,
                    "win_rate": round(overall, 3),
                    "kill_bar": f"<{E0_KILL_WINRATE:.0%} at n>={E0_KILL_MIN_DECIDED}"}
    window = decided[-trailing:]
    if len(window) < trailing:
        return {"armed": True, "reason": f"history_short ({len(window)}/{trailing})",
                "decided": len(window),
                "wins": sum(1 for e in window if e["scalp"] == "favorable"),
                "win_rate": None}
    wins = sum(1 for e in window if e["scalp"] == "favorable")
    rate = wins / len(window)
    return {"armed": rate >= min_winrate,
            "reason": ("regime_alive" if rate >= min_winrate else "e0_regime_cold"),
            "decided": len(window), "wins": wins, "win_rate": round(rate, 3)}


def load_e0_regime_status(trailing: int, min_winrate: float,
                          now: datetime | None = None,
                          report_path: str | None = None) -> dict:
    """File-reading wrapper over `e0_regime_status` (default: the nightly forward-walk report
    the daemon refreshes at session end). Unreadable file = PARKED, same fail-closed contract."""
    now = now or datetime.now(_ET)
    if trailing <= 0:
        return e0_regime_status(None, trailing, min_winrate, now)
    if report_path is None:
        from core.paths import ODTE_REPORT_DIR
        report_path = os.path.join(ODTE_REPORT_DIR, "e0_forward_walk.json")
    try:
        with open(report_path) as fh:
            report = json.load(fh)
    except (OSError, ValueError):
        report = None
    return e0_regime_status(report, trailing, min_winrate, now)


def e0_vehicle_stop(fire: dict, vehicle: str) -> float | None:
    """The raced stop translated into `vehicle`'s own price frame, percentage-preserving.

    The study measured adverse = E0_ADVERSE_PTS on SPY from the signal bar's SPY close; the
    equivalent level on another index is the SAME percentage move from ITS close at that bar:
    stop = ref_vehicle * (1 -/+ E0_ADVERSE_PTS / ref_spy). For vehicle == SPY this reduces
    exactly to ref - / + E0_ADVERSE_PTS. None when the fire lacks the needed refs."""
    if not isinstance(fire, dict):
        return None
    refs = fire.get("refs") if isinstance(fire.get("refs"), dict) else {}
    ref_spy = refs.get(E0_REF_SYMBOL) or fire.get("ref")
    ref_veh = refs.get(vehicle)
    if vehicle == E0_REF_SYMBOL and ref_veh is None:
        ref_veh = ref_spy
    if not isinstance(ref_spy, (int, float)) or not isinstance(ref_veh, (int, float)) \
            or ref_spy <= 0 or ref_veh <= 0:
        return None
    frac = E0_ADVERSE_PTS / ref_spy
    direction = str(fire.get("direction") or "").lower()
    if direction == "bullish":
        return round(ref_veh * (1.0 - frac), 4)
    if direction == "bearish":
        return round(ref_veh * (1.0 + frac), 4)
    return None
