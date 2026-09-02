#!/usr/bin/env python
"""E0-15MIN forward walk (frozen 2026-08-21).

Scores the E0-15MIN entry family on every session AFTER the study freeze (2026-08-19),
using the daemon's own nightly archive (data/odte/days/<date>/bars_5m.json) plus any
backfilled days in data/odte/bars_history/. Zero broker calls, zero dollars — the bars
corpus IS the shadow.

FROZEN SPEC (no drift permitted; changes require a new named family):
  - 15-minute opening range = bars 0-2 (09:30-09:45 ET), per symbol, frozen thereafter.
  - Entry: the FIRST bar (index >= 3) where ANY of SPY/QQQ/IWM closes beyond its own
    15-min ORB with VWAP agreement (close>vwap & close>orb_high = bull; symmetric bear).
  - One entry per (day, direction) maximum. Direction races on SPY from the entry close.
  - Races (12 bars = 60 min): scalp +0.50 before -0.60; trend +1.00 before -0.60.
  - Economics: $50/SPY-pt (fill-calibrated delta 0.5), $2 friction/trade.

Pre-registered gates (from the study + the plan file's revival trigger):
  ARM  : scalp win rate >= 55% sustained over >= 4 forward weeks (n >= 20).
  KILL : scalp win rate < 45% (placebo) over >= 20 forward entries.
Backtest reference (39 days, 2026-06-25..2026-08-19): scalp 60.9%/64, trend $+5.97/trade.

FADE SIDE (added 2026-08-27, PRE-REGISTERED before any fade number was observed): each fire is
also raced from the OPPOSITE side (bull fire -> bearish position at the same SPY ref, same
+0.50-before-−0.60 shape in the fade's favor) — the untested family the mean-reverting tape
suggests. Phase 3 killed fading at ALIGNMENT onset; fading the FIRST break is a different,
never-tested trigger. Gate to arm it: fade_scalp >= 55% sustained >= 4 weeks (n >= 20) on the
FORWARD walk AND >= 50% on the full corpus replay — paper only until both hold; it inherits
the same regime-gate/stop-rule/KILL machinery if ever armed.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from odte_entry_study import SYMS, _load_day  # noqa: E402

# FIRE DETECTION IS THE SHARED LIVE IMPLEMENTATION (2026-08-27). This scorer originally rolled
# its own fire loop and drifted from the live signal on its first automated night: the live
# detector fired bull on the 09:50 ET bar (index-aligned replay fired 10:20 instead — volume
# revisions and min-length alignment flip borderline VWAP fires). The walk is the regime gate's
# GROUND TRUTH, so its fires must be the same function the daemon and controller compute —
# data/odte_e0.e0_signals — or the gate arms/parks on a record live trading would not produce.
from data.odte_e0 import e0_signals  # noqa: E402

FREEZE = "2026-08-19"
DAYS_DIR = ROOT / "data" / "odte" / "days"
HIST_DIR = ROOT / "data" / "odte" / "bars_history"
OUT = ROOT / "data" / "odte" / "reports" / "e0_forward_walk.json"
LOSS = 0.60
RACES = {"scalp": 0.50, "trend": 1.00}


def _race(spy, i, d, fav_pts):
    base = spy[i]["close"]
    for b in spy[i + 1:i + 13]:
        adv = (base - b["low"]) if d == "bull" else (b["high"] - base)
        fav = (b["high"] - base) if d == "bull" else (base - b["low"])
        if adv >= LOSS:
            return "adverse"
        if fav >= fav_pts:
            return "favorable"
    return "neither"


def _race_wide(spy, i, d):
    """2026-09-02 sweep survivor F7:t1/s0.8/eod — the WIDE exit shape on the same fires:
    target +1.0 before stop -0.8, horizon to close. The sweep's coherent structural finding:
    every 0.4-stop cell was deeply negative and every 0.8-stop cell positive on holdout —
    the ±0.5/0.6 race was death by whipsaw, not (only) a dead entry. Paper-only."""
    base = spy[i]["close"]
    for b in spy[i + 1:]:
        adv = (base - b["low"]) if d == "bull" else (b["high"] - base)
        fav = (b["high"] - base) if d == "bull" else (base - b["low"])
        if adv >= 0.8:
            return "adverse"
        if fav >= 1.0:
            return "favorable"
    if not spy[i + 1:]:
        return "neither"
    pts = (spy[-1]["close"] - base) if d == "bull" else (base - spy[-1]["close"])
    return "favorable" if pts > 0 else "adverse" if pts < 0 else "neither"


def forward_paths() -> list[Path]:
    seen: dict[str, Path] = {}
    for p in sorted(HIST_DIR.glob("*.json")):
        if p.stem > FREEZE:
            seen[p.stem] = p
    for day in sorted(DAYS_DIR.iterdir()):
        f = day / "bars_5m.json"
        if f.exists() and day.name > FREEZE:
            seen.setdefault(day.name, f)
    return [seen[k] for k in sorted(seen)]


def _journal_fires(date: str) -> dict[str, dict]:
    """LIVE-OBSERVED fires for `date` from the detector's journal — the daemon's first_sighting
    rows carry `checks.e0_fired_at` computed from PROVISIONAL intraday bars, which is what live
    trading actually acts on. Final archived bars revise volumes and flip borderline VWAP fires
    (first seen 2026-08-27: live bull 09:55 ET, final-data replay 10:20 ET), so when the daemon
    was watching, its record outranks the replay. {direction: {bar_ts, symbol}} (earliest per
    direction)."""
    try:
        from data.odte_journal import read_events
        events = read_events(str(ROOT / "data" / "odte" / "decision_journal.jsonl"))
    except Exception:
        return {}
    out: dict[str, dict] = {}
    for e in events:
        if e.get("event_type") != "candidate_evaluation":
            continue
        if not str(e.get("ts") or "").startswith(date):
            continue
        checks = e.get("checks") if isinstance(e.get("checks"), dict) else {}
        fired = checks.get("e0_fired_at")
        direction = str(e.get("direction") or "").lower()
        if not fired or direction not in ("bullish", "bearish"):
            continue
        try:
            bar_ts = datetime.fromisoformat(str(fired)) - timedelta(minutes=5)
        except ValueError:
            continue
        prev = out.get(direction)
        if prev is None or bar_ts < prev["bar_ts"]:
            out[direction] = {"bar_ts": bar_ts, "symbol": checks.get("e0_symbol")}
    return out


def score_day(path: Path, date: str) -> list[dict]:
    day = _load_day(path)
    if day is None:
        return []
    # Shared-implementation shape: e0_signals expects tz-aware "ts" bars.
    tape_bars = {}
    for s in SYMS:
        rows = []
        for b in day[s]:
            r = dict(b)
            ts = b["dt"]
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            r["ts"] = ts
            rows.append(r)
        tape_bars[s] = rows
    end = max(b["ts"] for rows in tape_bars.values() for b in rows) + timedelta(minutes=10)

    # Live-observed fires outrank final-data replay; replay fills directions the daemon
    # never sighted (and whole days before the family was armed / the daemon was down).
    live = _journal_fires(date)
    replay = e0_signals(tape_bars, end)
    fires: dict[str, dict] = {}
    for direction, f in replay.items():
        fires[direction] = {"bar_ts": datetime.fromisoformat(f["bar_ts"]),
                            "symbol": f.get("symbol"), "src": "replay"}
    for direction, f in live.items():
        fires[direction] = {**f, "src": "live"}

    spy = tape_bars["SPY"]
    spy_index = {b["ts"]: i for i, b in enumerate(spy)}
    out = []
    for direction in sorted(fires, key=lambda d: fires[d]["bar_ts"]):
        fire = fires[direction]
        i = spy_index.get(fire["bar_ts"])
        if i is None:
            continue
        d = "bull" if direction == "bullish" else "bear"
        fade_dir = "bear" if d == "bull" else "bull"
        out.append({"date": date, "dir": d, "bar": i, "src": fire["src"],
                    "et": str(fire["bar_ts"].astimezone(timezone.utc))[11:16],
                    "symbol": fire.get("symbol"),
                    **{k: _race(spy, i, d, f) for k, f in RACES.items()},
                    "fade_scalp": _race(spy, i, fade_dir, RACES["scalp"]),
                    "wide": _race_wide(spy, i, d)})

    # F2:follow-day overnight (sweep survivor, SHARES vehicle): 15:55 -> next-open in the
    # direction of the day. Scored as its own row so the summary tracks it separately; the
    # next session's open resolves it, so the row lands one day late by construction.
    first = spy[0] if spy else None
    close_b = next((b for b in spy if str(b["dt"])[11:16] == "19:55"), None)
    if first and close_b:
        day_ret = close_b["close"] - first["open"]
        if abs(day_ret) >= 0.10:
            out.append({"date": date, "dir": "bull" if day_ret > 0 else "bear",
                        "et": "19:55", "family": "overnight_follow",
                        "close_px": close_b["close"]})
    return out


def main() -> int:
    rows: list[dict] = []
    for p in forward_paths():
        rows.extend(score_day(p, p.stem if p.stem != "bars_5m" else p.parent.name))
    # Overnight rows resolve against the NEXT session's 09:35 close; unresolved ones stay
    # pending (no outcome key) and never count.
    paths = {(p.stem if p.stem != "bars_5m" else p.parent.name): p for p in forward_paths()}
    dates_sorted = sorted(paths)
    for r in rows:
        if r.get("family") != "overnight_follow":
            continue
        later = [d for d in dates_sorted if d > r["date"]]
        if not later:
            continue
        nxt = _load_day(paths[later[0]])
        if nxt is None:
            continue
        open_b = next((b for b in nxt["SPY"] if str(b["dt"])[11:16] == "13:35"), None)
        if open_b is None:
            continue
        pts = (open_b["close"] - r["close_px"]) if r["dir"] == "bull" else \
              (r["close_px"] - open_b["close"])
        r["overnight"] = "favorable" if pts > 0 else "adverse" if pts < 0 else "neither"
        r["pts"] = round(pts, 2)
    entries = [r for r in rows if r.get("family") != "overnight_follow"]
    overnight = [r for r in rows if r.get("family") == "overnight_follow"]
    print(f"forward sessions since {FREEZE}: "
          f"{len(set(e['date'] for e in entries))} | entries: {len(entries)} "
          f"| overnight rows: {len(overnight)}")
    report = {"freeze": FREEZE, "entries": rows, "summary": {}}
    for rn, fav in [*RACES.items(), ("fade_scalp", RACES["scalp"]), ("wide", 1.0)]:
        nn = len(entries)
        f = sum(1 for e in entries if e.get(rn) == "favorable")
        a = sum(1 for e in entries if e.get(rn) == "adverse")
        win = f / nn if nn else 0.0
        loss_pts = 0.8 if rn == "wide" else LOSS
        exp = ((f * fav - a * loss_pts) / nn * 50 - 2) if nn else 0.0
        report["summary"][rn] = {"n": nn, "win": round(win, 3), "exp_usd": round(exp, 2)}
        print(f"  {rn}: n={nn} win={win:.1%} exp=${exp:+.2f}/trade")
    decided_on = [r for r in overnight if r.get("overnight") in ("favorable", "adverse")]
    if decided_on:
        w = sum(1 for r in decided_on if r["overnight"] == "favorable")
        report["summary"]["overnight_follow"] = {
            "n": len(decided_on), "win": round(w / len(decided_on), 3),
            "avg_pts": round(sum(r["pts"] for r in decided_on) / len(decided_on), 3),
            "vehicle": "shares"}
        print(f"  overnight_follow (shares): n={len(decided_on)} win={w/len(decided_on):.1%} "
              f"avg={report['summary']['overnight_follow']['avg_pts']:+.2f} SPY pts")
    s = report["summary"].get("scalp", {})
    if s.get("n", 0) >= 20:
        verdict = ("ARM-ELIGIBLE (check 4-week sustain)" if s["win"] >= 0.55
                   else "KILL" if s["win"] < 0.45 else "CONTINUE")
    else:
        verdict = f"ACCRUING ({s.get('n', 0)}/20 entries toward first gate)"
    report["verdict"] = verdict
    print("verdict:", verdict)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1, default=str))
    print("frozen ->", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
