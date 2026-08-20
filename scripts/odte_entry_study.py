#!/usr/bin/env python
"""Phase 2 of the entry re-derivation (2026-08-20 plan): measure the base rates the incumbent
entry silently assumed, on the backfilled 5-minute bars.

The incumbent bet: "when SPY+QQQ+IWM all align (above/below VWAP AND outside the 30-min opening
range, same direction), the move CONTINUES." Every entry this system ever took is a variant of
that bet. This script measures, over data/odte/bars_history/*.json:

  * P(continuation) after an ALIGNMENT ONSET (all 3 aligned after not-all-aligned), at
    +5/+15/+30-minute horizons, in SPY points (the traded proxy);
  * the RACE the option P/L actually runs: does SPY travel +FAV points (harvest-equivalent)
    before -ADV points (stop-equivalent) within 30 minutes? FAV/ADV are calibrated from our own
    fills (~0.45-0.5 delta near-ATM: +20% harvest ~= +0.50 pts, -25% stop ~= -0.60 pts);
  * the same conditioned on time-of-day and on MOVE AGE (minutes since the direction's first
    ORB break today — the freshness clock's bar-level analogue);
  * a PLACEBO: the identical race from every bar, direction random-assigned by coin-flip parity,
    to show the unconditional base rate alignment must beat.

Pure read-only analysis. Interpolated bars are excluded. Output: printed tables + JSON at
data/odte/reports/entry_study_phase2.json (frozen input to Phase 3).
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BARS_DIR = ROOT / "data" / "odte" / "bars_history"
OUT = ROOT / "data" / "odte" / "reports" / "entry_study_phase2.json"

SYMS = ("SPY", "QQQ", "IWM")
ORB_BARS = 6                      # 30-minute opening range, matching the live tape
FAV_PTS, ADV_PTS = 0.50, 0.60     # harvest/stop equivalents in SPY points (fill-calibrated)
RACE_BARS = 6                     # 30-minute race window


def _load_day(path: Path) -> dict | None:
    d = json.loads(path.read_text())
    bars = d.get("bars") or {}
    if not all(s in bars and len(bars[s]) >= ORB_BARS + 2 for s in SYMS):
        return None
    out = {}
    for s in SYMS:
        rows = [b for b in bars[s] if not b.get("interpolated")]
        for b in rows:
            b["dt"] = datetime.fromisoformat(str(b["ts"]))
        out[s] = rows
    return out


def _vwap_series(rows: list[dict]) -> list[float]:
    pv = v = 0.0
    out = []
    for b in rows:
        typ = (b["high"] + b["low"] + b["close"]) / 3.0
        vol = b.get("volume") or 0.0
        pv += typ * vol
        v += vol
        out.append(pv / v if v else typ)
    return out


def _states(rows: list[dict], vwap: list[float]) -> list[str | None]:
    """Per bar: 'bull' if close>vwap and close>orb_high, 'bear' symmetric, else None.
    ORB frozen after the first ORB_BARS bars; None before the freeze (matching the live tape)."""
    orb_h = max(b["high"] for b in rows[:ORB_BARS])
    orb_l = min(b["low"] for b in rows[:ORB_BARS])
    out: list[str | None] = []
    for i, b in enumerate(rows):
        if i < ORB_BARS:
            out.append(None)
            continue
        if b["close"] > vwap[i] and b["close"] > orb_h:
            out.append("bull")
        elif b["close"] < vwap[i] and b["close"] < orb_l:
            out.append("bear")
        else:
            out.append(None)
    return out


def _race(spy: list[dict], i: int, direction: str) -> str:
    """From bar i's close: +FAV_PTS before -ADV_PTS within RACE_BARS? conservative: a bar that
    crosses both counts adverse."""
    base = spy[i]["close"]
    sign = 1.0 if direction == "bull" else -1.0
    for b in spy[i + 1:i + 1 + RACE_BARS]:
        fav = (b["high"] - base) * sign if sign > 0 else (base - b["low"])
        adv = (base - b["low"]) * sign if sign > 0 else (b["high"] - base)
        if adv >= ADV_PTS:
            return "adverse"
        if fav >= FAV_PTS:
            return "favorable"
    return "neither"


def _bucket(dt: datetime) -> str:
    h, m = dt.hour, dt.minute
    mins = h * 60 + m
    if mins < 16 * 60:                      # ts are UTC; 13:30Z=09:30ET .. RTH
        return "open(9:30-11)" if mins < 15 * 60 else "late-open(11-12)"
    if mins < 17 * 60 + 30:
        return "midday(12-13:30)"
    return "afternoon(13:30-16)"


def main() -> int:
    days = sorted(BARS_DIR.glob("*.json"))
    onsets, placebo = [], {"favorable": 0, "adverse": 0, "neither": 0}
    for path in days:
        day = _load_day(path)
        if day is None:
            continue
        n = min(len(day[s]) for s in SYMS)
        rows = {s: day[s][:n] for s in SYMS}
        vwaps = {s: _vwap_series(rows[s]) for s in SYMS}
        states = {s: _states(rows[s], vwaps[s]) for s in SYMS}
        spy = rows["SPY"]

        first_break: dict[str, int | None] = {"bull": None, "bear": None}
        for i in range(n):
            per = [states[s][i] for s in SYMS]
            for d in ("bull", "bear"):
                if first_break[d] is None and any(p == d for p in per):
                    first_break[d] = i
            aligned = per[0] is not None and all(p == per[0] for p in per)
            prev = [states[s][i - 1] for s in SYMS] if i else [None] * 3
            was = prev[0] is not None and all(p == prev[0] for p in prev)
            if aligned and not was and i + 1 < n:
                d = per[0]
                fb = first_break[d]
                age_min = (i - fb) * 5 if fb is not None else 0
                fwd = {h: round((spy[min(i + h, n - 1)]["close"] - spy[i]["close"]) *
                                (1 if d == "bull" else -1), 3) for h in (1, 3, 6)}
                onsets.append({"date": path.stem, "i": i, "dir": d,
                               "bucket": _bucket(spy[i]["dt"]), "age_min": age_min,
                               "race": _race(spy, i, d), "fwd": fwd})
            # placebo: every post-freeze bar, parity-coin direction
            if i >= ORB_BARS and i + 1 < n:
                placebo[_race(spy, i, "bull" if i % 2 == 0 else "bear")] += 1

    def tab(rows, label):
        n = len(rows)
        if not n:
            print(f"{label}: n=0")
            return {}
        f = sum(1 for r in rows if r["race"] == "favorable")
        a = sum(1 for r in rows if r["race"] == "adverse")
        m5 = sorted(r["fwd"][1] for r in rows)[n // 2]
        m30 = sorted(r["fwd"][6] for r in rows)[n // 2]
        out = {"n": n, "fav": f, "adv": a, "win_rate": round(f / n, 3),
               "med_fwd_5m": m5, "med_fwd_30m": m30}
        print(f"{label:34} n={n:4}  fav={f:4} adv={a:4}  P(win)={f/n:.1%}  "
              f"med fwd 5m={m5:+.2f} 30m={m30:+.2f}")
        return out

    print(f"days analyzed: {len(days)} | alignment onsets: {len(onsets)}")
    result = {"days": len(days), "params": {"fav_pts": FAV_PTS, "adv_pts": ADV_PTS,
                                            "race_bars": RACE_BARS}}
    result["all"] = tab(onsets, "ALL 3-index alignment onsets")
    for b in sorted({r["bucket"] for r in onsets}):
        result[f"bucket:{b}"] = tab([r for r in onsets if r["bucket"] == b], f"  {b}")
    result["fresh(<20m)"] = tab([r for r in onsets if r["age_min"] < 20], "  fresh (<20m move age)")
    result["stale(>=20m)"] = tab([r for r in onsets if r["age_min"] >= 20], "  stale (>=20m)")
    pn = sum(placebo.values())
    result["placebo"] = {**placebo, "win_rate": round(placebo["favorable"] / pn, 3) if pn else None}
    print(f"{'PLACEBO (every bar, coin dir)':34} n={pn:4}  fav={placebo['favorable']:4} "
          f"adv={placebo['adverse']:4}  P(win)={placebo['favorable']/pn:.1%}" if pn else "no placebo")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({**result, "onsets": onsets}, indent=1, default=str))
    print("frozen ->", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
