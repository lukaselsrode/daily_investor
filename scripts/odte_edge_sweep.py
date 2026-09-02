#!/usr/bin/env python
"""Structured edge sweep over the bars corpus (2026-09-02, operator: "there is a strat
we are not seeing — run the sweep, find the edge").

Everything killed so far is ONE family class: opening-range directional breaks raced ±0.5/0.6
over 60 min. This sweep scores the UNSEARCHED axes, PRE-REGISTERED here before any scoring:

  F1  window-momentum   sign of the prior 30 min at window start, held to window end,
                        windows 10:00-11:00 / 11:00-13:00 / 13:00-15:00 / 15:00-15:55.
  F2  overnight         hold 15:55 close -> next session 09:35; both raw and sign-of-day
                        conditioned. VEHICLE: SHARES (0DTE cannot span sessions) — scored in
                        SPY points on ~1 share economics, flagged accordingly.
  F3  lunch-reversion   fade the 09:30->12:00 move at 12:00, exit 14:00.
  F4  vixy-regime E0    the existing first-break fires split by VIXY day-change sign at fire.
  F5  pm-persistence    sign of 09:30->13:00 move, held 13:00 -> 15:55.
  F6  gamma-hour        sign of 15:00->15:30 move, held 15:30 -> 15:55.
  F7  exit-shapes on E0 the existing fires re-raced: targets {0.75,1.0,1.5} x stops {0.4,0.8}
                        x horizon {6,24,to-close} bars — does ANY exit shape rescue the entry?
  F8  day-of-week       E0 fires and F2 split by weekday.

CONTROLS (identical for every family): chronological 2/3 train / 1/3 holdout; a placebo of the
same trade frequency with coin-flip direction at the same timestamps; economics $50/SPY-pt,
$2 friction/trade (options families) or $0.50 friction (share families, 1-2 shares).

PRE-REGISTERED SURVIVAL BAR (frozen before results): holdout n >= 8, holdout beats its placebo
by >= 10pp, positive holdout $ after friction, and train/holdout agree in sign. Anything that
survives goes to the PAPER walk, never directly live. ~40 cells are scored: expect ~2 false
positives at the bar by chance — the walk exists to burn those off.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
ET = ZoneInfo("America/New_York")
SYMS = ("SPY", "QQQ", "IWM")
OUT = ROOT / "data" / "odte" / "reports" / "edge_sweep_2026-09-02.json"


def load_corpus() -> dict[str, dict[str, list[dict]]]:
    files: dict[str, Path] = {p.stem: p for p in
                              sorted((ROOT / "data/odte/bars_history").glob("*.json"))}
    for day in sorted((ROOT / "data/odte/days").iterdir()):
        f = day / "bars_5m.json"
        if f.exists():
            files.setdefault(day.name, f)
    corpus = {}
    for date, path in sorted(files.items()):
        d = json.loads(path.read_text())
        bars = d.get("bars") or {}
        if not all(s in bars and len(bars[s]) >= 10 for s in SYMS):
            continue
        day = {}
        for s in list(SYMS) + (["VIXY"] if "VIXY" in bars else []):
            rows = []
            for b in bars[s]:
                if b.get("interpolated"):
                    continue
                ts = datetime.fromisoformat(str(b["ts"]).replace("Z", "+00:00"))
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=timezone.utc)
                rows.append({"ts": ts, "et": ts.astimezone(ET).strftime("%H:%M"),
                             "open": float(b["open"]), "high": float(b["high"]),
                             "low": float(b["low"]), "close": float(b["close"]),
                             "volume": float(b.get("volume") or 0.0)})
            day[s] = rows
        corpus[date] = day
    return corpus


def at(day, sym, hhmm):
    for b in day[sym]:
        if b["et"] == hhmm:
            return b
    return None


def between(day, sym, a, z):
    return [b for b in day[sym] if a <= b["et"] <= z]


def pnl_points(entry: float, exit_: float, direction: str) -> float:
    return (exit_ - entry) if direction == "bull" else (entry - exit_)


def seg(trades, dates_sorted):
    split = dates_sorted[len(dates_sorted) * 2 // 3]
    return ([t for t in trades if t["date"] <= split],
            [t for t in trades if t["date"] > split])


def summarize(trades, friction=2.0):
    if not trades:
        return {"n": 0}
    pts = [t["pts"] for t in trades]
    wins = sum(1 for p in pts if p > 0)
    return {"n": len(trades), "win": round(wins / len(pts), 3),
            "exp_usd": round(sum(p * 50 for p in pts) / len(pts) - friction, 2),
            "total_pts": round(sum(pts), 2)}


def main() -> int:
    corpus = load_corpus()
    dates = sorted(corpus)
    print(f"corpus: {dates[0]}..{dates[-1]} ({len(dates)} sessions)")
    results: dict[str, dict] = {}
    import random
    rng = random.Random(20260902)                      # frozen seed: placebo is reproducible

    def record(cell: str, trades: list[dict], friction=2.0, vehicle="0dte"):
        tr, ho = seg(trades, dates)
        placebo = [dict(t, pts=t["pts"] * rng.choice((1.0, -1.0))) for t in trades]
        _, ho_p = seg(placebo, dates)
        results[cell] = {"vehicle": vehicle,
                         "train": summarize(tr, friction), "holdout": summarize(ho, friction),
                         "holdout_placebo": summarize(ho_p, friction)}

    # F1 window momentum
    for w0, w1, label in (("10:00", "11:00", "F1:10-11"), ("11:00", "13:00", "F1:11-13"),
                          ("13:00", "15:00", "F1:13-15"), ("15:00", "15:55", "F1:15-1555")):
        trades = []
        for date in dates:
            day = corpus[date]
            look = between(day, "SPY", "09:30", w0)
            win = between(day, "SPY", w0, w1)
            if len(look) < 7 or len(win) < 2:
                continue
            mom = look[-1]["close"] - look[-7]["close"]         # prior 30 min
            if abs(mom) < 0.10:
                continue
            d = "bull" if mom > 0 else "bear"
            trades.append({"date": date,
                           "pts": pnl_points(win[0]["close"], win[-1]["close"], d)})
        record(label, trades)

    # F2 overnight (shares)
    for cond, label in ((None, "F2:always-long"), ("follow", "F2:follow-day"),
                        ("fade", "F2:fade-day")):
        trades = []
        for i in range(len(dates) - 1):
            day, nxt = corpus[dates[i]], corpus[dates[i + 1]]
            close_b = at(day, "SPY", "15:55")
            open_b = at(nxt, "SPY", "09:35")
            first = at(day, "SPY", "09:30")
            if not (close_b and open_b and first):
                continue
            day_ret = close_b["close"] - first["open"]
            if cond is None:
                d = "bull"
            elif abs(day_ret) < 0.10:
                continue
            else:
                d = ("bull" if day_ret > 0 else "bear") if cond == "follow" else \
                    ("bear" if day_ret > 0 else "bull")
            trades.append({"date": dates[i],
                           "pts": pnl_points(close_b["close"], open_b["close"], d)})
        record(label, trades, friction=0.5, vehicle="shares")

    # F3 lunch reversion
    trades = []
    for date in dates:
        day = corpus[date]
        a, b, c = at(day, "SPY", "09:30"), at(day, "SPY", "12:00"), at(day, "SPY", "14:00")
        if not (a and b and c):
            continue
        move = b["close"] - a["open"]
        if abs(move) < 0.5:
            continue
        d = "bear" if move > 0 else "bull"
        trades.append({"date": date, "pts": pnl_points(b["close"], c["close"], d)})
    record("F3:lunch-fade", trades)

    # F4 VIXY-regime split of E0 fires + F7 exit shapes + F8 weekday — reuse live fires
    from data.odte_e0 import e0_signals
    fires_by_date: dict[str, list[dict]] = {}
    for date in dates:
        day = corpus[date]
        tape = {s: [dict(b, session="reg") for b in day[s]] for s in SYMS}
        end = max(b["ts"] for r in tape.values() for b in r)
        from datetime import timedelta
        fs = e0_signals(tape, end + timedelta(minutes=10))
        rows = []
        for direction, f in fs.items():
            ts = datetime.fromisoformat(f["bar_ts"])
            idx = next((i for i, b in enumerate(day["SPY"]) if b["ts"] == ts), None)
            if idx is not None:
                rows.append({"dir": "bull" if direction == "bullish" else "bear", "i": idx})
        fires_by_date[date] = rows

    def race(day, i, d, target, stop, horizon):
        spy = day["SPY"]
        base = spy[i]["close"]
        rng_ = spy[i + 1:] if horizon is None else spy[i + 1:i + 1 + horizon]
        for b in rng_:
            adv = (base - b["low"]) if d == "bull" else (b["high"] - base)
            fav = (b["high"] - base) if d == "bull" else (base - b["low"])
            if adv >= stop:
                return -stop
            if fav >= target:
                return target
        return pnl_points(base, rng_[-1]["close"], d) if rng_ else 0.0

    for vname, vtest in (("vixup", lambda ch: ch > 0), ("vixdn", lambda ch: ch <= 0)):
        trades = []
        for date in dates:
            day = corpus[date]
            vix = day.get("VIXY")
            for f in fires_by_date[date]:
                if not vix or len(vix) <= f["i"]:
                    continue
                ch = vix[f["i"]]["close"] - vix[0]["open"]
                if vtest(ch):
                    trades.append({"date": date,
                                   "pts": race(day, f["i"], f["dir"], 0.5, 0.6, 12)})
        record(f"F4:e0-{vname}", trades)

    for target in (0.75, 1.0, 1.5):
        for stop in (0.4, 0.8):
            for hz, hname in ((6, "30m"), (24, "2h"), (None, "eod")):
                trades = []
                for date in dates:
                    day = corpus[date]
                    for f in fires_by_date[date]:
                        trades.append({"date": date,
                                       "pts": race(day, f["i"], f["dir"], target, stop, hz)})
                record(f"F7:t{target:g}/s{stop:g}/{hname}", trades)

    # F5 afternoon persistence / F6 gamma hour
    trades = []
    for date in dates:
        day = corpus[date]
        a, b, c = at(day, "SPY", "09:30"), at(day, "SPY", "13:00"), at(day, "SPY", "15:55")
        if not (a and b and c):
            continue
        move = b["close"] - a["open"]
        if abs(move) < 0.5:
            continue
        d = "bull" if move > 0 else "bear"
        trades.append({"date": date, "pts": pnl_points(b["close"], c["close"], d)})
    record("F5:pm-persist", trades)
    trades = []
    for date in dates:
        day = corpus[date]
        a, b, c = at(day, "SPY", "15:00"), at(day, "SPY", "15:30"), at(day, "SPY", "15:55")
        if not (a and b and c):
            continue
        move = b["close"] - a["close"]
        if abs(move) < 0.10:
            continue
        d = "bull" if move > 0 else "bear"
        trades.append({"date": date, "pts": pnl_points(b["close"], c["close"], d)})
    record("F6:gamma-hour", trades)

    # F8 weekday splits of E0
    for wd, wname in ((0, "mon"), (1, "tue"), (2, "wed"), (3, "thu"), (4, "fri")):
        trades = []
        for date in dates:
            if datetime.fromisoformat(date).weekday() != wd:
                continue
            day = corpus[date]
            for f in fires_by_date[date]:
                trades.append({"date": date,
                               "pts": race(day, f["i"], f["dir"], 0.5, 0.6, 12)})
        record(f"F8:e0-{wname}", trades)

    # ── survival bar ──────────────────────────────────────────────────────────
    survivors = []
    print(f"\n{'cell':22} {'veh':6} {'trainW':>7} {'holdW':>6} {'plboW':>6} {'hold$':>8}  verdict")
    for cell, r in results.items():
        tr, ho, pl = r["train"], r["holdout"], r["holdout_placebo"]
        ok = (ho.get("n", 0) >= 8
              and ho.get("win") is not None and pl.get("win") is not None
              and (ho["win"] - pl["win"]) >= 0.10
              and ho.get("exp_usd", 0) > 0
              and tr.get("n", 0) > 0 and tr.get("exp_usd", 0) * ho.get("exp_usd", 0) > 0)
        verdict = "SURVIVES" if ok else ""
        if ok:
            survivors.append(cell)
        print(f"{cell:22} {r['vehicle']:6} {tr.get('win', '-')!s:>7} {ho.get('win', '-')!s:>6} "
              f"{pl.get('win', '-')!s:>6} {ho.get('exp_usd', '-')!s:>8}  {verdict}")
    print(f"\ncells scored: {len(results)} | survivors: {survivors or 'NONE'}")
    print("expected false positives at this bar over this many cells: ~2 — survivors go to")
    print("the paper walk, never directly live.")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"cells": results, "survivors": survivors,
                               "sessions": len(dates)}, indent=1))
    print("frozen ->", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
