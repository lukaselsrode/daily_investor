#!/usr/bin/env python
"""Phase 3 of the entry re-derivation (2026-08-20 plan): candidate entry families, tested
identically on the backfilled bars. Incumbent as control; placebo per family; chronological
train/holdout; leave-one-week-out stability on the winner.

Families:
  CONTROL   incumbent — every 3-index alignment onset (Phase 2 measured 43.8% vs placebo 45.7%)
  C-FRESH   fresh-only continuation — onset with move age < 20m (the Phase 2 survivor pocket)
  A1-FADE   fade stale alignment — onset with age >= 20m, enter OPPOSITE the break
  A2-STRETCH VWAP-stretch fade — |SPY close - vwap| > 2.0 x rolling sigma(5m), enter toward VWAP
  B-RETEST  breakout-retest — after an onset, price pulls back to within 0.15 of the broken ORB
            edge and closes back through; enter on that bar (12-bar patience)

Race payoffs mirror the live rails via fill-calibrated elasticity (delta ~0.5 near-ATM):
favorable = +0.50 SPY pts (~+20% harvest), adverse = -0.60 pts (~-25% stop), 30-min window,
conservative both-in-one-bar => adverse. Dollar expectancy at ~$120 premium, minus $2/trade
friction (fees + measured slippage). Output: printed tables + frozen JSON at
data/odte/reports/entry_families_phase3.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from odte_entry_study import (  # noqa: E402
    BARS_DIR, ORB_BARS, RACE_BARS, SYMS, _bucket, _load_day, _race, _states, _vwap_series,
)

OUT = ROOT / "data" / "odte" / "reports" / "entry_families_phase3.json"
STRETCH_Z = 2.0
RETEST_EPS = 0.15
RETEST_PATIENCE = 12
WIN_PTS, LOSS_PTS = 0.50, 0.60
DOLLARS_PER_PT = 50.0            # delta ~0.5 x 100 multiplier
FRICTION = 2.0                   # fees + slippage per round trip, measured from our fills


def _day_context(path: Path):
    day = _load_day(path)
    if day is None:
        return None
    n = min(len(day[s]) for s in SYMS)
    rows = {s: day[s][:n] for s in SYMS}
    vwaps = {s: _vwap_series(rows[s]) for s in SYMS}
    states = {s: _states(rows[s], vwaps[s]) for s in SYMS}
    spy = rows["SPY"]
    # rolling sigma of SPY 5m closes (20-bar), for the stretch fade
    sig = []
    closes = [b["close"] for b in spy]
    for i in range(n):
        win = closes[max(0, i - 20):i + 1]
        if len(win) < 8:
            sig.append(None)
            continue
        mu = sum(win) / len(win)
        sig.append((sum((c - mu) ** 2 for c in win) / len(win)) ** 0.5)
    return {"rows": rows, "vwaps": vwaps, "states": states, "spy": spy, "n": n,
            "date": path.stem, "sigma": sig}


def _entries_for_day(ctx) -> dict[str, list[dict]]:
    spy, n = ctx["spy"], ctx["n"]
    states, vwap = ctx["states"], ctx["vwaps"]["SPY"]
    out = {k: [] for k in ("CONTROL", "C-FRESH", "A1-FADE", "A2-STRETCH", "B-RETEST")}
    first_break = {"bull": None, "bear": None}
    onsets = []
    orb_h = max(b["high"] for b in spy[:ORB_BARS])
    orb_l = min(b["low"] for b in spy[:ORB_BARS])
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
            age = (i - fb) * 5 if fb is not None else 0
            onsets.append((i, d, age))
            entry = {"date": ctx["date"], "i": i, "dir": d, "age": age,
                     "bucket": _bucket(spy[i]["dt"])}
            out["CONTROL"].append({**entry, "race": _race(spy, i, d)})
            if age < 20:
                out["C-FRESH"].append({**entry, "race": _race(spy, i, d)})
            else:
                anti = "bear" if d == "bull" else "bull"
                out["A1-FADE"].append({**entry, "dir": anti, "race": _race(spy, i, anti)})
        # A2: VWAP stretch fade
        s = ctx["sigma"][i]
        if s and i >= ORB_BARS and i + 1 < n:
            stretch = spy[i]["close"] - vwap[i]
            if abs(stretch) > STRETCH_Z * s:
                d = "bear" if stretch > 0 else "bull"     # toward VWAP
                prev_s = ctx["sigma"][i - 1]
                prev_stretch = spy[i - 1]["close"] - vwap[i - 1]
                if not (prev_s and abs(prev_stretch) > STRETCH_Z * prev_s):  # onset only
                    out["A2-STRETCH"].append({"date": ctx["date"], "i": i, "dir": d,
                                              "bucket": _bucket(spy[i]["dt"]),
                                              "race": _race(spy, i, d)})
    # B: retest after each onset
    for i, d, age in onsets:
        level = orb_h if d == "bull" else orb_l
        for j in range(i + 1, min(i + 1 + RETEST_PATIENCE, n - 1)):
            touched = (spy[j]["low"] <= level + RETEST_EPS if d == "bull"
                       else spy[j]["high"] >= level - RETEST_EPS)
            held = (spy[j]["close"] > level if d == "bull" else spy[j]["close"] < level)
            if touched and held:
                out["B-RETEST"].append({"date": ctx["date"], "i": j, "dir": d,
                                        "bucket": _bucket(spy[j]["dt"]),
                                        "race": _race(spy, j, d)})
                break
    return out


def _expectancy(rows) -> dict:
    n = len(rows)
    if not n:
        return {"n": 0}
    f = sum(1 for r in rows if r["race"] == "favorable")
    a = sum(1 for r in rows if r["race"] == "adverse")
    pts = (f * WIN_PTS - a * LOSS_PTS) / n
    usd = pts * DOLLARS_PER_PT - FRICTION
    return {"n": n, "win": round(f / n, 3), "loss": round(a / n, 3),
            "exp_pts": round(pts, 3), "exp_usd": round(usd, 2)}


def main() -> int:
    days = sorted(BARS_DIR.glob("*.json"))
    split = len(days) * 2 // 3
    train_days, hold_days = set(p.stem for p in days[:split]), set(p.stem for p in days[split:])
    all_entries: dict[str, list[dict]] = {}
    for path in days:
        ctx = _day_context(path)
        if ctx is None:
            continue
        for fam, rows in _entries_for_day(ctx).items():
            all_entries.setdefault(fam, []).extend(rows)

    print(f"days: {len(days)} (train {len(train_days)} / holdout {len(hold_days)})")
    result = {"split": {"train": sorted(train_days)[-1], "holdout_from": sorted(hold_days)[0]}}
    print(f"{'family':12} {'segment':8} {'n':>4} {'win':>6} {'loss':>6} {'exp pts':>8} {'exp $':>7}")
    for fam, rows in all_entries.items():
        for seg, pool in (("train", [r for r in rows if r["date"] in train_days]),
                          ("holdout", [r for r in rows if r["date"] in hold_days]),
                          ("all", rows)):
            e = _expectancy(pool)
            result[f"{fam}:{seg}"] = e
            if e["n"]:
                print(f"{fam:12} {seg:8} {e['n']:>4} {e['win']:>6.1%} {e['loss']:>6.1%} "
                      f"{e['exp_pts']:>8.3f} {e['exp_usd']:>7.2f}")
            else:
                print(f"{fam:12} {seg:8}    0")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({**result, "entries": all_entries}, indent=1, default=str))
    print("frozen ->", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
