#!/usr/bin/env python
"""Early-entry families (2026-08-21, operator hypothesis: "most of the moves have been right,
just too late" — enter at FIRST directional evidence instead of waiting for 3-index consensus).

Pre-registered BEFORE results were seen:
  E1-FIRST   enter when the FIRST index breaks its 30-min ORB with VWAP agreement (onset only,
             one entry per (day, direction)) — the earliest evidence the tape can give.
  E2-TWO     enter when TWO of three indices are aligned (onset) — earlier than consensus,
             later than a lone break.
Both raced two ways (both pre-registered, no post-hoc selection):
  scalp race: +0.50 pts before -0.60 (the live rails' equivalent)
  trend race: +1.00 pts before -0.60 (early entries leave more move ahead; winners-run shape)
Controls: the Phase-3 incumbent numbers (CONTROL/C-FRESH) and the every-bar placebo stand as
comparators; chronological train/holdout identical to Phase 3. Bar: beats placebo AND incumbent
on HOLDOUT by >=5pp with positive $ after friction, or the early hypothesis joins the null.

Research-only. Output: printed table + frozen JSON at data/odte/reports/early_entry_study.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from odte_entry_study import BARS_DIR, ORB_BARS, SYMS, _bucket, _load_day, _vwap_series  # noqa: E402

OUT = ROOT / "data" / "odte" / "reports" / "early_entry_study.json"
LOSS_PTS = 0.60
RACES = {"scalp(+0.5)": 0.50, "trend(+1.0)": 1.00}
DOLLARS_PER_PT = 50.0
FRICTION = 2.0


def _race(spy, i, direction, fav_pts, bars=12):
    base = spy[i]["close"]
    for b in spy[i + 1:i + 1 + bars]:
        adv = (base - b["low"]) if direction == "bull" else (b["high"] - base)
        fav = (b["high"] - base) if direction == "bull" else (base - b["low"])
        if adv >= LOSS_PTS:
            return "adverse"
        if fav >= fav_pts:
            return "favorable"
    return "neither"


def main() -> int:
    days = sorted(BARS_DIR.glob("*.json"))
    split = len(days) * 2 // 3
    train = set(p.stem for p in days[:split])
    entries = {"E1-FIRST": [], "E2-TWO": []}
    for path in days:
        day = _load_day(path)
        if day is None:
            continue
        n = min(len(day[s]) for s in SYMS)
        rows = {s: day[s][:n] for s in SYMS}
        vwaps = {s: _vwap_series(rows[s]) for s in SYMS}
        spy = rows["SPY"]
        orb = {s: (max(b["high"] for b in rows[s][:ORB_BARS]),
                   min(b["low"] for b in rows[s][:ORB_BARS])) for s in SYMS}

        def state(s, i):
            b, (hi, lo) = rows[s][i], orb[s]
            if b["close"] > vwaps[s][i] and b["close"] > hi:
                return "bull"
            if b["close"] < vwaps[s][i] and b["close"] < lo:
                return "bear"
            return None

        done = {"E1-FIRST": set(), "E2-TWO": set()}     # one entry per (direction) per day
        for i in range(ORB_BARS, n - 1):
            per = [state(s, i) for s in SYMS]
            for d in ("bull", "bear"):
                cnt = sum(1 for p in per if p == d)
                if cnt >= 1 and d not in done["E1-FIRST"]:
                    done["E1-FIRST"].add(d)
                    entries["E1-FIRST"].append(
                        {"date": path.stem, "dir": d, "bucket": _bucket(spy[i]["dt"]),
                         **{k: _race(spy, i, d, f) for k, f in RACES.items()}})
                if cnt >= 2 and d not in done["E2-TWO"]:
                    done["E2-TWO"].add(d)
                    entries["E2-TWO"].append(
                        {"date": path.stem, "dir": d, "bucket": _bucket(spy[i]["dt"]),
                         **{k: _race(spy, i, d, f) for k, f in RACES.items()}})

    print(f"days: {len(days)} | E1 entries: {len(entries['E1-FIRST'])} | "
          f"E2 entries: {len(entries['E2-TWO'])}")
    frozen = {}
    print(f"{'family':10} {'race':12} {'segment':8} {'n':>4} {'win':>6} {'loss':>6} {'exp $':>7}")
    for fam, rows_ in entries.items():
        for race_name, fav in RACES.items():
            for seg, pool in (("train", [r for r in rows_ if r["date"] in train]),
                              ("holdout", [r for r in rows_ if r["date"] not in train]),
                              ("all", rows_)):
                nn = len(pool)
                if not nn:
                    continue
                f = sum(1 for r in pool if r[race_name] == "favorable")
                a = sum(1 for r in pool if r[race_name] == "adverse")
                exp = (f * fav - a * LOSS_PTS) / nn * DOLLARS_PER_PT - FRICTION
                frozen[f"{fam}:{race_name}:{seg}"] = {
                    "n": nn, "win": round(f / nn, 3), "loss": round(a / nn, 3),
                    "exp_usd": round(exp, 2)}
                print(f"{fam:10} {race_name:12} {seg:8} {nn:>4} {f/nn:>6.1%} {a/nn:>6.1%} "
                      f"{exp:>7.2f}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({**frozen, "entries": entries}, indent=1, default=str))
    print("frozen ->", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
