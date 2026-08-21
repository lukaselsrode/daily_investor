#!/usr/bin/env python
"""Gate B of the rework plan (2026-08-21): the fade-side credit-spread win-rate curve.

For every STALE 3-index alignment onset (move age >= 20m — the 39.7%-continuation cohort), the
would-be trade is: sell a credit spread AGAINST the breakout direction with the short strike X
points beyond the onset price. The seller WINS if SPY never closes beyond onset+X (bull break /
call spread above; symmetric for bear) through 16:00 ET.

Output: P(win) by X in {0.5, 1.0, 1.5, 2.0, 3.0}, with the breakeven credit each win rate
supports on a $1-wide spread (breakeven: credit >= width x (1 - P(win)) ... i.e. P(win) must
exceed (w - c)/w). Research-only — frozen numbers for the $2,000 + margin + Level 3 revival
trigger. Uses the same loaders as Phase 3; interpolated bars excluded there.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from odte_entry_study import BARS_DIR, ORB_BARS, SYMS, _load_day, _states, _vwap_series  # noqa: E402

OUT = ROOT / "data" / "odte" / "reports" / "fade_spread_gateb.json"
DISTANCES = (0.5, 1.0, 1.5, 2.0, 3.0)


def main() -> int:
    results = {x: {"win": 0, "loss": 0} for x in DISTANCES}
    onsets = 0
    for path in sorted(BARS_DIR.glob("*.json")):
        day = _load_day(path)
        if day is None:
            continue
        n = min(len(day[s]) for s in SYMS)
        rows = {s: day[s][:n] for s in SYMS}
        states = {s: _states(rows[s], _vwap_series(rows[s])) for s in SYMS}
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
            if not (aligned and not was and i + 1 < n):
                continue
            d = per[0]
            fb = first_break[d]
            age_min = (i - fb) * 5 if fb is not None else 0
            if age_min < 20:
                continue                                   # fade STALE breaks only
            onsets += 1
            base = spy[i]["close"]
            rest = spy[i + 1:]
            for x in DISTANCES:
                breached = any((b["close"] - base >= x) if d == "bull"
                               else (base - b["close"] >= x) for b in rest)
                results[x]["loss" if breached else "win"] += 1

    print(f"stale alignment onsets (fade candidates): {onsets}")
    print(f"{'short strike @':>15} {'P(win)':>8} {'breakeven credit on $1 width':>30}")
    frozen = {"onsets": onsets, "curve": {}}
    for x in DISTANCES:
        r = results[x]
        t = r["win"] + r["loss"]
        p = r["win"] / t if t else 0.0
        be_credit = round((1 - p) * 1.00, 3)               # credit needed to break even
        frozen["curve"][str(x)] = {"p_win": round(p, 3), "breakeven_credit": be_credit,
                                   "n": t}
        print(f"{('+' + str(x) + ' pts'):>15} {p:>8.1%} "
              f"{('need >= $' + format(be_credit, '.2f') + ' credit'):>30}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(frozen, indent=1))
    print("frozen ->", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
