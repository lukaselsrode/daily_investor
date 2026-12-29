"""Detect and repair adjustment-basis seams in the FMP price cache.

A pre-2026-12-29 top-up appended new bars (on FMP's CURRENT split/dividend
basis) onto stored bars fetched earlier (on the OLD basis), with no overlap
check. Any split between the two fetches left every pre-seam bar mis-scaled —
the 2026-12-29 audit found 1,129 of 6,208 symbols seamed, 951 of them on the
first trading day after the 2026-07-03 bulk fetch (worst cases 5-80x). The
backtest engine (backtesting/survivorship.assemble) reads this cache directly,
so seams become fake price jumps inside backtests.

Detection compares each FMP series against the Yahoo closes store
(data/research_inputs_v1/closes/) on their common dates: the close ratio is
~constant when both are on one basis; a step in the ratio is a seam. Only
symbols present in BOTH stores can be checked (the Yahoo store covers the
actively-scored universe; delisted names cannot be verified this way, but they
also stop receiving top-ups, so they are at much lower risk).

Repair quarantines the seamed parquet+meta into quarantine_seam/ and re-fetches
the full covered range fresh (one coherent basis). On a failed fetch the
quarantined files are restored unchanged. A manifest ledger makes re-runs
resume where they left off.

Usage:
    set -a && source .env && set +a      # FMP_KEY
    PYTHONPATH=src python scripts/repair_fmp_basis_seams.py --dry-run   # detect only
    PYTHONPATH=src python scripts/repair_fmp_basis_seams.py            # detect + repair + verify
    PYTHONPATH=src python scripts/repair_fmp_basis_seams.py --limit 50 # first 50 (resumable)
"""

from __future__ import annotations

import argparse
import datetime
import glob
import json
import os
import shutil
import sys
import urllib.parse

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data import fmp_client as fmp  # noqa: E402

YAHOO_DIR = "data/research_inputs_v1/closes"
QUARANTINE = os.path.join("data", "fmp_cache_adj", "quarantine_seam")
MANIFEST = os.path.join(QUARANTINE, "manifest.json")
TOLERANCE = 0.02  # flag drift beyond 2% — splits are 2x+, dividend drift is <1-2%
MIN_COMMON_BARS = 40


def _load_fmp(symbol: str) -> pd.DataFrame | None:
    path = fmp._price_path(symbol)
    if not os.path.exists(path):
        return None
    df = pd.read_parquet(path).reset_index(drop=False)
    df = df.loc[:, ~df.columns.duplicated()]
    df["d"] = pd.to_datetime(df["date"]).dt.normalize()
    return df


def detect() -> list[dict]:
    """Return [{symbol, ratio, seam_date}] for every checkable seamed symbol."""
    seams: list[dict] = []
    checked = 0
    for yf_path in sorted(glob.glob(os.path.join(YAHOO_DIR, "*.parquet"))):
        sym = urllib.parse.unquote(os.path.basename(yf_path)[: -len(".parquet")])
        try:
            f = _load_fmp(sym)
            if f is None:
                continue
            y = pd.read_parquet(yf_path)
            ycol = "close" if "close" in y.columns else y.columns[0]
            y = y.reset_index()
            dcol = next(
                c
                for c in y.columns
                if "date" in str(c).lower() or np.issubdtype(y[c].dtype, np.datetime64)
            )
            y["d"] = pd.to_datetime(y[dcol]).dt.tz_localize(None).dt.normalize()
            m = pd.merge(y[["d", ycol]], f[["d", "close"]], on="d", suffixes=("_y", "_f")).dropna()
            if len(m) < MIN_COMMON_BARS:
                continue
            checked += 1
            ratio = (m["close"] / m[ycol]).to_numpy()
            old, new = np.median(ratio[:20]), np.median(ratio[-20:])
            if new and abs(old / new - 1) > TOLERANCE:
                rel = np.abs(ratio / new - 1)
                seam_i = int(np.argmax(rel < 0.01))
                seams.append(
                    {
                        "symbol": sym,
                        "ratio": round(float(old / new), 4),
                        "seam_date": str(m["d"].iloc[seam_i].date()),
                    }
                )
        except Exception as exc:  # noqa: BLE001 — a bad file must not stop the scan
            print(f"  scan error {sym}: {exc!r}", file=sys.stderr)
    print(f"detect: {checked} symbols checkable, {len(seams)} seamed (> {TOLERANCE:.0%} drift)")
    return seams


def _manifest() -> dict:
    try:
        with open(MANIFEST) as fh:
            return json.load(fh)
    except (FileNotFoundError, ValueError):
        return {"repaired": {}, "failed": {}}


def _save_manifest(m: dict) -> None:
    os.makedirs(QUARANTINE, exist_ok=True)
    tmp = MANIFEST + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(m, fh, indent=1, sort_keys=True)
    os.replace(tmp, MANIFEST)


def repair(seams: list[dict], limit: int | None) -> None:
    man = _manifest()
    today = fmp._today()
    todo = [s for s in seams if s["symbol"] not in man["repaired"]]
    if limit:
        todo = todo[:limit]
    print(f"repair: {len(todo)} to do ({len(man['repaired'])} already repaired)")
    for i, item in enumerate(todo, 1):
        sym = item["symbol"]
        pq, mt = fmp._price_path(sym), fmp._meta_path(sym)
        meta = fmp._read_meta(sym) or {}
        start = meta.get("req_start") or "2006-01-01"
        os.makedirs(QUARANTINE, exist_ok=True)
        qpq = os.path.join(QUARANTINE, os.path.basename(pq))
        qmt = os.path.join(QUARANTINE, os.path.basename(mt))
        try:
            if os.path.exists(pq):
                shutil.move(pq, qpq)
            if os.path.exists(mt):
                shutil.move(mt, qmt)
            df = fmp.eod_prices(sym, start, today, allow_fetch=True)
            if df is None or df.empty or not os.path.exists(pq):
                raise RuntimeError("empty re-fetch")
            man["repaired"][sym] = {"bars": len(pd.read_parquet(pq)), "was": item}
            man["failed"].pop(sym, None)
            print(f"  [{i}/{len(todo)}] {sym}: repaired ({man['repaired'][sym]['bars']} bars)")
        except Exception as exc:  # noqa: BLE001 — restore and continue
            for q, orig in ((qpq, pq), (qmt, mt)):
                if os.path.exists(q) and not os.path.exists(orig):
                    shutil.move(q, orig)
            man["failed"][sym] = {"error": repr(exc), "was": item}
            print(f"  [{i}/{len(todo)}] {sym}: FAILED, restored ({exc!r})", file=sys.stderr)
        if i % 25 == 0 or i == len(todo):
            _save_manifest(man)
    _save_manifest(man)
    print(f"repair done: {len(man['repaired'])} repaired, {len(man['failed'])} failed")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true", help="detect and report only")
    ap.add_argument("--limit", type=int, default=None, help="repair at most N symbols")
    args = ap.parse_args()

    seams = detect()
    worst = sorted(seams, key=lambda s: -abs(s["ratio"] - 1))[:10]
    for s in worst:
        print(f"  {s['symbol']:8s} ratio {s['ratio']:>8.3f}  seam {s['seam_date']}")
    if args.dry_run or not seams:
        return
    if not os.environ.get("FMP_KEY"):
        sys.exit("FMP_KEY not set — source .env first")
    repair(seams, args.limit)
    residual = detect()
    print(f"verify: {len(residual)} still seamed after repair")
    if residual:
        for s in residual[:10]:
            print(f"  residual: {s['symbol']} ratio {s['ratio']} seam {s['seam_date']}")


if __name__ == "__main__":
    main()
