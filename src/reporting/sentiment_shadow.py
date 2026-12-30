"""Offline prospective comparisons of frozen decisions. Never an input to live scoring."""

from __future__ import annotations

import json
import math
import os
import re
import textwrap
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from functools import cache
from pathlib import Path
from statistics import mean
from zoneinfo import ZoneInfo

import pandas as pd

_ET = ZoneInfo("America/New_York")
_GATES = ("passed", "declined", "unavailable", "not_requested", "missing")
_SYMBOL = re.compile(r"[A-Z0-9]+(?:[.-][A-Z0-9]+)*")


def _reports():
    # core.paths (imported by run_review) creates data/ on import. In a bare
    # checkout only an explicit report directory can exist; don't create data/.
    if (Path(__file__).resolve().parents[2] / "data").is_dir():
        from reporting.run_review import directory

        root = directory()
    elif override := os.getenv("DAILY_INVESTOR_REPORT_DIR"):
        root = Path(override)
    else:
        return []
    return [] if root.is_symlink() else sorted(root.glob("*.json"))


def _number(value):
    return type(value) in (int, float) and -math.inf < value < math.inf


def _groups(excluded):
    groups = defaultdict(list)
    seen = set()
    for path in _reports():
        try:
            if path.is_symlink() or not path.is_file():
                continue
            run = json.loads(path.read_bytes())
            if run.get("command") != "run":
                continue
            passes = run.get("sentiment", {}).get("shadow_passes", [])
            if not isinstance(passes, list) or not isinstance(run["id"], str) or not run["id"]:
                raise ValueError
        except (OSError, ValueError, KeyError, AttributeError, RecursionError):
            excluded["invalid_reports"] += 1
            continue
        if not passes:
            excluded["no_shadow"] += 1
        for item in passes:
            try:
                if item["status"] != "complete":
                    excluded["incomplete"] += 1
                    continue
                key = (item["model"], item["prompt_version"], item["config_hash"], run["mode"])
                ident = (run["id"], item["pass_no"])
                started = datetime.fromisoformat(item["started"].replace("Z", "+00:00"))
                if (
                    not all(isinstance(v, str) and v.strip() and v.isprintable() for v in key)
                    or type(item["pass_no"]) is not int
                    or started.utcoffset() != timedelta(0)
                    or not isinstance(item["rows"], list)
                    or not _number(item["threshold"])
                ):
                    raise ValueError
                if ident in seen:
                    excluded["duplicate"] += 1
                    continue
                seen.add(ident)
                day = started.astimezone(_ET).date()
                groups[(*key, item["threshold"])].append((day, item["rows"]))
            except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
                excluded["invalid_passes"] += 1
    return groups


def _pairs(day, rows, counts):
    earlier = {}
    ranks = Counter(r["rank"] for r in rows if isinstance(r, dict) and type(r.get("rank")) is int)
    for row in rows:
        if not isinstance(row, dict):
            counts["invalid_rows"] += 1
            continue
        gate, rank, symbol = row.get("gate"), row.get("rank"), row.get("symbol")
        counts[gate if gate in _GATES else "missing"] += 1
        if (
            type(rank) is not int
            or rank < 1
            or ranks[rank] != 1
            or not isinstance(symbol, str)
            or not _SYMBOL.fullmatch(symbol)
        ):
            counts["invalid_rows"] += 1
            continue
        if gate == "declined" and row.get("shadow_check") == "pass":
            earlier[rank] = symbol
        amount = row.get("final_allocation")
        if (
            row.get("stage") == "selected"
            and gate == "passed"
            and row.get("risk_check_passed") is True
            and _number(amount)
            and amount > 0
        ):
            ref = row.get("alternative_rank")
            if type(ref) is int and ref < rank and ref in earlier and earlier[ref] != symbol:
                yield day, earlier[ref], symbol
            else:
                counts["unpaired"] += 1


def _closes(root, symbol):
    path = root / "prices" / f"{symbol}.parquet"
    try:
        if root.is_symlink() or path.parent.is_symlink() or path.is_symlink() or not path.is_file():
            return {}
        # A file object keeps parquet readers local and prevents directory scans.
        with path.open("rb") as source:
            frame = pd.read_parquet(source)
        dates = pd.to_datetime(frame.get("date", frame.index), format="%Y-%m-%d", errors="coerce")
        values = pd.to_numeric(frame["close"], errors="coerce")
        closes = pd.Series(
            values.to_numpy(dtype=float, na_value=math.nan), index=pd.DatetimeIndex(dates).date
        )
        closes[closes.index.duplicated(keep=False)] = math.nan
        return closes[closes.index.notna()].to_dict()
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return {}


def _change(series, entry, exit_day):
    first, last = series.get(entry, 0), series.get(exit_day, 0)
    if 0 < first < math.inf and 0 < last < math.inf:
        change = 100 * (last / first - 1)
        if math.isfinite(change):
            return change
    return None


def _horizon(pairs, days, through, sessions, prices):
    by_date = defaultdict(list)
    excluded = Counter()
    for day, alt, selected in pairs:
        if (through - day).days < days:
            excluded["immature"] += 1
            continue
        target = day + timedelta(days=days)
        start, end = bisect_right(sessions, day), bisect_left(sessions, target)
        if end == len(sessions) or start >= end:
            excluded["missing_spy"] += 1
            continue
        entry, exit_day = sessions[start], sessions[end]
        if exit_day > through:
            excluded["immature"] += 1
            continue
        # Freeze both endpoints on SPY before checking either leg. Never roll a missing price.
        if _change(prices("SPY"), entry, exit_day) is None:
            excluded["missing_spy"] += 1
            continue
        a = _change(prices(alt), entry, exit_day)
        b = _change(prices(selected), entry, exit_day)
        if a is None or b is None:
            excluded["missing_price"] += 1
        else:
            by_date[day].append(a - b)
    n = sum(map(len, by_date.values()))
    line = f"  {days}d matched={n} dates={len(by_date)}"
    if n:
        line += f" date mean={mean(mean(v) for v in by_date.values()):+.2f} pp"
    if excluded:
        line += "\n    Excluded: " + "  ".join(
            f"{key}={value}" for key, value in excluded.items() if value
        )
    return line, n


def _counts(counts, keys):
    return " ".join(f"{k}={counts[k]}" for k in keys)


def report(now: datetime | None = None) -> str:
    et = (now or datetime.now(_ET)).astimezone(_ET)
    through = et.date() - timedelta(days=int(et.hour < 16))
    root = Path(os.getenv("FMP_CACHE_DIR", "data/fmp_cache_adj"))

    @cache
    def prices(symbol):
        return _closes(root, symbol)

    excluded = Counter()
    groups = _groups(excluded)
    lines = [
        f"Sentiment comparison  ·  Offline through {through:%b %d, %Y} (Eastern)",
        "Equal-dollar decisions, not verified fills. Not for live use.",
        "Return gap = alternative minus selected, in percentage points (pp).",
        "Each date counts equally. Positive means the alternative did better.",
    ]
    if excluded["no_shadow"]:
        lines.append(f"Reports without saved comparisons: {excluded['no_shadow']:,}")
    if groups or any(v for k, v in excluded.items() if k != "no_shadow"):
        lines.append("Skipped: " + _counts(excluded, ("incomplete", "duplicate")))
        lines.append("         " + _counts(excluded, ("invalid_reports", "invalid_passes")))
    mature = 0
    sessions = sorted(prices("SPY")) if groups else []
    for (model, prompt, config, mode, threshold), passes in sorted(groups.items()):
        counts = Counter()
        dates = len({day for day, _ in passes})
        pairs = [pair for day, rows in passes for pair in _pairs(day, rows, counts)]
        lines.extend(
            [
                "",
                f"model={model}  mode={mode}  threshold={threshold}",
                f"prompt={prompt}  config={config}",
                f"  passes={len(passes)} dates={dates} repeats={len(passes) - dates} pairs={len(pairs)}",
                "  Sentiment: " + _counts(counts, _GATES),
                "  Excluded: " + _counts(counts, ("unpaired", "invalid_rows")),
            ]
        )
        for days in (7, 30, 90):
            line, n = _horizon(pairs, days, through, sessions, prices)
            mature += n
            lines.append(line)
    if not mature:
        lines.append("No mature matched data. No return comparison is available yet.")
    if groups:
        lines.append("Immature = not enough time has passed. Missing prices are not zero returns.")
    return "\n".join(textwrap.fill(line, width=78, subsequent_indent="    ") for line in lines)
