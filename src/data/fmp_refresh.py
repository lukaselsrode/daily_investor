"""Resumable FMP maintenance for fresh data runs and explicit catch-up only."""

from __future__ import annotations

import datetime as dt
import logging
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from itertools import zip_longest
from pathlib import Path
from threading import Event

import pandas as pd

from core import progress
from core.display import source_name
from data import fmp_client as fmp
from data.background import serial_mode
from data.fmp_ops import STATEMENT_KINDS
from data.fundamental_features import _DIVIDEND_CACHE_STALE_DAYS, _STATEMENT_STALE_MEDIAN_AGE_DAYS
from data.volume_features import _PRICE_CACHE_STALE_DAYS

logger = logging.getLogger(__name__)
# These are ages of successful provider checks, NOT of a company's last payment
# or filing. Quarterly non-payers must not be downloaded every morning.
TTL = {"prices": _PRICE_CACHE_STALE_DAYS, "dividends": 30, **dict.fromkeys(STATEMENT_KINDS, 45)}


def _age(stamp: str | None, today: dt.date) -> int:
    try:
        days = (today - dt.date.fromisoformat(stamp or "")).days
        # The client timestamps in UTC; local evening refreshes can be a day behind.
        if days >= -1:
            return max(0, days)
    except (TypeError, ValueError):
        pass
    return 100000  # missing, invalid or future metadata


def plan(
    symbols: list[str],
    today: dt.date,
    payers: set[str],
    held: set[str],
    *,
    delayed: list | None = None,
) -> list[tuple[str, str]]:
    """Holdings first. Interleave datasets so a backlog cannot monopolize a batch."""
    from data.freshness import current, forced

    session = current()
    force = forced()
    lanes = defaultdict(dict)
    for symbol in sorted(set(symbols)):
        if not symbol:
            continue
        for kind, ttl in TTL.items():
            if session and session.only and ((session.only == "prices") != (kind == "prices")):
                continue
            price = kind == "prices"
            path = (
                Path(fmp._price_path(symbol))
                if price
                else Path(fmp._STMT_DIR) / kind / f"{fmp._safe(symbol)}.json"
            )
            if kind == "dividends" and symbol not in payers and not path.exists():
                continue
            meta = fmp._read_meta(symbol if price else f"{kind}:{symbol}") or {}
            age = _age(meta.get("fetched"), today)
            if meta.get("status") in ("empty", "premium", "error") and age < 90:
                continue
            if price:
                age = max(age, _age(fmp._cover_end(meta), today))
            if kind in STATEMENT_KINDS and meta.get("old_filing"):
                ttl = 7
            if session:
                session.note("FMP " + kind, age * 86400 if age < 100000 else None)
            if not force and meta.get("status") == "ok" and age < ttl and path.is_file():
                if session:
                    session.note("FMP " + kind, hit=1)
                continue
            if session:
                session.note("FMP " + kind, miss=1, expired=int(path.is_file()))
            if meta.get("auto_retry_after", "") > today.isoformat():
                if delayed is not None:
                    delayed.append((symbol, kind))
                continue
            lane = "statements" if kind in STATEMENT_KINDS else kind
            # Keep the three reports adjacent. Restore known coverage before
            # probing missing histories, oldest successful check first.
            priority = 0 if symbol in held else 1 if session and symbol in session.candidates else 2
            group = lanes[priority, lane].setdefault(symbol, [])
            group.append((not path.is_file(), ttl - age, kind))

    tasks = []
    for priority in (0, 1, 2):
        streams = []
        for lane in ("prices", "dividends", "statements"):
            groups = lanes[priority, lane]
            ordered = sorted(groups.items(), key=lambda item: (min(item[1])[:2], item[0]))
            streams.append(ordered)
        for cycle in zip_longest(*streams):
            for group in cycle:
                if group:
                    symbol, reports = group
                    tasks.extend((symbol, kind) for _, _, kind in reports)
    return tasks


def mask_stale_dividends(df: pd.DataFrame, today: dt.date) -> None:
    """Live only. A partially refreshed cohort can pass the cross-sectional guard."""
    cols = ["div_growth_1y", "div_streak_quarters"]
    valid = df[cols].notna().any(axis=1)
    stale = set()
    for symbol in df.loc[valid, "symbol"].dropna().unique():
        meta = fmp._read_meta(f"dividends:{symbol}") or {}
        if (
            meta.get("status") != "ok"
            or _age(meta.get("fetched"), today) > _DIVIDEND_CACHE_STALE_DAYS
        ):
            stale.add(symbol)
    if stale:
        progress.observe(
            "health",
            source="Dividend guard",
            status="degraded",
            detail=f"{len(stale):,} unverified; growth and streak suppressed",
        )
        df.loc[df["symbol"].isin(stale), cols] = float("nan")
        logger.warning(
            "dividend cache is STALE or unverified for %d symbols; ignoring growth and streak",
            len(stale),
        )


def update_one(symbol: str, kind: str, today: dt.date) -> bool | str:
    if kind == "prices":
        # Request enough bars for the longest live feature. The client fills
        # the missing tail from the last covered day, preserving deep history.
        start = (today - dt.timedelta(days=150)).isoformat()
        frame = fmp.eod_prices(symbol, start, today.isoformat(), allow_fetch=True, refresh=True)
    else:
        frame = fmp.statement(symbol, kind, allow_fetch=True, refresh=True)
    if frame is None or frame.empty:
        return False
    if kind in STATEMENT_KINDS:
        latest = max(
            (v for v in frame["filingDate"] if isinstance(v, str) and v < today.isoformat()),
            default=None,
        )
        if _age(latest, today) > _STATEMENT_STALE_MEDIAN_AGE_DAYS:
            key = f"{kind}:{symbol}"
            fmp.mark_old_filing(key)
            return "old filing"
    return True


def _check(task, today, window):
    symbol, kind = task
    key = symbol if kind == "prices" else f"{kind}:{symbol}"
    try:
        with window.bind():
            result = update_one(symbol, kind, today)
        if result:
            return "old filing" if result == "old filing" else "updated"
        fmp.defer_auto_retry(key, today + dt.timedelta(days=7))
        return "no data"
    except fmp.FMPNetworkError as exc:
        msg = str(exc)
        if msg == "HTTP 402":
            fmp.defer_auto_retry(key, today + dt.timedelta(days=30))
            return "HTTP 402"
        # Symbol-specific client errors (renamed/delisted ticker → 400/404): cool
        # the SYMBOL down and keep draining. Before 2026-12-29 these stopped the
        # whole window WITHOUT a cooldown for the offender, which then sat at the
        # same deterministic queue position and wedged every subsequent run
        # (observed: ~35 due items deferred run after run, oldest ~200 days).
        # 429/5xx/provider-wide errors still stop the window: those are global.
        if msg.startswith("HTTP 4") and msg != "HTTP 429":
            fmp.defer_auto_retry(key, today + dt.timedelta(days=7))
            return "failed"
        window.stop.set()
        raise
    except (ValueError, KeyError, TypeError) as exc:
        logger.warning("FMP rejected %s %s (%s)", symbol, kind, type(exc).__name__)
        fmp.defer_auto_retry(key, today + dt.timedelta(days=2))
        return "failed"


def _summary(counts, total):
    fields = [f"{counts['updated']:,} updated"]
    for label in ("old filing", "no data", "failed", "HTTP 402"):
        if counts[label]:
            fields.append(f"{counts[label]:,} {label}")
    remaining = total - sum(counts.values())
    if remaining:
        fields.append(f"{remaining:,} deferred")
    return " · ".join(fields)


def _run_batch(tasks, today, window, totals):
    workers = 1 if serial_mode() else max(1, min(int(os.getenv("FMP_AUTO_WORKERS", "4")), 8))
    workers = min(workers, len(tasks))
    from data.freshness import current

    session = current()
    counts = Counter()
    by_kind = defaultdict(Counter)
    consecutive = 0
    reason = ""
    total = sum(totals.values())
    with (
        progress.track(len(tasks), progress.DATA_FRESHNESS, "checks") as bar,
        ThreadPoolExecutor(max_workers=workers, thread_name_prefix="fmp") as pool,
    ):
        pending = {}
        index = 0
        try:
            while pending or index < len(tasks):
                # Probe once before fanning out: bad keys / throttling stop at one GET.
                width = workers if counts else 1
                while not window.stop.is_set() and index < len(tasks) and len(pending) < width:
                    task = tasks[index]
                    index += 1
                    pending[pool.submit(_check, task, today, window)] = task, time.monotonic()
                    bar.set_note(
                        f"{task[0]} · {task[1]} · {len(pending)} active · {counts['updated']:,} updated / {total:,} due"
                    )
                if not pending:
                    break
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    (_, kind), launched = pending.pop(future)
                    if session:
                        session.note("FMP " + kind, seconds=time.monotonic() - launched)
                    try:
                        outcome = future.result()
                    except fmp.FMPNetworkError as exc:
                        reason = (
                            str(exc)
                            if str(exc).startswith("HTTP ") or str(exc) == "provider error"
                            else "network error"
                        )
                        window.stop.set()
                        continue
                    except fmp.FMPQuotaExceeded as exc:
                        reason = reason or str(exc)
                        window.stop.set()
                        continue
                    counts[outcome] += 1
                    by_kind[kind][outcome] += 1
                    bar.advance()
                    consecutive = consecutive + 1 if outcome in ("failed", "HTTP 402") else 0
                    if consecutive >= 5:
                        reason = reason or "repeated errors"
                        window.stop.set()
        finally:
            window.stop.set()
    for kind, due in totals.items():
        if current():
            outcomes = by_kind[kind]
            current().note(
                "FMP " + kind,
                refreshed=outcomes["updated"],
                failed=outcomes["failed"] + outcomes["HTTP 402"],
                stale=outcomes["old filing"],
                negative=outcomes["no data"],
                deferred=due - sum(outcomes.values()),
            )
        detail = _summary(by_kind[kind], due)
        logger.info("FMP %s: %s", kind, detail)
        progress.observe(
            "health",
            source=f"FMP {kind}",
            status="healthy" if by_kind[kind]["updated"] == due else "degraded",
            detail=detail,
        )
    return _summary(counts, total) + (f" · {reason}" if reason else ""), not reason and sum(
        counts.values()
    ) == len(tasks)


def refresh(
    symbols: list[str],
    today: dt.date,
    payers: set[str],
    held: set[str],
    cancel: Event | None = None,
) -> str:
    """Automatic callers can continue with validated disk inputs after a partial pass."""
    return _refresh(symbols, today, payers, held, cancel)[0]


def _refresh(symbols, today, payers, held, cancel) -> tuple[str, bool]:
    """Return the report and whether all eligible checks ran (not all filings are fresh)."""
    if os.getenv("FMP_AUTO_REFRESH", "1").strip().lower() not in ("1", "true", "yes", "on"):
        return "disabled", False
    if not os.getenv("FMP_KEY", "").strip():
        return "skipped: no FMP_KEY", False
    import fcntl

    fmp._ensure_dirs()
    with (Path(fmp._META_DIR) / ".auto-refresh.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return "deferred: another refresh is running", False
        delayed = []
        due = plan(symbols, today, payers, held, delayed=delayed)
        total = len(due) + len(delayed)
        from data.freshness import current

        if current():
            for kind in TTL:
                if "FMP " + kind in current().stats:
                    current().report("FMP " + kind)
        if not due and delayed:
            if current():
                for kind, n in Counter(k for _, k in delayed).items():
                    current().note("FMP " + kind, deferred=n)
            return f"{total:,} deferred: retry cooldown", True
        if not due:
            return "current: no checks due", True
        # Unset means one pass over the finite queue, not an unlimited retry loop.
        # Explicit zero still means no requests; retries share any configured cap.
        budget = fmp.calls_remaining()
        if "FMP_AUTO_MAX_CALLS" in os.environ:
            limit = int(os.environ["FMP_AUTO_MAX_CALLS"])
            budget = limit if budget is None else min(limit, budget)
        if budget is not None and budget <= 0:
            if current():
                for kind, n in Counter(k for _, k in due + delayed).items():
                    current().note("FMP " + kind, deferred=n)
            return f"{total:,} deferred: quota or call limit", False
        deadline = float("inf")
        if "FMP_AUTO_MAX_SECONDS" in os.environ:
            deadline = time.monotonic() + int(os.environ["FMP_AUTO_MAX_SECONDS"])
        totals = Counter(kind for _, kind in due + delayed)
        window = fmp.RequestWindow(budget, deadline, cancel)
        report, finished = _run_batch(due[:budget], today, window, totals)
        if finished and budget is not None and budget < len(due):
            return report + " · call limit", False
        return report, finished


def catch_up(*, dry_run: bool) -> tuple[str, bool]:
    """Use the last published universe without refreshing accounts or scoring."""
    from data import cache
    from data.market import _cached_held_symbols

    frame = cache.read_data_as_pd("agg_data")
    if frame is None or frame.empty or not {"symbol", "dividend_yield"} <= set(frame):
        return "Missing scored universe; run fetch-data first.", False
    symbols = frame.symbol.dropna().unique().tolist()
    if not symbols:
        return "Empty symbol list; run fetch-data first.", False
    payers = set(frame.symbol[pd.to_numeric(frame.dividend_yield, errors="coerce") > 0])
    held = _cached_held_symbols()
    today = dt.date.today()
    if dry_run:
        delayed = []
        tasks = plan(symbols, today, payers, held, delayed=delayed)
        counts = Counter(kind for _, kind in tasks)
        lines = [
            f"{len(symbols):,} scored symbols  ·  {len(tasks):,} due checks  ·  {len(delayed):,} waiting to retry",
            "",
        ]
        for kind in TTL:
            label = source_name("FMP " + kind).removeprefix("FMP ").capitalize()
            lines.append(f"  {label:<22} {counts[kind]:>8,}")
        if tasks:
            lines.append("\nRun make fmp-catch-up to refresh due data without trading.")
        return "\n".join(lines), True
    progress.stage(progress.DATA_FRESHNESS, f"Catch-up · {len(symbols):,} symbols")
    report, finished = _refresh(symbols, today, payers, held, None)
    progress.stage_result(progress.DATA_FRESHNESS, report, warning=not finished)
    return report, finished


def maintain(
    symbols: list[str], today: dt.date, payers: set[str], held: set[str], cancel: Event
) -> None:
    try:
        result = refresh(symbols, today, payers, held, cancel)
    except Exception as exc:
        # Do not log provider URLs: the client authenticates via query string.
        result = f"failed: {type(exc).__name__}; using disk cache"
    warning = any(
        word in result
        for word in ("failed", "deferred", "skipped", "no data", "old filing", "HTTP")
    )
    logger.log(
        logging.WARNING if warning else logging.INFO,
        "%s (FMP): %s",
        progress.DATA_FRESHNESS,
        result,
    )
    progress.stage_result(progress.DATA_FRESHNESS, result, warning=warning)
    if result == "disabled" or result.startswith(("skipped:", "deferred:", "failed:")):
        mode = "not refreshed"
    elif result.startswith("current:"):
        mode = "current"
    elif "updated" in result:
        mode = "maintenance"
    else:
        mode = "deferred"
    progress.observe(
        "health",
        source=f"{progress.DATA_FRESHNESS} · FMP",
        mode=mode,
        status="disabled" if result == "disabled" else "degraded" if warning else "healthy",
        detail=result,
    )
