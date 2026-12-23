"""Bounded, resumable FMP maintenance for fresh data runs only, never research reads."""

from __future__ import annotations

import datetime as dt
import logging
import os
import time
from pathlib import Path
from threading import Event

import pandas as pd

from core import progress
from data import fmp_client as fmp
from data.fmp_ops import STATEMENT_KINDS
from data.fundamental_features import _DIVIDEND_CACHE_STALE_DAYS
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
    """Holdings first, then the most overdue input, breaking ties by symbol."""
    tasks = []
    for symbol in sorted(set(symbols)):
        if not symbol:
            continue
        for kind, ttl in TTL.items():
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
            if meta.get("status") == "ok" and age < ttl and path.is_file():
                continue
            if meta.get("auto_retry_after", "") > today.isoformat():
                if delayed is not None:
                    delayed.append((symbol, kind))
                continue
            tasks.append((symbol not in held, ttl - age, symbol, kind))
    tasks.sort(key=lambda t: t[:3])
    return [(s, k) for _, _, s, k in tasks]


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


def update_one(symbol: str, kind: str, today: dt.date) -> bool:
    if kind == "prices":
        # Request enough bars for the longest live feature. The client fills
        # the missing tail from the last covered day, preserving deep history.
        start = (today - dt.timedelta(days=150)).isoformat()
        frame = fmp.eod_prices(symbol, start, today.isoformat(), allow_fetch=True, refresh=True)
    else:
        frame = fmp.statement(symbol, kind, allow_fetch=True, refresh=True)
    return frame is not None and not frame.empty


def refresh(
    symbols: list[str],
    today: dt.date,
    payers: set[str],
    held: set[str],
    cancel: Event | None = None,
) -> str:
    """Run one automatic batch; share the client's quota and throttle with manual calls."""
    if os.getenv("FMP_AUTO_REFRESH", "1").strip().lower() not in ("1", "true", "yes", "on"):
        return "disabled"
    if not os.getenv("FMP_KEY", "").strip():
        return "skipped: no FMP_KEY"
    import fcntl

    fmp._ensure_dirs()
    with (Path(fmp._META_DIR) / ".auto-refresh.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return "deferred: another refresh is running"
        delayed = []
        due = plan(symbols, today, payers, held, delayed=delayed)
        total = len(due) + len(delayed)
        if not due and delayed:
            return f"{total:,} deferred: retry cooldown"
        if not due:
            return "current: no checks due"
        budget = int(os.getenv("FMP_AUTO_MAX_CALLS", "2400"))
        quota = fmp.calls_remaining()
        if quota is not None:
            budget = min(budget, quota)
        if budget <= 0:
            return f"{total:,} deferred: quota or call limit"
        deadline = time.monotonic() + int(os.getenv("FMP_AUTO_MAX_SECONDS", "1500"))
        updated = failed = empty = blocked = consecutive = 0
        reason = ""
        tasks = due[:budget]
        with progress.track(len(tasks), "FMP cache", "checks") as bar:
            for symbol, kind in tasks:
                if (cancel and cancel.is_set()) or time.monotonic() >= deadline:
                    reason = "time limit or cancellation"
                    break
                bar.set_note(f"{symbol} · {kind} · {updated:,} updated / {total:,} due")
                key = symbol if kind == "prices" else f"{kind}:{symbol}"
                try:
                    if update_one(symbol, kind, today):
                        updated += 1
                    else:
                        empty += 1
                        # Empty top-ups keep the last good file. Don't let a
                        # delisted name consume the front of every batch.
                        fmp.defer_auto_retry(key, today + dt.timedelta(days=7))
                    consecutive = 0
                except (fmp.FMPNetworkError, fmp.FMPQuotaExceeded) as exc:
                    if str(exc) != "HTTP 402":
                        reason = str(exc) if str(exc).startswith("HTTP ") else type(exc).__name__
                        break
                    blocked += 1
                    consecutive += 1
                    fmp.defer_auto_retry(key, today + dt.timedelta(days=30))
                except (ValueError, KeyError, TypeError) as exc:
                    logger.warning("FMP rejected %s %s (%s)", symbol, kind, type(exc).__name__)
                    failed += 1
                    consecutive += 1
                    fmp.defer_auto_retry(key, today + dt.timedelta(days=2))
                bar.advance()
                if consecutive >= 5:
                    reason = "repeated errors"
                    break
        remaining = total - updated - empty - failed - blocked
        fields = [f"{updated:,} updated"]
        for count, label in [
            (empty, "no data"),
            (failed, "failed"),
            (blocked, "HTTP 402"),
            (remaining, "deferred"),
        ]:
            if count:
                fields.append(f"{count:,} {label}")
        if reason:
            fields.append(reason)
        return " · ".join(fields)


def maintain(
    symbols: list[str], today: dt.date, payers: set[str], held: set[str], cancel: Event
) -> None:
    try:
        result = refresh(symbols, today, payers, held, cancel)
    except Exception as exc:
        # Do not log provider URLs: the client authenticates via query string.
        result = f"failed: {type(exc).__name__}; using disk cache"
    warning = any(word in result for word in ("failed", "deferred", "skipped", "no data", "HTTP"))
    logger.log(logging.WARNING if warning else logging.INFO, "FMP cache: %s", result)
    progress.stage_result("FMP cache", result, warning=warning)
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
        source="FMP cache",
        mode=mode,
        status="disabled" if result == "disabled" else "degraded" if warning else "healthy",
        detail=result,
    )
