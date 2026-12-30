"""Session-scoped sharing and persistent public research inputs. Never account or quote data."""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import sqlite3
import time
from collections import Counter, defaultdict
from contextlib import closing, contextmanager
from contextvars import ContextVar
from statistics import median
from threading import Lock, RLock
from zoneinfo import ZoneInfo

from core import progress
from core.paths import DATA_DIR

ROOT = DATA_DIR / "research_inputs_v1"
HOURS = {"indexes": 24, "fundamentals": 6, "ratings": 24, "earnings": 24, "grades-consensus": 12}
ET = ZoneInfo("America/New_York")
_session = ContextVar("refresh_session", default=None)
log = logging.getLogger(__name__)
now = time.time


def current():
    return _session.get()


@contextmanager
def force_scope(enabled):
    before = os.getenv("FORCE_REFRESH")
    if enabled:
        os.environ["FORCE_REFRESH"] = "1"
    try:
        yield
    finally:
        if before is None:
            os.environ.pop("FORCE_REFRESH", None)
        else:
            os.environ["FORCE_REFRESH"] = before


def forced():
    return os.getenv("FORCE_REFRESH", "").lower() in ("true", "1", "yes")


def event_window(rows):
    """Only shorten freshness near a scheduled or just-reported earnings date."""
    today = dt.datetime.fromtimestamp(now(), ET).date()
    for row in rows:
        try:
            if abs((dt.date.fromisoformat(str(row.get("date"))[:10]) - today).days) <= 1:
                return True
        except (ValueError, AttributeError):
            continue
    return False


def age_fields(ages):
    return (
        dict(median_h=round(median(ages) / 3600, 2), oldest_h=round(max(ages) / 3600, 2))
        if ages
        else {}
    )


@contextmanager
def refresh_scope():
    if current() is not None:
        yield current()
        return
    cache = RefreshSession()
    token = _session.set(cache)
    try:
        yield cache
    finally:
        _session.reset(token)
        cache.flush()


class RefreshSession:
    def __init__(self):
        self.only = None
        self.held = set()
        self.candidates = set()
        self.events = {}
        self.records = {}
        self.pending = {}
        self.shared = {}
        self.locks = defaultdict(Lock)
        self.lock = RLock()
        self.stats = defaultdict(Counter)
        self.ages = defaultdict(list)
        self.force = forced()
        self.path = ROOT / "research.sqlite"
        try:
            if self.path.is_file():
                with closing(sqlite3.connect(self.path)) as db:
                    for kind, sym, stamp, raw in db.execute(
                        "select kind,symbol,stamp,payload from inputs"
                    ):
                        try:
                            value = json.loads(raw)
                            if kind == "fundamentals" and (
                                not isinstance(value, dict)
                                or value.get("symbol") != sym
                                or any(
                                    k in value
                                    for k in (
                                        "current_price",
                                        "last_trade_price",
                                        "adjusted_open_price",
                                    )
                                )
                            ):
                                continue
                            if kind == "indexes" and (
                                not isinstance(value, list)
                                or not all(isinstance(x, str) for x in value)
                            ):
                                continue
                            if kind == "ratings" and not isinstance(value, dict):
                                continue
                            if kind == "earnings" and not isinstance(value, list):
                                continue
                            self.records[kind, sym] = (float(stamp), value)
                        except (TypeError, ValueError):
                            continue
        except sqlite3.Error as exc:
            log.warning("Cache read skipped: %s", type(exc).__name__)

    def prioritize(self, held):
        from data.cache import read_data_as_pd
        from data.news import _base_articles_by_symbol, _priority_tickers

        self.held = set(held)
        try:
            self.candidates = (
                _priority_tickers(read_data_as_pd("robinhood_data"), self.held) - self.held
            )
            self.record_news(_base_articles_by_symbol(read_data_as_pd("news")))
        except Exception as exc:
            log.warning("No prior research priorities: %s", type(exc).__name__)

    def record_news(self, articles):
        import re

        for sym, rows in articles.items():
            for row in rows:
                if not re.search(
                    r"earnings|results|upgrade|downgrade|price target|rating|guidance|analyst",
                    str(row.get("title")),
                    re.I,
                ):
                    continue
                try:
                    stamp = dt.datetime.fromisoformat(row["pub_date"]).timestamp()
                except (TypeError, ValueError, KeyError):
                    continue
                with self.lock:
                    if self.events.get(sym, 0) < stamp <= now():
                        self.events[sym] = stamp
                        for k in ("ratings", "earnings"):
                            if (k, sym) not in self.pending:
                                self.shared.pop((k, sym), None)

    def priority(self, sym):
        return 0 if sym in self.held else 1 if sym in self.candidates else 2

    def note(self, kind, age=None, **counts):
        with self.lock:
            self.stats[kind].update(counts)
            if age is not None and age >= 0:
                self.ages[kind].append(age)
            if counts.get("refreshed") and self.stats[kind]["refreshed"] % 100 == 1:
                self.report(kind)

    def report(self, kind):
        with self.lock:
            progress.observe(
                "freshness", source=kind, **self.stats[kind], **age_fields(self.ages[kind])
            )

    def flush(self):
        with self.lock:
            rows = list(self.pending.values())
            kinds = list(self.stats)
        for kind in kinds:
            self.report(kind)
        if not rows:
            return
        try:
            ROOT.mkdir(exist_ok=True, parents=True)
            with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
                db.execute(
                    "create table if not exists inputs(kind text,symbol text,stamp real,payload text,primary key(kind,symbol))"
                )
                db.executemany(
                    "insert into inputs values(?,?,?,?) on conflict(kind,symbol) do update set stamp=excluded.stamp,payload=excluded.payload where excluded.stamp>=inputs.stamp",
                    rows,
                )
        except (OSError, sqlite3.Error) as exc:
            log.warning("Cache write skipped: %s", type(exc).__name__)
            progress.observe(
                "health",
                source="Data Freshness",
                status="degraded",
                detail="Could not persist refreshed inputs",
            )

    def put(self, kind, sym, value):
        stamp = now()
        try:
            raw = json.dumps(value, allow_nan=False)
        except (TypeError, ValueError):
            return
        with self.lock:
            self.shared[kind, sym] = value
            self.pending[kind, sym] = (kind, sym, stamp, raw)

    def valid_until(self, kind, sym, stamp, value):
        ttl = HOURS[kind] * 3600 if value else 900
        if kind == "earnings" and value and event_window(value):
            ttl = 3600
        if kind == "fundamentals" and stamp:
            next_date = dt.datetime.fromtimestamp(stamp, ET).date() + dt.timedelta(days=1)
            midnight = dt.datetime.combine(next_date, dt.time(), tzinfo=ET).timestamp()
            ttl = min(ttl, midnight - stamp)
        if kind in ("earnings", "ratings", "fundamentals") and self.events.get(sym, 0) > stamp:
            ttl = 0
        return stamp + ttl

    def lookup(self, kind, sym):
        key = kind, sym
        if key in self.shared:
            self.note(kind, hit=1)
            return True, self.shared[key]
        stamp, value = self.records.get(key, (0, None))
        age = now() - stamp
        ttl = self.valid_until(kind, sym, stamp, value) - stamp
        if key in self.records and not self.force and 0 <= age < ttl:
            self.note(kind, age, hit=1, negative=int(not value))
            self.shared[key] = value
            return True, value
        self.note(
            kind, age if stamp else None, miss=1, expired=int(bool(stamp) and not 0 <= age < ttl)
        )
        return False, None

    def one(self, kind, sym, fetch):
        with self.locks[kind, sym]:
            hit, value = self.lookup(kind, sym)
            if hit:
                self.note(kind, avoided=1)
                return value
            start = time.monotonic()
            try:
                value = fetch()
                if kind == "indexes":
                    stamp, old = self.records.get((kind, sym), (0, None))
                    if not value or (old and len(value) < 0.8 * len(old)):
                        self.note(kind, failed=1)
                        if old and 0 <= now() - stamp < 7 * 86400:
                            self.note(kind, fallback=1)
                            return old
                        return []
                if value is None:
                    self.note(kind, failed=1)
                    return None
                if kind == "ratings" and (
                    not isinstance(value, dict)
                    or (value and not isinstance(value.get("summary"), dict))
                ):
                    self.note(kind, failed=1)
                    return None
                if kind == "earnings" and (
                    not isinstance(value, list)
                    or not all(isinstance(r, dict) and "eps" in r for r in value)
                ):
                    self.note(kind, failed=1)
                    return None
                if kind == "ratings":
                    # Persist only public aggregate counts, never broker payloads.
                    summary = value.get("summary") or {}
                    counts = {
                        k: int(summary.get(k) or 0)
                        for k in ("num_buy_ratings", "num_sell_ratings", "num_hold_ratings")
                    }
                    if min(counts.values()) < 0:
                        return None
                    value = {"summary": counts} if sum(counts.values()) else {}
                elif kind == "earnings" and not value:
                    # A blank response must not erase published quarters (actual EPS
                    # is a historical fact): keep serving the stored history and do
                    # not re-stamp, so the next run retries the fetch.
                    _stamp, old = self.records.get((kind, sym), (0, []))
                    if old:
                        self.note(kind, fallback=1)
                        with self.lock:
                            self.shared[kind, sym] = old
                        return old
                elif kind == "earnings":
                    value = [
                        {
                            # robin_stocks nests the report date under "report";
                            # top-level "date" kept as fallback (and matches our
                            # own normalized records).
                            "date": (r.get("report") or {}).get("date") or r.get("date"),
                            "eps": {k: (r["eps"] or {}).get(k) for k in ("estimate", "actual")},
                        }
                        for r in value
                    ]
                    # Merge completed quarters, keeping a published EPS if a later
                    # response temporarily returns a blank for that same date.
                    if all(r["date"] for r in value):
                        merged = {
                            r["date"]: r
                            for r in self.records.get((kind, sym), (0, []))[1]
                            if r.get("date") and (r.get("eps") or {}).get("actual") is not None
                        }
                        for r in value:
                            if r["date"] not in merged or r["eps"]["actual"] is not None:
                                merged[r["date"]] = r
                        value = sorted(merged.values(), key=lambda r: r["date"], reverse=True)
                self.put(kind, sym, value)
                self.note(kind, refreshed=int(bool(value)), negative=int(not value))
                return value
            except Exception:
                self.note(kind, failed=1)
                raise
            finally:
                self.note(kind, seconds=time.monotonic() - start)

    def closes(self, batch, reference, download, threaded):
        from data.price_history import closes

        return closes(self, batch, reference, download, threaded)
