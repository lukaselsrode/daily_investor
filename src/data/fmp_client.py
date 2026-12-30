"""
data/fmp_client.py — Quota-aware, disk-cached Financial Modeling Prep client.

Purpose: survivorship-bias-free price history. FMP's `/stable` API serves daily prices
for DELISTED tickers (acquisitions, some bankruptcies) that yfinance drops entirely —
the missing 34.8% of the universe. This client uses a persistent cache:

  - every successful price pull is written to <cache>/prices/<SYMBOL>.parquet (default
    cache = data/fmp_cache_adj, split+dividend-adjusted; override with FMP_CACHE_DIR)
  - 402-premium / empty / error responses are NEGATIVE-cached in meta/<SYMBOL>.json so a
    dead symbol is never retried (a wasted call) on a later run
  - meta/_quota.json coordinates request spacing and counts attempts. No daily ceiling
    unless the operator explicitly sets a positive FMP_DAILY_CAP.

Endpoints (only the /stable ones validated on the current key):
  /stable/historical-price-eod/full?symbol=&from=&to=   daily EOD bars
  /stable/delisted-companies?page=N                     delisted roster (+ delist dates)

Read paths never hit the network — only `eod_prices(..., allow_fetch=True)` can, and only
within quota. Safe to call from backtests: cache-only by default.
"""

from __future__ import annotations

import datetime
import fcntl
import json
import math
import os
import tempfile
import time
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Event, Lock

import pandas as pd
import requests

from core.logging import get_logger
from core.paths import atomic_write_text

logger = get_logger(__name__)

_BASE = "https://financialmodelingprep.com/stable"
# Canonical store is the split+dividend-ADJUSTED cache. (The old unadjusted data/fmp_cache from the
# first backfill is stale — superseded by this and safe to delete.)
_CACHE_DIR = os.environ.get("FMP_CACHE_DIR", "data/fmp_cache_adj")
_PRICE_DIR = os.path.join(_CACHE_DIR, "prices")
_STMT_DIR = os.path.join(_CACHE_DIR, "statements")
_META_DIR = os.path.join(_CACHE_DIR, "meta")
_QUOTA_PATH = os.path.join(_META_DIR, "_quota.json")

# FMP paid plans are rate-limited rather than lifetime/daily-call limited. Set FMP_DAILY_CAP=0
# (the default) for rate-limit-only behavior; set a positive value such as 240 if you want a
# self-imposed daily safety budget for a free/conservative key.
_DAILY_CAP = int(os.environ.get("FMP_DAILY_CAP", "0"))
_THROTTLE_S = float(os.environ.get("FMP_THROTTLE_S", "0.4"))  # polite spacing between live calls


class FMPQuotaExceeded(RuntimeError):
    """Raised when a live fetch is needed but today's call budget is spent."""


def _ensure_dirs() -> None:
    os.makedirs(_PRICE_DIR, exist_ok=True)
    os.makedirs(_META_DIR, exist_ok=True)


def _today() -> str:
    # Date passed explicitly nowhere reachable here; use UTC date for the rolling counter.
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%d")


def _load_quota() -> dict:
    try:
        with open(_QUOTA_PATH) as fh:
            q = json.load(fh)
    except (OSError, ValueError):
        q = {}
    if q.get("date") != _today():
        q = {"date": _today(), "count": 0}
    return q


def _save_quota(q: dict) -> None:
    _ensure_dirs()
    atomic_write_text(_QUOTA_PATH, json.dumps(q))


def calls_remaining() -> int | None:
    """How many self-budgeted live FMP calls remain today; None means rate-limit-only."""
    if _DAILY_CAP <= 0:
        return None
    return max(0, _DAILY_CAP - _load_quota().get("count", 0))


def _asof_iso(asof: datetime.date | str) -> str:
    """ISO date string for a date or an ISO-prefixed string (shared by the feature modules)."""
    return asof[:10] if isinstance(asof, str) else asof.isoformat()


def _safe(symbol: str) -> str:
    """Filename-safe symbol — odd tickers carry '/', '.', ':' (preferreds, foreign, units)."""
    return symbol.replace("/", "_").replace("\\", "_").replace(":", "_")


def _api_symbol(symbol: str) -> str:
    """FMP's API spells share classes with hyphens (BRK-B, BF-B) where brokers use
    dots (BRK.B). Cache files and meta keep the broker spelling; only the HTTP
    query uses the FMP one. Without this, dot-class tickers were never fetched
    under either spelling and silently vanished from the backtest universe."""
    return symbol.replace(".", "-")


def _meta_path(symbol: str) -> str:
    return os.path.join(_META_DIR, f"{_safe(symbol)}.json")


def _price_path(symbol: str) -> str:
    return os.path.join(_PRICE_DIR, f"{_safe(symbol)}.parquet")


# A new dividend re-bases the whole adjusted series by a fraction of a percent, so
# small overlap drift is normal; a split re-bases it 2x+. 5% separates the two.
_BASIS_TOLERANCE = 0.05


def _basis_break(prior: pd.DataFrame, new: pd.DataFrame) -> bool:
    """True when `new` is on a different adjustment basis than the cached bars.

    Compares closes on the overlapping dates; the median ratio is ~1.0 when both
    are on the same split/dividend basis. Returns False when there is no usable
    overlap (nothing to verify) or on any comparison error (fail-open: the merge
    then behaves exactly as before this guard existed).
    """
    try:
        overlap = prior.index.intersection(new.index)
        if not len(overlap) or "close" not in prior.columns or "close" not in new.columns:
            return False
        old_c = pd.to_numeric(prior.loc[overlap, "close"], errors="coerce")
        new_c = pd.to_numeric(new.loc[overlap, "close"], errors="coerce")
        ratio = (new_c / old_c).replace([float("inf"), -float("inf")], float("nan"))
        if not ratio.notna().any():
            return False
        med = float(ratio.median())
        if abs(med - 1.0) <= _BASIS_TOLERANCE:
            return False
        logger.warning(
            "adjustment basis changed since last fetch (overlap ratio %.4f) — "
            "re-fetching full history to avoid splicing bases",
            med,
        )
        return True
    except Exception:
        return False


def _read_meta(symbol: str) -> dict | None:
    try:
        with open(_meta_path(symbol)) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def mark_old_filing(key: str) -> None:
    """A valid check did not produce a recent public filing. Recheck sooner."""
    meta = _read_meta(key) or {}
    meta["old_filing"] = True
    atomic_write_text(_meta_path(key), json.dumps(meta))


def defer_auto_retry(key: str, until: datetime.date) -> None:
    """Keep successful coverage dates intact; a later successful write clears the delay."""
    meta = _read_meta(key) or {}
    meta["auto_retry_after"] = until.isoformat()
    atomic_write_text(_meta_path(key), json.dumps(meta))


def _write_meta(
    symbol: str,
    status: str,
    note: str = "",
    req_start: str | None = None,
    req_end: str | None = None,
) -> None:
    _ensure_dirs()
    rec = {"status": status, "note": note, "fetched": _today()}
    if req_start is not None:
        rec["req_start"] = req_start
    if req_end is not None:
        # Coverage can only honestly extend to the fetch date. Recording a requested FUTURE
        # end (e.g. the backfill default 2030-01-01) would mark the symbol as covered through
        # 2030 forever, so every later request is served from a permanently-stale cache.
        # Clamp to the fetch date, NOT the last bar — data through "today" was requested and
        # received, and the last bar lags only on weekends/holidays (clamping to it would
        # force a pointless refetch every weekend).
        rec["req_end"] = min(req_end, rec["fetched"])
    atomic_write_text(_meta_path(symbol), json.dumps(rec))


def _cover_end(meta: dict) -> str | None:
    """Honest coverage end for a meta record: req_end capped at the fetch date.

    Older metas recorded the REQUESTED end verbatim, so a backfill to 2030-01-01 marked the
    symbol covered through 2030 forever — every later read hit the frozen cache and `covers()`
    made backfills skip it. Capping at the fetch date heals those poisoned metas at read time
    (no forced re-backfill needed); from the fetch date onward the cache is honestly stale and
    a top-up triggers."""
    fe, fetched = meta.get("req_end"), meta.get("fetched")
    if fe and fetched and fe > fetched:
        return fetched
    return fe


def covers(symbol: str, start: str, end: str) -> bool:
    """True when the cached price range already spans [start, end] — i.e. no fetch is
    needed. Used by backfill to deepen ONLY symbols whose cache doesn't yet reach `start`
    (a plain parquet-exists check would skip a 2021-cached symbol on a 2006 request)."""
    if not os.path.exists(_price_path(symbol)):
        return False
    meta = _read_meta(symbol) or {}
    fs, fe = meta.get("req_start"), _cover_end(meta)
    return bool(fs and fe and fs <= start and fe >= end)


def _api_key() -> str:
    key = os.getenv("FMP_KEY")
    if not key:
        raise RuntimeError("FMP_KEY not set in environment (.env)")
    return key


class FMPNetworkError(RuntimeError):
    """Transient network failure after retries — caller should skip + retry later (NOT cache)."""


_dispatch_lock = Lock()
_window = ContextVar("fmp_window", default=None)


class RequestWindow:
    """Shared by one maintenance batch, not unrelated manual calls."""

    def __init__(self, limit: int | None, deadline: float, cancel: Event | None):
        self.remaining = limit
        self.deadline = deadline
        self.cancel = cancel
        self.stop = Event()

    def check(self, delay: float = 0) -> None:
        if (
            self.stop.is_set()
            or (self.cancel and self.cancel.is_set())
            or time.monotonic() + delay >= self.deadline
        ):
            raise FMPQuotaExceeded("time limit or cancellation")
        if self.remaining is not None and self.remaining <= 0:
            raise FMPQuotaExceeded("call limit")

    @contextmanager
    def bind(self):
        token = _window.set(self)
        try:
            self.check()
            yield
        finally:
            _window.reset(token)


def _reserve_request() -> None:
    """Serialize spacing and quota, not HTTP. A timed-out GET may still cost a call."""
    _ensure_dirs()
    window = _window.get()
    with _dispatch_lock, open(f"{_QUOTA_PATH}.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        q = _load_quota()
        if _DAILY_CAP > 0 and q.get("count", 0) >= _DAILY_CAP:
            raise FMPQuotaExceeded("daily cap")
        delay = min(_THROTTLE_S, _THROTTLE_S - (time.time() - q.get("last_start", 0)))
        if delay > 0:
            if window:
                window.check(delay)
            time.sleep(delay)
        if window:
            window.check()
            if window.remaining is not None:
                window.remaining -= 1
        q.update(count=q.get("count", 0) + 1, last_start=time.time())
        _save_quota(q)


def _get(url: str) -> tuple[int, object]:
    """Reserve every attempt, including transport retries, before sending it."""
    last_exc: Exception | None = None
    for attempt in range(4):
        _reserve_request()
        try:
            resp = requests.get(url, timeout=25)
        except requests.exceptions.RequestException as exc:
            last_exc = exc
            if attempt < 3:
                delay = 1.5 * (attempt + 1)
                window = _window.get()
                if window:
                    window.check(delay)
                    window.stop.wait(delay)
                else:
                    time.sleep(delay)
            continue
        try:
            return resp.status_code, resp.json()
        except ValueError:
            return resp.status_code, resp.text
    # requests errors may include a URL containing the API credential.
    raise FMPNetworkError(f"{url.split('?')[0]}: {type(last_exc).__name__}")


def eod_prices(
    symbol: str,
    start: str,
    end: str,
    allow_fetch: bool = False,
    adjusted: bool = True,
    *,
    refresh: bool = False,
) -> pd.DataFrame | None:
    """Daily EOD prices for `symbol` over [start, end], cache-first.

    Returns a DataFrame indexed by date (columns: open/high/low/close/volume) or None when
    the symbol is unavailable (premium-gated, empty, or not yet cached and allow_fetch=False).
    Never spends a call for a symbol already known-bad (negative cache).

    adjusted=True uses the split+dividend-adjusted endpoint (mandatory for factor backtests).
    adjusted=False uses the raw `/full` endpoint — required for INDICES like ^VIX, which the
    dividend-adjusted endpoint 402s (an index has no dividends to adjust).
    """
    cached = _price_path(symbol)
    meta = _read_meta(symbol)
    # fetch_* = the span we will actually request from FMP (only the MISSING part on a
    # re-run, so a daily top-up pulls a few bars not the whole 5000-bar history).
    # cover_* = the union of every range ever requested, recorded in meta so the deep
    # floor is remembered as persistently covered even though FMP serves a rolling window.
    fetch_start, fetch_end = start, end
    cover_start, cover_end = start, end
    if os.path.exists(cached):
        # Range-aware: the cache is keyed by symbol, so a prior NARROW fetch must NOT satisfy a
        # wider request (that bug truncated pre-probed names like NVDA to a few bars). Trust the
        # cache only when the previously-fetched window covers [start, end]; otherwise re-fetch the
        # missing span. Old meta without req_start/req_end is treated as not-covering -> re-fetch.
        # _cover_end caps future-dated req_end at the fetch date so a stale cache tops up.
        fs, fe = (meta or {}).get("req_start"), _cover_end(meta or {})
        if not refresh and fs and fe and fs <= start and fe >= end:
            df = pd.read_parquet(cached)
            return df.loc[(df.index >= start) & (df.index <= end)]
        if not allow_fetch:
            df = pd.read_parquet(cached)  # best effort with what we have
            return df.loc[(df.index >= start) & (df.index <= end)]
        if fs and fe:
            cover_start, cover_end = min(start, fs), max(end, fe)
            if start >= fs and end > fe:  # only the tail (recent days) is missing
                # Overlap the stored bars by ~3 weeks instead of starting exactly at
                # the old coverage end: the overlap lets the merge below verify that
                # the response is on the SAME adjustment basis as the cache. A split
                # or dividend between fetches re-bases FMP's whole adjusted series,
                # and splicing the new tail onto old-basis bars created fake price
                # jumps (2026-12-29 audit: 1,129 cached symbols seamed, 951 on the
                # first trading day after the 2026-07-03 bulk fetch; worst 80x).
                fetch_start = (
                    datetime.date.fromisoformat(fe) - datetime.timedelta(days=21)
                ).isoformat()
                if fetch_start < fs:
                    fetch_start = fs
            elif end <= fe and start < fs:  # only the head (deeper history) is missing
                fetch_end = fs

    if not refresh and meta and meta.get("status") in ("premium", "empty", "error"):
        return None  # known-bad — do not waste a call

    if not allow_fetch:
        return None

    # SPLIT+DIVIDEND-ADJUSTED prices — mandatory for factor backtests (unadjusted prices turn a
    # 10:1 split into a fake -90% crash, which corrupts momentum on exactly the winners).
    _endpoint = "dividend-adjusted" if adjusted else "full"
    url = f"{_BASE}/historical-price-eod/{_endpoint}?symbol={_api_symbol(symbol)}&from={fetch_start}&to={fetch_end}&apikey={_api_key()}"
    status, payload = _get(url)
    if refresh:
        _check_refresh(status, payload, symbol)
        if not payload and os.path.exists(cached):
            return None
    if status == 402:
        _write_meta(symbol, "premium", "402 paywalled on current plan")
        return None
    if status != 200 or not isinstance(payload, list) or not payload:
        # A failed/empty top-up must NOT discard or negative-cache a symbol whose deep
        # history we already hold — return what we have and leave the cache intact.
        if os.path.exists(cached):
            df = pd.read_parquet(cached)
            return df.loc[(df.index >= start) & (df.index <= end)]
        if status == 429 or status >= 500:
            # Transient (rate-limit burst / server error) — retry on a later run; permanently
            # negative-caching it would punch holes in the universe mid-backfill.
            raise FMPNetworkError(f"{symbol}: transient HTTP {status}")
        _write_meta(symbol, "empty", f"status={status}")
        return None

    df = pd.DataFrame(payload)
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df = df.set_index("date").sort_index()
    if adjusted:
        df = df.rename(
            columns={"adjOpen": "open", "adjHigh": "high", "adjLow": "low", "adjClose": "close"}
        )
    # else: the /full endpoint already returns open/high/low/close/volume.
    keep = [c for c in ("open", "high", "low", "close", "volume") if c in df.columns]
    df = df[keep]
    if refresh:
        # Never replace a good bar with a malformed or out-of-range response.
        if (
            not {"open", "high", "low", "close", "volume"} <= set(df.columns)
            or df.index.hasnans
            or df.index.has_duplicates
            or df.index.max() > end
            or df.index.min() < fetch_start
        ):
            raise ValueError("invalid FMP price response")
        df = df.apply(pd.to_numeric, errors="coerce")
        if (
            df.isna().any().any()
            or df.abs().eq(float("inf")).any().any()
            or df["close"].le(0).any()
            or df["volume"].lt(0).any()
        ):
            raise ValueError("invalid FMP price values")
        if (
            datetime.date.fromisoformat(end) - datetime.date.fromisoformat(df.index.max())
        ).days > 7:
            return None
    # MERGE with the existing cache so the deep history PERSISTS. FMP serves a rolling
    # most-recent ~5000 bars, so a plain overwrite erodes the deep floor on every refresh.
    # Union old+new; new wins on overlapping dates (its dividend adjustments are current).
    # BASIS GUARD: before merging, compare closes on the overlapping dates. Small drift
    # (<5%) is normal — every new dividend re-bases the adjusted series slightly — but a
    # split re-bases it 2x+; concatenating across that break splices two adjustment bases
    # into one series. On a detected break, re-fetch the WHOLE covered range once and
    # OVERWRITE (bars older than FMP's ~5000-bar rolling window are lost, which is the
    # price of a coherent series; backtests read far less history than that).
    if os.path.exists(cached):
        prior = None
        try:
            prior = pd.read_parquet(cached)
        except Exception:
            if refresh:
                raise  # never truncate deep history to just a top-up
        if prior is not None and _basis_break(prior, df):
            # Re-fetch the whole covered range once and OVERWRITE with a single
            # coherent basis. On any failure, keep the cache as it was (coherent,
            # stale) rather than splicing; the next run retries.
            url_full = (
                f"{_BASE}/historical-price-eod/{_endpoint}?symbol={_api_symbol(symbol)}"
                f"&from={cover_start}&to={fetch_end}&apikey={_api_key()}"
            )
            f_status, f_payload = _get(url_full)
            if f_status == 200 and isinstance(f_payload, list) and f_payload:
                full = pd.DataFrame(f_payload)
                full["date"] = pd.to_datetime(full["date"]).dt.strftime("%Y-%m-%d")
                full = full.set_index("date").sort_index()
                if adjusted:
                    full = full.rename(
                        columns={
                            "adjOpen": "open",
                            "adjHigh": "high",
                            "adjLow": "low",
                            "adjClose": "close",
                        }
                    )
                keep_f = [c for c in ("open", "high", "low", "close", "volume") if c in full.columns]
                df, prior = full[keep_f], None  # overwrite: single coherent basis
            else:
                return prior.loc[(prior.index >= start) & (prior.index <= end)]
        if prior is not None:
            df = pd.concat([prior, df])
            df = df[~df.index.duplicated(keep="last")].sort_index()
    _ensure_dirs()
    with tempfile.NamedTemporaryFile(dir=_PRICE_DIR, suffix=".tmp", delete=False) as tmp:
        tmp_name = tmp.name
    try:
        df.to_parquet(tmp_name)
        os.replace(tmp_name, cached)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    _write_meta(symbol, "ok", f"{len(df)} bars", req_start=cover_start, req_end=cover_end)
    return df.loc[(df.index >= start) & (df.index <= end)]


_PERIOD_ENDPOINTS = {"income-statement", "balance-sheet-statement", "cash-flow-statement"}


def _check_refresh(status: int, payload: object, symbol: str) -> None:
    if status != 200:
        raise FMPNetworkError(f"HTTP {status}")
    # A provider-wide error is not a bad symbol. Never persist the message or URL.
    if isinstance(payload, dict) and ("Error Message" in payload or "error" in payload):
        raise FMPNetworkError("provider error")
    # FMP echoes ITS OWN spelling (BRK-B) in each row, never the broker one (BRK.B);
    # comparing against the broker spelling permanently rejected every dot-class
    # refresh (ValueError → 2-day defer, forever) while still burning the API call.
    if not isinstance(payload, list) or any(
        not isinstance(row, dict) or row.get("symbol", symbol) not in (symbol, _api_symbol(symbol))
        for row in payload
    ):
        raise ValueError("invalid FMP response")


def _merge_statement(path: str, kind: str, rows: list[dict]) -> list[dict]:
    """Keep older periods outside the rolling window and separate same-day specials."""
    fields = {
        "income-statement": "netIncome",
        "cash-flow-statement": "operatingCashFlow",
        "balance-sheet-statement": "totalAssets",
    }
    previous = []
    if os.path.exists(path):
        with open(path) as fh:
            previous = json.load(fh)
    known = {r["date"] for r in previous}
    dates = [datetime.date.fromisoformat(row.get("date") or "") for row in rows]
    newest = max(dates)
    accepted = []
    for row, date in zip(rows, dates):
        if kind == "dividends":
            if not math.isfinite(float(row.get("adjDividend", row.get("dividend")))):
                raise ValueError("invalid dividend amount")
        else:
            if row.get("filingDate") is None or row.get(fields[kind]) is None:
                # Preserve an already cached older period rather than losing a
                # valid new quarter to a null field in the rolling history.
                if date < newest and row["date"] in known:
                    continue
                raise ValueError("incomplete statement")
            datetime.date.fromisoformat(row["filingDate"])
            if not math.isfinite(float(row[fields[kind]])):
                raise ValueError("incomplete statement")
        accepted.append(row)
    # Replace overlapping events by date as a group, not by amount (splits).
    replaced = {row["date"] for row in accepted}
    accepted.extend(r for r in previous if r["date"] not in replaced)
    return sorted(accepted, key=lambda r: r["date"], reverse=True)


_signal_locks = [Lock() for _ in range(64)]


def _signal(symbol, kind, path, limit, refresh):
    """On-demand catalysts: expired earnings/consensus must never enter the prompt."""
    from core.progress import observe
    from data import freshness as pc

    key = f"{kind}:{symbol}"
    started = time.monotonic()

    def report(**counts):
        observe(
            "freshness_delta", source="FMP " + kind, seconds=time.monotonic() - started, **counts
        )

    meta = _read_meta(key) or {}
    now = pc.now()
    if meta.get("retry_at", 0) > now:
        report(negative=1, avoided=1)
        return None
    stamp = meta.get("fetched_at", 0)
    age = now - stamp
    prior = []
    try:
        with open(path) as fh:
            prior = json.load(fh)
        if not isinstance(prior, list) or not all(
            isinstance(row, dict) and row.get("symbol", symbol) in (symbol, _api_symbol(symbol))
            for row in prior
        ):
            prior = []
    except (ValueError, OSError):
        pass
    ttl = 3600 if kind == "earnings" and pc.event_window(prior) else pc.HOURS[kind] * 3600
    if prior and meta.get("status") == "ok" and not refresh and not pc.forced() and 0 <= age < ttl:
        report(hit=1, avoided=1)
        return pd.DataFrame(prior)

    def cooldown(seconds):
        _ensure_dirs()
        meta["retry_at"] = now + seconds
        atomic_write_text(_meta_path(key), json.dumps(meta))

    if not os.getenv("FMP_KEY"):
        report(deferred=1)
        return None
    try:
        status, rows = _get(f"{_BASE}/{kind}?symbol={_api_symbol(symbol)}&limit={limit}&apikey={_api_key()}")
        _check_refresh(status, rows, symbol)
        if not rows:
            cooldown(3600)
            report(miss=1, negative=1)
            return None
        if kind == "earnings":
            for row in rows:
                datetime.date.fromisoformat(row.get("date") or "")
                if "epsActual" not in row:
                    raise ValueError("missing actual")
            if not any(r.get("epsActual") is not None for r in rows):
                raise ValueError("no reported EPS")
            prior_actual = {
                r.get("date"): r for r in prior if r.get("date") and r.get("epsActual") is not None
            }
            rows = [
                prior_actual.get(r["date"], r) if r.get("epsActual") is None else r for r in rows
            ]
            dates = {r["date"] for r in rows}
            rows.extend(r for r in prior if r.get("date") and r["date"] not in dates)
            rows.sort(key=lambda r: r["date"], reverse=True)
        else:
            counts = [
                int(rows[0].get(k) or 0) for k in ("strongBuy", "buy", "hold", "sell", "strongSell")
            ]
            if min(counts) < 0 or not sum(counts):
                raise ValueError("no consensus")
        raw = json.dumps(rows, allow_nan=False)
    except FMPQuotaExceeded:
        report(deferred=1)
        return None
    except (FMPNetworkError, ValueError, TypeError, OverflowError) as exc:
        cooldown(86400 if str(exc) == "HTTP 402" else 900)
        report(miss=1, failed=1)
        return None
    os.makedirs(os.path.dirname(path), exist_ok=True)
    atomic_write_text(path, raw)
    _ensure_dirs()
    atomic_write_text(
        _meta_path(key),
        json.dumps(
            dict(
                status="ok",
                fetched=_today(),
                fetched_at=now,
                check_hours=1 if kind == "earnings" and pc.event_window(rows) else pc.HOURS[kind],
            )
        ),
    )
    report(miss=1, expired=int(bool(prior)), refreshed=1)
    return pd.DataFrame(rows)


def statement(
    symbol: str,
    kind: str,
    period: str = "quarter",
    limit: int = 44,
    allow_fetch: bool = False,
    *,
    refresh: bool = False,
) -> pd.DataFrame | None:
    """Cached raw FMP statement for point-in-time fundamentals reconstruction.

    kind ∈ {income-statement, balance-sheet-statement, cash-flow-statement, earnings,
            shares-float, dividends}. Statements carry `filingDate`, so they can be used
            causally (only filings public as-of a backtest date). Cached as JSON per symbol;
            402/empty negative-cached so a bad symbol never re-spends a call.

    Returns a DataFrame (rows = reporting periods, newest first) or None when unavailable.
    """
    sdir = os.path.join(_STMT_DIR, kind)
    path = os.path.join(sdir, f"{_safe(symbol)}.json")
    if allow_fetch and kind in ("earnings", "grades-consensus"):
        with _signal_locks[hash((symbol, kind)) % len(_signal_locks)]:
            return _signal(symbol, kind, path, limit, refresh)
    if os.path.exists(path) and not (refresh and allow_fetch):
        try:
            with open(path) as fh:
                return pd.DataFrame(json.load(fh))
        except (OSError, ValueError):
            pass

    mkey = f"{kind}:{symbol}"
    meta = _read_meta(mkey)
    if not refresh and meta and meta.get("status") in ("premium", "empty", "error"):
        return None
    if not allow_fetch:
        return None

    if kind in _PERIOD_ENDPOINTS:
        url = f"{_BASE}/{kind}?symbol={_api_symbol(symbol)}&period={period}&limit={limit}&apikey={_api_key()}"
    else:
        url = f"{_BASE}/{kind}?symbol={_api_symbol(symbol)}&limit={limit}&apikey={_api_key()}"
    status, payload = _get(url)
    if refresh:
        _check_refresh(status, payload, symbol)
        if payload:
            payload = _merge_statement(path, kind, payload)
        elif os.path.exists(path):
            return None
    if status == 402:
        _write_meta(mkey, "premium", "402 paywalled on current plan")
        return None
    if status == 429 or status >= 500:
        # Transient (rate-limit burst / server error) — retry on a later run, never negative-cache.
        raise FMPNetworkError(f"{mkey}: transient HTTP {status}")
    if status != 200 or not isinstance(payload, list) or not payload:
        _write_meta(mkey, "empty", f"status={status}")
        return None

    os.makedirs(sdir, exist_ok=True)
    atomic_write_text(path, json.dumps(payload, allow_nan=False))
    _write_meta(mkey, "ok", f"{len(payload)} periods")
    return pd.DataFrame(payload)


_PROFILE_DIR = os.path.join(_CACHE_DIR, "profiles")


def company_profile(symbol: str, allow_fetch: bool = False) -> dict | None:
    """Cached FMP company profile (carries `sector`, `industry`, `companyName`, …).

    Used as a SECOND classification source to cross-validate Robinhood's sector/industry.
    Cached as JSON per symbol; 402/empty negative-cached so a bad symbol never re-spends a
    call. Returns the profile dict or None when unavailable.
    """
    path = os.path.join(_PROFILE_DIR, f"{_safe(symbol)}.json")
    if os.path.exists(path):
        try:
            with open(path) as fh:
                return json.load(fh)
        except (OSError, ValueError):
            pass

    mkey = f"profile:{symbol}"
    meta = _read_meta(mkey)
    if meta and meta.get("status") in ("premium", "empty", "error"):
        return None
    if not allow_fetch:
        return None

    url = f"{_BASE}/profile?symbol={_api_symbol(symbol)}&apikey={_api_key()}"
    status, payload = _get(url)
    if status == 402:
        _write_meta(mkey, "premium", "402 paywalled on current plan")
        return None
    if status == 429 or status >= 500:
        raise FMPNetworkError(f"{mkey}: transient HTTP {status}")
    # /profile returns a single-element list; normalize to the dict.
    record = payload[0] if isinstance(payload, list) and payload else None
    if status != 200 or not isinstance(record, dict):
        _write_meta(mkey, "empty", f"status={status}")
        return None

    os.makedirs(_PROFILE_DIR, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(record, fh)
    _write_meta(mkey, "ok", "company profile")
    return record


def delisted_companies(max_pages: int = 50, allow_fetch: bool = False) -> pd.DataFrame:
    """The delisted-company roster (symbol, exchange, ipoDate, delistedDate), cache-first.

    Cached as a single parquet so the whole roster costs <= max_pages calls ONCE, then free.
    """
    roster = os.path.join(_CACHE_DIR, "delisted_roster.parquet")
    if os.path.exists(roster):
        return pd.read_parquet(roster)
    if not allow_fetch:
        return pd.DataFrame()
    rows: list[dict] = []
    for page in range(max_pages):
        status, payload = _get(f"{_BASE}/delisted-companies?page={page}&apikey={_api_key()}")
        if status != 200 or not isinstance(payload, list) or not payload:
            break
        rows.extend(payload)
    df = pd.DataFrame(rows)
    if not df.empty:
        _ensure_dirs()
        df.to_parquet(roster)
    return df
