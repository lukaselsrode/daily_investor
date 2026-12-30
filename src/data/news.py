"""
data/news.py — News and Reddit sentiment fetching.

get_news_df() and get_news_for_tickers_by_symbol() are the canonical
pipeline functions (moved from source_data._get_news and sentiments.py).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import sys
import threading
import time
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any

import pandas as pd
import robin_stocks.robinhood as rb
import yfinance as yf

from core.utils import run_async
from data.cache import read_data_as_pd, read_recent_data_as_pd, store_data_as_csv

logger = logging.getLogger(__name__)

# yfinance logs at ERROR level for rate-limited/empty tickers but returns [] safely.
# Silence to reduce log noise.
logging.getLogger("yfinance").addFilter(
    type(
        "_NoNewsFilter",
        (logging.Filter,),
        {"filter": staticmethod(lambda r: "faulty response" not in r.getMessage())},
    )()
)

# ---------------------------------------------------------------------------
# News — shared helpers
# ---------------------------------------------------------------------------


def _robinhood_news(ticker: str, max_articles: int) -> list[dict] | None:
    """Fetch news from Robinhood. Returns None if not logged in or on any error —
    distinct from [], which means the source ANSWERED and has no articles.

    Captures the structured ``related_instruments`` field (instrument UUIDs of other
    securities the article links) and resolves it to ``related_symbols`` via the
    cached data-layer resolver — the source for the co-mention graph.
    """
    try:
        from .instrument_resolver import resolve_symbols

        items = rb.get_news(ticker) or []
        result = []
        for item in items[:max_articles]:
            rel_ids = item.get("related_instruments") or []
            rel_map = resolve_symbols(rel_ids) if rel_ids else {}
            related = sorted({s for s in rel_map.values() if s and s != ticker})
            # `source` may be a plain string (e.g. "MarketWatch") or a dict.
            src = item.get("source")
            publisher = (
                src.get("name", "Robinhood") if isinstance(src, dict) else (src or "Robinhood")
            )
            result.append(
                {
                    "title": item.get("title", ""),
                    "publisher": publisher,
                    "link": item.get("url", ""),
                    # `summary` is PRESENT BUT EMPTY in the payload (100% of the 6,083
                    # articles in the 2026-12-17 scrape), so .get("summary", default)
                    # never reached preview_text. Titles are stored whole — nothing
                    # here truncates them.
                    "summary": item.get("summary") or item.get("preview_text") or "",
                    "pub_date": item.get("published_at", ""),
                    "formatted_date": item.get("published_at", ""),
                    "api_source": "robinhood",
                    "related_symbols": related,
                    # How many instruments the payload links to this article (may
                    # include the subject itself): 0–1 = a company article, dozens =
                    # a sector roundup filed under every ticker it mentions.
                    "n_related_tickers": len(rel_ids),
                }
            )
        return result
    except Exception:
        return None


def _parse_yfinance_item(item: dict) -> dict | None:
    content = item.get("content") or {}
    if not content:
        return None
    # A missing/unparseable publish date stays EMPTY. It used to be filled with "now",
    # which made an undated article look brand new to the sentiment prompt's age filter.
    pub_date = content.get("pubDate") or ""
    try:
        formatted_date = datetime.strptime(pub_date, "%Y-%m-%dT%H:%M:%SZ").strftime("%m-%d-%Y")
    except Exception:
        formatted_date = ""
    return {
        "title": content.get("title", "No title"),
        "publisher": (content.get("provider") or {}).get("displayName", "Unknown"),
        "link": (content.get("canonicalUrl") or {}).get("url", ""),
        "summary": content.get("summary", ""),
        "pub_date": pub_date,
        "formatted_date": formatted_date,
        "related_symbols": [],  # yfinance payload carries no structured related tickers
    }


def _parse_robinhood_item(item: dict) -> dict:
    return {
        "title": item.get("title", "No title"),
        "publisher": item.get("publisher", "Robinhood"),
        "link": item.get("link", ""),
        "summary": item.get("summary", ""),
        "pub_date": item.get("pub_date", ""),
        "formatted_date": item.get("formatted_date", ""),
        "related_symbols": item.get("related_symbols", []),
        "n_related_tickers": item.get("n_related_tickers", len(item.get("related_symbols", []))),
    }


def _stamp_fetched(articles: list[dict]) -> list[dict]:
    """Record WHEN each article was fetched. The stamp travels with the article through
    the per-ticker cache, so a carried-over item still says how old the fetch is; the
    article's own publish date (pub_date / formatted_date) is never touched."""
    fetched_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for a in articles:
        a.setdefault("fetched_at", fetched_at)
    return articles


# ---------------------------------------------------------------------------
# Source health: yfinance circuit breaker
# ---------------------------------------------------------------------------

# Consecutive yfinance exceptions before the source is treated as down for the run.
YF_BREAKER_THRESHOLD = 8
# While the breaker is open, one ticker in this many still probes yfinance so a
# recovered source is picked up again mid-run (a failed probe costs one fast call).
YF_PROBE_EVERY = 250


class _SourceBreaker:
    """Thread-safe consecutive-failure breaker for the primary (yfinance) source.

    2026-10 → 2026-12 run logs: Yahoo's news endpoint failed for EVERY ticker, and the
    old per-ticker retry ladder slept ~7.25 s on each of ~4,800 tickers before reaching
    Robinhood — 88% of a 3.6-hour news stage was sleep on a dead source. A source that
    has failed ``threshold`` times in a row is skipped (bar a periodic probe) instead.
    """

    def __init__(self, threshold: int = YF_BREAKER_THRESHOLD, probe_every: int = YF_PROBE_EVERY):
        self.threshold = threshold
        self.probe_every = probe_every
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._fails = 0
            self._skipped = 0

    @property
    def is_open(self) -> bool:
        return self._fails >= self.threshold

    def allow(self) -> bool:
        """True if this ticker should try the primary source."""
        with self._lock:
            if self._fails < self.threshold:
                return True
            self._skipped += 1
            if self._skipped >= self.probe_every:
                self._skipped = 0
                return True
            return False

    def record(self, ok: bool) -> None:
        with self._lock:
            if ok:
                self._fails = 0
                self._skipped = 0
            else:
                self._fails += 1


_YF_BREAKER = _SourceBreaker()


# ---------------------------------------------------------------------------
# Cancellation (get_news_df may run on a background thread)
# ---------------------------------------------------------------------------


class NewsFetchCancelled(BaseException):
    """The scrape was cancelled. A BaseException on purpose: KeyboardInterrupt only
    ever reaches the main thread, so this is how an interrupt is relayed to a scrape
    running on a worker thread — and no ``except Exception`` can swallow it."""


_CANCEL = threading.Event()
_JOB_CANCEL: ContextVar[threading.Event] = ContextVar("news_job_cancel", default=_CANCEL)


def _check_cancelled() -> None:
    if _JOB_CANCEL.get().is_set():
        raise NewsFetchCancelled


def cancel_news_fetch() -> None:
    """Ask a running (or about-to-run) get_news_df to stop. Thread-safe.

    Queued tickers are dropped at once and the (at most NEWS_CONCURRENCY) in-flight
    requests are allowed to return; get_news_df then raises NewsFetchCancelled without
    writing anything, so the previous scrape and the fetch-state stay intact. The flag
    is cleared when that get_news_df call exits.
    """
    _CANCEL.set()


def _yfinance_news(ticker: str, max_articles: int) -> list[dict]:
    """One yfinance news request. Raises on transport/parse failure; [] means "no news"."""
    items = (yf.Ticker(ticker).news or [])[:max_articles]
    parsed = [_parse_yfinance_item(i) for i in items]
    return [p for p in parsed if p is not None]


def _fetch_news_with_retry(
    ticker: str, max_articles: int, max_retries: int = 2
) -> list[dict] | None:
    """Fetch news for one ticker: yfinance first, Robinhood when yfinance has nothing.

    * An EMPTY yfinance answer is an answer, not an error — it is never sleep-retried
      (the old ladder slept ~7 s on every ticker that simply has no news) and it now
      falls through to Robinhood like a failure does.
    * A rate-limit error backs off once (3–7 s) and retries, while the breaker is closed.
    * Any other exception goes straight to Robinhood: no sleep.
    * Each source is asked at most once per ticker (yfinance twice only after a
      rate-limit backoff); Robinhood is never re-asked for the same ticker.
    * Returns None when NEITHER source answered (both errored/unavailable) — distinct
      from [], which means at least one source answered "no articles". The merge keeps
      the previous articles and leaves the symbol unstamped so the next run retries.
    """
    _check_cancelled()
    yf_answered = False
    if _YF_BREAKER.allow():
        for attempt in range(max_retries):
            try:
                articles = _yfinance_news(ticker, max_articles)
            except Exception as e:
                _YF_BREAKER.record(False)
                msg = str(e).lower()
                is_rate_limit = "rate limit" in msg or "too many requests" in msg
                if is_rate_limit and attempt < max_retries - 1 and not _YF_BREAKER.is_open:
                    # Interruptible backoff: returns early if the scrape is cancelled.
                    if not _JOB_CANCEL.get().wait(random.uniform(3, 7)):
                        continue
                break
            _YF_BREAKER.record(True)
            yf_answered = True
            if articles:
                return _stamp_fetched(articles)
            break

    rb_news = _robinhood_news(ticker, max_articles)
    if rb_news is None:
        if yf_answered:
            return []  # yfinance answered "no articles"; Robinhood merely failed
        logger.debug("Both news sources FAILED for %s (not 'no news')", ticker)
        return None
    if not rb_news:
        logger.debug("No news available for %s from either API", ticker)
    return _stamp_fetched([_parse_robinhood_item(i) for i in rb_news])


# ---------------------------------------------------------------------------
# Async news fetching
# ---------------------------------------------------------------------------

# Concurrent news fetches. With the retry sleeps gone this is ~4 requests/s against
# Robinhood — the same rate the Universe stage (321 catalog pages in ~75 s) has run at
# on every logged refresh without a throttle. Raising it is NOT log-validated.
# Override per-run with NEWS_CONCURRENCY=N (e.g. a cautious 2 after a 429 storm).
MAX_NEWS_CONCURRENT = 3

# Reuse an existing same-symbol news scrape if it is younger than this many hours,
# rather than re-running the fetch. Headlines move slowly intraday.
NEWS_MAX_AGE_HOURS = 8.0

# --- Tiering -----------------------------------------------------------------
# The only TRADING consumer of news is the sentiment gate, which reads the rows of
# held names (sell review) and of buy candidates (portfolio.manager._build_stocks_data).
# Everything else in the frame feeds the research-only co-mention graph. So:
#   priority tier — held ∪ names at/above the lowest entry-ladder rung ∪ the top
#                   NEWS_PRIORITY_TOP_N by value_metric: fetched fresh on EVERY scrape;
#   tail tier     — the rest of the liquid universe: re-fetched only when its last
#                   fetch is older than NEWS_TAIL_TTL_HOURS, otherwise carried over.
# 72 h: Robinhood's feed only spans ~6 days (max article age 6.0–6.2 d in every
# 2026-11/12 scrape), so a 3-day rotation still samples each tail name twice per
# feed window. The weekly full run is unaffected (everything is >72 h old by then).
NEWS_TAIL_TTL_HOURS = 72.0
NEWS_PRIORITY_TOP_N = 500
# Articles kept by the degraded-scrape guard are dropped once their last good fetch
# is older than this (one feed window): stale news must not pose as current forever.
NEWS_STALE_MAX_HOURS = 168.0
# Degraded-scrape guard: a scrape whose hit rate (symbols with >=1 article) falls
# below this fraction of what the previous scrape had for the SAME symbols is treated
# as a source outage. Healthy week-over-week ratios in the 2026-11/12 scrapes were
# 0.82–1.22; the 2026-10 outage scrapes were 0.00–0.01.
NEWS_DEGRADED_RATIO = 0.5
NEWS_GUARD_MIN_SAMPLE = 50

_FETCH_STATE_FILE = "news_fetch_state.json"  # .json on purpose: read_data_as_pd("news") globs *.csv


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _tail_ttl_hours() -> float:
    """Per-run override: NEWS_TAIL_TTL_HOURS=0 re-fetches the whole liquid universe."""
    return max(0.0, _env_float("NEWS_TAIL_TTL_HOURS", NEWS_TAIL_TTL_HOURS))


def _news_concurrency() -> int:
    """Return the bounded per-run news concurrency override."""
    try:
        requested = int(os.environ.get("NEWS_CONCURRENCY", MAX_NEWS_CONCURRENT))
    except (TypeError, ValueError):
        return MAX_NEWS_CONCURRENT
    return max(1, min(requested, 16))


async def _fetch_all_news_async(
    tickers: list[str], max_articles: int
) -> dict[str, list | None]:
    from core.progress import track

    _YF_BREAKER.reset()
    semaphore = asyncio.Semaphore(_news_concurrency())
    total = len(tickers)
    with_news = 0

    # A live bar with an ETA is the difference between "working" and "hung".
    with track(total, "News", "tickers") as _bar:

        async def _one(ticker: str) -> tuple[str, list | None]:
            nonlocal with_news
            async with semaphore:
                _check_cancelled()
                await asyncio.sleep(random.uniform(0.1, 0.4))
                articles = await asyncio.to_thread(_fetch_news_with_retry, ticker, max_articles)
                if articles:
                    with_news += 1
                _bar.advance(note=f"{ticker} · {with_news:,} with articles")
                return ticker, articles

        # NewsFetchCancelled (a BaseException) from any ticker propagates out of the
        # gather; asyncio.run() then cancels the queued tasks and closes the loop.
        results = await asyncio.gather(*[_one(t) for t in tickers])
    if _YF_BREAKER.is_open:
        logger.warning(
            "yfinance news was unavailable (%d+ consecutive failures) — served from Robinhood.",
            _YF_BREAKER.threshold,
        )
    return dict(results)


def get_news_for_tickers_by_symbol(
    tickers: list[str],
    max_articles: int = 3,
) -> dict[str, list[dict[str, Any]]]:
    """Fetch news for all tickers concurrently. Returns {symbol: [article, ...]}.

    Safe off the main thread: run_async() starts (and closes) a private event loop on
    the calling thread via asyncio.run — no main-thread loop or signal handler is used.
    """
    logger.info("Fetching news for %d tickers (%d concurrent)", len(tickers), _news_concurrency())
    return run_async(_fetch_all_news_async(tickers, max_articles))


# ---------------------------------------------------------------------------
# Per-ticker fetch state (when was each symbol last fetched?)
# ---------------------------------------------------------------------------


def _data_dir() -> str:
    # Resolved through data.cache at call time so tests' DATA_DIRECTORY redirect applies.
    from data import cache as _cache

    return _cache.DATA_DIRECTORY


def _latest_scrape_time() -> float | None:
    """Epoch seconds of the newest news_YYYY_MM_DD_HH_MM.csv (from its filename)."""
    try:
        names = sorted(
            f for f in os.listdir(_data_dir()) if f.startswith("news_") and f.endswith(".csv")
        )
    except OSError:
        return None
    if not names:
        return None
    try:
        return datetime.strptime(
            names[-1][len("news_") : -len(".csv")], "%Y_%m_%d_%H_%M"
        ).timestamp()
    except ValueError:
        return None


def _load_fetch_state(prev_articles: dict[str, list[dict]]) -> dict[str, float]:
    """{symbol: epoch of its last good fetch}.

    With no state file yet (first run after this shipped) it is seeded from the newest
    scrape's filename timestamp — but only for symbols that scrape has articles for, so
    a previously-empty symbol is re-fetched rather than trusted.
    """
    path = os.path.join(_data_dir(), _FETCH_STATE_FILE)
    try:
        with open(path) as fh:
            raw = json.load(fh).get("fetched_at", {})
        return {str(k): float(v) for k, v in raw.items()}
    except FileNotFoundError:
        pass
    except Exception as exc:
        logger.warning("news fetch-state unreadable (%s) — treating every ticker as stale", exc)
        return {}
    scraped_at = _latest_scrape_time()
    if scraped_at is None:
        return {}
    return {sym: scraped_at for sym, arts in prev_articles.items() if arts}


def _save_fetch_state(state: dict[str, float]) -> None:
    from core.paths import atomic_write_text

    try:
        atomic_write_text(
            os.path.join(_data_dir(), _FETCH_STATE_FILE),
            json.dumps({"version": 1, "fetched_at": state}, sort_keys=True),
        )
    except Exception as exc:
        logger.warning("news fetch-state not saved: %s", exc)


_BASE_SOURCES = (None, "", "robinhood", "yfinance")


def _is_base_article(article: dict) -> bool:
    return article.get("api_source") in _BASE_SOURCES


def _base_articles_by_symbol(
    df: pd.DataFrame | None, include_social: bool = False
) -> dict[str, list[dict]]:
    """{symbol: news articles} from a stored news frame, WITHOUT the Reddit/X items
    merged in by social enrichment (those are re-fetched and re-merged every scrape;
    carrying them over would duplicate them) unless ``include_social``."""
    out: dict[str, list[dict]] = {}
    if df is None or df.empty or not {"symbol", "news"} <= set(df.columns):
        return out
    for sym, raw in zip(df["symbol"], df["news"]):
        try:
            arts = json.loads(raw) if isinstance(raw, str) else []
        except Exception:
            arts = []
        out[str(sym)] = [
            a for a in arts if isinstance(a, dict) and (include_social or _is_base_article(a))
        ]
    return out


# ---------------------------------------------------------------------------
# Tier selection
# ---------------------------------------------------------------------------


def _entry_floor() -> float | None:
    """Lowest value_metric a buy candidate can have: the bottom rung of the entry ladder."""
    try:
        from util import CANDIDATE_SELECTION_PARAMS, METRIC_THRESHOLD

        override = CANDIDATE_SELECTION_PARAMS.get("entry_threshold_override")
        rungs = [float(override) if override is not None else float(METRIC_THRESHOLD)]
        rungs += [float(t) for t in CANDIDATE_SELECTION_PARAMS.get("fallback_thresholds", [])]
        return min(rungs)
    except Exception as exc:
        logger.debug("entry floor unavailable (%s) — priority tier uses top-N only", exc)
        return None


def _held_symbols() -> set[str]:
    """Held names from the newest holdings CSV (written earlier in the same refresh)."""
    try:
        df = read_data_as_pd("holdings")
    except Exception:
        return set()
    if df is None or df.empty or "symbol" not in df.columns:
        return set()
    return {s for s in df["symbol"].tolist() if isinstance(s, str) and s}


def _priority_tickers(rb_data: pd.DataFrame | None, held: set[str]) -> set[str]:
    """Tickers whose news the sentiment gate can actually read this run.

    held (sell review) ∪ every scored name at/above the lowest entry-ladder rung ∪ the
    top NEWS_PRIORITY_TOP_N by value_metric (margin for score drift between this scrape
    and the trade). Scores come from the robinhood_data block written by the Scoring
    stage of the same refresh.
    """
    priority = set(held)
    if rb_data is None or rb_data.empty or not {"symbol", "value_metric"} <= set(rb_data.columns):
        return priority
    scores = pd.to_numeric(rb_data["value_metric"], errors="coerce")
    scored = rb_data.loc[scores.notna(), "symbol"].astype(str)
    scores = scores[scores.notna()]
    floor = _entry_floor()
    if floor is not None:
        priority |= set(scored[scores >= floor])
    priority |= set(scored.loc[scores.nlargest(NEWS_PRIORITY_TOP_N).index])
    return priority


def _plan_news_fetch(
    fetchable: list[str],
    priority: set[str],
    state: dict[str, float],
    prev_articles: dict[str, list[dict]],
    now: float,
    tail_ttl_hours: float,
) -> tuple[list[str], list[str]]:
    """Split ``fetchable`` into (to_fetch, reuse).

    to_fetch lists the priority tier FIRST (an interrupted or throttled scrape still
    has the names the sentiment gate reads), then every tail ticker that has never been
    fetched, is missing from the previous scrape, or is older than the TTL. ``reuse``
    is the tail whose cached articles are still inside the TTL.
    """
    first: list[str] = []
    stale: list[str] = []
    reuse: list[str] = []
    ttl_s = tail_ttl_hours * 3600.0
    for sym in dict.fromkeys(fetchable):
        if sym in priority:
            first.append(sym)
        elif sym in prev_articles and sym in state and 0 <= (now - state[sym]) < ttl_s:
            reuse.append(sym)
        else:
            stale.append(sym)
    return first + stale, reuse


def _is_degraded_fetch(fetched: dict[str, list], prev_articles: dict[str, list[dict]]) -> bool:
    """True when this fetch found news for far fewer symbols than the previous scrape
    had for the same symbols — the signature of a source outage or a silent throttle
    (both sources swallow errors into [])."""
    if len(fetched) < NEWS_GUARD_MIN_SAMPLE:
        return False
    prev_hits = sum(1 for s in fetched if prev_articles.get(s))
    if prev_hits < NEWS_GUARD_MIN_SAMPLE:
        return False
    hits = sum(1 for arts in fetched.values() if arts)
    return hits < NEWS_DEGRADED_RATIO * prev_hits


# ---------------------------------------------------------------------------
# Pipeline function
# ---------------------------------------------------------------------------


def _enrich_news_with_social(news_df: pd.DataFrame) -> pd.DataFrame:
    """ALWAYS merge normalized Reddit/X social items into the news frame (same
    ["symbol","news"] schema) so the active-sleeve sentiment substrate carries social
    provenance.

    Best-effort and fail-closed: any error (or missing network) returns the frame unchanged,
    so social enrichment can never break the news pipeline. Operators can opt out by setting
    social_news.disable_social_news_enrichment: true."""
    try:
        from util import SOCIAL_NEWS_PARAMS

        if SOCIAL_NEWS_PARAMS.get("disable_social_news_enrichment", False):
            logger.info("social news enrichment disabled (disable_social_news_enrichment).")
            return news_df
        from data.social_sentiment import enrich_news_with_social

        merged = enrich_news_with_social(news_df=news_df)
        logger.info("News enriched with social items (Reddit/X provenance).")
        return merged
    except Exception as exc:
        logger.warning("social news enrichment skipped: %s", exc)
        return news_df


# A usable scrape has articles for at least this share of its symbols. Every full
# scrape since the universe settled (2026-06-11 → 2026-12-17, 56 files) sits at
# 0.415–0.598 bar two partial failures (0.087, 0.334); the four 2026-10 outage scrapes
# sit at 0.003–0.004 (22–28 symbols of ~6,960, all of it social chatter) and USED to
# pass the old "any symbol has an article" test.
NEWS_MIN_ARTICLE_SHARE = 0.15
# --skip-fetch-news reuses a scrape of any age. Warn past this: the weekly full scrape
# plus a day of slack, which is also beyond the ~6-day span of the feed itself.
NEWS_SKIP_FETCH_WARN_HOURS = 192.0


def _article_share(df: pd.DataFrame | None) -> float:
    """Share of the frame's symbols that carry at least one article."""
    if df is None or df.empty or "news" not in df.columns:
        return 0.0
    return float((df["news"].astype(str).str.len() > 2).mean())


def _is_valid_news_scrape(df: pd.DataFrame | None) -> bool:
    """A reusable scrape has articles for >= NEWS_MIN_ARTICLE_SHARE of its symbols.

    Guards against reusing a botched run that wrote a (nearly) all-empty news frame —
    a rate-limited or logged-out fetch, with only a few social items in it."""
    return _article_share(df) >= NEWS_MIN_ARTICLE_SHARE


def _skip_fetch_news() -> bool:
    """True when the operator passed --skip-fetch-news.

    Honored via either the env var set by the `daily-investor` CLI or a raw
    sys.argv scan (mirrors how --skip-data is read by the legacy main.py entry),
    so both invocation paths work."""
    if os.environ.get("SKIP_FETCH_NEWS", "").strip() in ("1", "true", "True"):
        return True
    return "--skip-fetch-news" in sys.argv


def _merge_fetched(
    fetched: dict[str, list | None],
    prev_articles: dict[str, list[dict]],
    state: dict[str, float],
    now: float,
) -> dict[str, list]:
    """Fold a fetch into {symbol: articles}, stamping ``state`` for every good fetch.

    Degraded-scrape guard: a fetch that came back (nearly) empty where the last scrape
    had news must not replace it — the 2026-10 outage overwrote ~3,800 symbols of news
    with "[]" four weeks running. In a degraded fetch, symbols that came back empty
    keep their last good articles (while inside one feed window) and are NOT stamped,
    so the next scrape retries them.
    """
    degraded = _is_degraded_fetch(fetched, prev_articles)
    stale_cutoff = now - NEWS_STALE_MAX_HOURS * 3600.0
    out: dict[str, list] = {}
    kept = 0
    failed = 0
    for sym, articles in fetched.items():
        if articles is None:
            # Both sources FAILED for this symbol (distinct from both answering
            # "no articles"): keep the last good articles while inside the feed
            # window and do NOT stamp, so the next scrape retries it. Previously
            # this was indistinguishable from "no news" and got stamped fresh.
            failed += 1
            out[sym] = (
                prev_articles[sym]
                if prev_articles.get(sym) and state.get(sym, 0.0) >= stale_cutoff
                else []
            )
            continue
        if degraded and not articles:
            if prev_articles.get(sym) and state.get(sym, 0.0) >= stale_cutoff:
                out[sym] = prev_articles[sym]
                kept += 1
            else:
                out[sym] = []
            continue
        out[sym] = articles
        state[sym] = now
    if failed:
        logger.warning(
            "News fetch FAILED for %d/%d tickers (both sources errored) — kept prior "
            "articles where fresh enough; they retry next run.",
            failed,
            len(fetched),
        )
    if degraded:
        from core.progress import note as _note

        msg = (
            f"News scrape DEGRADED: {sum(1 for a in fetched.values() if a):,}/{len(fetched):,} "
            "tickers returned articles (previous scrape had "
            f"{sum(1 for s in fetched if prev_articles.get(s)):,}) — kept the last good "
            f"articles for {kept:,} tickers; they will be re-fetched next run."
        )
        logger.warning(msg)
        _note(msg)
    return out


def _liquid_symbols(scored: pd.DataFrame | None) -> list[str] | None:
    """Symbols passing the news volume filter, or None when volumes are unavailable."""
    if scored is None or scored.empty or not {"symbol", "volume"} <= set(scored.columns):
        return None
    return scored[scored["volume"] >= 50_000]["symbol"].tolist()


def top_up_priority_news(
    scored: pd.DataFrame | None,
    held: set[str] | None = None,
    max_age_hours: float = NEWS_MAX_AGE_HOURS,
) -> pd.DataFrame | None:
    """Fetch fresh news for priority-tier tickers the last scrape did not refresh.

    For callers that run get_news_df() CONCURRENTLY with scoring: that scrape can only
    rank the priority tier on the PREVIOUS refresh's scores. Call this afterwards with
    the freshly scored frame (``symbol``, ``volume``, ``value_metric``): any held name
    or buy-candidate-range name whose news is older than ``max_age_hours`` is fetched
    now (typically a handful of tickers), and the news CSV is re-written. Returns the
    current news frame; a no-op under --skip-fetch-news or with no stored scrape.
    """
    news_df = read_data_as_pd("news")
    if _skip_fetch_news() or not _is_valid_news_scrape(news_df):
        return news_df
    held = set(held) if held is not None else _held_symbols()
    eligible = set(_liquid_symbols(scored) or []) | held
    rows = _base_articles_by_symbol(news_df, include_social=True)
    prev_articles = {s: [a for a in arts if _is_base_article(a)] for s, arts in rows.items()}
    state = _load_fetch_state(prev_articles)
    now = time.time()
    cutoff = now - max_age_hours * 3600.0
    due = sorted(
        s
        for s in _priority_tickers(scored, held) & eligible
        if s not in rows or state.get(s, 0.0) < cutoff
    )
    if not due:
        return news_df
    logger.info("News top-up: %d priority tickers not fresh in the last scrape", len(due))
    try:
        fetched = get_news_for_tickers_by_symbol(due, max_articles=3)
    finally:
        _CANCEL.clear()
    for sym, articles in _merge_fetched(fetched, prev_articles, state, now).items():
        rows[sym] = articles + [a for a in rows.get(sym, []) if not _is_base_article(a)]
    store_data_as_csv(
        "news",
        ["symbol", "news"],
        pd.DataFrame([{"symbol": s, "news": json.dumps(a)} for s, a in rows.items()]),
    )
    _save_fetch_state({s: ts for s, ts in state.items() if s in rows})
    return read_data_as_pd("news")


def get_news_df(
    tickers: list[str], force_refresh: bool, *, cancel: threading.Event | None = None
) -> pd.DataFrame | None:
    """News frame ["symbol", "news"] for the universe (see the tiering notes above).

    Thread-safe to run off the main thread, concurrently with fundamentals / price
    history: it owns its event loop, touches no state shared with data.fundamentals
    (no multitasking pool, no module cache of theirs), and stops on
    cancel_news_fetch() by raising NewsFetchCancelled before anything is written.
    """
    if not force_refresh:
        return read_data_as_pd("news")
    token = _JOB_CANCEL.set(cancel if cancel is not None else _CANCEL)
    try:
        _check_cancelled()
        return _refresh_news_df(tickers)
    finally:
        _JOB_CANCEL.reset(token)
        if cancel is None:
            _CANCEL.clear()


def _refresh_news_df(tickers: list[str]) -> pd.DataFrame | None:
    from core.progress import note as _note
    from core.progress import observe
    from core.progress import stage as _stage

    _stage("News", f"{len(tickers):,} tickers in the universe")

    # --skip-fetch-news: reuse the most-recent cached scrape regardless of age and
    # skip the fetch entirely, even on a fresh-data run. Falls through to a normal
    # fetch only if no valid cached scrape exists (nothing to reuse).
    from data.freshness import current, forced

    session = current()
    if _skip_fetch_news():
        cached = read_data_as_pd("news")
        if _is_valid_news_scrape(cached):
            scraped_at = _latest_scrape_time()
            age_h = (time.time() - scraped_at) / 3600.0 if scraped_at is not None else None
            if session:
                session.note("News", age_h * 3600 if age_h is not None else None, hit=len(cached))
            age_txt = f"{age_h:.1f}h old" if age_h is not None else "age unknown"
            logger.info(
                "--skip-fetch-news: reusing latest cached news (%d symbols, %s).",
                len(cached),
                age_txt,
            )
            if age_h is None or age_h > NEWS_SKIP_FETCH_WARN_HOURS:
                msg = (
                    f"--skip-fetch-news: cached news is {age_txt} "
                    f"(> {NEWS_SKIP_FETCH_WARN_HOURS:g}h) — the sentiment gate is reading "
                    "stale headlines; run once without --skip-fetch-news."
                )
                logger.warning(msg)
                _note(msg)
            observe(
                "health",
                source="News",
                mode="cached",
                status="degraded"
                if age_h is None or age_h > NEWS_SKIP_FETCH_WARN_HOURS
                else "cached",
                detail=f"{age_txt} · {_article_share(cached):.1%} with articles",
            )
            return cached
        logger.warning(
            "--skip-fetch-news set but no valid cached news exists "
            "(%.1f%% of symbols have articles, need %.0f%%); fetching.",
            100 * _article_share(cached),
            100 * NEWS_MIN_ARTICLE_SHARE,
        )

    # News changes little intraday, so if a valid scrape exists within the freshness
    # window, reuse it instead of refetching. Set NEWS_FORCE_REFETCH=1 to override
    # (e.g. to pick up breaking headlines) — it also bypasses the per-ticker tail TTL.
    force_refetch = forced() or os.environ.get("NEWS_FORCE_REFETCH", "").strip() in (
        "1",
        "true",
        "True",
    )
    if not force_refetch:
        cached = read_recent_data_as_pd("news", NEWS_MAX_AGE_HOURS)
        if _is_valid_news_scrape(cached):
            print(
                f"News: reusing recent cached scrape ({len(cached)} symbols, "
                f"<{NEWS_MAX_AGE_HOURS:g}h old) — skipping fetch. "
                "Set NEWS_FORCE_REFETCH=1 to force."
            )
            if session:
                session.note("News", hit=len(cached))
                for ts in _load_fetch_state({}).values():
                    session.note("News", time.time() - ts)
            logger.info("Reusing recent news scrape (%d symbols).", len(cached))
            observe(
                "health",
                source="News",
                mode="cached",
                status="cached",
                detail=f"{len(cached):,} symbols · {_article_share(cached):.1%} with articles",
            )
            return cached

    held = _held_symbols()
    # NOTE: when this runs concurrently with scoring, this is the PREVIOUS refresh's
    # robinhood_data (volumes + scores one refresh old); top_up_priority_news() closes
    # the gap once the fresh scores exist.
    rb_data = read_data_as_pd("robinhood_data")
    liquid = _liquid_symbols(rb_data)
    universe = set(tickers)
    if liquid is not None:
        liquid = [symbol for symbol in liquid if symbol in universe]
        print(f"News filter: {len(tickers)} total → {len(liquid)} liquid tickers")
    else:
        liquid = tickers
    # Held names are always fetchable: the sell review reads their news whatever
    # their volume.
    fetchable = liquid + sorted((held & universe) - set(liquid))

    prev_articles = _base_articles_by_symbol(read_data_as_pd("news"))
    state = _load_fetch_state(prev_articles)
    now = time.time()
    to_fetch, reuse = _plan_news_fetch(
        fetchable,
        _priority_tickers(rb_data, held),
        state,
        prev_articles,
        now,
        0.0 if force_refetch else _tail_ttl_hours(),
    )
    if session:
        to_fetch.sort(key=session.priority)
    if reuse:
        _note(
            f"News: fetching {len(to_fetch):,} tickers (priority tier + stale tail); "
            f"reusing {len(reuse):,} tail tickers fetched <{_tail_ttl_hours():g}h ago"
        )

    started = time.monotonic()
    fetched = get_news_for_tickers_by_symbol(to_fetch, max_articles=3) if to_fetch else {}
    if session:
        session.record_news({s: rows for s, rows in fetched.items() if rows})
        session.note(
            "News",
            hit=len(reuse),
            miss=len(to_fetch),
            refreshed=len(fetched),
            seconds=time.monotonic() - started,
        )
        for sym in reuse:
            if state.get(sym):
                session.note("News", now - state[sym])
    news_by_symbol = _merge_fetched(fetched, prev_articles, state, now)
    for sym in reuse:
        news_by_symbol[sym] = prev_articles[sym]

    for t in tickers:
        news_by_symbol.setdefault(t, [])

    news_df = pd.DataFrame(
        [{"symbol": sym, "news": json.dumps(articles)} for sym, articles in news_by_symbol.items()]
    )
    news_df = _enrich_news_with_social(news_df)
    valid = _is_valid_news_scrape(news_df)
    observe(
        "health",
        source="News",
        mode="incremental" if reuse else "full",
        status="healthy" if valid else "degraded",
        detail=f"{len(to_fetch):,} requested · {len(reuse):,} reused · {_article_share(news_df):.1%} with articles",
    )
    if not valid:
        # Nothing better exists to keep (the per-ticker guard above already carried
        # over every article still inside the feed window) — but say so loudly; the
        # reuse paths will refuse this file.
        logger.error(
            "News scrape has articles for only %.1f%% of %d symbols (floor %.0f%%) — "
            "stored, but it will not be reused as a valid scrape.",
            100 * _article_share(news_df),
            len(news_df),
            100 * NEWS_MIN_ARTICLE_SHARE,
        )
    _check_cancelled()
    store_data_as_csv("news", ["symbol", "news"], news_df)
    _save_fetch_state({s: ts for s, ts in state.items() if s in news_by_symbol})
    return read_data_as_pd("news")
