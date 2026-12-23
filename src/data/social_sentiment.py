"""Read-only Reddit/X collection, ticker evidence, and news enrichment.

Fetchers use official APIs or public Reddit JSON/RSS, cache results, and fail closed.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from collections import Counter
from datetime import datetime, timezone
from xml.etree import ElementTree as ET

import pandas as pd
import requests

from core.paths import DATA_DIR

logger = logging.getLogger(__name__)

_UA = "daily-investor-research/1.0 (social-sentiment analysis; non-commercial)"
_CACHE_DIR = DATA_DIR / "social_cache"
_REDDIT_URL = "https://www.reddit.com/r/{sub}/{listing}.json"
_REDDIT_RSS_URL = "https://www.reddit.com/r/{sub}/.rss"
_REDDIT_TOKEN_URL = "https://www.reddit.com/api/v1/access_token"
_REDDIT_OAUTH_URL = "https://oauth.reddit.com/r/{sub}/{listing}"
_REDDIT_COMMENTS_JSON_URL = "https://www.reddit.com/comments/{id}.json"
_REDDIT_OAUTH_COMMENTS_URL = "https://oauth.reddit.com/comments/{id}"
_REDDIT_MORECHILDREN_URL = "https://www.reddit.com/api/morechildren.json"
_REDDIT_OAUTH_MORECHILDREN_URL = "https://oauth.reddit.com/api/morechildren"
_X_RECENT_URL = "https://api.twitter.com/2/tweets/search/recent"

# Supported social sources:
#   • Reddit posts via the official app-only OAuth API (preferred) → public listing JSON →
#     Atom/RSS feed. No browser/HTML scraping (brittle + ToS risk; Chrome is unreliable here).
#   • Reddit *comments* for the top posts (people analyze comment threads, not just titles) —
#     bounded + cached + opt-in via reddit_comments_enrich. /comments/{id} (OAuth or public JSON).
#   • X/Twitter via the official recent-search API, only when X_BEARER_TOKEN is set (.env).
#   • Mention counts / bullish ratios / hype-momentum are derived transparently in score_social()
#     for single-stock research; news enrichment intentionally gets raw items only.
# TODO (not yet wired, no scraping required): multiple subreddits (r/options, r/stocks, r/Daytrading),
#   StockTwits message-stream API, and post/comment export volume — all fit the same fail-closed,
#   cached, official-API/RSS pattern; add as additional `sources` entries when needed.

# Uppercase tokens that look like tickers but aren't (extend as needed). Sentiment words
# (PUT/CALL/BUY/SELL/...) are excluded as TICKERS here but still counted as lowercase
# sentiment terms in the lexicons below — the two passes are independent.
_STOPWORDS = frozenset(
    {
        "I",
        "A",
        "AN",
        "THE",
        "DD",
        "YOLO",
        "FD",
        "FDS",
        "CEO",
        "CFO",
        "IPO",
        "ETF",
        "ATH",
        "EOD",
        "EOW",
        "WSB",
        "IMO",
        "IMHO",
        "TLDR",
        "US",
        "USA",
        "IT",
        "BE",
        "TO",
        "OR",
        "AND",
        "FOR",
        "ON",
        "IN",
        "OF",
        "IS",
        "AT",
        "BY",
        "UP",
        "SO",
        "NO",
        "GO",
        "DO",
        "AM",
        "PM",
        "ER",
        "OG",
        "GG",
        "LOL",
        "LMAO",
        "PUT",
        "PUTS",
        "CALL",
        "CALLS",
        "BUY",
        "SELL",
        "HOLD",
        "MOON",
        "BULL",
        "BEAR",
        "RH",
        "API",
        "CPI",
        "FED",
        "GDP",
        "EPS",
        "PE",
        "ROI",
        "WSJ",
        "CNBC",
        "SEC",
        "IRS",
        "OK",
        "TA",
        "HODL",
        "RIP",
        "ELI",
        "EV",
        "AI",
        "OP",
        "IV",
        "OTM",
        "ITM",
        "YOY",
        "QOQ",
        "EOY",
        # 'V' in trading chatter is the V-shaped-recovery / 'V bounce' pattern, NOT Visa — exclude it so
        # "we get a V here" doesn't surface as a Visa mention (the bare-letter false positive the user hit):
        "V",
        # Options-flow jargon that looks like a ticker but isn't (kept out of mention ranking):
        "FOMC",
        "OPEX",
        "GEX",
        "OI",
        "ALERT",
        "WHALE",
        "PR",
        "DTE",
        "ODTE",
        "SPX",
        "VIX",
        # TA-indicator abbreviations — in market chatter these mean the indicator, not the (minor) ticker:
        "RSI",
        "MACD",
        "EMA",
        "SMA",
    }
)
_BULL = (
    "call",
    "calls",
    "moon",
    "mooning",
    "moonshot",
    "rocket",
    "buy",
    "long",
    "bull",
    "bullish",
    "pump",
    "squeeze",
    "breakout",
    "rip",
    "ripping",
    "tendies",
    "printing",
    "diamond hands",
    "hold the line",
    "send it",
    "🚀",
    "💎",
)
_BEAR = (
    "put",
    "puts",
    "short",
    "sell",
    "bear",
    "bearish",
    "crash",
    "dump",
    "drill",
    "tank",
    "tanking",
    "tanked",
    "collapse",
    "puke",
    "cooked",
    "toast",
    "rug",
    "rugged",
    "rug pull",
    "bagholder",
    "bagholders",
    "bagholding",
    "exit liquidity",
    "dead cat",
    "capitulation",
    "guh",
)


# ---------------------------------------------------------------------------
# Tiny TTL JSON cache (so repeated runs / tests don't hammer the network)
# ---------------------------------------------------------------------------


def _cache_path(key: str):
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return _CACHE_DIR / f"{re.sub(r'[^A-Za-z0-9_]', '_', key)}.json"


def _read_cache(key: str, ttl_s: float):
    p = _cache_path(key)
    if p.exists() and (time.time() - p.stat().st_mtime) < ttl_s:
        try:
            return json.loads(p.read_text())
        except Exception:
            return None
    return None


def _write_cache(key: str, data) -> None:
    try:
        _cache_path(key).write_text(json.dumps(data))
    except Exception as exc:
        logger.debug("social cache write failed: %s", exc)


# ---------------------------------------------------------------------------
# Fetchers — fail closed (empty + status), never raise to the caller
# ---------------------------------------------------------------------------


def _parse_reddit_rss(text: str, limit: int) -> list[dict]:
    """Parse Reddit's public Atom feed as a fallback when listing JSON is blocked.

    Reddit frequently returns 403 for anonymous ``/hot.json`` requests from servers, while
    the subreddit Atom feed remains publicly accessible. The feed gives title/link/date but
    not score/comment counts, so engagement fields are neutral 0. This keeps the social
    report live without credentialed Reddit API setup and without scraping HTML.
    """
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return []
    ns = {"a": "http://www.w3.org/2005/Atom"}
    posts: list[dict] = []
    for entry in root.findall("a:entry", ns)[:limit]:
        title = (entry.findtext("a:title", default="", namespaces=ns) or "").strip()
        summary = (
            entry.findtext("a:content", default="", namespaces=ns)
            or entry.findtext("a:summary", default="", namespaces=ns)
            or ""
        )
        link_el = entry.find("a:link", ns)
        href = link_el.get("href", "") if link_el is not None else ""
        updated = entry.findtext("a:updated", default="", namespaces=ns) or ""
        ts = _parse_x_ts(updated)
        author = entry.findtext("a:author/a:name", default="", namespaces=ns) or None
        posts.append(
            {
                "title": title,
                "selftext": re.sub(r"<[^>]+>", " ", summary).strip(),
                "score": 0,
                "num_comments": 0,
                "permalink": href,
                "created_utc": ts,
                "author": author,
                "api_source": "reddit_rss",
            }
        )
    return posts


def _reddit_user_agent() -> str:
    """Reddit asks for a descriptive, unique UA. Honor REDDIT_USER_AGENT if the operator set one."""
    return os.environ.get("REDDIT_USER_AGENT") or _UA


def _parse_reddit_children(children: list, api_source: str) -> list[dict]:
    """Parse a Reddit listing `data.children` array (same shape for public JSON and OAuth) into
    the post dicts the rest of the module consumes."""
    posts: list[dict] = []
    for c in children:
        d = c.get("data", {}) if isinstance(c, dict) else {}
        posts.append(
            {
                "id": d.get("id", "") or "",  # base36 post id — needed for /comments/{id}.json
                "title": d.get("title", "") or "",
                "selftext": d.get("selftext", "") or "",
                "score": int(d.get("score", 0) or 0),
                "num_comments": int(d.get("num_comments", 0) or 0),
                "permalink": "https://www.reddit.com" + (d.get("permalink", "") or ""),
                "created_utc": float(d.get("created_utc", 0) or 0),
                "author": d.get("author"),
                "api_source": api_source,
            }
        )
    return posts


def _fetch_reddit_oauth(subreddit: str, listing: str, limit: int) -> list[dict] | None:
    """Official Reddit app-only OAuth (``client_credentials``) listing fetch.

    Preferred over anonymous endpoints when REDDIT_CLIENT_ID + REDDIT_CLIENT_SECRET are set:
    it is ToS-clean, stable, and not rate-limited/403'd like anonymous server requests. Returns
    parsed posts on success, or ``None`` when creds are absent OR the call fails — the caller
    then falls back to public JSON, then Atom/RSS. No browser/HTML scraping is ever used.
    """
    cid = os.environ.get("REDDIT_CLIENT_ID")
    secret = os.environ.get("REDDIT_CLIENT_SECRET")
    if not cid or not secret:
        logger.debug("reddit OAuth: REDDIT_CLIENT_ID/SECRET not set — using public endpoints")
        return None
    ua = _reddit_user_agent()
    try:
        tok = requests.post(
            _REDDIT_TOKEN_URL,
            auth=(cid, secret),
            data={"grant_type": "client_credentials"},
            headers={"User-Agent": ua},
            timeout=15,
        )
        tok.raise_for_status()
        access = (tok.json() or {}).get("access_token")
        if not access:
            logger.warning("reddit OAuth: token response carried no access_token; falling back")
            return None
        r = requests.get(
            _REDDIT_OAUTH_URL.format(sub=subreddit, listing=listing),
            headers={"Authorization": f"bearer {access}", "User-Agent": ua},
            params={"limit": limit},
            timeout=15,
        )
        r.raise_for_status()
        children = (r.json() or {}).get("data", {}).get("children", [])
        posts = _parse_reddit_children(children, api_source="reddit_oauth")
        logger.info("reddit OAuth fetch ok: %d posts from r/%s/%s", len(posts), subreddit, listing)
        return posts
    except Exception as exc:
        logger.warning("reddit OAuth fetch failed (%s); falling back to public endpoints", exc)
        return None


def fetch_reddit_posts(
    subreddit: str = "wallstreetbets",
    listing: str = "hot",
    limit: int = 50,
    ttl_s: float = 900,
    allow_fetch: bool = True,
) -> list[dict]:
    """Fetch a subreddit listing, cache-backed, in preference order (each fails closed to the
    next): (1) official OAuth app-only API when REDDIT_CLIENT_ID/SECRET are set, (2) public
    listing JSON, (3) public Atom/RSS feed. Returns a list of
    {title, selftext, score, num_comments, permalink, created_utc, author, api_source}; [] on
    total failure. No Selenium / HTML scraping."""
    key = f"reddit_{subreddit}_{listing}_{limit}"
    cached = _read_cache(key, ttl_s)
    if cached is not None:
        return cached
    if not allow_fetch:
        return []
    # 1) Official OAuth (preferred). None => creds absent or call failed → fall through.
    oauth_posts = _fetch_reddit_oauth(subreddit, listing, limit)
    if oauth_posts is not None:
        _write_cache(key, oauth_posts)
        return oauth_posts
    # 2) Public listing JSON.
    url = _REDDIT_URL.format(sub=subreddit, listing=listing)
    try:
        r = requests.get(
            url, headers={"User-Agent": _reddit_user_agent()}, params={"limit": limit}, timeout=15
        )
        r.raise_for_status()
        children = (r.json() or {}).get("data", {}).get("children", [])
    except Exception as exc:
        logger.warning("reddit JSON fetch failed (%s): %s; trying Atom feed", url, exc)
        # 3) Public Atom/RSS feed.
        try:
            rss = requests.get(
                _REDDIT_RSS_URL.format(sub=subreddit),
                headers={"User-Agent": _reddit_user_agent()},
                params={"limit": limit},
                timeout=15,
            )
            rss.raise_for_status()
            posts = _parse_reddit_rss(rss.text, limit)
            _write_cache(key, posts)
            return posts
        except Exception as rss_exc:
            logger.warning("reddit RSS fetch failed (%s): %s", subreddit, rss_exc)
            return []
    posts = _parse_reddit_children(children, api_source="reddit_json")
    _write_cache(key, posts)
    return posts


def _reddit_oauth_token() -> str | None:
    """Mint an app-only OAuth bearer token (``client_credentials``) when REDDIT_CLIENT_ID +
    REDDIT_CLIENT_SECRET are set; ``None`` otherwise / on failure. Used by the comments fetcher
    (the listing fetcher mints its own inline). No browser/HTML scraping."""
    cid = os.environ.get("REDDIT_CLIENT_ID")
    secret = os.environ.get("REDDIT_CLIENT_SECRET")
    if not cid or not secret:
        return None
    try:
        tok = requests.post(
            _REDDIT_TOKEN_URL,
            auth=(cid, secret),
            data={"grant_type": "client_credentials"},
            headers={"User-Agent": _reddit_user_agent()},
            timeout=15,
        )
        tok.raise_for_status()
        return (tok.json() or {}).get("access_token") or None
    except Exception as exc:
        logger.warning("reddit OAuth token fetch failed (%s)", exc)
        return None


def _comment_dict(d: dict) -> dict | None:
    """One top-level comment's fields, or None for an empty body. Captures the vote signals
    upvote-scoring needs — ``score`` (net karma ups−downs), ``score_hidden`` (Reddit's initial
    vote-fuzzing window), ``controversiality`` (0/1, near-tied votes) — plus ``created_utc`` for
    recency weighting (newer comments weigh more)."""
    body = (d.get("body") or "").strip()
    if not body:
        return None
    return {
        "body": body[:500],
        "score": int(d.get("score", 0) or 0),
        "score_hidden": bool(d.get("score_hidden", False)),
        "controversiality": int(d.get("controversiality", 0) or 0),
        "created_utc": float(d.get("created_utc", 0.0) or 0.0),
        "author": d.get("author"),
    }


def _parse_reddit_comment_listing(payload, limit: int) -> tuple[list[dict], list[str]]:
    """Parse Reddit's ``/comments/{id}`` JSON ([post_listing, comments_listing]) into
    (top-level comment dicts, remaining 'more'-child ids). The 'more' ids let the caller page the
    rest of a big thread (_expand_more_comments); deeper-reply nodes are skipped."""
    try:
        children = payload[1]["data"]["children"]
    except Exception:
        return [], []
    out: list[dict] = []
    more_ids: list[str] = []
    for c in children:
        if not isinstance(c, dict):
            continue
        if c.get("kind") == "more":
            more_ids.extend((c.get("data", {}) or {}).get("children", []) or [])
            continue
        if c.get("kind") != "t1":
            continue
        cd = _comment_dict(c.get("data", {}) or {})
        if cd and len(out) < limit:
            out.append(cd)
    return out, more_ids


def _reddit_comment_auth(bearer_token: str | None) -> tuple[bool, dict]:
    """(use_oauth, headers) for the comment endpoints, honoring the auth order app OAuth → explicit
    caller bearer → anonymous public. Headers may carry the token but are NEVER logged."""
    ua = _reddit_user_agent()
    token = _reddit_oauth_token()
    if token:  # (A) app-only OAuth
        return True, {"Authorization": f"bearer {token}", "User-Agent": ua}
    if bearer_token:  # (B) explicit caller-supplied bearer (never logged)
        return True, {"Authorization": f"Bearer {bearer_token}", "User-Agent": ua}
    return False, {"User-Agent": ua}  # (C) anonymous public JSON


def _expand_more_comments(
    post_id: str,
    out: list[dict],
    more_ids: list[str],
    limit: int,
    use_oauth: bool,
    headers: dict,
    max_pages: int = 120,
) -> list[dict]:
    """Follow Reddit's ``more``-children links (the morechildren API, 100 ids/request) to pull the
    WHOLE thread's top-level comments — so the caller never manages pagination. Bounded by ``limit``
    and ``max_pages`` (a runaway safety net) and FAIL-CLOSED: any error stops paging and keeps what
    was already collected. Extends and returns ``out`` (<= ``limit``)."""
    url = _REDDIT_OAUTH_MORECHILDREN_URL if use_oauth else _REDDIT_MORECHILDREN_URL
    ids = list(more_ids)
    pages = 0
    while ids and len(out) < limit and pages < max_pages:
        batch, ids = ids[:100], ids[100:]
        pages += 1
        try:
            r = requests.get(
                url,
                headers=headers,
                params={
                    "api_type": "json",
                    "link_id": f"t3_{post_id}",
                    "children": ",".join(batch),
                    "sort": "new",
                    "raw_json": 1,
                },
                timeout=15,
            )
            r.raise_for_status()
            things = (((r.json() or {}).get("json") or {}).get("data") or {}).get("things") or []
        except Exception as exc:
            logger.warning(
                "reddit morechildren fetch failed for %s (%s)", post_id, exc
            )  # never logs token
            break  # fail-closed: keep the comments already collected
        for c in things:
            if not isinstance(c, dict):
                continue
            if c.get("kind") == "more":
                ids.extend((c.get("data", {}) or {}).get("children", []) or [])
            elif c.get("kind") == "t1" and len(out) < limit:
                cd = _comment_dict(c.get("data", {}) or {})
                if cd:
                    out.append(cd)
    if ids and len(out) >= limit:
        logger.info(
            "reddit comments for %s capped at %d (%d more unfetched)", post_id, limit, len(ids)
        )
    return out[:limit]


def fetch_reddit_comments(
    post_id: str,
    limit: int = 5,
    ttl_s: float = 900,
    allow_fetch: bool = True,
    bearer_token: str | None = None,
) -> list[dict]:
    """Top-level comments for a post, cache-backed and fail-closed. AUTO-PAGINATES Reddit's
    'more comments' links so it returns the WHOLE thread's top-level comments up to ``limit`` (the
    caller never manages paging). Auth order: (A) app-only OAuth when REDDIT_CLIENT_ID/SECRET are
    set; (B) an explicit, caller-supplied ``bearer_token`` (read-only, ephemeral — passed as an
    ARGUMENT, never read from cookies/.env, never logged); (C) anonymous public JSON. Returns
    ``[{body, score, score_hidden, controversiality, created_utc, author}]`` (<= ``limit``). The
    token is used ONLY as an ``Authorization`` header against oauth.reddit.com and is never cached,
    returned, or logged."""
    if not post_id:
        return []
    key = f"reddit_comments_{post_id}_{limit}"
    cached = _read_cache(key, ttl_s)
    if cached is not None:
        return cached
    if not allow_fetch:
        return []
    use_oauth, headers = _reddit_comment_auth(bearer_token)
    base = _REDDIT_OAUTH_COMMENTS_URL if use_oauth else _REDDIT_COMMENTS_JSON_URL
    # Reddit caps a single comments listing near ~500; request that, then page the rest via 'more'.
    params = {"limit": min(limit, 500), "depth": 1, "sort": "new", "raw_json": 1}
    try:
        r = requests.get(base.format(id=post_id), headers=headers, params=params, timeout=15)
        r.raise_for_status()
        out, more_ids = _parse_reddit_comment_listing(r.json() or [], limit)
        out = _expand_more_comments(post_id, out, more_ids, limit, use_oauth, headers)
        _write_cache(key, out)
        return out
    except Exception as exc:
        logger.warning("reddit comments fetch failed for %s (%s)", post_id, exc)  # never logs token
        return []


def _fold_comments_into_posts(
    posts: list[dict], top_posts: int, per_post: int, allow_fetch: bool
) -> list[dict]:
    """Bounded comments enrichment: for the top `top_posts` posts by score, fetch up to
    `per_post` top comments and append their text to that post's selftext, so the active-sleeve
    LLM (and ticker extraction) sees the crowd discussion, not just the title. Returns copies;
    fail-closed (a failed fetch just leaves the post unchanged)."""
    enriched = [dict(q) for q in posts]
    ranked = sorted(range(len(enriched)), key=lambda i: -int(enriched[i].get("score", 0) or 0))
    for i in ranked[: max(0, top_posts)]:
        pid = enriched[i].get("id")
        if not pid:
            continue
        comments = fetch_reddit_comments(pid, limit=per_post, allow_fetch=allow_fetch)
        if comments:
            joined = " | ".join(c["body"] for c in comments)
            base = (enriched[i].get("selftext", "") or "").strip()
            enriched[i]["selftext"] = f"{base} Top comments: {joined}".strip()
            enriched[i]["comments_sampled"] = len(comments)
    return enriched


def fetch_x_mentions(query: str, limit: int = 50, ttl_s: float = 900) -> tuple[list[dict], str]:
    """X/Twitter recent search — ONLY via the official API when X_BEARER_TOKEN is set; otherwise
    SKIP cleanly (no ToS-bypassing scraping). Returns (posts, status)."""
    token = os.environ.get("X_BEARER_TOKEN")
    if not token:
        return [], "skipped: X_BEARER_TOKEN not set"
    key = f"x_{query}_{limit}"
    cached = _read_cache(key, ttl_s)
    if cached is not None:
        return cached, "cache"
    try:
        r = requests.get(
            _X_RECENT_URL,
            headers={"Authorization": f"Bearer {token}", "User-Agent": _UA},
            params={
                "query": query,
                "max_results": min(max(limit, 10), 100),
                "tweet.fields": "public_metrics,created_at",
            },
            timeout=15,
        )
        r.raise_for_status()
        data = (r.json() or {}).get("data", []) or []
    except Exception as exc:
        logger.warning("X fetch failed: %s", exc)
        return [], f"error: {exc}"
    posts = [
        {
            "text": t.get("text", "") or "",
            "created_at": t.get("created_at", ""),
            "id": t.get("id", ""),
        }
        for t in data
    ]
    _write_cache(key, posts)
    return posts, "ok"


# ---------------------------------------------------------------------------
# Extraction + transparent scoring
# ---------------------------------------------------------------------------

# A ticker is either a cashtag ($spy, ANY case → normalized) or a BARE all-caps token (SPY). A
# plain lowercase word ("spy", "put") is intentionally NOT a ticker — it needs the $ or all-caps.
_TICKER_RE = re.compile(r"\$([A-Za-z]{1,5})\b|\b([A-Z]{1,5})\b")


def _iter_symbols(text: str):
    """Yield normalized (uppercase) ticker symbols from `text`: lowercase cashtags are recognized
    and normalized; plain lowercase words are not."""
    for m in _TICKER_RE.finditer(text or ""):
        sym = (m.group(1) or m.group(2) or "").upper()
        if sym:
            yield sym


def extract_ticker_mentions(texts, allowed: set[str] | None = None) -> Counter:
    """Count $ticker / TICKER tokens (cashtags case-insensitive, normalized to uppercase), dropping
    stopwords. If `allowed` is given, restrict to it. Plain lowercase words are not tickers."""
    cnt: Counter = Counter()
    for t in texts:
        for sym in _iter_symbols(t):
            if sym in _STOPWORDS:
                continue
            if allowed is not None and sym not in allowed:
                continue
            cnt[sym] += 1
    return cnt


def engagement_weight(score) -> float:
    """Bounded community-endorsement weight for one doc, from its net Reddit score (ups − downs):
    ``1 + log10(1 + max(score, 0))``. A score of 0 (X posts, brand-new comments) weighs 1.0; +9 → 2.0;
    +99 → 3.0; a viral +5000 → ~4.7. The log damping lets a strongly-upvoted comment lift a ticker's
    rank without one heavily upvoted post swamping ordinary ones. Negative scores are clamped at zero."""
    return 1.0 + math.log10(1.0 + max(float(score or 0), 0.0))


_RECENCY_HALF_LIFE_S = 7200.0  # A social item loses half its weight every two hours.


def _recency_weight(
    ts, ref_ts, half_life_s: float = _RECENCY_HALF_LIFE_S, floor: float = 0.1
) -> float:
    """Recency multiplier in (floor, 1]: 1.0 for the newest doc, halving every ``half_life_s`` of age
    measured against the most-recent item (``ref_ts``). A floor retains some weight for older
    items; missing/zero timestamps or no reference time give a neutral weight of 1.0."""
    if not ts or not ref_ts or ts >= ref_ts:
        return 1.0
    return max(floor, 0.5 ** ((ref_ts - ts) / half_life_s))


def _doc_weight(score, ts, ref_ts) -> float:
    """Combined per-doc weight = community endorsement (upvotes) × recency (newer = heavier)."""
    return engagement_weight(score) * _recency_weight(ts, ref_ts)


def score_social(mentions: Counter, documents: list[dict]) -> dict:
    """RAW-CHATTER ranking heuristic (coarse keyword tally) — per-ticker transparent scores from
    `documents` (each {text, ts, weight}), where ``weight`` is the doc's net Reddit score:
      hype      = share of total mentions (0..1)               [raw mention share — honest count]
      sentiment = (bull-bear)/(bull+bear) over docs mentioning the ticker (-1..1), with each doc's
                  bull/bear keyword hits weighted by _doc_weight (upvotes × recency) so upvoted AND
                  recent comments drive the lean while ignored or stale ones barely register
      momentum  = share of the ticker's mention-docs newer than the median doc timestamp (0..1)
    bull/bear are reported as RAW keyword counts (display honesty); only `sentiment` is weighted.

    These are descriptive research metrics, not trade signals.
    """
    total = sum(mentions.values()) or 1
    ts_all = sorted(d.get("ts", 0.0) for d in documents)
    median_ts = ts_all[len(ts_all) // 2] if ts_all else 0.0
    ref_ts = ts_all[-1] if ts_all else 0.0  # newest doc — recency anchor for _doc_weight
    out: dict = {}
    for tk, n in mentions.items():
        tkl = tk.lower()
        pat = re.compile(rf"\$?\b{re.escape(tkl)}\b", re.IGNORECASE)
        bull = bear = recent = hits = 0  # raw keyword / doc counts (display)
        bull_w = bear_w = 0.0  # upvote × recency-weighted keyword strength (drives sentiment)
        for d in documents:
            txt = d.get("text", "") or ""
            if not pat.search(txt):
                continue
            hits += 1
            low = txt.lower()
            w = _doc_weight(d.get("weight", 0), d.get("ts", 0.0), ref_ts)
            nb = sum(low.count(x) for x in _BULL)
            nk = sum(low.count(x) for x in _BEAR)
            bull += nb
            bear += nk
            bull_w += w * nb
            bear_w += w * nk
            if d.get("ts", 0.0) >= median_ts:
                recent += 1
        denom_w = (bull_w + bear_w) or 1.0
        out[tk] = {
            "mentions": int(n),
            "hype": round(n / total, 4),
            "bull": int(bull),
            "bear": int(bear),
            "sentiment": round((bull_w - bear_w) / denom_w, 3),
            "momentum": round(recent / hits, 3) if hits else 0.0,
        }
    return out


# ---------------------------------------------------------------------------
# Transparent spam / quality filtering (NO ML model, no network). X recent-search in
# particular returns promo/scam noise — Telegram/VIP/100X signal pumps, crypto promo, and
# class-action/legal blasts that inflate mention counts. These are inspectable substring/regex checks.
# ---------------------------------------------------------------------------

# High-precision promo/scam/off-topic substrings (matched case-insensitively).
_SPAM_TERMS = (
    "telegram",
    "t.me/",
    "vip",
    "100x",
    "1000x",
    "free signal",
    "join my",
    "join our",
    "join the",
    "whatsapp",
    "dm me",
    "dm for",
    "dm us",
    "discord",
    "discord.gg",
    "giveaway",
    "guaranteed",
    "link in bio",
    "copy my trade",
    "signals group",
    "premium group",
    "alerts group",
    "cash app",
    "cashapp",
    "venmo",
    "promo code",
    # paid-signal / alert-bot promo (passes other gates because it names $SPY + options context)
    "real-time options flow",
    "real time options flow",
    "options flow alert",
    "try free",
    "free trial",
    "sign up",
    "subscribe",
    "members only",
    "join free",
    # class-action / legal blast spam (frequent on $TICKER searches)
    "class action",
    "law firm",
    "rosen law",
    "shareholder rights",
    "securities fraud",
    "investors who purchased",
    "investigation on behalf",
)
# Alert-bot "Conviction 3/5"-style scoring badges (promo signal), matched case-insensitively.
_SPAM_RE = re.compile(r"\bconviction\s*\d\s*/\s*5\b", re.IGNORECASE)
# Crypto/off-topic terms: only spam when the doc is NOT also about index options (below).
_CRYPTO_TERMS = (
    "bitcoin",
    "btc",
    "ethereum",
    "crypto",
    "altcoin",
    "dogecoin",
    " doge",
    "solana",
    "$sol",
    "xrp",
    "forex",
    "memecoin",
    "shitcoin",
    "xauusd",
)
# Options / market context used to distinguish mixed market discussion from crypto spam.
_OPTIONS_CONTEXT_RE = re.compile(
    r"\b(0dte|odte|calls?|puts?|options?|strikes?|expir\w+|contracts?|theta|gamma|delta|"
    r"premium|scalp\w*|intraday|day[\s-]?trade\w*|swing|hedg\w*|spx|spreads?|fomc|cpi|opex|"
    r"implied\s+vol\w*)\b",
    re.IGNORECASE,
)
_CASHTAG_RE = re.compile(r"\$[A-Za-z]{1,5}\b")
_MAX_CASHTAGS = 6  # shotgun ticker-spam: a tweet tagging many tickers is not focused signal
_MAX_MENTIONS = 4  # shotgun @account-spam


def _has_options_context(text: str) -> bool:
    """True for options, trading, or market-catalyst terms; bare tickers do not count."""
    return bool(_OPTIONS_CONTEXT_RE.search(text or ""))


def _is_spam(text: str) -> bool:
    """Transparent promo/scam/off-topic check (no ML): hard promo terms, crypto-focused-and-not-
    options, or shotgun cashtag/@account spam."""
    low = (text or "").lower()
    if any(t in low for t in _SPAM_TERMS) or _SPAM_RE.search(low):
        return True
    if any(t in low for t in _CRYPTO_TERMS) and not _has_options_context(low):
        return True
    if len(_CASHTAG_RE.findall(low)) > _MAX_CASHTAGS or low.count("@") > _MAX_MENTIONS:
        return True
    return False


def _dedup_key(text: str) -> str:
    """Normalized key for near-duplicate detection: lowercase, URLs/mentions/punctuation stripped,
    whitespace collapsed, truncated. Catches reposted/boilerplate spam that differs only in
    links, casing, or trailing tags."""
    low = re.sub(r"https?://\S+", " ", (text or "").lower())
    low = re.sub(r"[@#]\w+", " ", low)
    low = re.sub(r"[^a-z0-9 ]+", " ", low)
    return " ".join(low.split())[:160]


def _quality_filter(items: list, text_fn) -> list:
    """Drop spam and near-duplicates while preserving order and provenance."""
    kept: list = []
    seen: set[str] = set()
    for it in items:
        text = text_fn(it) or ""
        if _is_spam(text):
            continue
        key = _dedup_key(text)
        if not key or key in seen:
            continue
        seen.add(key)
        kept.append(it)
    return kept


def _parse_x_ts(s: str) -> float:
    """Best-effort X created_at (ISO) -> epoch seconds; 0.0 if unparseable (X support partial)."""
    if s:
        try:
            return datetime.fromisoformat(str(s).replace("Z", "+00:00")).timestamp()
        except Exception:
            pass
    for fmt in ("%Y-%m-%dT%H:%M:%S.%fZ", "%Y-%m-%dT%H:%M:%SZ"):
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc).timestamp()
        except Exception:
            continue
    return 0.0


# ---------------------------------------------------------------------------
# Shared enrichment — normalize social items into the data/news.py article shape
# and merge them into the cached "news" substrate so the EXISTING data.sentiment
# context (PortfolioManager active-sleeve sentiment) can consume richer context.
# ---------------------------------------------------------------------------


# Tickers that are also ordinary words, abbreviations or forum jargon. A bare all-caps token
# equal to one of these is NOT attributed to the ticker when a social item is filed into the
# news substrate; a cashtag ($NOW) still is. Measured on the 2,851 social items stored in the
# 49 enriched news scrapes (2026-06-15 → 2026-11-11): 62% of attributions came from a bare
# token, and the top "tickers" included S (98 items — from "U.S."), P ("S&P"), U, E, T, EDIT
# ("EDIT:" in a post body), YOU, ARE, UK, EU, ES and LIVE.
_AMBIGUOUS_BARE = frozenset(
    """
    ALL ANY ARE BIG CAN CASH DAY EAT EDIT EVER FAST FLY FUN GAIN GOOD HAS HE HOPE JOB KEY LIFE
    LIVE LOVE LOW MAN NEW NEXT NICE NOW OLD ONE OPEN OUT PAY PLAY POST REAL RIDE RUN SAVE SEE
    SUN TELL TRUE TWO VERY WAY WELL WISH YOU BEST CARS CAT DOG FREE ICE HEAR ELSE EVEN FOUR
    GLAD HUGE JUST KIDS LAND MAIN MASS MIND MORE NEAR ONCE ONTO PLUS PURE ROCK SAFE SELF STAY
    TALK TEAM TECH TERM TOWN TREE TRIP TURN UNIT WEEK WEST WIRE ZERO BILL BOX CARE COOL COST
    DEEP DOOR EASY EYE FIVE FORM FUND GOLD HOME IDEA LAZY LINE LOAN MOVE NET PEAK PLAN PUMP
    RARE RENT ROAD ROLL SHIP SHOP SITE SIX SKY SNOW SOLO STEP TAP TEN TILE TOP TRUE WOW
    UK EU ES TV PC CD AM PM ET PT EST PST GMT USD CAD EUR GBP JPY FCF EPS ETF IPO CEO CFO COO
    CTO DOJ FDA FTC DOW AGI LLM API APP GPU CPU RAM ATM OTC IRA HSA LLC INC LTD PLC ESG ROE
    MOU DCA ATH TLDR IMO FYI AKA ASAP MAX MIN AVG
    """.split()
)

# Bare tokens need 2+ letters: every single-letter "ticker" in the stored items came from an
# abbreviation or possessive ("U.S." → U and S, "S&P" → S and P, "AT&T" → T, "P/E" → P and E).
# Single-letter tickers are still reachable by cashtag ($S, $T).
_BARE_TICKER_RE = re.compile(r"(?<![A-Za-z0-9$])([A-Z]{2,5})(?![A-Za-z0-9])")
_STRICT_CASHTAG_RE = re.compile(r"\$([A-Za-z]{1,5})\b")
_WORD_RE = re.compile(r"[A-Za-z]{2,}")
_SHOUT_MIN_WORDS = 6
_SHOUT_RATIO = 0.5


def _is_shouting(text: str) -> bool:
    """Mostly-uppercase prose (headline blasts, wire copy, hype posts): there, capitalisation
    carries no information, so a bare all-caps token cannot be told from an ordinary word."""
    words = _WORD_RE.findall(text or "")
    if len(words) < _SHOUT_MIN_WORDS:
        return False
    return sum(1 for w in words if w.isupper()) / len(words) > _SHOUT_RATIO


def _tickers_in(text: str, allowed: set[str] | None = None) -> list[str]:
    """Tickers a social item is FILED UNDER in the news substrate (cashtags normalized;
    stopwords dropped; restricted to `allowed`).

    Stricter than extract_ticker_mentions (the research / chatter tally, unchanged): this
    decides which stock's sentiment prompt a Reddit/X post is shown in, where one false
    attribution puts an unrelated post in front of the buy/sell guard as that stock's news.
      • a cashtag always counts ($now, $S);
      • a bare all-caps token counts only if it is 2+ letters (so "U.S." / "S&P" / "P/E"
        yield nothing), is not an ordinary word or abbreviation (_AMBIGUOUS_BARE), and the
        text is not written mostly in capitals."""
    found: set[str] = set()
    text = text or ""

    def _ok(sym: str) -> bool:
        return sym not in _STOPWORDS and (allowed is None or sym in allowed)

    for m in _STRICT_CASHTAG_RE.finditer(text):
        sym = m.group(1).upper()
        if _ok(sym):
            found.add(sym)
    if not _is_shouting(text):
        for m in _BARE_TICKER_RE.finditer(text):
            sym = m.group(1)
            if sym not in _AMBIGUOUS_BARE and _ok(sym):
                found.add(sym)
    return sorted(found)


def _norm_item(
    *, title, summary, link, author, ts, source, engagement, allowed: set[str] | None = None
) -> dict:
    """Build ONE normalized item in the data/news.py article-dict shape so social items merge
    into the "news" dataset and render in data.sentiment._format_news exactly like a news
    article. We intentionally do NOT attach a precomputed bullish/bearish/net sentiment to the
    item: the active-sleeve LLM must judge social and news uniformly from the raw text, not from
    a separate social score.
    Only factual provenance is additive — author + raw engagement counts."""
    text = f"{title} {summary}"
    try:
        iso = (
            datetime.fromtimestamp(float(ts), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            if ts
            else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        )
    except Exception:
        iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        fdate = datetime.strptime(iso, "%Y-%m-%dT%H:%M:%SZ").strftime("%m-%d-%Y")
    except Exception:
        fdate = datetime.now(timezone.utc).strftime("%m-%d-%Y")
    return {
        # --- data/news.py article schema (consumed by data.sentiment._format_news) ---
        "title": (title or "")[:300],
        "publisher": source,
        "link": link or "",
        "summary": (summary or "")[:500],
        "pub_date": iso,
        "formatted_date": fdate,
        "related_symbols": _tickers_in(text, allowed),
        "api_source": source,  # 'reddit_wsb' | 'x'
        # --- additive factual provenance (counts/handles, NOT a sentiment verdict) ---
        "author": author,
        "engagement": engagement,
    }


def normalize_social_items(
    reddit_posts: list[dict] | None = None,
    x_posts: list[dict] | None = None,
    allowed: set[str] | None = None,
) -> list[dict]:
    """Normalize raw Reddit/X posts into the shared news article-dict shape."""
    items: list[dict] = []
    for q in reddit_posts or []:
        items.append(
            _norm_item(
                title=q.get("title", ""),
                summary=q.get("selftext", ""),
                link=q.get("permalink", ""),
                author=q.get("author"),
                ts=q.get("created_utc", 0.0),
                source="reddit_wsb",
                engagement={
                    "score": int(q.get("score", 0) or 0),
                    "num_comments": int(q.get("num_comments", 0) or 0),
                },
                allowed=allowed,
            )
        )
    for t in x_posts or []:
        items.append(
            _norm_item(
                title=(t.get("text", "") or "")[:120],
                summary=t.get("text", ""),
                link=f"https://twitter.com/i/web/status/{t.get('id', '')}",
                author=t.get("author_id"),
                ts=_parse_x_ts(t.get("created_at", "")),  # real tweet time, not 'now'
                source="x",
                engagement={"id": t.get("id", "")},
                allowed=allowed,
            )
        )
    return items


def social_items_by_symbol(items: list[dict]) -> dict[str, list[dict]]:
    """Group normalized social items by each related symbol they mention."""
    out: dict[str, list[dict]] = {}
    for it in items:
        for sym in it.get("related_symbols", []):
            out.setdefault(sym, []).append(it)
    return out


def merge_social_into_news(news_df, social_by_symbol: dict[str, list[dict]]):
    """Append normalized social items into the cached "news" frame, PRESERVING its
    ["symbol","news"] schema (news = JSON list of article dicts). Existing news is kept;
    symbols absent from the frame get a new row. Returns a NEW DataFrame."""
    rows: dict[str, list[dict]] = {}
    if (
        news_df is not None
        and not getattr(news_df, "empty", True)
        and {"symbol", "news"} <= set(news_df.columns)
    ):
        for _, r in news_df.iterrows():
            try:
                rows[str(r["symbol"])] = json.loads(r["news"]) if r["news"] else []
            except Exception:
                rows[str(r["symbol"])] = []
    for sym, items in social_by_symbol.items():
        rows.setdefault(sym, [])
        rows[sym].extend(items)
    return pd.DataFrame([{"symbol": s, "news": json.dumps(a)} for s, a in rows.items()])


def enrich_news_with_social(news_df=None, allow_fetch: bool = True, params: dict | None = None):
    """Fetch social (reddit/x per config) → normalize → merge into the "news" substrate.
    Returns the merged frame; never writes the production news cache (the caller persists)."""
    from data.cache import read_data_as_pd
    from util import SOCIAL_NEWS_PARAMS

    p = params if params is not None else SOCIAL_NEWS_PARAMS
    if news_df is None:
        news_df = read_data_as_pd("news")

    # Allowed-universe so enrichment NEVER injects false-positive all-caps symbols into the
    # active-sleeve sentiment substrate: core_universe + symbols already in the news frame +
    # cached agg_data symbols. None only if all are empty (then stopword-only filtering).
    allowed: set[str] = {str(s).upper() for s in p.get("core_universe", ["SPY", "QQQ"])}
    if (
        news_df is not None
        and not getattr(news_df, "empty", True)
        and "symbol" in getattr(news_df, "columns", [])
    ):
        allowed |= {str(s).upper() for s in news_df["symbol"].dropna()}
    try:
        _agg = read_data_as_pd("agg_data")
        if _agg is not None and "symbol" in getattr(_agg, "columns", []):
            allowed |= {str(s).upper() for s in _agg["symbol"].dropna()}
    except Exception:
        pass
    allowed_set: set[str] | None = allowed or None

    sources = p.get("sources", ["reddit"])
    reddit = (
        fetch_reddit_posts(
            subreddit=p.get("subreddit", "wallstreetbets"),
            limit=int(p.get("reddit_limit", 50)),
            allow_fetch=allow_fetch,
        )
        if "reddit" in sources
        else []
    )
    # Optional, bounded, opt-in comments enrichment: fold top comments of the top posts into
    # their selftext so the LLM (and ticker extraction) sees the discussion, not just the title.
    if reddit and bool(p.get("reddit_comments_enrich", False)):
        reddit = _fold_comments_into_posts(
            reddit,
            int(p.get("reddit_comments_top_posts", 3)),
            int(p.get("reddit_comments_per_post", 5)),
            allow_fetch,
        )
    x_posts: list[dict] = []
    if "x" in sources:
        x_posts, _ = fetch_x_mentions(
            query=p.get("x_query", "($SPY OR $QQQ) lang:en -is:retweet -crypto -gold -xauusd"),
            limit=int(p.get("x_limit", 50)),
        )
    items = normalize_social_items(reddit, x_posts, allowed=allowed_set)
    # Conservative quality pass for the active-sleeve substrate: drop promo/scam/off-topic spam
    # and near-duplicates so the sentiment LLM never reads Telegram/VIP/100X/crypto/legal blasts —
    # and preserve each surviving item's source/provenance.
    items = _quality_filter(items, lambda it: f"{it.get('title', '')} {it.get('summary', '')}")
    return merge_social_into_news(news_df, social_items_by_symbol(items))
