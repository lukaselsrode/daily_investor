"""WallStreetBets discussion totals for the refresh report, never individual news items."""

from __future__ import annotations

import logging
import re
from datetime import datetime
from zoneinfo import ZoneInfo

import requests

from data.cache import read_json_cache, store_json_cache

logger = logging.getLogger(__name__)
_ET = ZoneInfo("America/New_York")
_CACHE = "wsb_activity"
_TRADESTIE = "https://tradestie.com/api/v1/apps/reddit"
_APEWISDOM = "https://apewisdom.io/api/v1.0/filter/wallstreetbets"


def _counts(rows, field: str) -> dict[str, int]:
    """Keep real counts for distinct tickers, not provider HTML, errors or empty rows."""
    result = {}
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        ticker, n = row.get("ticker"), row.get(field)
        if isinstance(n, str) and re.fullmatch(r"[0-9]{1,12}", n):
            n = int(n)
        if (
            isinstance(ticker, str)
            and re.fullmatch(r"[A-Z][A-Z0-9.-]{0,9}", ticker)
            and type(n) is int
            and n > 0
        ):
            result[ticker] = n
    return dict(sorted(result.items(), key=lambda pair: -pair[1]))


def _summary(data: dict) -> str:
    counts = data["counts"]
    unit = "comments" if data["source"] == "Tradestie" else "mentions"
    labels = data.get("sentiment", {})
    top = ", ".join(
        f"{k} {v:,}" + (f" {labels[k]}" if k in labels else "") for k, v in list(counts.items())[:3]
    )
    return f"{data['source']} · {len(counts)} tickers · {unit}: {top} · totals only, not scored"


def activity(*, refresh: bool = False) -> str | None:
    """Display the last check offline. A refresh can reuse it for 15 minutes, never overnight."""
    now = datetime.now(_ET)
    day = now.date().isoformat()
    cached = read_json_cache(_CACHE, max_age_hours=0.25 if refresh else 24)
    if isinstance(cached, dict) and cached.get("day") == day:
        try:
            return f"{_summary(cached)} · checked {cached['checked']} ET"
        except (KeyError, TypeError, ValueError, AttributeError):
            pass
    if not refresh:
        return None
    # Both requests are public and identical for every user. Never send positions or queries.
    for source, url, params, field in (
        ("Tradestie", _TRADESTIE, {"date": day}, "no_of_comments"),
        ("ApeWisdom", _APEWISDOM, {}, "mentions"),
    ):
        try:
            response = requests.get(
                url, params=params, timeout=6, headers={"User-Agent": "daily-investor-research/1.0"}
            )
            response.raise_for_status()
            raw = response.json()
            if source == "ApeWisdom":
                raw = raw.get("results") if isinstance(raw, dict) else None
            counts = _counts(raw, field)
            if not counts:
                raise ValueError("No valid WSB counts")
        except (requests.RequestException, ValueError, TypeError) as exc:
            logger.info("WSB %s unavailable (%s)", source, type(exc).__name__)
            continue
        data = {"source": source, "day": day, "checked": now.strftime("%H:%M"), "counts": counts}
        if source == "Tradestie":
            data["sentiment"] = {
                row["ticker"]: row["sentiment"].lower()
                for row in raw
                if isinstance(row, dict)
                and isinstance(row.get("ticker"), str)
                and row["ticker"] in counts
                and row.get("sentiment") in ("Bullish", "Bearish", "Neutral")
            }
        store_json_cache(_CACHE, data)
        return _summary(data)
    return None
