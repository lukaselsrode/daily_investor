"""
data/universe.py — Stock universe generation.

gen_symbols_list() is the canonical implementation. UniverseBuilder wraps it.
"""

from __future__ import annotations

import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

import requests
import robin_stocks.robinhood as rb
from bs4 import BeautifulSoup

from data.cache import MIN_SNAPSHOT_ROW_RATIO, read_json_cache, store_json_cache
from util import read_data_as_pd, store_data_as_csv

logger = logging.getLogger(__name__)

# Use dedicated company lists. The Russell 2000 overview has no constituent
# table; the separate instrument catalog supplies broad small-cap discovery.
_INDEX_URLS = [
    "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
    "https://en.wikipedia.org/wiki/List_of_NASDAQ-100_companies",
    "https://en.wikipedia.org/wiki/List_of_Dow_Jones_Industrial_Average_companies",
    "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies",
]

_WIKI_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/91.0.4472.124 Safari/537.36"
    )
}

# Robinhood market tags (/midlands/tags/tag/<x>/, incl. top-movers and
# 100-most-popular) were retired 2026-12: every tag answers 404. The instruments
# catalog below is NOT a superset of the tags under a {"stock", "adr"} filter:
# the tags ("real-estate", "energy", "oil-and-gas") were what carried REITs,
# MLPs/LPs and royalty trusts, which the catalog types separately. Without them
# in the type filter every such name outside the Wikipedia index lists vanished
# (MPLX, LTC, ARLP, EPD, ET, ...).
_ROBINHOOD_INSTRUMENTS_URL = "https://api.robinhood.com/instruments/"
# Operating-company-like types. "nyrs" = New York registry shares (ASML, STM,
# PHG) — the same thing as an ADR for our purposes. Fund/wrapper types (etp,
# cef, pfd, unit, wrt, right) stay out: fund exposure is routed through the
# dedicated ETF/index sleeves.
_ROBINHOOD_ACTIVE_STOCK_TYPES = frozenset({"stock", "adr", "nyrs", "reit", "mlp", "lp", "rlt"})
_VALID_TICKER_RE = re.compile(r"^[A-Z]{1,5}(\.[A-Z]{1,2})?$")
_TICKER_HEADER_KEYWORDS = frozenset({"symbol", "ticker"})

# The catalog walk is ~320 cursor-chained pages (each page names the next, so it
# cannot be fanned out): 54-90s in the run log, nearly the whole Universe stage.
# A complete walk is reused by any later refresh the same day — the second run of
# a trading day, or a rerun after a failure. The default is deliberately shorter
# than the gap between two daily runs, so every scheduled run still walks it.
# UNIVERSE_CATALOG_TTL_HOURS=0 disables the reuse.
_CATALOG_CACHE_NAME = "robinhood_catalog_symbols"
_DEFAULT_CATALOG_TTL_HOURS = 12.0


def _catalog_ttl_hours() -> float:
    raw = os.getenv("UNIVERSE_CATALOG_TTL_HOURS", "").strip()
    try:
        return float(raw) if raw else _DEFAULT_CATALOG_TTL_HOURS
    except ValueError:
        return _DEFAULT_CATALOG_TTL_HOURS


def _robinhood_catalog_symbols() -> set[str]:
    """The Robinhood catalog symbols: a same-day complete walk if one is cached,
    otherwise a fresh walk (cached only when it returned something)."""
    from data.freshness import current, forced

    cached = None if forced() else read_json_cache(_CATALOG_CACHE_NAME, _catalog_ttl_hours())
    if isinstance(cached, list) and cached:
        symbols = {s for s in cached if _is_valid_ticker(s)}
        if symbols:
            logger.info(
                "Robinhood instruments catalog: %d symbols reused from the walk cached "
                "within the last %gh",
                len(symbols),
                _catalog_ttl_hours(),
            )
            if current():
                current().note("Instrument catalog", hit=len(symbols))
            return symbols
    symbols = _fetch_robinhood_instrument_symbols()
    if current():
        current().note(
            "Instrument catalog", miss=len(symbols), refreshed=len(symbols), failed=int(not symbols)
        )
    if symbols:
        store_json_cache(_CATALOG_CACHE_NAME, sorted(symbols))
    return symbols


def _is_valid_ticker(symbol: str) -> bool:
    return bool(symbol and isinstance(symbol, str) and _VALID_TICKER_RE.match(symbol))


def _scrape_wikipedia_tickers(url: str, retries: int = 3, base_delay: float = 5.0) -> set[str]:
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, headers=_WIKI_HEADERS, timeout=20)
            soup = BeautifulSoup(resp.content, "html.parser")
            table = None
            for _t in soup.find_all("table", class_="wikitable"):
                _rows = _t.find_all("tr")
                if not _rows:
                    continue
                headers = _rows[0].find_all(["th", "td"])
                idx = next(
                    (
                        i
                        for i, h in enumerate(headers)
                        if any(kw in h.get_text().strip().lower() for kw in _TICKER_HEADER_KEYWORDS)
                    ),
                    None,
                )
                if idx is not None:
                    table = _t
                    break
            if not table:
                logger.warning(
                    "Wikipedia scrape: no ticker table found at %s (HTTP %s) — page layout "
                    "changed or the request was blocked; 0 symbols from this index",
                    url,
                    getattr(resp, "status_code", "?"),
                )
                return set()
            symbols: set[str] = set()
            for row in table.find_all("tr")[1:]:
                cells = row.find_all(["th", "td"])
                if idx < len(cells):
                    text = cells[idx].get_text(strip=True).split("[")[0]
                    if _is_valid_ticker(text):
                        symbols.add(text)
            return symbols
        except Exception as e:
            if attempt < retries:
                wait = base_delay * (2 ** (attempt - 1))
                logger.warning(
                    "Wikipedia scrape attempt %d/%d failed for %s: %s — retrying in %.0fs",
                    attempt,
                    retries,
                    url,
                    e,
                    wait,
                )
                time.sleep(wait)
            else:
                logger.warning(
                    "Wikipedia scrape failed after %d attempts for %s: %s", retries, url, e
                )
    return set()


def _is_robinhood_active_stock(item: dict) -> bool:
    """Return True for active Robinhood stock-like instruments.

    Robinhood's instruments catalog includes ETFs/ETPs, warrants, units,
    preferreds, inactive listings, test rows, and other wrappers. The active
    stock-picking universe should only be expanded with operating companies —
    common stocks, ADRs / NY registry shares, REITs, MLPs/LPs, royalty trusts;
    fund/wrapper exposure remains routed through the dedicated ETF/index sleeves.
    """
    return (
        item.get("state") == "active"
        and item.get("tradeable") is True
        and item.get("rhs_tradability") == "tradable"
        and item.get("type") in _ROBINHOOD_ACTIVE_STOCK_TYPES
        and _is_valid_ticker(str(item.get("symbol", "")))
    )


def _fetch_robinhood_instrument_symbols(
    retries: int = 3,
    base_delay: float = 2.0,
) -> set[str]:
    """Fetch all active tradable stock/ADR symbols from Robinhood instruments.

    This paginated endpoint is the broad Robinhood catalog. It is intentionally
    best-effort: if Robinhood is unavailable, the universe still falls back to
    Wikipedia indexes + S&P 500 movers rather than failing the whole ETL run.
    """
    for attempt in range(1, retries + 1):
        try:
            session = requests.Session()
            symbols: set[str] = set()
            url: str | None = _ROBINHOOD_INSTRUMENTS_URL
            pages = 0
            from core.progress import track

            # ~320 pages with no total known up front: show a live page counter.
            with track(None, "Robinhood catalog", "pages") as _bar:
                while url:
                    resp = session.get(url, timeout=30)
                    resp.raise_for_status()
                    data = resp.json()
                    pages += 1
                    for item in data.get("results", []):
                        if _is_robinhood_active_stock(item):
                            symbols.add(str(item["symbol"]))
                    url = data.get("next")
                    _bar.advance(note=f"{len(symbols):,} tradable so far")
            logger.info(
                "Robinhood instruments catalog: %d active tradable stocks/ADRs from %d pages",
                len(symbols),
                pages,
            )
            return symbols
        except Exception as e:
            err = str(e)
            if attempt < retries:
                wait = base_delay * (2 ** (attempt - 1))
                logger.warning(
                    "Robinhood instruments attempt %d/%d failed: %s — retrying in %.0fs",
                    attempt,
                    retries,
                    err[:80],
                    wait,
                )
                time.sleep(wait)
            else:
                logger.warning(
                    "Robinhood instruments failed after %d attempts: %s",
                    retries,
                    err[:120],
                )
    return set()


def _symbols_from_sources(rb_sources: list) -> tuple[set[str], int]:
    """Collect valid tickers from Robinhood source lists.

    robin_stocks returns [None] (not an error) for retired/invalid market tags,
    so every item must be type-guarded — one bad tag must not crash the whole
    universe refresh. Returns (symbols, invalid_count)."""
    symbols: set[str] = set()
    invalid = 0
    for source in rb_sources:
        for item in source or []:
            if not isinstance(item, dict):
                invalid += 1
                continue
            sym = item.get("symbol", "")
            if _is_valid_ticker(sym):
                symbols.add(sym)
            else:
                invalid += 1
    return symbols, invalid


def _merge_extra_symbols(symbols: set[str], extra_symbols: set[str] | None, msg: str) -> None:
    """Fold portfolio holdings into a universe set (valid tickers only),
    logging any genuinely-new names with the caller's message template."""
    if not extra_symbols:
        return
    added = [s for s in sorted(extra_symbols) if _is_valid_ticker(s) and s not in symbols]
    if added:
        logger.info(msg, len(added), added)
    symbols.update(s for s in extra_symbols if _is_valid_ticker(s))


def _collect_robinhood_sources() -> list:
    """Fetch the Robinhood S&P 500 movers. Each failure is reported and
    skipped — discovery sources are additive, never load-bearing."""
    rb_sources: list = []
    for fn, args, label in [
        (rb.get_top_movers_sp500, ("down",), "top_movers_sp500(down)"),
        (rb.get_top_movers_sp500, ("up",), "top_movers_sp500(up)"),
    ]:
        try:
            result = fn(*args)
            if result:
                rb_sources.append(result)
        except Exception as e:
            print(f"  {label} failed: {str(e)[:60]}")
        time.sleep(0.5)

    return rb_sources


def gen_symbols_list(
    force_refresh: bool = False,
    extra_symbols: set[str] | None = None,
) -> list[str]:
    if not force_refresh:
        cached = read_data_as_pd("stock_tickers")
        if cached is not None and not cached.empty and "symbol" in cached.columns:
            # Defensive: keep only string symbols. A non-str (float NaN from a
            # stray empty row or an over-eager NaN parser) makes sorted() raise
            # "'<' not supported between instances of 'float' and 'str'".
            base = {s for s in cached["symbol"].tolist() if isinstance(s, str) and s}
            _merge_extra_symbols(
                base,
                extra_symbols,
                "Supplementing cached universe with %d portfolio holdings: %s",
            )
            return sorted(base)

    from core.progress import done, observe, stage, track

    stage("Universe", "Wikipedia indexes + Robinhood instruments catalog")
    missing_indexes = []
    all_symbols: set[str] = set()
    # The Wikipedia pages are independent of each other and of the Robinhood
    # catalog (another host), so they are fetched while the catalog walk runs and
    # folded in afterwards, in list order.
    with ThreadPoolExecutor(max_workers=len(_INDEX_URLS)) as _pool:
        from data.freshness import current

        session = current()

        def page_symbols(url):
            if not session:
                return _scrape_wikipedia_tickers(url)
            return session.one("indexes", url, lambda: sorted(_scrape_wikipedia_tickers(url)))

        index_pages = [_pool.submit(page_symbols, url) for url in _INDEX_URLS]
        instrument_symbols = _robinhood_catalog_symbols()
        with track(len(_INDEX_URLS), "Index constituents", "pages") as _bar:
            for url, page in zip(_INDEX_URLS, index_pages, strict=True):
                names = page.result()
                if not names:
                    missing_indexes.append(url.rsplit("/", 1)[-1].replace("_", " "))
                all_symbols.update(names)
                _bar.advance(note=url.rsplit("/", 1)[-1].replace("_", " ")[:40])

    if session and session.stats["indexes"]["fallback"]:
        observe(
            "health",
            source="Index fallback",
            status="degraded",
            detail=f"{session.stats['indexes']['fallback']} last-good lists, up to 7 days old",
        )
    observe(
        "health",
        source="Wikipedia",
        status="degraded" if missing_indexes else "healthy",
        detail=f"{len(_INDEX_URLS) - len(missing_indexes)}/{len(_INDEX_URLS)} indexes parsed"
        + (": missing " + ", ".join(missing_indexes) if missing_indexes else ""),
    )
    observe(
        "health",
        source="Robinhood catalog",
        status="healthy" if instrument_symbols else "failed",
        detail=f"{len(instrument_symbols):,} active instruments",
    )
    if instrument_symbols:
        before = len(all_symbols)
        all_symbols.update(instrument_symbols)
        done(
            f"Robinhood instruments: {len(instrument_symbols):,} active tradable "
            f"({len(all_symbols) - before:,} beyond the indexes)"
        )

    syms, invalid = _symbols_from_sources(_collect_robinhood_sources())
    all_symbols.update(syms)
    _merge_extra_symbols(
        all_symbols,
        extra_symbols,
        "Adding %d portfolio holdings to refreshed universe: %s",
    )

    previous = _previous_universe()
    if len(all_symbols) < MIN_SNAPSHOT_ROW_RATIO * len(previous):
        # A failed catalog walk leaves only the index constituents (~900 names on
        # 2026-11-11, 11-25 and 12-03 against ~6,200). Scoring that as "the
        # universe" re-ranks every cross-section, so keep the last good list and
        # do not store the collapsed one.
        kept = set(previous)
        _merge_extra_symbols(
            kept,
            extra_symbols,
            "Supplementing cached universe with %d portfolio holdings: %s",
        )
        logger.error(
            "Universe refresh returned %d symbols, under %.0f%% of the previous %d — a "
            "source failed (Robinhood catalog: %d symbols). Keeping the previous universe; "
            "nothing stored.",
            len(all_symbols),
            MIN_SNAPSHOT_ROW_RATIO * 100,
            len(previous),
            len(instrument_symbols),
        )
        observe(
            "health",
            source="Universe",
            status="degraded",
            detail=f"Kept previous list: {len(kept):,} vs {len(all_symbols):,} returned",
        )
        observe("funnel", label="Cached universe", count=len(kept))
        return sorted(kept)

    done(f"Universe: {len(all_symbols):,} valid tickers ({invalid} invalid skipped)")
    observe("funnel", label="Universe", count=len(all_symbols))
    store_data_as_csv("stock_tickers", ["symbol"], [[s] for s in sorted(all_symbols)])
    return sorted(all_symbols)


def _previous_universe() -> list[str]:
    """Symbols of the newest stored universe file ([] when there is none)."""
    try:
        cached = read_data_as_pd("stock_tickers")
    except Exception:
        return []
    if cached is None or cached.empty or "symbol" not in cached.columns:
        return []
    return [s for s in cached["symbol"].tolist() if isinstance(s, str) and s]
