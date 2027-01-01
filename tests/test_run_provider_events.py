"""Exercise real provider entry points with no network or shared cache writes."""

import datetime as dt
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pandas as pd
import pytest

from cli.run_dashboard import RunState
from core import progress
from data import fmp_client, fmp_refresh, fundamentals, news, sentiment, universe


def test_attempts_and_verdicts_are_different_units(monkeypatch):
    def response(text):
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=text)],
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=100, output_tokens=10),
        )

    send = AsyncMock(
        side_effect=[
            response("invalid"),
            response(
                "STOCK: ABC\nACTION: BUY\nSENTIMENT: bullish\nCONFIDENCE: 77%\nREASONING: good\n"
            ),
        ]
    )
    monkeypatch.setattr(
        sentiment, "_async_client", SimpleNamespace(messages=SimpleNamespace(create=send))
    )
    monkeypatch.setattr(sentiment, "_trace_exchange", lambda *args: None)
    monkeypatch.setattr(sentiment, "_CLAUDE_MODEL", "claude-opus-5-6")
    # The prompt looks up earnings and grades; a missing one would be fetched.
    monkeypatch.setattr(fmp_client, "statement", lambda *args, **kwargs: None)
    state = RunState()
    with progress.reporting_to(state):
        results = sentiment.get_batch_sentiment_recommendations([{"symbol": "ABC"}])
        monkeypatch.setattr(sentiment, "_async_client", None)
        sentiment.get_batch_sentiment_recommendations([{"symbol": "DEF"}])
    assert results["ABC"]["action"] == "BUY"
    s = state.snapshot()["sentiment"]
    assert (s["fresh"], s["unavailable"], s["requests"], s["retries"]) == (1, 1, 2, 1)
    assert s["actions"] == {"BUY": 1} and s["confidence"] == {"70–89": 1}
    assert (s["input_tokens"], s["output_tokens"]) == (200, 20)
    assert s["estimated_cost"] == pytest.approx(0.0012)


def test_kept_universe_and_parallel_source_gaps(monkeypatch):
    monkeypatch.setattr(universe, "_INDEX_URLS", ["foo/index_A", "foo/index_B"])
    monkeypatch.setattr(
        universe, "_scrape_wikipedia_tickers", lambda url: ["ABC"] if url.endswith("A") else []
    )
    monkeypatch.setattr(universe, "_robinhood_catalog_symbols", lambda: [])
    monkeypatch.setattr(universe, "_collect_robinhood_sources", lambda: [])
    monkeypatch.setattr(universe, "_previous_universe", lambda: ["ABC", "BCD", "DEF", "GHI"])
    monkeypatch.setattr(
        universe, "store_data_as_csv", lambda *a: pytest.fail("should not store collapsed universe")
    )
    state = RunState()
    with progress.reporting_to(state):
        assert len(universe.gen_symbols_list(True)) == 4
    assert state.book.health["Robinhood catalog"]["status"] == "failed"
    assert "index B" in state.book.health["Wikipedia"]["detail"]
    assert state.book.health["Universe"]["status"] == "degraded"
    assert state.snapshot()["funnel"][-1]["count"] == 4


def test_news_cache_and_fmp_failure_are_visible(monkeypatch):
    cached = pd.DataFrame({"symbol": ["ABC"], "news": ['[{"title":"earnings"}]']})
    monkeypatch.setattr(news, "_skip_fetch_news", lambda: True)
    monkeypatch.setattr(news, "read_data_as_pd", lambda *a: cached)
    monkeypatch.setattr(news, "_latest_scrape_time", lambda: 0)

    def down(*args):
        raise RuntimeError("secret=hidden")

    monkeypatch.setattr(fmp_refresh, "refresh", down)
    state = RunState()
    with progress.reporting_to(state):
        assert news._refresh_news_df(["ABC"]) is cached
        fmp_refresh.maintain(["ABC"], dt.date(2026, 12, 23), set(), set(), Event())
    assert state.book.health["News"]["mode"] == "cached"
    assert state.book.health["News"]["status"] == "degraded"
    assert "RuntimeError" in state.book.health["Data Freshness · FMP"]["detail"]
    assert "hidden" not in str(state.snapshot())


def test_yahoo_coverage_floor_is_reported_before_raise(monkeypatch):
    monkeypatch.setattr(
        fundamentals, "_spy_reference", lambda: (dict.fromkeys(["5d", "1m", "3m", "6m"]), None)
    )
    monkeypatch.setattr(fundamentals, "_download_closes", lambda *a, **kw: {})
    monkeypatch.setattr(fundamentals, "_pause", lambda *a: None)
    monkeypatch.setattr(fundamentals, "_PRICE_COVERAGE_MIN_SYMBOLS", 1)
    state = RunState()
    with progress.reporting_to(state), pytest.raises(RuntimeError, match="coverage too low"):
        fundamentals._enrich_with_momentum(["ABC"], {"ABC": {}})
    assert state.book.health["Yahoo"]["status"] == "failed"
    assert "1 missing" in state.book.health["Yahoo"]["detail"]
