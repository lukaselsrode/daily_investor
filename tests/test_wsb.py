"""WSB activity is automatic, attributable, and separate from individual news items."""

from datetime import datetime, timedelta

import pandas as pd
import pytest
import requests

from core import progress
from data import cache, news, social_sentiment, wsb


@pytest.fixture(autouse=True)
def offline(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "DATA_DIRECTORY", str(tmp_path))
    monkeypatch.setattr(cache, "read_data_as_pd", lambda name: None)
    monkeypatch.setattr(social_sentiment, "_CACHE_DIR", tmp_path / "social")
    for key in ("REDDIT_CLIENT_ID", "REDDIT_CLIENT_SECRET", "X_BEARER_TOKEN"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(requests, "get", lambda *a, **kw: pytest.fail("unexpected network"))
    monkeypatch.setattr(requests, "post", lambda *a, **kw: pytest.fail("unexpected login"))


def respond(monkeypatch, *responses):
    calls = []
    queue = iter(responses)

    def get(url, **kwargs):
        assert set(kwargs["headers"]) == {"User-Agent"}
        calls.append((url, kwargs["params"]))
        item = next(queue, None)
        if item is None:
            pytest.fail("unexpected new request")
        if isinstance(item, Exception):
            raise item
        resp = requests.Response()
        resp.status_code = 200
        resp.json = lambda: item
        return resp

    monkeypatch.setattr(requests, "get", get)
    return calls


def test_normal_refresh_gets_wsb_without_login_and_preserves_news(monkeypatch):
    import util

    monkeypatch.setattr(util, "SOCIAL_NEWS_PARAMS", {"sources": ["reddit", "x"]})
    metrics = {}
    monkeypatch.setattr(progress, "metric", metrics.__setitem__)
    calls = respond(
        monkeypatch,
        [
            {"ticker": "SPY", "no_of_comments": 23, "sentiment": "Bullish"},
            {"ticker": "QQQ", "no_of_comments": -1},
            None,
        ],
    )
    base = pd.DataFrame([{"symbol": "SPY", "news": "[]"}])
    assert news._enrich_news_with_social(base) is base
    assert "SPY 23 bullish" in metrics["WSB"] and "not scored" in metrics["WSB"]
    assert "QQQ" not in metrics["WSB"]
    assert base.iloc[0].news == "[]"
    assert "Tradestie" in wsb.activity(refresh=True)
    assert "checked" in wsb.activity()
    assert calls == [(wsb._TRADESTIE, {"date": datetime.now(wsb._ET).date().isoformat()})]


@pytest.mark.parametrize("failure", [requests.Timeout(), [], {"error": 403}, [{"ticker": "SPY"}]])
def test_fallback_is_mentions_only(monkeypatch, failure):
    calls = respond(monkeypatch, failure, {"results": [{"ticker": "SPY", "mentions": "9"}]})
    result = wsb.activity(refresh=True)
    assert "ApeWisdom" in result and "mentions: SPY 9" in result and "comments" not in result
    assert [url for url, _ in calls] == [wsb._TRADESTIE, wsb._APEWISDOM]


def test_yesterday_and_failed_requests_do_not_count_as_today(monkeypatch):
    old = {
        "day": (datetime.now(wsb._ET).date() - timedelta(days=1)).isoformat(),
        "counts": {"SPY": 12},
        "source": "Tradestie",
        "checked": "18:00",
    }
    cache.store_json_cache(wsb._CACHE, old)
    assert wsb.activity() is None
    respond(monkeypatch, requests.Timeout(), {"results": []})
    assert wsb.activity(refresh=True) is None
    assert cache.read_json_cache(wsb._CACHE, 1) == old


def test_opt_out_offline_and_other_subs_make_no_public_calls(monkeypatch):
    base = pd.DataFrame(columns=["symbol", "news"])
    for override in [
        {"wsb_activity_fallback": False},
        {"subreddit": "stocks"},
        {"disable_social_news_enrichment": True},
        {"sources": []},
    ]:
        assert social_sentiment.enrich_news_with_social(base, params=override) is base
    monkeypatch.setenv("X_BEARER_TOKEN", "test-only")
    monkeypatch.setenv("REDDIT_CLIENT_ID", "test-only")
    monkeypatch.setenv("REDDIT_CLIENT_SECRET", "test-only")
    assert (
        social_sentiment.enrich_news_with_social(
            base, allow_fetch=False, params={"sources": ["reddit", "x"]}
        )
        is base
    )
    assert wsb.activity() is None


def test_x_billing_error_does_not_leak_search_query(monkeypatch, caplog):
    monkeypatch.setenv("X_BEARER_TOKEN", "test-only")
    resp = requests.Response()
    resp.status_code = 402

    def reject(url, **kwargs):
        assert url == social_sentiment._X_RECENT_URL
        assert kwargs["headers"]["Authorization"] == "Bearer test-only"
        raise requests.HTTPError("sensitive-query", response=resp)

    monkeypatch.setattr(requests, "get", reject)
    posts, status = social_sentiment.fetch_x_mentions("sensitive-query")
    assert not posts and "HTTP 402" in status and "billing" in caplog.text
    assert "sensitive-query" not in caplog.text + status
