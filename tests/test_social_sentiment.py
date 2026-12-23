"""Offline tests for shared Reddit/X collection, scoring, and news enrichment."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest

import data.social_sentiment as ss


class _FakeResp:
    def __init__(self, payload):
        self._payload = payload
        self.text = payload if isinstance(payload, str) else ""

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


def _reddit_payload(created_utc: float | None = None):
    import time as _t
    cu = _t.time() if created_utc is None else created_utc  # fresh by default (day-of filter)

    def _post(title, body, score, pl):
        return {"data": {"title": title, "selftext": body, "score": score,
                         "num_comments": 5, "permalink": pl, "created_utc": cu}}
    return {"data": {"children": [
        _post("GME to the moon 🚀 buy calls", "loading up", 500, "/r/wsb/1"),
        _post("SPY calls printing, bullish breakout", "long SPY", 300, "/r/wsb/2"),
        _post("GME squeeze incoming, more calls", "buy buy", 200, "/r/wsb/3"),
        _post("The DD on YOLO PUTS — I sold THE top", "puts crash dump", 50, "/r/wsb/4"),
    ]}}


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    # Redirect cache to tmp so tests never touch the real data dir or stale cache.
    monkeypatch.setattr(ss, "_CACHE_DIR", tmp_path / "social_cache")
    monkeypatch.delenv("X_BEARER_TOKEN", raising=False)
    # Clear Reddit OAuth creds by default so anonymous-path tests never hit oauth.reddit.com.
    for _v in ("REDDIT_CLIENT_ID", "REDDIT_CLIENT_SECRET", "REDDIT_USER_AGENT"):
        monkeypatch.delenv(_v, raising=False)


def test_extract_excludes_stopwords_and_counts_tickers():
    texts = ["GME to the moon buy calls", "SPY calls, the DD on YOLO PUTS"]
    c = ss.extract_ticker_mentions(texts)
    assert c["GME"] == 1 and c["SPY"] == 1
    for sw in ("THE", "DD", "YOLO", "PUTS", "BUY", "CALLS", "TO"):
        assert sw not in c


def test_score_social_sentiment_sign_and_momentum():
    docs = [
        {"text": "GME calls moon buy bullish", "ts": 10.0},
        {"text": "GME puts short bearish crash", "ts": 0.0},
        {"text": "SPY puts dump short", "ts": 10.0},
    ]
    mentions = ss.extract_ticker_mentions([d["text"] for d in docs])
    sc = ss.score_social(mentions, docs)
    assert sc["GME"]["sentiment"] == pytest.approx(0.0, abs=1e-9) or sc["GME"]["bull"] > 0
    assert sc["SPY"]["sentiment"] < 0          # SPY only bearish words
    assert 0.0 <= sc["GME"]["momentum"] <= 1.0


def test_score_social_wsb_slang_terms_without_ticker_noise():
    docs = [
        {"text": "SPY 0DTE YOLO calls printing", "ts": 10.0},
        {"text": "QQQ puts printing, bulls cooked", "ts": 10.0},
        {"text": "TSLA bagholders cooked, exit liquidity", "ts": 10.0},
        {"text": "IWM diamond hands my calls", "ts": 10.0},
        {"text": "YOLO FD FDS PUTS CALLS", "ts": 10.0},
    ]
    mentions = ss.extract_ticker_mentions([d["text"] for d in docs])
    for sw in ("YOLO", "FD", "FDS", "PUTS", "CALLS"):
        assert sw not in mentions
    sc = ss.score_social(mentions, docs)
    assert sc["SPY"]["sentiment"] > 0
    assert sc["QQQ"]["sentiment"] < 0
    assert sc["TSLA"]["sentiment"] < 0
    assert sc["IWM"]["sentiment"] > 0


def test_fetch_reddit_parses_and_caches(monkeypatch):
    monkeypatch.setattr(ss.requests, "get", lambda *a, **k: _FakeResp(_reddit_payload()))
    posts = ss.fetch_reddit_posts(limit=10)
    assert len(posts) == 4
    assert posts[0]["title"].startswith("GME")
    assert posts[0]["permalink"].startswith("https://www.reddit.com/r/wsb/")
    # second call served from cache even if network now fails
    monkeypatch.setattr(ss.requests, "get", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("net down")))
    assert len(ss.fetch_reddit_posts(limit=10)) == 4


def test_fetch_reddit_fails_closed(monkeypatch):
    def _boom(*a, **k):
        raise ss.requests.RequestException("no network")
    monkeypatch.setattr(ss.requests, "get", _boom)
    assert ss.fetch_reddit_posts(limit=10) == []


def test_fetch_reddit_falls_back_to_atom_feed(monkeypatch):
    """Reddit often blocks anonymous JSON with 403; the public Atom feed keeps live runs usable."""
    atom = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <title>SPY calls into close</title>
        <content type="html">QQQ moon</content>
        <updated>2023-01-15T12:00:00+00:00</updated>
        <author><name>u/tester</name></author>
        <link href="https://www.reddit.com/r/wallstreetbets/comments/abc/test/" />
      </entry>
    </feed>"""

    calls = []

    def _fake_get(url, **kwargs):
        calls.append(url)
        if url.endswith(".json"):
            raise ss.requests.HTTPError("blocked")
        return _FakeResp(atom)

    monkeypatch.setattr(ss.requests, "get", _fake_get)
    posts = ss.fetch_reddit_posts(limit=10)
    assert len(posts) == 1
    assert posts[0]["title"] == "SPY calls into close"
    assert posts[0]["permalink"].startswith("https://www.reddit.com/")
    assert any(url.endswith(".rss") for url in calls)


def test_fetch_x_skips_without_token():
    posts, status = ss.fetch_x_mentions("SPY")
    assert posts == [] and "X_BEARER_TOKEN not set" in status


def test_fetch_x_uses_official_api_with_token(monkeypatch):
    monkeypatch.setenv("X_BEARER_TOKEN", "abc")
    captured = {}

    def _fake_get(url, headers=None, params=None, timeout=None):
        captured["url"] = url
        captured["auth"] = (headers or {}).get("Authorization", "")
        return _FakeResp({"data": [{"text": "SPY 0DTE calls", "created_at": "t", "id": "1"}]})

    monkeypatch.setattr(ss.requests, "get", _fake_get)
    posts, status = ss.fetch_x_mentions("SPY")
    assert status == "ok" and len(posts) == 1
    assert captured["url"].startswith("https://api.twitter.com/2/")
    assert captured["auth"] == "Bearer abc"


# The fixture posts are stamped 2023-11-14; _format_news omits items older than
# NEWS_MAX_AGE_DAYS, so render them as of the day after they were posted.
_RAW_REDDIT_AS_OF = __import__("datetime").date(2023, 11, 15)


def _raw_reddit():
    return [
        {"title": "GME to the moon buy calls", "selftext": "loading SPY too",
         "permalink": "https://www.reddit.com/r/wsb/1", "score": 500, "num_comments": 5,
         "created_utc": 1_700_000_000.0},
        {"title": "the DD on YOLO PUTS", "selftext": "sold THE top",
         "permalink": "https://www.reddit.com/r/wsb/2", "score": 50, "num_comments": 2,
         "created_utc": 1_700_000_500.0},
    ]


def test_normalize_social_items_news_schema():
    items = ss.normalize_social_items(reddit_posts=_raw_reddit())
    assert items, "expected normalized items"
    a = items[0]
    # data/news.py article-dict schema keys present
    for k in ("title", "publisher", "link", "summary", "pub_date", "formatted_date",
              "related_symbols", "api_source"):
        assert k in a, f"missing news-schema key {k}"
    assert a["api_source"] == "reddit_wsb"
    # ticker extraction: GME + SPY captured, stopwords (THE/DD/YOLO/PUTS) excluded
    syms = set(a["related_symbols"]) | set(items[1]["related_symbols"])
    assert "GME" in syms and "SPY" in syms
    assert not ({"THE", "DD", "YOLO", "PUTS"} & syms)


def test_merge_preserves_news_schema_and_includes_social():
    import json as _json

    import pandas as pd
    existing = pd.DataFrame([{"symbol": "AAPL",
                              "news": _json.dumps([{"title": "Apple earnings", "summary": "beat",
                                                    "api_source": "robinhood"}])}])
    items = ss.normalize_social_items(reddit_posts=_raw_reddit())
    merged = ss.merge_social_into_news(existing, ss.social_items_by_symbol(items))
    # schema preserved exactly
    assert list(merged.columns) == ["symbol", "news"]
    by = {r["symbol"]: _json.loads(r["news"]) for _, r in merged.iterrows()}
    # existing AAPL news preserved untouched
    assert any(x.get("api_source") == "robinhood" for x in by["AAPL"])
    # social merged in for a mentioned ticker (e.g. GME or SPY), as reddit_wsb items
    social_syms = [s for s in by if any(x.get("api_source") == "reddit_wsb" for x in by[s])]
    assert "GME" in social_syms or "SPY" in social_syms


def test_social_flows_into_existing_sentiment_context():
    """Normalized social items render in data.sentiment._format_news — the SAME context path
    PortfolioManager active-sleeve sentiment consumes (proves enrichment reaches the substrate)."""
    sentiment = pytest.importorskip("data.sentiment")
    items = ss.normalize_social_items(reddit_posts=_raw_reddit())
    by_sym = ss.social_items_by_symbol(items)
    sym = "GME" if "GME" in by_sym else next(iter(by_sym))
    rendered = sentiment._format_news({sym: by_sym[sym]}, sym, as_of=_RAW_REDDIT_AS_OF)
    assert "GME to the moon" in rendered or by_sym[sym][0]["title"][:20] in rendered


def test_get_news_df_always_enriches_social(monkeypatch):
    """The news pipeline preserves provenance and the allow-list unless enrichment is disabled."""
    import json as _json

    import data.news as news
    import util
    store: dict = {}
    monkeypatch.setattr(news, "read_data_as_pd", lambda ds: store.get(ds))
    monkeypatch.setattr(news, "store_data_as_csv",
                        lambda name, cols, df: store.__setitem__(name, df.copy()))
    monkeypatch.setattr(news, "get_news_for_tickers_by_symbol",
                        lambda tickers, max_articles=3: {
                            "AAPL": [{"title": "Apple earnings", "summary": "beat",
                                      "api_source": "yfinance"}]})
    # Post mentions SPY (core, allowed) + FOMO/GETOUT (all-caps noise, NOT allowed).
    monkeypatch.setattr(ss, "fetch_reddit_posts",
                        lambda **k: [{"title": "SPY calls moon FOMO GETOUT", "selftext": "buy",
                                      "permalink": "u", "score": 9, "num_comments": 1,
                                      "created_utc": 1.7e9}])
    # Force agg_data absent so the allow-list is core_universe (SPY/QQQ) + news symbols (AAPL).
    import data.cache as _cache
    monkeypatch.setattr(_cache, "read_data_as_pd", lambda ds: None)
    monkeypatch.setitem(util.SOCIAL_NEWS_PARAMS, "sources", ["reddit"])
    monkeypatch.setitem(util.SOCIAL_NEWS_PARAMS, "disable_social_news_enrichment", False)

    news.get_news_df(["AAPL"], force_refresh=True)
    rows = {r["symbol"]: _json.loads(r["news"]) for _, r in store["news"].iterrows()}
    assert list(store["news"].columns) == ["symbol", "news"]               # schema preserved
    assert any(a.get("api_source") == "reddit_wsb"
               for a in rows.get("SPY", [])), "SPY social not merged though enrichment is always-on"
    assert any(a.get("api_source") == "yfinance" for a in rows.get("AAPL", [])), "base news lost"
    # false-positive all-caps must NOT create rows (allowed-universe filter)
    assert "FOMO" not in rows and "GETOUT" not in rows, f"false positives leaked: {set(rows)}"

    # explicit opt-out -> unchanged (no social merged)
    monkeypatch.setitem(util.SOCIAL_NEWS_PARAMS, "disable_social_news_enrichment", True)
    news.get_news_df(["AAPL"], force_refresh=True)
    rows2 = {r["symbol"]: _json.loads(r["news"]) for _, r in store["news"].iterrows()}
    assert not any(a.get("api_source") == "reddit_wsb"
                   for items in rows2.values() for a in items), \
        "social merged despite disable_social_news_enrichment"


def test_fetch_reddit_uses_official_oauth_when_creds_present(monkeypatch):
    """When REDDIT_CLIENT_ID/SECRET are set, fetch goes through the official OAuth app-only API
    (oauth.reddit.com with a bearer token) and never touches the anonymous JSON endpoint."""
    monkeypatch.setenv("REDDIT_CLIENT_ID", "cid")
    monkeypatch.setenv("REDDIT_CLIENT_SECRET", "secret")
    monkeypatch.setenv("REDDIT_USER_AGENT", "daily-investor-test/1.0")
    calls: dict = {"token_auth": None, "get_urls": [], "bearer": None}

    def _fake_post(url, auth=None, data=None, headers=None, timeout=None):
        calls["token_auth"] = auth
        assert url == ss._REDDIT_TOKEN_URL
        assert data == {"grant_type": "client_credentials"}
        return _FakeResp({"access_token": "tok123", "token_type": "bearer"})

    def _fake_get(url, headers=None, params=None, timeout=None):
        calls["get_urls"].append(url)
        calls["bearer"] = (headers or {}).get("Authorization")
        return _FakeResp({"data": {"children": [
            {"data": {"title": "SPY calls", "selftext": "buy", "score": 12, "num_comments": 3,
                      "permalink": "/r/wsb/o", "created_utc": 1.7e9, "author": "u/x"}}]}})

    monkeypatch.setattr(ss.requests, "post", _fake_post)
    monkeypatch.setattr(ss.requests, "get", _fake_get)

    posts = ss.fetch_reddit_posts(limit=10)
    assert calls["token_auth"] == ("cid", "secret")
    assert calls["bearer"] == "bearer tok123"
    assert any("oauth.reddit.com" in u for u in calls["get_urls"]), calls["get_urls"]
    assert not any(u.endswith(".json") for u in calls["get_urls"]), "anonymous JSON must be skipped"
    assert len(posts) == 1 and posts[0]["title"] == "SPY calls"
    assert posts[0]["api_source"] == "reddit_oauth" and posts[0]["score"] == 12


def test_fetch_reddit_oauth_falls_back_to_public_json_on_token_error(monkeypatch):
    """If OAuth creds are present but the token call fails, fetch falls back to public JSON
    (then Atom/RSS). Proves the fallback ORDER without requiring a browser/HTML path."""
    monkeypatch.setenv("REDDIT_CLIENT_ID", "cid")
    monkeypatch.setenv("REDDIT_CLIENT_SECRET", "secret")

    def _boom_post(*a, **k):
        raise ss.requests.HTTPError("401 unauthorized")

    def _fake_get(url, headers=None, params=None, timeout=None):
        assert url.endswith(".json"), f"should hit public JSON, got {url}"
        return _FakeResp({"data": {"children": [
            {"data": {"title": "QQQ puts", "selftext": "", "score": 5, "num_comments": 1,
                      "permalink": "/r/wsb/j", "created_utc": 1.7e9}}]}})

    monkeypatch.setattr(ss.requests, "post", _boom_post)
    monkeypatch.setattr(ss.requests, "get", _fake_get)

    posts = ss.fetch_reddit_posts(limit=10)
    assert len(posts) == 1 and posts[0]["title"] == "QQQ puts"
    assert posts[0]["api_source"] == "reddit_json"


def _comments_payload():
    """Reddit /comments/{id} JSON shape: [post_listing, comments_listing]."""
    return [
        {"kind": "Listing", "data": {"children": [{"kind": "t3", "data": {"id": "abc"}}]}},
        {"kind": "Listing", "data": {"children": [
            {"kind": "t1", "data": {"body": "SPY calls printing today", "score": 42, "author": "u/a"}},
            {"kind": "t1", "data": {"body": "loading QQQ puts", "score": 7, "author": "u/b"}},
            {"kind": "more", "data": {"children": ["x1", "x2"]}},   # load-more node — must be skipped
        ]}},
    ]


def test_fetch_reddit_comments_parses(monkeypatch):
    """Comments fetch parses top-level (t1) comment bodies/scores and skips load-more nodes."""
    monkeypatch.setattr(ss.requests, "get", lambda *a, **k: _FakeResp(_comments_payload()))
    comments = ss.fetch_reddit_comments("abc", limit=5)
    assert len(comments) == 2, comments
    assert comments[0]["body"].startswith("SPY calls") and comments[0]["score"] == 42
    assert all("body" in c and c["body"] for c in comments)


def test_fetch_reddit_comments_fail_closed(monkeypatch):
    """Comments fetch fails closed: network error → []; empty id → [] with no request at all."""
    def _boom(*a, **k):
        raise ss.requests.RequestException("no net")
    monkeypatch.setattr(ss.requests, "get", _boom)
    assert ss.fetch_reddit_comments("abc") == []
    assert ss.fetch_reddit_comments("") == []
    assert ss.fetch_reddit_comments("abc", allow_fetch=False) == []


def test_fold_comments_into_posts(monkeypatch):
    """Top comments are folded into the top posts' selftext (bounded), posts without an id are
    left untouched, and the originals are not mutated."""
    monkeypatch.setattr(ss, "fetch_reddit_comments",
                        lambda pid, limit=5, allow_fetch=True: [
                            {"body": "buy SPY calls", "score": 10, "author": "u/a"}])
    posts = [{"id": "p1", "title": "SPY thread", "selftext": "base", "score": 100},
             {"id": "", "title": "no id", "selftext": "x", "score": 5}]
    out = ss._fold_comments_into_posts(posts, top_posts=3, per_post=5, allow_fetch=True)
    assert "Top comments: buy SPY calls" in out[0]["selftext"]
    assert out[0]["comments_sampled"] == 1
    assert out[1]["selftext"] == "x" and "comments_sampled" not in out[1]
    assert posts[0]["selftext"] == "base", "original post must not be mutated"


def test_enrich_folds_comments_when_enabled(monkeypatch):
    """When reddit_comments_enrich is on, comment text is folded into the post → it reaches the
    news substrate and its tickers (e.g. QQQ from a comment) surface as related symbols."""
    import json as _json

    import data.cache as _cache
    monkeypatch.setattr(ss, "fetch_reddit_posts",
                        lambda **k: [{"id": "p1", "title": "SPY calls", "selftext": "",
                                      "permalink": "u", "score": 50, "num_comments": 9,
                                      "created_utc": 1.7e9}])
    monkeypatch.setattr(ss, "fetch_reddit_comments",
                        lambda pid, limit=5, allow_fetch=True: [
                            {"body": "QQQ puts too", "score": 3, "author": "u/z"}])
    monkeypatch.setattr(_cache, "read_data_as_pd", lambda ds: None)
    merged = ss.enrich_news_with_social(news_df=None, allow_fetch=True, params={
        "sources": ["reddit"], "core_universe": ["SPY", "QQQ"],
        "reddit_comments_enrich": True, "reddit_comments_top_posts": 3,
        "reddit_comments_per_post": 5})
    rows = {r["symbol"]: _json.loads(r["news"]) for _, r in merged.iterrows()}
    spy_summary = " ".join(a.get("summary", "") for a in rows.get("SPY", []))
    assert "Top comments: QQQ puts too" in spy_summary, rows
    assert "QQQ" in rows, "ticker from a folded comment should surface as a related symbol"


def test_enrich_skips_comments_when_disabled(monkeypatch):
    """Default off: comments are NOT fetched/folded unless reddit_comments_enrich is true."""
    monkeypatch.setattr(ss, "fetch_reddit_posts",
                        lambda **k: [{"id": "p1", "title": "SPY calls", "selftext": "",
                                      "permalink": "u", "score": 50, "num_comments": 9,
                                      "created_utc": 1.7e9}])

    def _must_not_call(*a, **k):
        raise AssertionError("comments fetched while reddit_comments_enrich is off")
    monkeypatch.setattr(ss, "fetch_reddit_comments", _must_not_call)
    import data.cache as _cache
    monkeypatch.setattr(_cache, "read_data_as_pd", lambda ds: None)
    merged = ss.enrich_news_with_social(news_df=None, allow_fetch=True, params={
        "sources": ["reddit"], "core_universe": ["SPY", "QQQ"]})  # reddit_comments_enrich absent → off
    assert "SPY" in {r["symbol"] for _, r in merged.iterrows()}


def test_spam_predicates_are_transparent():
    """_is_spam / _has_options_context are simple inspectable rules: promo/scam, off-topic crypto
    (unless options-focused), and shotgun cashtag/@ spam are flagged; legit options tweets aren't."""
    assert ss._is_spam("Join my Telegram for VIP 0DTE signals 100X gains")
    assert ss._is_spam("BTC to the moon — buy bitcoin now, crypto season")        # crypto, no opts
    assert ss._is_spam("Class action: investors who purchased $QQQ — law firm")   # legal blast
    assert ss._is_spam("$AAA $BBB $CCC $DDD $EEE $FFF $GGG all squeezing")         # shotgun cashtags
    assert not ss._is_spam("SPY 0DTE calls into FOMC, watching the 540 strike")
    assert not ss._is_spam("hedging my SPY puts against BTC exposure")            # crypto + options
    assert ss._has_options_context("buying SPY puts at the 540 strike")
    assert not ss._has_options_context("SPY is a great long-term hold")


def test_quality_filter_drops_spam_and_dedupes_keeps_legit():
    """Drop promo/legal spam and near-duplicates, not ordinary market discussion."""
    docs = [
        {"text": "Join my Telegram VIP for free signals 100X gains $SPY", "id": 1},
        {"text": "Class action lawsuit: investors who purchased $QQQ may recover", "id": 2},
        {"text": "Risk management is essential whenever you trade SPY and QQQ", "id": 3},  # no opts
        {"text": "SPY 0DTE calls ripping into the close, 540 strike", "id": 4},
        {"text": "SPY 0DTE calls ripping into the close, 540 strike!!!", "id": 5},  # near-dup of 4
    ]
    kept = ss._quality_filter(docs, lambda d: d["text"])
    assert [d["id"] for d in kept] == [3, 4]


def test_enrichment_does_not_inject_spam(monkeypatch):
    """Active-sleeve news enrichment drops promo spam (Telegram/100X) before merging, so the
    sentiment substrate never carries it — but keeps a legitimate SPY options post."""
    import json as _json

    import data.cache as _cache
    monkeypatch.setattr(ss, "fetch_reddit_posts", lambda **k: [
        {"id": "a", "title": "Join my Telegram VIP free SPY signals 100X", "selftext": "",
         "permalink": "u1", "score": 9, "num_comments": 1, "created_utc": 1.7e9},
        {"id": "b", "title": "SPY breakout, buying calls", "selftext": "long SPY",
         "permalink": "u2", "score": 20, "num_comments": 2, "created_utc": 1.7e9},
    ])
    monkeypatch.setattr(_cache, "read_data_as_pd", lambda ds: None)
    merged = ss.enrich_news_with_social(news_df=None, allow_fetch=True, params={
        "sources": ["reddit"], "core_universe": ["SPY", "QQQ"]})
    rows = {r["symbol"]: _json.loads(r["news"]) for _, r in merged.iterrows()}
    titles = " ".join(a.get("title", "") for a in rows.get("SPY", [])).lower()
    assert "telegram" not in titles and "100x" not in titles, titles
    assert "breakout" in titles, titles   # the legitimate options post survives


def test_formatted_sentiment_includes_source_provenance_uniformly():
    """data.sentiment._format_news must render social items UNIFORMLY as articles: it surfaces
    source/provenance (api_source, link), raw engagement counts, and the title/summary text — but
    must NOT inject a precomputed social bullish/bearish label or net score, so the LLM judges
    social and news together from raw text rather than a separate aggregated social signal."""
    sentiment = pytest.importorskip("data.sentiment")
    items = ss.normalize_social_items(reddit_posts=_raw_reddit())
    by_sym = ss.social_items_by_symbol(items)
    sym = "GME" if "GME" in by_sym else next(iter(by_sym))
    rendered = sentiment._format_news({sym: by_sym[sym]}, sym, as_of=_RAW_REDDIT_AS_OF)
    # provenance is visible (source + link + factual engagement counts)
    assert "Source: reddit_wsb" in rendered, rendered
    assert "Engagement:" in rendered and "upvotes" in rendered, rendered
    assert "Link:" in rendered and "reddit.com" in rendered, rendered
    # but NO precomputed social sentiment label / net is fed to the active-sleeve prompt
    # (raw title/summary text may say anything — we only assert our injected verdict is gone)
    assert "Social:" not in rendered, rendered
    assert "net=" not in rendered, rendered


def test_normalized_social_item_has_no_precomputed_sentiment():
    """The normalized article dict carries factual provenance only — no social_sentiment/social_net
    fields — so there is a single uniform article shape and no separate social aggregation path."""
    items = ss.normalize_social_items(reddit_posts=_raw_reddit())
    assert items
    for a in items:
        assert "social_sentiment" not in a and "social_net" not in a, a
        assert a["api_source"] == "reddit_wsb"
        assert isinstance(a.get("engagement"), dict)


def test_x_normalized_pub_date_reflects_created_at():
    """X items must carry the tweet's created_at as pub_date (not 'now') so enriched news is
    time-correct for the active-sleeve sentiment substrate."""
    items = ss.normalize_social_items(
        x_posts=[{"text": "SPY 0DTE calls", "created_at": "2023-01-15T12:00:00.000Z", "id": "1"}])
    assert items and items[0]["api_source"] == "x"
    assert items[0]["pub_date"].startswith("2023-01-15"), items[0]["pub_date"]


def test_reddit_rss_updated_parses_timestamp():
    """Atom <updated> must parse to a real created_utc so RSS-fallback posts are day-of filterable."""
    atom = ('<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom">'
            '<entry><title>SPY calls</title><updated>2025-06-14T12:00:00+00:00</updated>'
            '<link href="https://www.reddit.com/r/wsb/z"/></entry></feed>')
    posts = ss._parse_reddit_rss(atom, 10)
    assert posts and posts[0]["created_utc"] > 0
    import datetime as _dt
    got = _dt.datetime.fromtimestamp(posts[0]["created_utc"], _dt.timezone.utc).date().isoformat()
    assert got == "2025-06-14", got


def test_hardening_lowercase_cashtags_normalized():
    """(3) Lowercase cashtags '$spy $qqq' normalize to SPY/QQQ; plain lowercase words do not."""
    c = ss.extract_ticker_mentions(["$spy and $qqq are ripping", "AAPL too"])
    assert c["SPY"] == 1 and c["QQQ"] == 1 and c["AAPL"] == 1
    assert "SPY" not in ss.extract_ticker_mentions(["i spy with my little eye"])
    assert ss._tickers_in("$spy calls", allowed={"SPY"}) == ["SPY"]


def test_reddit_comments_uses_oauth_bearer_when_creds_present(monkeypatch):
    """Verify the existing requests-OAuth path: with creds, comments are fetched from
    oauth.reddit.com/comments/{id} with a bearer header (same app-only flow PRAW uses) — so PRAW
    is unnecessary for this. No username/password; read-only application-only."""
    captured = {}

    def fake_get(url, headers=None, params=None, timeout=None):
        captured["url"], captured["headers"] = url, headers or {}
        return _FakeResp([{}, {"data": {"children": [
            {"kind": "t1", "data": {"body": "SPY 0dte calls", "score": 3, "author": "u"}}]}}])

    monkeypatch.setattr(ss, "_reddit_oauth_token", lambda: "TKN")
    monkeypatch.setattr(ss.requests, "get", fake_get)
    out = ss.fetch_reddit_comments("1u85wuy", limit=5, allow_fetch=True)
    assert out and out[0]["body"].startswith("SPY")
    assert captured["url"] == "https://oauth.reddit.com/comments/1u85wuy"
    assert captured["headers"].get("Authorization") == "bearer TKN"


def test_reddit_comments_public_json_without_creds(monkeypatch):
    """Without creds, it falls back to public JSON (no bearer) — the path that 403s server-side,
    which is exactly why REDDIT_CLIENT_ID/SECRET are needed for reliable daily-thread comments."""
    captured = {}

    def fake_get(url, headers=None, params=None, timeout=None):
        captured["url"] = url
        return _FakeResp([{}, {"data": {"children": []}}])

    monkeypatch.setattr(ss, "_reddit_oauth_token", lambda: None)
    monkeypatch.setattr(ss.requests, "get", fake_get)
    ss.fetch_reddit_comments("xyz789", limit=3, allow_fetch=True)
    assert captured["url"] == "https://www.reddit.com/comments/xyz789.json"


def test_no_praw_dependency_added():
    """Option A stays dependency-light: no PRAW import in the module (requests OAuth only)."""
    import inspect
    src = inspect.getsource(ss)
    assert "import praw" not in src and "from praw" not in src


def test_reddit_comments_bearer_token_path(monkeypatch):
    """Explicit bearer arg hits oauth.reddit.com/comments/{id} with 'Authorization: Bearer <token>'
    and never leaks the token into the returned comments."""
    captured = {}

    def fake_get(url, headers=None, params=None, timeout=None):
        captured["url"], captured["headers"] = url, headers or {}
        return _FakeResp([{}, {"data": {"children": [
            {"kind": "t1", "data": {"body": "$QQQ 0dte calls", "score": 2, "author": "u"}}]}}])

    monkeypatch.setattr(ss, "_reddit_oauth_token", lambda: None)   # no app creds
    monkeypatch.setattr(ss.requests, "get", fake_get)
    token = "tok_v2_SECRET_abc123"
    out = ss.fetch_reddit_comments("1u9240r", limit=100, allow_fetch=True, bearer_token=token)
    assert out and out[0]["body"].startswith("$QQQ")
    assert captured["url"] == "https://oauth.reddit.com/comments/1u9240r"
    assert captured["headers"].get("Authorization") == f"Bearer {token}"
    assert token not in str(out)   # token never in returned data


def test_reddit_comments_auth_order_app_over_bearer(monkeypatch):
    """Fetch order: app OAuth preferred over bearer when app creds exist; bearer used when absent."""
    captured = {}

    def fake_get(url, headers=None, params=None, timeout=None):
        captured["auth"] = (headers or {}).get("Authorization")
        return _FakeResp([{}, {"data": {"children": []}}])

    monkeypatch.setattr(ss.requests, "get", fake_get)
    monkeypatch.setattr(ss, "_reddit_oauth_token", lambda: "APPTOKEN")   # app creds present
    ss.fetch_reddit_comments("a1", allow_fetch=True, bearer_token="BEARERTOK")
    assert captured["auth"] == "bearer APPTOKEN"     # app OAuth wins
    monkeypatch.setattr(ss, "_reddit_oauth_token", lambda: None)         # no app creds
    ss.fetch_reddit_comments("a2", allow_fetch=True, bearer_token="BEARERTOK")
    assert captured["auth"] == "Bearer BEARERTOK"    # explicit bearer used


def test_engagement_weight_bounded_and_monotone():
    """Upvote weight is 1.0 at score 0 (X posts / new comments), strictly increasing, and log-damped
    so a viral comment lifts but never swamps: +5000 stays under 5x a single ignored doc."""
    assert ss.engagement_weight(0) == pytest.approx(1.0)
    assert ss.engagement_weight(-50) == pytest.approx(1.0)        # net-negative floored (dropped upstream)
    assert ss.engagement_weight(9) == pytest.approx(2.0)
    assert ss.engagement_weight(99) == pytest.approx(3.0)
    assert ss.engagement_weight(1) < ss.engagement_weight(42) < ss.engagement_weight(5000)
    assert ss.engagement_weight(5000) < 5.0                       # damped, not unbounded


def test_parse_comments_captures_vote_signals(monkeypatch):
    """The comment parser captures the vote signals upvote-scoring needs: score, score_hidden, and
    controversiality (defaulting safely when Reddit omits them)."""
    payload = [
        {"kind": "Listing", "data": {"children": []}},
        {"kind": "Listing", "data": {"children": [
            {"kind": "t1", "data": {"body": "SPY calls", "score": 42,
                                    "score_hidden": True, "controversiality": 1, "author": "u/a"}},
            {"kind": "t1", "data": {"body": "QQQ puts", "score": -8, "author": "u/b"}},
        ]}},
    ]
    monkeypatch.setattr(ss.requests, "get", lambda *a, **k: _FakeResp(payload))
    c = ss.fetch_reddit_comments("abc", limit=5)
    assert c[0]["score_hidden"] is True and c[0]["controversiality"] == 1
    assert c[1]["score"] == -8 and c[1]["score_hidden"] is False and c[1]["controversiality"] == 0


def test_recency_weight_monotone_and_bounded():
    """Newest doc weighs 1.0; older docs decay (half every 2h) but never below the floor; missing ts
    or no anchor → neutral 1.0."""
    ref = 100_000.0
    assert ss._recency_weight(ref, ref) == pytest.approx(1.0)            # newest
    assert ss._recency_weight(ref - 7200, ref) == pytest.approx(0.5)     # one half-life older
    assert ss._recency_weight(ref - 14400, ref) == pytest.approx(0.25)   # two half-lives older
    assert ss._recency_weight(0, ref) == 1.0                             # no ts → neutral
    assert ss._recency_weight(ref - 10**9, ref) == pytest.approx(0.1)    # floored, not ~0


def test_fetch_reddit_comments_paginates_more(monkeypatch):
    """fetch_reddit_comments auto-follows 'more' links (morechildren) so a thread larger than one
    page is fully read — the caller never manages pagination."""
    listing = [
        {"kind": "Listing", "data": {"children": [{"kind": "t3", "data": {"id": "abc"}}]}},
        {"kind": "Listing", "data": {"children": [
            {"kind": "t1", "data": {"body": "first page comment", "score": 5, "author": "u/a"}},
            {"kind": "more", "data": {"children": ["m1", "m2"]}},
        ]}},
    ]
    paged = {"json": {"data": {"things": [
        {"kind": "t1", "data": {"body": "paged comment one", "score": 3, "author": "u/b"}},
        {"kind": "t1", "data": {"body": "paged comment two", "score": 2, "author": "u/c"}},
    ]}}}
    monkeypatch.setattr(ss.requests, "get",
                        lambda url, *a, **k: _FakeResp(paged if "morechildren" in url else listing))
    comments = ss.fetch_reddit_comments("abc", limit=100)
    assert [c["body"] for c in comments] == [
        "first page comment", "paged comment one", "paged comment two"]


def test_fetch_reddit_comments_pagination_fail_closed(monkeypatch):
    """If a morechildren page errors, paging stops and the comments already read are kept (never
    drops back to empty)."""
    listing = [
        {"kind": "Listing", "data": {"children": []}},
        {"kind": "Listing", "data": {"children": [
            {"kind": "t1", "data": {"body": "page one only", "score": 4, "author": "u/a"}},
            {"kind": "more", "data": {"children": ["m1"]}},
        ]}},
    ]

    def flaky_get(url, *a, **k):
        if "morechildren" in url:
            raise ss.requests.RequestException("boom")
        return _FakeResp(listing)

    monkeypatch.setattr(ss.requests, "get", flaky_get)
    comments = ss.fetch_reddit_comments("abc", limit=100)
    assert [c["body"] for c in comments] == ["page one only"]


def test_comment_dict_captures_created_utc(monkeypatch):
    """created_utc is parsed onto each comment so recency weighting has a real timestamp."""
    payload = [
        {"kind": "Listing", "data": {"children": []}},
        {"kind": "Listing", "data": {"children": [
            {"kind": "t1", "data": {"body": "SPY calls", "score": 1, "created_utc": 1_700_000_123.0,
                                    "author": "u/a"}},
        ]}},
    ]
    monkeypatch.setattr(ss.requests, "get", lambda *a, **k: _FakeResp(payload))
    c = ss.fetch_reddit_comments("abc", limit=5)
    assert c[0]["created_utc"] == 1_700_000_123.0


def test_no_cookie_secrets_used():
    """Hard rule: the module never uses cookies, a cookie env secret, or the cookie/csrf token-mint
    endpoint — official OAuth + explicit bearer arg only."""
    import inspect
    src = inspect.getsource(ss)
    assert "cookies=" not in src
    assert "REDDIT_COOKIE" not in src
    assert '"Cookie"' not in src and "'Cookie'" not in src
    assert "shreddit/token" not in src   # no automatic cookie/csrf token minting


def test_social_news_config_keeps_legacy_enrichment_settings():
    from config.manager import ConfigManager

    legacy = {"sources": ["reddit", "x"], "disable_social_news_enrichment": True}
    migrated = ConfigManager.from_dict({"options_social": legacy}).social_news
    assert migrated.sources == ("reddit", "x")
    assert migrated.disable_social_news_enrichment
    current = ConfigManager.from_dict({
        "options_social": legacy,
        "social_news": {"reddit_comments_top_posts": 2},
    }).social_news
    assert current.reddit_comments_top_posts == 2
    assert not current.disable_social_news_enrichment
