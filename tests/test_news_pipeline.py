"""News stage: source fallback without sleep ladders, per-ticker freshness cache,
priority/tail tiering, and the degraded-scrape guard.

Everything runs offline: the two news sources and social enrichment are stubbed,
and the autouse ``isolate_data_writers`` fixture points the CSV cache (and therefore
the news fetch-state sidecar) at a per-test tmp dir.
"""

from __future__ import annotations

import json
import os
import time

import pandas as pd
import pytest

import data.news as news


def _article(title: str, **extra) -> dict:
    return {"title": title, "publisher": "T", "link": f"https://x/{title}", **extra}


@pytest.fixture
def sources(monkeypatch):
    """Stub both sources + sleeps. Returns a recorder the test configures."""

    class Rec:
        yf_calls: list[str] = []
        rh_calls: list[str] = []
        sleeps: list[float] = []
        yf = staticmethod(lambda t: [])
        rh = staticmethod(lambda t: [])

    rec = Rec()
    rec.yf_calls, rec.rh_calls, rec.sleeps = [], [], []

    def _yf(ticker, max_articles):
        rec.yf_calls.append(ticker)
        return rec.yf(ticker)

    def _rh(ticker, max_articles):
        rec.rh_calls.append(ticker)
        return rec.rh(ticker)

    monkeypatch.setattr(news, "_yfinance_news", _yf)
    monkeypatch.setattr(news, "_robinhood_news", _rh)
    monkeypatch.setattr(news.time, "sleep", lambda s: rec.sleeps.append(s))
    # The rate-limit backoff is an interruptible wait on the cancel flag.
    monkeypatch.setattr(news._CANCEL, "wait", lambda s: rec.sleeps.append(s) or False)
    news._CANCEL.clear()
    news._YF_BREAKER.reset()
    yield rec
    news._YF_BREAKER.reset()


# ---------------------------------------------------------------------------
# Per-ticker fetch: no sleep ladder, one request per source
# ---------------------------------------------------------------------------


def test_empty_yfinance_answer_falls_through_to_robinhood_without_sleeping(sources):
    sources.rh = lambda t: [_article("from robinhood", related_symbols=["MSFT"])]

    out = news._fetch_news_with_retry("AAPL", 3)

    assert [a["title"] for a in out] == ["from robinhood"]
    assert out[0]["related_symbols"] == ["MSFT"]
    assert sources.yf_calls == ["AAPL"], "an empty answer must not be retried"
    assert sources.rh_calls == ["AAPL"]
    assert sources.sleeps == []


def test_yfinance_hit_never_asks_robinhood(sources):
    sources.yf = lambda t: [_article("from yahoo")]

    out = news._fetch_news_with_retry("AAPL", 3)

    assert [a["title"] for a in out] == ["from yahoo"]
    assert sources.rh_calls == [] and sources.sleeps == []


def test_no_news_anywhere_costs_one_request_per_source(sources):
    assert news._fetch_news_with_retry("ZZZZ", 3) == []
    assert sources.yf_calls == ["ZZZZ"] and sources.rh_calls == ["ZZZZ"]
    assert sources.sleeps == []


def test_generic_yfinance_error_goes_straight_to_robinhood(sources):
    def boom(t):
        raise ValueError("Expecting value: line 1 column 1 (char 0)")

    sources.yf = boom
    sources.rh = lambda t: [_article("rh")]

    out = news._fetch_news_with_retry("AAPL", 3)

    assert [a["title"] for a in out] == ["rh"]
    assert sources.yf_calls == ["AAPL"] and sources.rh_calls == ["AAPL"]
    assert sources.sleeps == []


def test_rate_limit_backs_off_once_then_retries(sources):
    answers = iter([RuntimeError("Too Many Requests. Rate limited."), [_article("yahoo")]])

    def flaky(t):
        nxt = next(answers)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    sources.yf = flaky

    out = news._fetch_news_with_retry("AAPL", 3)

    assert [a["title"] for a in out] == ["yahoo"]
    assert len(sources.sleeps) == 1 and 3 <= sources.sleeps[0] <= 7
    assert sources.rh_calls == []


def test_breaker_skips_dead_yfinance_then_probes_and_recovers(sources):
    def boom(t):
        raise ValueError("faulty response")

    sources.yf = boom
    sources.rh = lambda t: [_article("rh")]

    n_dead = news.YF_BREAKER_THRESHOLD
    for i in range(n_dead):
        news._fetch_news_with_retry(f"D{i}", 3)
    assert len(sources.yf_calls) == n_dead and news._YF_BREAKER.is_open

    # Open: the next probe_every-1 tickers never touch yfinance, and never sleep.
    for i in range(news.YF_PROBE_EVERY - 1):
        assert news._fetch_news_with_retry(f"S{i}", 3), "Robinhood still serves the ticker"
    assert len(sources.yf_calls) == n_dead
    assert sources.sleeps == []

    # The probe_every-th ticker probes; yfinance is back, so the breaker closes.
    sources.yf = lambda t: [_article("yahoo is back")]
    assert news._fetch_news_with_retry("PROBE", 3)[0]["title"] == "yahoo is back"
    assert not news._YF_BREAKER.is_open
    news._fetch_news_with_retry("NEXT", 3)
    assert sources.yf_calls[-2:] == ["PROBE", "NEXT"]


def test_rate_limited_source_does_not_sleep_once_breaker_is_open(sources):
    def limited(t):
        raise RuntimeError("Too Many Requests. Rate limited. Try after a while.")

    sources.yf = limited
    for i in range(news.YF_BREAKER_THRESHOLD * 3):
        news._fetch_news_with_retry(f"T{i}", 3)
    # Backoffs happen only while the breaker is still closed.
    assert len(sources.sleeps) < news.YF_BREAKER_THRESHOLD
    assert news._YF_BREAKER.is_open


# ---------------------------------------------------------------------------
# Failure vs "no news": None is a failure signal, [] is an answer
# ---------------------------------------------------------------------------


def test_both_sources_failing_returns_none_not_empty(sources):
    def boom(t):
        raise ValueError("connection reset")

    sources.yf = boom
    sources.rh = lambda t: None  # _robinhood_news returns None on any error

    assert news._fetch_news_with_retry("AAPL", 3) is None


def test_yfinance_empty_answer_survives_robinhood_failure(sources):
    # yfinance ANSWERED "no articles"; a Robinhood error must not turn that
    # genuine answer into a failure signal.
    sources.rh = lambda t: None

    assert news._fetch_news_with_retry("AAPL", 3) == []


def test_failed_fetch_keeps_prior_articles_and_is_not_stamped():
    now = 1_000_000.0
    prev = {"AAPL": [_article("kept")]}
    state = {"AAPL": now - 3600.0}
    out = news._merge_fetched({"AAPL": None}, prev, state, now)
    assert [a["title"] for a in out["AAPL"]] == ["kept"]
    # Not re-stamped: the next scrape must retry this symbol.
    assert state["AAPL"] == now - 3600.0


def test_failed_fetch_without_history_yields_empty_and_no_stamp():
    state: dict[str, float] = {}
    out = news._merge_fetched({"NEWCO": None}, {}, state, 1_000_000.0)
    assert out["NEWCO"] == []
    assert "NEWCO" not in state


def test_failed_fetch_drops_articles_older_than_feed_window():
    now = 1_000_000.0
    stale = now - (news.NEWS_STALE_MAX_HOURS + 1) * 3600.0
    prev = {"AAPL": [_article("too old")]}
    state = {"AAPL": stale}
    out = news._merge_fetched({"AAPL": None}, prev, state, now)
    assert out["AAPL"] == []
    assert state["AAPL"] == stale  # still unstamped — retried next run


# ---------------------------------------------------------------------------
# Tier selection + cache freshness
# ---------------------------------------------------------------------------


def test_plan_fetches_priority_first_and_only_stale_tail():
    now = 1_000_000.0
    ttl = news.NEWS_TAIL_TTL_HOURS
    fresh = now - (ttl - 1) * 3600
    expired = now - (ttl + 1) * 3600
    prev = {s: [] for s in ("HELD", "FRESH", "OLD", "NEVER")}
    state = {"HELD": fresh, "FRESH": fresh, "OLD": expired, "GONE": fresh}

    to_fetch, reuse = news._plan_news_fetch(
        ["FRESH", "OLD", "HELD", "NEVER", "GONE"], {"HELD"}, state, prev, now, ttl
    )

    assert to_fetch[0] == "HELD", "priority tier is fetched first even when its cache is fresh"
    assert set(to_fetch) == {"HELD", "OLD", "NEVER", "GONE"}
    assert reuse == ["FRESH"]


def test_plan_ttl_boundary_and_zero_ttl():
    now = 1_000_000.0
    ttl = news.NEWS_TAIL_TTL_HOURS
    prev = {"A": []}
    just_inside = {"A": now - ttl * 3600 + 1}
    exactly_expired = {"A": now - ttl * 3600}

    assert news._plan_news_fetch(["A"], set(), just_inside, prev, now, ttl) == ([], ["A"])
    assert news._plan_news_fetch(["A"], set(), exactly_expired, prev, now, ttl) == (["A"], [])
    # TTL 0 (NEWS_FORCE_REFETCH / NEWS_TAIL_TTL_HOURS=0) re-fetches everything.
    assert news._plan_news_fetch(["A"], set(), just_inside, prev, now, 0.0) == (["A"], [])


def test_priority_tier_is_held_plus_entry_ladder_plus_top_n(monkeypatch):
    from util import CANDIDATE_SELECTION_PARAMS, METRIC_THRESHOLD

    override = CANDIDATE_SELECTION_PARAMS.get("entry_threshold_override")
    rungs = [override if override is not None else METRIC_THRESHOLD]
    rungs += list(CANDIDATE_SELECTION_PARAMS.get("fallback_thresholds", []))
    floor = min(float(r) for r in rungs)
    assert news._entry_floor() == pytest.approx(floor)

    monkeypatch.setattr(news, "NEWS_PRIORITY_TOP_N", 2)
    rb = pd.DataFrame(
        {
            "symbol": ["AT_FLOOR", "ABOVE", "TOP2", "LOW", "UNSCORED"],
            "value_metric": [floor, floor + 0.2, floor - 0.01, floor - 1.0, None],
        }
    )

    prio = news._priority_tickers(rb, held={"HELDX"})

    # held always; every name at/above the lowest entry rung (even beyond top-N).
    assert {"HELDX", "AT_FLOOR", "ABOVE"} <= prio
    assert "LOW" not in prio and "UNSCORED" not in prio
    # top-N is by score: with N=2 it is ABOVE + AT_FLOOR, so TOP2 stays out…
    assert "TOP2" not in prio
    # …and with N=3 the margin pulls in the best name below the floor.
    monkeypatch.setattr(news, "NEWS_PRIORITY_TOP_N", 3)
    assert "TOP2" in news._priority_tickers(rb, held=set())


def test_priority_tier_without_scores_is_just_held():
    assert news._priority_tickers(None, {"A"}) == {"A"}
    assert news._priority_tickers(pd.DataFrame({"symbol": ["B"]}), {"A"}) == {"A"}


# ---------------------------------------------------------------------------
# get_news_df end to end (tmp data dir, stubbed fetcher)
# ---------------------------------------------------------------------------


@pytest.fixture
def pipeline(monkeypatch, tmp_path):
    """A tiny universe on disk + a recording fetcher. PRIO clears the live entry
    floor; TAIL*/EMPTY do not; HELDTHIN is held but below the news volume filter."""
    from data.cache import store_data_as_csv

    monkeypatch.delenv("NEWS_FORCE_REFETCH", raising=False)
    monkeypatch.delenv("SKIP_FETCH_NEWS", raising=False)
    monkeypatch.delenv("NEWS_TAIL_TTL_HOURS", raising=False)
    monkeypatch.setattr(news.sys, "argv", ["pytest"])
    monkeypatch.setattr(news, "NEWS_PRIORITY_TOP_N", 1)
    monkeypatch.setattr(news, "_enrich_news_with_social", lambda df: df)
    # The whole-scrape reuse window would short-circuit every second call in a test.
    monkeypatch.setattr(news, "read_recent_data_as_pd", lambda ds, hrs: None)

    floor = news._entry_floor()
    tail = [f"TAIL{i}" for i in range(news.NEWS_GUARD_MIN_SAMPLE + 10)]
    symbols = ["PRIO", *tail, "EMPTY", "HELDTHIN", "THIN"]
    store_data_as_csv(
        "robinhood_data",
        [],
        pd.DataFrame(
            {
                "symbol": symbols,
                "volume": [1e6] * (len(symbols) - 2) + [10, 10],
                "value_metric": [floor + 0.1] + [floor - 0.5] * (len(symbols) - 1),
            }
        ),
    )
    store_data_as_csv("holdings", [], pd.DataFrame({"symbol": ["HELDTHIN"]}))

    class P:
        calls: list[list[str]] = []
        version = 1
        empty: set[str] = {"EMPTY"}
        all_empty = False

    p = P()
    p.calls = []
    p.symbols, p.tail, p.tmp = symbols, tail, tmp_path

    def fake_fetch(tickers, max_articles=3):
        p.calls.append(list(tickers))
        if p.all_empty:
            return {t: [] for t in tickers}
        return {t: ([] if t in p.empty else [_article(f"{t} v{p.version}")]) for t in tickers}

    monkeypatch.setattr(news, "get_news_for_tickers_by_symbol", fake_fetch)

    def run():
        df = news.get_news_df(p.symbols, force_refresh=True)
        return {r.symbol: json.loads(r.news) for r in df.itertuples()}

    def state():
        with open(os.path.join(tmp_path, news._FETCH_STATE_FILE)) as fh:
            return json.load(fh)["fetched_at"]

    def age_state(hours: float, only: set[str] | None = None):
        st = state()
        for s in st:
            if only is None or s in only:
                st[s] -= hours * 3600
        news._save_fetch_state(st)

    p.run, p.state, p.age_state = run, state, age_state
    return p


def test_first_scrape_fetches_liquid_universe_plus_held_priority_first(pipeline):
    rows = pipeline.run()

    fetched = pipeline.calls[0]
    assert fetched[0] == "PRIO"
    assert set(fetched) == {"PRIO", *pipeline.tail, "EMPTY", "HELDTHIN"}
    assert "THIN" not in fetched, "illiquid, not held: never fetched (unchanged)"
    assert rows["THIN"] == [] and rows["EMPTY"] == []
    assert rows["PRIO"][0]["title"] == "PRIO v1"
    assert set(rows) == set(pipeline.symbols), "every universe symbol keeps a row"


def test_second_scrape_refetches_priority_tier_and_reuses_fresh_tail(pipeline):
    pipeline.run()
    pipeline.version = 2

    rows = pipeline.run()

    assert set(pipeline.calls[1]) == {"PRIO", "HELDTHIN"}
    assert rows["PRIO"][0]["title"] == "PRIO v2"
    assert rows["HELDTHIN"][0]["title"] == "HELDTHIN v2"
    assert rows["TAIL0"][0]["title"] == "TAIL0 v1", "fresh tail is carried over, not refetched"


def test_tail_is_refetched_once_its_ttl_expires(pipeline):
    pipeline.run()
    before = pipeline.state()["TAIL1"]
    pipeline.age_state(news.NEWS_TAIL_TTL_HOURS + 1, only={"TAIL0", "EMPTY"})
    pipeline.version = 2

    rows = pipeline.run()

    assert set(pipeline.calls[1]) == {"PRIO", "HELDTHIN", "TAIL0", "EMPTY"}
    assert rows["TAIL0"][0]["title"] == "TAIL0 v2"
    assert rows["TAIL1"][0]["title"] == "TAIL1 v1"
    assert pipeline.state()["TAIL1"] == before, "a reused ticker keeps its original fetch time"
    assert pipeline.state()["TAIL0"] > before


def test_force_refetch_and_ttl_zero_bypass_the_per_ticker_cache(pipeline, monkeypatch):
    pipeline.run()
    everything = set(pipeline.calls[0])

    monkeypatch.setenv("NEWS_FORCE_REFETCH", "1")
    pipeline.run()
    assert set(pipeline.calls[1]) == everything

    monkeypatch.delenv("NEWS_FORCE_REFETCH")
    monkeypatch.setenv("NEWS_TAIL_TTL_HOURS", "0")
    pipeline.run()
    assert set(pipeline.calls[2]) == everything


def test_legitimately_empty_refetch_overwrites_old_articles(pipeline):
    """The feed is a rolling ~6-day window: on a HEALTHY scrape, empty means aged out."""
    pipeline.run()
    pipeline.age_state(news.NEWS_TAIL_TTL_HOURS + 1)
    pipeline.empty = {"EMPTY", "TAIL0"}

    rows = pipeline.run()

    assert rows["TAIL0"] == []
    assert rows["TAIL1"][0]["title"] == "TAIL1 v1"


def test_degraded_scrape_does_not_replace_good_news(pipeline):
    pipeline.run()
    pipeline.age_state(news.NEWS_TAIL_TTL_HOURS + 1)
    stamped = pipeline.state()
    pipeline.all_empty = True  # outage: both sources swallow their errors into []

    rows = pipeline.run()

    assert rows["PRIO"][0]["title"] == "PRIO v1"
    assert rows["TAIL0"][0]["title"] == "TAIL0 v1"
    assert news._is_valid_news_scrape(news.read_data_as_pd("news"))
    assert pipeline.state() == stamped, "kept articles are not stamped fresh"

    # …so the very next scrape retries all of them, and a recovered source wins.
    pipeline.all_empty = False
    pipeline.version = 3
    rows = pipeline.run()
    assert set(pipeline.calls[-1]) == set(pipeline.calls[0])
    assert rows["TAIL0"][0]["title"] == "TAIL0 v3"


def test_degraded_guard_drops_articles_older_than_one_feed_window(pipeline):
    pipeline.run()
    pipeline.age_state(news.NEWS_STALE_MAX_HOURS + 1)
    pipeline.all_empty = True

    rows = pipeline.run()

    assert rows["PRIO"] == [] and rows["TAIL0"] == []


def test_degraded_threshold_uses_live_ratio(pipeline):
    fetched = {f"S{i}": [] for i in range(news.NEWS_GUARD_MIN_SAMPLE * 2)}
    prev = {s: [_article(s)] for s in fetched}
    n_ok = int(news.NEWS_DEGRADED_RATIO * len(fetched))
    for s in list(fetched)[:n_ok]:
        fetched[s] = [_article(s)]

    assert not news._is_degraded_fetch(fetched, prev), "exactly at the ratio is healthy"
    fetched[next(iter(fetched))] = []
    assert news._is_degraded_fetch(fetched, prev)
    # Too small a sample, or no baseline, never trips the guard.
    few = dict(list(fetched.items())[: news.NEWS_GUARD_MIN_SAMPLE - 1])
    assert not news._is_degraded_fetch({s: [] for s in few}, prev)
    assert not news._is_degraded_fetch({s: [] for s in fetched}, {})


def test_reused_tail_does_not_carry_stale_social_items(pipeline, monkeypatch):
    def enrich(df):
        rows = {r.symbol: json.loads(r.news) for r in df.itertuples()}
        rows["TAIL0"] = rows["TAIL0"] + [_article("wsb post", api_source="reddit_wsb")]
        return pd.DataFrame([{"symbol": s, "news": json.dumps(a)} for s, a in rows.items()])

    monkeypatch.setattr(news, "_enrich_news_with_social", enrich)

    pipeline.run()
    rows = pipeline.run()

    titles = [a["title"] for a in rows["TAIL0"]]
    assert titles.count("wsb post") == 1, "social items are re-merged each scrape, never stacked"
    assert "TAIL0 v1" in titles


def test_fetch_state_is_seeded_from_the_last_scrape_when_missing(pipeline):
    pipeline.run()
    os.remove(os.path.join(pipeline.tmp, news._FETCH_STATE_FILE))

    pipeline.run()

    # Seeded only for symbols the previous scrape had articles for: fresh tail is
    # reused, the previously-empty symbol is re-fetched rather than trusted.
    assert set(pipeline.calls[1]) == {"PRIO", "HELDTHIN", "EMPTY"}
    scraped_at = news._latest_scrape_time()
    assert scraped_at is not None and abs(time.time() - scraped_at) < 120


def test_corrupt_fetch_state_means_everything_is_stale(pipeline):
    pipeline.run()
    with open(os.path.join(pipeline.tmp, news._FETCH_STATE_FILE), "w") as fh:
        fh.write("{not json")

    pipeline.run()

    assert set(pipeline.calls[1]) == set(pipeline.calls[0])


def test_fetch_state_file_is_invisible_to_the_csv_cache(pipeline):
    pipeline.run()
    df = news.read_data_as_pd("news")
    assert list(df.columns) == ["symbol", "news"]
    assert not news._FETCH_STATE_FILE.endswith(".csv")


def test_progress_bar_advances_once_per_ticker(sources, monkeypatch):
    import contextlib

    import core.progress as progress

    ticks: list[str] = []

    class Bar:
        def advance(self, n=1, note=None):
            ticks.append(note)

    @contextlib.contextmanager
    def fake_track(total, label, unit=""):
        assert (total, label) == (4, "News")
        yield Bar()

    monkeypatch.setattr(progress, "track", fake_track)

    async def no_sleep(_s):
        return None

    monkeypatch.setattr(news.asyncio, "sleep", no_sleep)
    sources.rh = lambda t: [_article(t)] if t != "C" else []

    out = news.get_news_for_tickers_by_symbol(["A", "B", "C", "D"])

    assert len(ticks) == 4
    assert {t for t, a in out.items() if a} == {"A", "B", "D"}


# ---------------------------------------------------------------------------
# Background-thread safety, cancellation, post-scoring top-up
# ---------------------------------------------------------------------------


def _fast_jitter(monkeypatch):
    async def no_sleep(_s):
        return None

    monkeypatch.setattr(news.asyncio, "sleep", no_sleep)


def test_fetch_runs_on_a_background_thread_with_its_own_event_loop(sources, monkeypatch):
    import asyncio
    import threading

    _fast_jitter(monkeypatch)
    sources.rh = lambda t: [_article(t)]
    result: dict = {}

    def work():
        result["out"] = news.get_news_for_tickers_by_symbol([f"T{i}" for i in range(20)])
        try:
            asyncio.get_running_loop()
            result["loop_left_running"] = True
        except RuntimeError:
            result["loop_left_running"] = False

    th = threading.Thread(target=work)
    th.start()
    th.join(timeout=30)

    assert not th.is_alive()
    assert len(result["out"]) == 20 and all(result["out"].values())
    assert result["loop_left_running"] is False


def test_cancel_stops_the_scrape_promptly_and_writes_nothing(pipeline, sources, monkeypatch):
    """Real orchestration (not the recording fetcher): cancel after a few tickers."""
    import threading

    _fast_jitter(monkeypatch)
    pipeline.run()  # a good scrape on disk
    before = pipeline.state()
    good = news.read_data_as_pd("news")
    pipeline.age_state(news.NEWS_TAIL_TTL_HOURS + 1)
    aged = pipeline.state()

    done: list[str] = []

    def rh(t):
        done.append(t)
        if len(done) == 5:
            news.cancel_news_fetch()
        return [_article(f"{t} new")]

    sources.rh = rh
    monkeypatch.setattr(
        news,
        "get_news_for_tickers_by_symbol",
        lambda tk, max_articles=3: news.run_async(news._fetch_all_news_async(tk, max_articles)),
    )
    outcome: dict = {}

    def work():
        try:
            news.get_news_df(pipeline.symbols, force_refresh=True)
            outcome["raised"] = None
        except BaseException as exc:
            outcome["raised"] = type(exc)

    th = threading.Thread(target=work)
    th.start()
    th.join(timeout=30)

    assert not th.is_alive()
    assert outcome["raised"] is news.NewsFetchCancelled
    assert not issubclass(news.NewsFetchCancelled, Exception), "must survive `except Exception`"
    in_flight = news._news_concurrency()
    assert len(done) <= 5 + in_flight, "queued tickers are dropped, only in-flight ones finish"
    assert pipeline.state() == aged and before.keys() == aged.keys(), "fetch-state untouched"
    pd.testing.assert_frame_equal(news.read_data_as_pd("news"), good)
    assert not news._CANCEL.is_set(), "the flag is cleared for the next scrape"


def test_cancel_interrupts_a_rate_limit_backoff(sources, monkeypatch):
    waits: list[float] = []

    def fake_wait(timeout):
        waits.append(timeout)
        return True  # cancelled while backing off

    monkeypatch.setattr(news._CANCEL, "wait", fake_wait)

    def limited(t):
        raise RuntimeError("Too Many Requests")

    sources.yf = limited
    news._fetch_news_with_retry("AAPL", 3)

    assert len(waits) == 1 and len(sources.yf_calls) == 1, "no retry after a cancelled backoff"


def test_top_up_fetches_only_priority_names_the_scrape_left_stale(pipeline):
    """Scrape ranked on the previous refresh's scores; today TAIL3 enters candidate range."""
    pipeline.run()
    pipeline.age_state(news.NEWS_MAX_AGE_HOURS + 1, only={"TAIL3", "TAIL4"})
    pipeline.version = 2
    floor = news._entry_floor()
    fresh_scores = pd.DataFrame(
        {
            "symbol": ["PRIO", "TAIL3", "TAIL4", "THIN"],
            "volume": [1e6, 1e6, 1e6, 10],
            "value_metric": [floor + 0.2, floor + 0.1, floor - 0.5, floor + 0.3],
        }
    )

    df = news.top_up_priority_news(fresh_scores, held={"HELDTHIN"})

    rows = {r.symbol: json.loads(r.news) for r in df.itertuples()}
    # PRIO + HELDTHIN were fetched by the scrape minutes ago; TAIL4 is below the floor
    # and outside the top-N; THIN fails the volume filter and is not held.
    assert pipeline.calls[-1] == ["TAIL3"]
    assert rows["TAIL3"][0]["title"] == "TAIL3 v2"
    assert rows["PRIO"][0]["title"] == "PRIO v1" and rows["TAIL4"][0]["title"] == "TAIL4 v1"
    assert set(rows) == set(pipeline.symbols)

    n_calls = len(pipeline.calls)
    news.top_up_priority_news(fresh_scores, held={"HELDTHIN"})
    assert len(pipeline.calls) == n_calls, "second top-up is a no-op: everything is fresh"


def test_top_up_fetches_a_new_priority_symbol_absent_from_the_prior_scrape(pipeline):
    pipeline.run()
    pipeline.version = 2
    scored = pd.DataFrame(
        {"symbol": ["NEW"], "volume": [1e6], "value_metric": [news._entry_floor() + 0.1]}
    )
    result = news.top_up_priority_news(scored, held=set())
    assert pipeline.calls[-1] == ["NEW"]
    stored = json.loads(result.set_index("symbol").loc["NEW", "news"])
    assert stored[0]["title"] == "NEW v2"


def test_top_up_keeps_social_items_and_respects_skip_fetch_news(pipeline, monkeypatch):
    def enrich(df):
        rows = {r.symbol: json.loads(r.news) for r in df.itertuples()}
        rows["TAIL3"] = rows["TAIL3"] + [_article("wsb post", api_source="reddit_wsb")]
        return pd.DataFrame([{"symbol": s, "news": json.dumps(a)} for s, a in rows.items()])

    monkeypatch.setattr(news, "_enrich_news_with_social", enrich)
    pipeline.run()
    pipeline.age_state(news.NEWS_MAX_AGE_HOURS + 1, only={"TAIL3"})
    pipeline.version = 2
    scores = pd.DataFrame(
        {"symbol": ["TAIL3"], "volume": [1e6], "value_metric": [news._entry_floor() + 0.1]}
    )

    monkeypatch.setenv("SKIP_FETCH_NEWS", "1")
    news.top_up_priority_news(scores, held=set())
    assert len(pipeline.calls) == 1, "--skip-fetch-news means no news request at all"

    monkeypatch.delenv("SKIP_FETCH_NEWS")
    df = news.top_up_priority_news(scores, held=set())
    titles = [a["title"] for a in json.loads(df.set_index("symbol").loc["TAIL3", "news"])]
    assert titles == ["TAIL3 v2", "wsb post"]


# ---------------------------------------------------------------------------
# Scrape validity floor, --skip-fetch-news age, payload parsing, provenance
# ---------------------------------------------------------------------------


def _frame(n_symbols: int, n_with_news: int) -> pd.DataFrame:
    one = json.dumps([_article("a")])
    return pd.DataFrame(
        {
            "symbol": [f"S{i}" for i in range(n_symbols)],
            "news": [one] * n_with_news + ["[]"] * (n_symbols - n_with_news),
        }
    )


def test_outage_scrape_is_not_a_valid_scrape():
    # news_2026_10_14_16_09.csv: articles under a couple of dozen of 6,952 symbols.
    assert not news._is_valid_news_scrape(_frame(6952, 25))
    assert not news._is_valid_news_scrape(None)
    assert not news._is_valid_news_scrape(pd.DataFrame(columns=["symbol", "news"]))
    assert not news._is_valid_news_scrape(pd.DataFrame({"symbol": ["A"]}))


def test_validity_floor_is_the_live_share_constant():
    n = 1000
    at_floor = int(news.NEWS_MIN_ARTICLE_SHARE * n)
    assert news._is_valid_news_scrape(_frame(n, at_floor))
    assert not news._is_valid_news_scrape(_frame(n, at_floor - 1))
    # The weakest good full scrape on record (2026-12-02: 2,571 of 6,196) clears it easily.
    assert news._is_valid_news_scrape(_frame(6196, 2571))
    assert news._article_share(_frame(6196, 2571)) > 2 * news.NEWS_MIN_ARTICLE_SHARE


def _write_scrape(tmp_path, age_hours: float, df: pd.DataFrame) -> None:
    from datetime import datetime, timedelta

    stamp = (datetime.now() - timedelta(hours=age_hours)).strftime("%Y_%m_%d_%H_%M")
    df.to_csv(tmp_path / f"news_{stamp}.csv", index=False)


def test_skip_fetch_news_logs_age_and_warns_only_when_stale(pipeline, monkeypatch, caplog):
    import logging

    monkeypatch.setenv("SKIP_FETCH_NEWS", "1")
    _write_scrape(pipeline.tmp, news.NEWS_SKIP_FETCH_WARN_HOURS - 24, _frame(100, 60))

    with caplog.at_level(logging.INFO, logger="data.news"):
        df = news.get_news_df(pipeline.symbols, force_refresh=True)

    assert len(df) == 100 and pipeline.calls == []
    expected_age = f"age: {int(news.NEWS_SKIP_FETCH_WARN_HOURS // 24) - 1} days"
    assert any(expected_age in r.getMessage() for r in caplog.records if r.levelno == logging.INFO)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_skip_fetch_news_warns_past_the_stale_threshold(pipeline, monkeypatch, caplog):
    import logging

    monkeypatch.setenv("SKIP_FETCH_NEWS", "1")
    _write_scrape(pipeline.tmp, news.NEWS_SKIP_FETCH_WARN_HOURS + 24, _frame(100, 60))

    with caplog.at_level(logging.INFO, logger="data.news"):
        df = news.get_news_df(pipeline.symbols, force_refresh=True)

    assert len(df) == 100 and pipeline.calls == [], "still reused — it is the operator's flag"
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "stale" in warnings[0]


def test_skip_fetch_news_refuses_an_outage_scrape_and_fetches(pipeline, monkeypatch):
    monkeypatch.setenv("SKIP_FETCH_NEWS", "1")
    _write_scrape(pipeline.tmp, 1, _frame(6952, 25))

    rows = pipeline.run()

    assert pipeline.calls, "an outage scrape is not reusable: the fetch runs"
    assert rows["PRIO"][0]["title"] == "PRIO v1"


def test_recent_outage_scrape_is_not_reused_inside_the_freshness_window(pipeline, monkeypatch):
    monkeypatch.setattr(news, "read_recent_data_as_pd", lambda ds, hrs: _frame(6952, 25))

    pipeline.run()

    assert pipeline.calls, "the 8h reuse window only applies to a valid scrape"


def _rh_payload(**over) -> dict:
    base = {
        "title": "T",
        "source": "Benzinga",
        "url": "https://b/x",
        "summary": "",
        "preview_text": "",
        "published_at": "2026-12-16T14:10:14Z",
        "related_instruments": [],
    }
    return {**base, **over}


def test_robinhood_item_keeps_full_title_preview_text_and_related_count(monkeypatch):
    import data.instrument_resolver as resolver

    long_title = "Shares of semiconductor companies are trading higher " * 6  # > 300 chars
    ids = [f"id{i}" for i in range(25)]
    monkeypatch.setattr(
        news.rb,
        "get_news",
        lambda t: [
            _rh_payload(title=long_title, preview_text="the preview", related_instruments=ids),
            _rh_payload(title="Company piece", summary="real summary", preview_text="ignored"),
        ],
    )
    monkeypatch.setattr(resolver, "resolve_symbols", lambda refs: {r: r.upper() for r in refs})

    roundup, company = (news._parse_robinhood_item(i) for i in news._robinhood_news("ADI", 3))

    assert roundup["title"] == long_title, "titles are never truncated at the source"
    assert roundup["summary"] == "the preview", "empty `summary` falls back to preview_text"
    assert roundup["n_related_tickers"] == 25 and len(roundup["related_symbols"]) == 25
    assert roundup["pub_date"] == "2026-12-16T14:10:14Z"
    assert company["summary"] == "real summary"
    assert company["n_related_tickers"] == 0 and company["related_symbols"] == []


def test_yfinance_item_keeps_publish_date_and_never_invents_one():
    dated = news._parse_yfinance_item(
        {"content": {"title": "x" * 250, "summary": "s", "pubDate": "2026-09-30T08:00:00Z"}}
    )
    undated = news._parse_yfinance_item({"content": {"title": "no date"}})

    assert dated["pub_date"] == "2026-09-30T08:00:00Z" and dated["formatted_date"] == "09-30-2026"
    assert len(dated["title"]) == 250 and dated["summary"] == "s"
    assert undated["pub_date"] == "" and undated["formatted_date"] == ""


def test_fetch_stamps_fetched_at_without_touching_publish_date(sources):
    sources.rh = lambda t: [_article("rh", pub_date="2026-12-10T00:00:00Z")]

    (art,) = news._fetch_news_with_retry("AAPL", 3)

    assert art["pub_date"] == "2026-12-10T00:00:00Z"
    assert art["fetched_at"].endswith("Z") and art["fetched_at"] > "2026-12-10"


def test_carried_over_articles_keep_publish_date_and_original_fetch_stamp(pipeline, monkeypatch):
    def fetch(tickers, max_articles=3):
        pipeline.calls.append(list(tickers))
        return {
            t: [
                _article(
                    f"{t} v{pipeline.version}",
                    pub_date=f"2026-12-1{pipeline.version}T00:00:00Z",
                    formatted_date=f"2026-12-1{pipeline.version}T00:00:00Z",
                    fetched_at=f"FETCH-{pipeline.version}",
                    n_related_tickers=7,
                )
            ]
            for t in tickers
        }

    monkeypatch.setattr(news, "get_news_for_tickers_by_symbol", fetch)
    pipeline.run()
    pipeline.version = 2

    rows = pipeline.run()

    (tail,) = rows["TAIL0"]  # reused from the cache
    assert tail["pub_date"] == tail["formatted_date"] == "2026-12-11T00:00:00Z"
    assert tail["fetched_at"] == "FETCH-1" and tail["n_related_tickers"] == 7
    (prio,) = rows["PRIO"]  # re-fetched
    assert prio["pub_date"] == "2026-12-12T00:00:00Z" and prio["fetched_at"] == "FETCH-2"
