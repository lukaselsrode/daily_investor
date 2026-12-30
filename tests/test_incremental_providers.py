"""Provider caches never replace broker truth. All providers here are offline doubles."""

import datetime as dt
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pytest

from cli.run_dashboard import RunState
from cli.run_views import panel
from core import progress
from data import fmp_client as client
from data import freshness as pc
from data import fundamentals as f


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(pc, "ROOT", tmp_path / "cache")
    monkeypatch.delenv("FORCE_REFRESH", raising=False)
    monkeypatch.setenv("FMP_KEY", "test")
    for attr, path in [
        ("_META_DIR", "meta"),
        ("_STMT_DIR", "statements"),
        ("_PRICE_DIR", "prices"),
    ]:
        monkeypatch.setattr(client, attr, str(tmp_path / path))
    monkeypatch.setattr(client, "_get", lambda *a: pytest.fail("network"))
    monkeypatch.setattr(f.yf, "download", lambda *a, **kw: pytest.fail("network"))


def test_hits_cooldown_expiry_force_and_singleflight(monkeypatch):
    calls = []

    def read():
        calls.append(1)
        return {"summary": {"num_buy_ratings": 3}}

    def get(c):
        return c.one("ratings", "ABC", read)

    with pc.refresh_scope() as c, ThreadPoolExecutor(4) as pool:
        assert len(list(pool.map(get, [c] * 8))) == 8
        assert c.one("earnings", "NONE", lambda: []) == []
    with pc.refresh_scope() as c:
        assert get(c)["summary"]["num_buy_ratings"] == 3
        assert not c.one("earnings", "NONE", lambda: pytest.fail("negative hit"))
    assert len(calls) == 1
    monkeypatch.setenv("FORCE_REFRESH", "1")
    with pc.refresh_scope() as c:
        get(c)
    assert len(calls) == 2
    monkeypatch.delenv("FORCE_REFRESH")
    with monkeypatch.context() as m:
        now = time.time()
        m.setattr(pc, "now", lambda: now + 86401)
        with pc.refresh_scope() as c:
            get(c)
    assert len(calls) == 3
    assert pc.current() is None


def test_fundamentals_cache_never_supplies_quotes_or_daily_volume(monkeypatch):
    calls = []

    def fetch(syms):
        calls.extend(syms)
        return [
            dict(
                symbol=s,
                industry="A",
                sector="B",
                pe_ratio=5,
                pb_ratio=1,
                volume=99,
                average_volume=123,
                current_price=32,
                last_trade_price=29,
                adjusted_open_price=25,
            )
            for s in syms
        ]

    monkeypatch.setattr(f.rb, "get_fundamentals", fetch)
    with pc.refresh_scope():
        f._load_fundamentals(["NA", "ABC"])
    state = RunState()
    with progress.reporting_to(state), pc.refresh_scope():
        rows = f._load_fundamentals(["NA", "ABC"])
        from data.market_structure import _fetch_fundamentals

        assert _fetch_fundamentals(["ABC"])["ABC"]["pe_ratio"] == 5
        assert rows["NA"]["volume"] == 123
        assert not {"adjusted_open_price", "last_trade_price", "current_price"} & rows["NA"].keys()
    assert calls == ["NA", "ABC"]
    assert "fundamentals" in panel("k", state.snapshot()).plain.lower()


def test_price_hits_overlap_and_rebase(monkeypatch):
    days = pd.bdate_range("2025-01-01", periods=231)
    calls = []

    def full(batch, *, threaded, start=None):
        calls.append(start)
        end = 230 if len(calls) == 1 else 231
        col = pd.Series(42.0, index=days[:end])
        if start:
            col = col.loc[str(start) :]
        if len(calls) >= 3:
            col = col / 2
        return {"ABC": col}

    def load(ref):
        with pc.refresh_scope() as c:
            return c.closes(["ABC"], ref, full, False)["ABC"]

    assert len(load(days[-2].date())) == 230
    assert len(load(days[-2].date())) == 230 and calls == [None]
    with pc.refresh_scope() as session:
        session.closes(["ABC"], days[-2].date(), full, False)
        assert f._price_activity(session) == "1 reused · 0 topped up · 0 full pulls"
    assert load(days[-1].date()).iloc[-1] == 42 and calls[-1] is not None
    assert load(days[-1].date()).iloc[0] == 42
    assert len(calls) == 2
    assert load((days[-1] + pd.Timedelta(days=1)).date()).iloc[0] == 21
    assert calls[-1] is None and len(calls) == 4


def test_fmp_signal_expiry_and_failed_response(monkeypatch):
    calls = []
    key = "grades-consensus:ABC"

    def fetch(url):
        calls.append(1)
        return (200, [{"symbol": "ABC", "buy": 2}]) if len(calls) == 1 else (503, [])

    monkeypatch.setattr(client, "_get", fetch)
    for _ in range(2):
        assert client.statement("ABC", "grades-consensus", allow_fetch=True).iloc[0].buy == 2
    assert len(calls) == 1
    now = time.time()
    monkeypatch.setattr(pc, "now", lambda: now + 43201)
    assert client.statement("ABC", "grades-consensus", allow_fetch=True) is None
    assert len(calls) == 2
    assert client.statement("ABC", "grades-consensus").iloc[0].buy == 2
    assert client._read_meta(key)["fetched_at"] <= now


@pytest.mark.parametrize("target", ["prices", "fundamentals"])
def test_target_isolation(target, monkeypatch):
    from cli import commands
    from cli.main import _cmd_fetch_data
    from data import data_status as ds
    from data import fmp_refresh, market

    calls = []
    monkeypatch.setattr(
        ds.cache, "read_data_as_pd", lambda key: pd.DataFrame({"symbol": ["AAA", "NA"]})
    )
    monkeypatch.setattr(market, "_cached_held_symbols", lambda: set())
    monkeypatch.setattr(
        f, "_load_fundamentals", lambda syms: calls.append("fundamentals") or {s: {} for s in syms}
    )
    monkeypatch.setattr(f, "_enrich_with_momentum", lambda syms, records: calls.append("prices"))
    monkeypatch.setattr(f, "store_data_as_csv", lambda *a: pytest.fail("should not write scores"))

    def maintain(syms, day, payers, held, cancel):
        assert pc.forced()
        assert set(syms) == {"AAA", "NA"}
        kinds = {k for _, k in fmp_refresh.plan(syms, day, payers, held)}
        assert kinds == ({"prices"} if target == "prices" else set(fmp_refresh.STATEMENT_KINDS))

    monkeypatch.setattr(fmp_refresh, "maintain", maintain)
    monkeypatch.setattr(commands, "cmd_refresh_only", lambda name, **kwargs: ds.refresh_only(name))
    _cmd_fetch_data(["--refresh-only", target, "--force-refresh"])
    assert not pc.forced() and calls == [target]
    with pytest.raises(SystemExit):
        _cmd_fetch_data(["--refresh-only", "bad"])


def test_wikipedia_sources_use_company_lists_not_index_overviews(monkeypatch):
    from types import SimpleNamespace

    from data import universe

    # Overview pages also return HTTP 200, but contain only performance tables.
    lists = {
        "List_of_S%26P_500_companies": ("Symbol", "BRK.B"),
        "List_of_S%26P_400_companies": ("Symbol", "AA"),
        "List_of_NASDAQ-100_companies": ("Ticker", "GOOG"),
        "List_of_Dow_Jones_Industrial_Average_companies": (
            "Company|Exchange|Symbol",
            "Apple|NASDAQ|AAPL",
        ),
    }

    def get(url, **kwargs):
        headers, row = lists.get(url.rsplit("/", 1)[-1], ("Year", "2025"))
        html = (
            '<table class="wikitable" id="constituents">'
            f"<tr><th>{headers.replace('|', '</th><th>')}</th></tr>"
            f"<tr><td>{row.replace('|', '</td><td>')}</td></tr></table>"
        )
        return SimpleNamespace(content=html.encode(), status_code=200)

    monkeypatch.setattr(universe.requests, "get", get)
    results = [universe._scrape_wikipedia_tickers(url, retries=1) for url in universe._INDEX_URLS]
    assert all(results)
    assert set().union(*results) == {"BRK.B", "AA", "GOOG", "AAPL"}


def test_wikipedia_nonfirst_column_and_expired_fallback(monkeypatch):
    from types import SimpleNamespace

    from data import universe

    html = b'<table class="wikitable"><tr><th>Company</th><th>Ticker symbol</th></tr><tr><td>NAME</td><td>ABC</td></tr></table>'
    monkeypatch.setattr(
        universe.requests, "get", lambda *a, **kw: SimpleNamespace(content=html, status_code=200)
    )
    assert universe._scrape_wikipedia_tickers("test", retries=1) == {"ABC"}
    with pc.refresh_scope() as session:
        session.one("indexes", "example", lambda: ["ABC"])
    stamp = pc.now()
    monkeypatch.setattr(pc, "now", lambda: stamp + 86401)
    with pc.refresh_scope() as session:
        assert session.one("indexes", "example", lambda: []) == ["ABC"]
        assert session.stats["indexes"]["fallback"] == 1
    monkeypatch.setattr(pc, "now", lambda: stamp + 8 * 86400)
    with pc.refresh_scope() as session:
        assert not session.one("indexes", "example", lambda: [])


def test_triggers_new_information_and_earnings_window(monkeypatch):
    stamp = pc.now()
    day = dt.datetime.fromtimestamp(stamp, pc.ET).date()
    first = {"date": day.isoformat(), "eps": {"actual": 5, "estimate": 4}}
    with pc.refresh_scope() as session:
        session.one("earnings", "ABC", lambda: [first])
        session.one("ratings", "ABC", lambda: {"summary": {"num_buy_ratings": 3}})
    monkeypatch.setattr(pc, "now", lambda: stamp + 3700)
    with pc.refresh_scope() as session:
        session.record_news(
            {
                "ABC": [
                    {
                        "title": "Analyst downgrade",
                        "pub_date": dt.datetime.fromtimestamp(stamp + 5, dt.UTC).isoformat(),
                    }
                ]
            }
        )
        assert (
            session.one("ratings", "ABC", lambda: {"summary": {"num_buy_ratings": 1}})["summary"][
                "num_buy_ratings"
            ]
            == 1
        )
        assert (
            session.one("earnings", "ABC", lambda: [dict(first, eps={"actual": None})])[0]["eps"][
                "actual"
            ]
            == 5
        )
    calls = []
    monkeypatch.setattr(
        client,
        "_get",
        lambda url: (calls.append(1) or 200, [{"date": day.isoformat(), "epsActual": 5}]),
    )
    client.statement("ABC", "earnings", allow_fetch=True)
    client.statement("ABC", "earnings", allow_fetch=True)
    assert len(calls) == 1
    monkeypatch.setattr(pc, "now", lambda: stamp + 7400)
    client.statement("ABC", "earnings", allow_fetch=True)
    assert len(calls) == 2


def test_settled_symbol_ahead_of_spy_is_reused_without_leaking_intraday(monkeypatch):
    from data.price_history import _file

    today = dt.datetime.fromtimestamp(time.time(), pc.ET).date() + dt.timedelta(days=1)
    days = pd.date_range(end=today, periods=21)
    ref = days[-2].date()
    clock = dt.datetime.combine(today, dt.time(13), tzinfo=pc.ET)
    monkeypatch.setattr(pc, "now", lambda: clock.timestamp())
    calls = []

    def fetch(batch, *, threaded, start=None):
        calls.append(start)
        return {"ABC": pd.Series(42.0, index=days)}

    with pc.refresh_scope() as session:
        session.closes(["ABC"], ref, fetch, False)
    assert not _file("ABC").exists()
    clock = clock.replace(hour=20)
    with pc.refresh_scope() as session:
        session.closes(["ABC"], ref, fetch, False)
    assert pd.read_parquet(_file("ABC")).index[-1].date() == today
    with pc.refresh_scope() as session:
        assert session.closes(["ABC"], ref, fetch, False)["ABC"].index[-1].date() == today
        assert session.stats["Yahoo prices"]["hit"] == 1
    assert calls == [None, None]


def test_empty_reference_retries_before_falling_back_to_full(monkeypatch):
    days = pd.bdate_range("2025-01-01", periods=230)
    data = pd.DataFrame({"Close": 42.0}, index=days)
    answers = iter([pd.DataFrame(), data])
    monkeypatch.setattr(f.yf, "download", lambda *args, **kw: next(answers))
    monkeypatch.setattr(f, "_pause", lambda seconds: None)
    assert f._spy_reference()[1] == days[-1].date()


def test_price_current_day_cannot_become_a_completed_bar(monkeypatch):
    now = dt.datetime(2026, 1, 9, 13, tzinfo=pc.ET)
    monkeypatch.setattr(pc, "now", lambda: now.timestamp())
    days = pd.bdate_range(end=now.date(), periods=21)

    def download(*a, **kw):
        return {"ABC": pd.Series(12.0, index=days)}

    with pc.refresh_scope() as session:
        session.closes(["ABC"], now.date(), download, False)
    from data.price_history import _file

    assert pd.read_parquet(_file("ABC")).index[-1] == days[-2]


def test_background_shares_inputs_only_inside_session():
    from data.background import BackgroundTask

    with pc.refresh_scope() as session:
        assert BackgroundTask(pc.current, "test").result() is session
    assert pc.current() is None


def test_data_freshness_shortcut_and_export(tmp_path, monkeypatch):
    import asyncio
    import threading

    from cli import run_dashboard as rd
    from reporting import run_review

    state = RunState()
    state.observe(
        "freshness",
        source="Yahoo prices",
        hit=10,
        miss=2,
        expired=1,
        avoided=10,
        incremental=1,
        full=1,
    )

    async def exercise():
        app = rd._build_app(state, lambda: None, "Daily Investor", "demo")
        app.worker = threading.current_thread()
        async with app.run_test(size=(140, 40)) as pilot:
            await pilot.press("k")
            await pilot.pause(0.3)
            body = str(app.query_one("#review-text").render())
            assert "Data Freshness" in body and "Yahoo prices" in body and "incremental" in body
            assert "1 full" in body
            await pilot.press("escape")
            await pilot.pause(0.2)
            assert app.query_one("#log").display

    asyncio.run(exercise())
    monkeypatch.setattr(run_review, "directory", lambda: tmp_path)
    report = state.snapshot()
    run_review.save(report)
    assert "Data Freshness" in next(tmp_path.glob("*.md")).read_text()
    assert "Yahoo prices" in next(tmp_path.glob("*.json")).read_text()


def test_force_uses_budgets_and_held_then_candidates(monkeypatch):
    from data import fmp_refresh as r

    names = ["A", "Y", "Z"]
    with pc.refresh_scope() as c:
        c.held = {"Z"}
        c.candidates = {"Y"}
        c.only = "prices"
        assert [s for s, k in r.plan(names, dt.date.today(), set(), c.held)] == ["Z", "Y", "A"]
        monkeypatch.setenv("FMP_AUTO_MAX_CALLS", "0")
        with pc.force_scope(True):
            assert "3 deferred" in r.refresh(names, dt.date.today(), set(), c.held)


def test_unchanged_earnings_and_ratings_share_instrument_lookup(monkeypatch):
    import robin_stocks.robinhood as rb

    from data import market_structure as ms

    calls = []
    monkeypatch.setattr(ms, "_INSTRUMENT_IDS", {})

    def fetch(symbol):
        calls.append(symbol)
        return {"summary": {"num_buy_ratings": 6, "num_sell_ratings": 2, "num_hold_ratings": 2}}

    monkeypatch.setattr(rb, "get_ratings", fetch)
    monkeypatch.setattr(rb.stocks, "get_ratings", lambda *a: pytest.fail("duplicate"))
    with pc.refresh_scope() as c:
        assert ms._fetch_ratings(["ABC"])["ABC"]["analyst_buy_pct"] == 0.6
        assert f._get_buy_to_sell_ratio("ABC", c) == 3
    assert calls == ["ABC"]


def test_reported_eps_survives_rollover_and_unavailable_is_not_fresh(monkeypatch):
    monkeypatch.setenv("FORCE_REFRESH", "1")
    rows = [{"date": "2025-02-01", "epsActual": 1.5}]
    monkeypatch.setattr(client, "_get", lambda url: (200, rows))
    assert client.statement("ABC", "earnings", allow_fetch=True).epsActual.iloc[0] == 1.5
    rows[:] = [{"date": "2025-05-01", "epsActual": 2.5}, {"date": "2025-02-01", "epsActual": None}]
    assert list(client.statement("ABC", "earnings", allow_fetch=True).epsActual) == [2.5, 1.5]
    rows[:] = [{"date": "2025-08-01", "epsActual": None}]
    assert client.statement("ABC", "earnings", allow_fetch=True) is None
    assert list(client.statement("ABC", "earnings").epsActual) == [2.5, 1.5]


def test_offline_inventory_includes_legacy_and_unknown(tmp_path, monkeypatch):
    from data import data_status, market_structure, news

    monkeypatch.setattr(news, "_load_fetch_state", lambda *_: {})
    monkeypatch.setattr(market_structure, "_load_cache", pd.DataFrame)
    path = tmp_path / "statements" / "earnings" / "ABC.json"
    path.parent.mkdir(parents=True)
    path.write_text("[]")
    client._write_meta("earnings:ABC", "ok")
    row = next(r for r in data_status.inventory() if "FMP earnings" in r)
    assert row.split()[2:5] == ["1", "0", "1"]
    assert not pc.ROOT.exists()


@pytest.mark.parametrize(
    ("hours", "label"),
    [
        (0, "today"),  # date-only records do not imply a check just now
        (1 / 120, "<1 min"),
        (0.5, "30 min"),
        (3.7, "3 hr 42 min"),
        (23.999, "23 hr 59 min"),
        (24, "1 day"),
        (28, "1 day 4 hr"),
        (120, "5 days"),
        (145.4, "6 days 1 hr"),
        (4968, "207 days"),
    ],
)
def test_inventory_age_uses_readable_units(hours, label):
    from core.display import format_age

    assert format_age(hours) == label


def test_inventory_explains_check_ages_and_counts_unknowns(monkeypatch):
    from data import data_status, market_structure, news

    monkeypatch.setattr(market_structure, "_load_cache", pd.DataFrame)
    monkeypatch.setattr(news, "_tail_ttl_hours", lambda: 24)
    monkeypatch.setattr(pc, "now", lambda: 1_800_000_000)
    stamps = {"A": pc.now() - 3600, "B": pc.now() - 86400, "C": None}
    monkeypatch.setattr(news, "_load_fetch_state", lambda *_: stamps)
    text = "\n".join(data_status.inventory())
    assert "1 of 3 entries fresh" in text and "2 due" in text
    assert "Median age" in text and "Oldest age" in text
    assert "12 hr 30 min" in text and "1 day" in text
    assert "TTL" not in text and max(map(len, text.splitlines())) <= 80
    stamps.clear()
    stamps["C"] = None
    row = next(line for line in data_status.inventory() if line.startswith("News"))
    assert row.split()[-5:] == ["1", "0", "1", "unknown", "unknown"]
    stamps.clear()
    empty = "\n".join(data_status.inventory())
    assert "No stored inputs" in empty and "Median age" not in empty
