"""tests/test_fmp_cache_freshness.py — FMP cache coverage honesty + transient-error handling.

Covers two cache-poisoning bugs:
  1. Future-dated coverage metadata (req_end=2030-01-01 from backfill defaults) permanently
     froze the price cache — `covers()`/the eod_prices cache-hit must cap claimed coverage
     at the meta's fetch date, healing already-poisoned metas without a forced re-backfill.
  2. Transient HTTP errors (429 / 5xx) were negative-cached as "empty" forever — they must
     raise FMPNetworkError instead, so the symbol is retried on a later run.
No network: the `_get` HTTP layer is monkeypatched and cache dirs point at tmp_path.
"""
import datetime
import json
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data import fmp_client as fmp


@pytest.fixture
def cache(tmp_path: Path, monkeypatch):
    """Redirect the whole FMP cache into tmp_path and stub the API key."""
    monkeypatch.setattr(fmp, "_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(fmp, "_PRICE_DIR", str(tmp_path / "prices"))
    monkeypatch.setattr(fmp, "_STMT_DIR", str(tmp_path / "statements"))
    monkeypatch.setattr(fmp, "_META_DIR", str(tmp_path / "meta"))
    monkeypatch.setattr(fmp, "_QUOTA_PATH", str(tmp_path / "meta" / "_quota.json"))
    monkeypatch.setenv("FMP_KEY", "test-key")
    return tmp_path


def _days_ago(n: int) -> str:
    return (datetime.date.fromisoformat(fmp._today()) - datetime.timedelta(days=n)).isoformat()


def _write_raw_meta(symbol: str, **rec) -> None:
    """Write a meta file verbatim — simulates legacy on-disk metas that predate the
    _write_meta clamp (i.e. poisoned with a future req_end)."""
    os.makedirs(fmp._META_DIR, exist_ok=True)
    with open(fmp._meta_path(symbol), "w") as fh:
        json.dump(rec, fh)


def _write_prices(symbol: str, dates: list[str]) -> None:
    os.makedirs(fmp._PRICE_DIR, exist_ok=True)
    df = pd.DataFrame(
        {"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 100},
        index=pd.Index(dates, name="date"),
    )
    df.to_parquet(fmp._price_path(symbol))


def _rows(dates: list[str]) -> list[dict]:
    """Payload rows as the dividend-adjusted endpoint returns them."""
    return [
        {"date": d, "adjOpen": 1.0, "adjHigh": 1.0, "adjLow": 1.0, "adjClose": 2.0, "volume": 100}
        for d in dates
    ]


def test_future_dated_meta_is_stale_and_tops_up(cache, monkeypatch):
    """A poisoned meta (req_end=2030, fetched days ago) must NOT count as covering today —
    covers() says no, and eod_prices fetches the missing tail (from the fetch date, so the
    deep history is not re-pulled)."""
    today = fmp._today()
    stale = _days_ago(7)
    _write_prices("AAPL", [_days_ago(9), _days_ago(8), stale])
    _write_raw_meta("AAPL", status="ok", note="legacy", fetched=stale,
                    req_start="2010-01-01", req_end="2030-01-01")

    assert not fmp.covers("AAPL", "2020-01-01", today)

    calls: list[str] = []

    def fake_get(url: str):
        calls.append(url)
        return 200, _rows([_days_ago(1), today])

    monkeypatch.setattr(fmp, "_get", fake_get)
    df = fmp.eod_prices("AAPL", "2020-01-01", today, allow_fetch=True)

    assert len(calls) == 1, "stale cache must trigger a live top-up"
    # The tail fetch starts ~3 weeks BEFORE the old coverage end (basis-verification
    # overlap, see eod_prices) — but never re-pulls the deep history.
    expected_from = (datetime.date.fromisoformat(stale) - datetime.timedelta(days=21)).isoformat()
    assert f"from={expected_from}" in calls[0], "tail + overlap window should be fetched"
    assert df is not None and today in df.index
    # New meta records honest coverage and now satisfies covers() for today.
    meta = fmp._read_meta("AAPL")
    assert meta["req_end"] == today
    assert fmp.covers("AAPL", "2020-01-01", today)


def test_future_dated_meta_fetched_today_still_covers(cache, monkeypatch):
    """A meta fetched TODAY with req_end=2030 still covers today — no refetch loop."""
    today = fmp._today()
    _write_prices("AAPL", [_days_ago(2), _days_ago(1)])
    _write_raw_meta("AAPL", status="ok", note="legacy", fetched=today,
                    req_start="2010-01-01", req_end="2030-01-01")

    assert fmp.covers("AAPL", "2020-01-01", today)

    def boom(url: str):
        raise AssertionError("cache-hit path must not reach the network")

    monkeypatch.setattr(fmp, "_get", boom)
    df = fmp.eod_prices("AAPL", "2020-01-01", today, allow_fetch=True)
    assert df is not None and len(df) == 2


def test_new_meta_clamps_requested_future_end(cache, monkeypatch):
    """A fresh backfill to end=2030-01-01 must record coverage only through today."""
    today = fmp._today()
    monkeypatch.setattr(fmp, "_get", lambda url: (200, _rows([_days_ago(1), today])))

    df = fmp.eod_prices("NEW", "2020-01-01", "2030-01-01", allow_fetch=True)

    assert df is not None
    meta = fmp._read_meta("NEW")
    assert meta["status"] == "ok"
    assert meta["req_end"] == today, "requested future end must be clamped to the fetch date"


@pytest.mark.parametrize("status", [429, 500, 503])
def test_transient_http_error_raises_and_is_not_negative_cached(cache, monkeypatch, status):
    monkeypatch.setattr(fmp, "_get", lambda url: (status, {"error": "try later"}))

    with pytest.raises(fmp.FMPNetworkError):
        fmp.eod_prices("XYZ", "2020-01-01", "2025-01-01", allow_fetch=True)

    assert fmp._read_meta("XYZ") is None, "transient errors must not write a meta"


def test_genuinely_empty_response_is_still_negative_cached(cache, monkeypatch):
    calls: list[str] = []

    def fake_get(url: str):
        calls.append(url)
        return 200, []

    monkeypatch.setattr(fmp, "_get", fake_get)

    assert fmp.eod_prices("DEAD", "2020-01-01", "2025-01-01", allow_fetch=True) is None
    assert fmp._read_meta("DEAD")["status"] == "empty"
    # Second call is served by the negative cache — no extra spend.
    assert fmp.eod_prices("DEAD", "2020-01-01", "2025-01-01", allow_fetch=True) is None
    assert len(calls) == 1


def test_statement_transient_error_raises_and_empty_is_cached(cache, monkeypatch):
    monkeypatch.setattr(fmp, "_get", lambda url: (429, {"error": "rate limited"}))
    with pytest.raises(fmp.FMPNetworkError):
        fmp.statement("XYZ", "income-statement", allow_fetch=True)
    assert fmp._read_meta("income-statement:XYZ") is None

    monkeypatch.setattr(fmp, "_get", lambda url: (200, []))
    assert fmp.statement("XYZ", "income-statement", allow_fetch=True) is None
    assert fmp._read_meta("income-statement:XYZ")["status"] == "empty"


def test_auto_refresh_resumes_and_merges_without_destroying_history(cache, monkeypatch):
    from data import fmp_refresh as auto

    today = datetime.date.fromisoformat(fmp._today())
    old = _days_ago(200)
    _write_prices("XYZ", [old])
    _write_raw_meta("XYZ", status="ok", fetched=old, req_start="2010-01-01", req_end="2030-01-01")
    divs = cache / "statements/dividends/XYZ.json"
    divs.parent.mkdir(parents=True)
    divs.write_text(json.dumps([{"date": old, "adjDividend": 1}]))
    calls = []

    def get(url):
        calls.append(url.split("?")[0].split("/")[-1])
        if calls[-1] == "dividend-adjusted":
            assert f"from={_days_ago(221)}" in url  # coverage end − 21d overlap window
            return 200, _rows([_days_ago(1)])
        if calls[-1] == "dividends":
            return 200, [{"date": _days_ago(7), "adjDividend": 1.1}]
        return 200, [
            {
                "date": _days_ago(80),
                "filingDate": _days_ago(22),
                "fiscalYear": "2026",
                "period": "Q3",
                "netIncome": 1,
                "totalAssets": 2,
                "operatingCashFlow": 3,
            }
        ]

    monkeypatch.setattr(fmp, "_get", get)
    monkeypatch.setenv("FMP_AUTO_MAX_CALLS", "2")
    assert "deferred" in auto.refresh(["XYZ"], today, {"XYZ"}, set())
    assert len(calls) == 2
    monkeypatch.setenv("FMP_AUTO_MAX_CALLS", "9")
    auto.refresh(["XYZ"], today, {"XYZ"}, set())
    assert len(set(calls)) == len(calls) == 5
    assert "current" in auto.refresh(["XYZ"], today, {"XYZ"}, set())
    assert len(calls) == 5
    assert len(json.loads(divs.read_text())) == 2
    assert list(pd.read_parquet(fmp._price_path("XYZ")).index) == [old, _days_ago(1)]


@pytest.mark.parametrize("status", [401, 402, 429, 503, 200])
def test_auto_bad_response_keeps_history_and_does_not_claim_success(cache, monkeypatch, status):
    from data import fmp_refresh as auto

    path = cache / "statements/income-statement/XYZ.json"
    path.parent.mkdir(parents=True)
    path.write_text('[{"date":"2022-01-01","filingDate":"2022-02-02"}]')
    before = path.read_bytes()
    monkeypatch.setattr(fmp, "_get", lambda url: (status, [{"error": "bad data"}]))
    with pytest.raises((ValueError, fmp.FMPNetworkError)):
        auto.update_one("XYZ", "income-statement", datetime.date.today())
    assert path.read_bytes() == before and not fmp._read_meta("income-statement:XYZ")


def test_no_fmp_calls_when_disabled_no_key_or_quota(cache, monkeypatch):
    from data import fmp_refresh as auto

    monkeypatch.setattr(fmp, "_get", lambda url: pytest.fail("unexpected network"))
    args = (["XYZ"], datetime.date.today(), set(), set())
    monkeypatch.setenv("FMP_AUTO_REFRESH", "0")
    assert "disabled" in auto.refresh(*args)
    monkeypatch.setenv("FMP_AUTO_REFRESH", "1")
    monkeypatch.setattr(fmp, "_DAILY_CAP", 1)
    fmp._save_quota({"date": fmp._today(), "count": 1})
    assert "quota" in auto.refresh(*args)
    monkeypatch.delenv("FMP_KEY")
    assert "FMP_KEY" in auto.refresh(*args)


def test_auto_rate_limit_stops_batch_and_preserves_price_metadata(cache, monkeypatch):
    from data import fmp_refresh as auto

    old = _days_ago(200)
    _write_prices("XYZ", [old])
    _write_raw_meta("XYZ", status="ok", fetched=old, req_start=old, req_end=old)
    calls = []
    monkeypatch.setattr(fmp, "_get", lambda url: (calls.append(1) or 429, []))
    result = auto.refresh(["XYZ", "ABC"], datetime.date.today(), set(), {"XYZ"})
    assert "429" in result and len(calls) == 1
    assert fmp._read_meta("XYZ")["fetched"] == old


def test_mixed_cache_does_not_reenable_stale_features(cache):
    from data import fmp_refresh as auto
    from data import volume_features as vf

    today = datetime.date.today()
    for symbol, age in [("OLD", 180), ("NEW", 1)]:
        _write_raw_meta(f"dividends:{symbol}", status="ok", fetched=_days_ago(age))
        _write_prices(symbol, [_days_ago(age + i) for i in reversed(range(40))])
    df = pd.DataFrame(
        {
            "symbol": ["OLD", "NEW"],
            "volume": 10.0,
            "current_price": 2.0,
            "div_growth_1y": 0.1,
            "div_streak_quarters": 5.0,
        }
    )
    vf.add_dollar_volume_features(df, today)
    assert df.dollar_vol_21d.tolist() == [20.0, 100.0]
    auto.mask_stale_dividends(df, today)
    assert df.div_growth_1y.isna().tolist() == [True, False]
    assert df.div_streak_quarters.isna().tolist() == [True, False]


def test_expiry_and_retry_delay_for_bad_symbol(cache, monkeypatch):
    from data import fmp_refresh as auto

    # Use the same UTC date as _days_ago, including after midnight UTC.
    today = datetime.date.fromisoformat(fmp._today())
    _write_prices("AAA", [_days_ago(9)])
    _write_raw_meta("AAA", status="ok", fetched=_days_ago(9), req_end=_days_ago(9))
    assert ("AAA", "prices") not in auto.plan(["AAA"], today, set(), set())
    assert ("AAA", "prices") in auto.plan(["AAA"], today + datetime.timedelta(days=1), set(), set())
    calls = []

    def fail(symbol, kind, asof):
        calls.append((symbol, kind))
        raise fmp.FMPNetworkError("HTTP 402")

    monkeypatch.setattr(auto, "update_one", fail)
    monkeypatch.setenv("FMP_AUTO_MAX_CALLS", "1")
    monkeypatch.setenv("FMP_AUTO_MAX_SECONDS", "0")
    assert "time limit" in auto.refresh(["AAA"], today, set(), set()) and not calls
    monkeypatch.setenv("FMP_AUTO_MAX_SECONDS", "60")
    for _ in range(2):
        assert "402" in auto.refresh(["AAA"], today, set(), set())
    assert len(set(calls)) == 2


@pytest.mark.parametrize("serial", [True, False])
def test_feature_inputs_refresh_before_warming_and_skip_cached_run(monkeypatch, serial):
    from cli.run_dashboard import RunState
    from core import progress
    from data import fmp_refresh as auto
    from data import fundamentals as ff

    state = RunState()
    events = []

    def update(symbols, today, payers, held, cancel):
        assert payers == held == {"AAA"}
        events.append("refresh")
        return "current: no checks due"

    def warm(*args):
        events.append("warm")
        return 1, 2

    monkeypatch.setattr(auto, "refresh", update)
    monkeypatch.setattr(ff, "serial_mode", lambda: serial)
    monkeypatch.setattr(ff, "_warm_feature_caches", warm)
    monkeypatch.setattr(
        ff, "_enrich_with_momentum", lambda *args: progress.stage("Price history", "prices")
    )
    monkeypatch.setattr(ff, "read_data_as_pd", lambda name: "cached")
    assert ff.get_fundamentals_df(["AAA"], False) == "cached" and not events
    progress.set_sink(state)
    try:
        result = ff._prepare_feature_inputs(
            ["AAA"], {"AAA": {"dividend_yield": 0.02}}, datetime.date.today(), {"AAA"}
        )
        assert result == ((None, None) if serial else (1, 2))
        assert events == (["refresh"] if serial else ["refresh", "warm"])
        assert [s.get("result") for s in state.steps if s["key"] == "Data Freshness"] == [
            "current: no checks due"
        ]
    finally:
        progress.set_sink(None)


def test_run_uses_shorter_budget_without_leaking_to_fetch(monkeypatch):
    from cli import commands
    from cli.main import _cmd_run

    seen = []
    monkeypatch.setattr(
        commands, "cmd_run", lambda **kwargs: seen.append(os.environ["FMP_AUTO_MAX_SECONDS"])
    )
    monkeypatch.delenv("FMP_AUTO_MAX_SECONDS", raising=False)
    _cmd_run([])
    assert "FMP_AUTO_MAX_SECONDS" not in os.environ
    monkeypatch.setenv("FMP_AUTO_MAX_SECONDS", "17")
    _cmd_run([])
    assert seen == ["120", "17"]


@pytest.mark.parametrize("value", [None, float("inf"), 0])
def test_bad_topup_price_does_not_replace_cache(cache, monkeypatch, value):
    from data import fmp_refresh as auto

    old = _days_ago(90)
    _write_prices("AAA", [old])
    rows = _rows([_days_ago(1)])
    rows[0]["adjClose"] = value
    monkeypatch.setattr(fmp, "_get", lambda url: (200, rows))
    with pytest.raises(ValueError):
        auto.update_one("AAA", "prices", datetime.date.today())
    assert list(pd.read_parquet(fmp._price_path("AAA")).index) == [old]
