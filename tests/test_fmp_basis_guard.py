"""FMP price top-ups must not splice two adjustment bases into one series.

Bug fixed 2026-12-29: a split/dividend between fetches re-bases FMP's whole
adjusted series, but the top-up merge concatenated the new tail onto old-basis
bars (1,129 cached symbols seamed; worst 80x). The guard: tail fetches overlap
the stored bars by ~3 weeks, the merge compares closes on the overlap, and a
median ratio off by >5% triggers one full-range re-fetch that OVERWRITES the
cache with a single coherent basis.

No network: `_get` is monkeypatched; cache dirs point at tmp_path.
"""

import datetime
import os

import pandas as pd
import pytest

from data import fmp_client as fmp


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(fmp, "_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(fmp, "_PRICE_DIR", str(tmp_path / "prices"))
    monkeypatch.setattr(fmp, "_STMT_DIR", str(tmp_path / "statements"))
    monkeypatch.setattr(fmp, "_META_DIR", str(tmp_path / "meta"))
    monkeypatch.setattr(fmp, "_QUOTA_PATH", str(tmp_path / "meta" / "_quota.json"))
    monkeypatch.setenv("FMP_KEY", "test-key")
    return tmp_path


def _days_ago(n: int) -> str:
    return (datetime.date.fromisoformat(fmp._today()) - datetime.timedelta(days=n)).isoformat()


def _write_prices(symbol: str, closes: dict[str, float]) -> None:
    os.makedirs(fmp._PRICE_DIR, exist_ok=True)
    df = pd.DataFrame(
        {
            "open": list(closes.values()),
            "high": list(closes.values()),
            "low": list(closes.values()),
            "close": list(closes.values()),
            "volume": 100,
        },
        index=pd.Index(list(closes.keys()), name="date"),
    )
    df.to_parquet(fmp._price_path(symbol))


def _write_meta(symbol: str, fetched: str, req_start: str, req_end: str) -> None:
    os.makedirs(fmp._META_DIR, exist_ok=True)
    import json

    with open(fmp._meta_path(symbol), "w") as fh:
        json.dump(
            {"status": "ok", "fetched": fetched, "req_start": req_start, "req_end": req_end}, fh
        )


def _rows(closes: dict[str, float]) -> list[dict]:
    return [
        {"date": d, "adjOpen": c, "adjHigh": c, "adjLow": c, "adjClose": c, "volume": 100}
        for d, c in closes.items()
    ]


def test_basis_break_detection():
    idx_old = pd.Index(["2026-01-02", "2026-01-03"], name="date")
    prior = pd.DataFrame({"close": [100.0, 102.0]}, index=idx_old)
    rebased = pd.DataFrame({"close": [10.0, 10.2]}, index=idx_old)  # 10:1 split
    drifted = pd.DataFrame({"close": [100.4, 102.4]}, index=idx_old)  # dividend drift
    disjoint = pd.DataFrame({"close": [1.0]}, index=pd.Index(["2026-02-02"], name="date"))
    assert fmp._basis_break(prior, rebased) is True
    assert fmp._basis_break(prior, drifted) is False
    assert fmp._basis_break(prior, disjoint) is False  # nothing to verify


def test_split_triggers_full_refetch_and_overwrite(cache, monkeypatch):
    """Old bars at 100.0; a 10:1 split re-bases everything to ~10.0. The top-up
    overlap disagrees -> one extra full-range call -> cache holds ONE basis."""
    today = fmp._today()
    stale = _days_ago(10)
    deep = _days_ago(400)
    _write_prices("SPLT", {deep: 100.0, _days_ago(12): 100.0, stale: 100.0})
    _write_meta("SPLT", fetched=stale, req_start=deep, req_end=stale)

    calls: list[str] = []

    def fake_get(url: str):
        calls.append(url)
        if len(calls) == 1:  # tail + overlap, on the NEW basis
            return 200, _rows({stale: 10.0, _days_ago(1): 10.2, today: 10.3})
        # full-range re-fetch, all on the new basis
        return 200, _rows(
            {deep: 10.0, _days_ago(12): 10.0, stale: 10.0, _days_ago(1): 10.2, today: 10.3}
        )

    monkeypatch.setattr(fmp, "_get", fake_get)
    df = fmp.eod_prices("SPLT", deep, today, allow_fetch=True)

    assert len(calls) == 2, "basis break must trigger exactly one full re-fetch"
    assert f"from={deep}" in calls[1], "the re-fetch must span the whole covered range"
    stored = pd.read_parquet(fmp._price_path("SPLT"))
    assert float(stored["close"].max()) <= 10.3, "no old-basis bars may survive"
    assert deep in stored.index, "deep history is kept, on the new basis"
    assert df is not None and today in df.index


def test_failed_refetch_keeps_cache_coherent(cache, monkeypatch):
    """When the full re-fetch fails, the old (coherent, stale) cache is preserved
    and nothing is spliced; meta is not advanced, so the next run retries."""
    today = fmp._today()
    stale = _days_ago(10)
    _write_prices("SPLT", {_days_ago(12): 100.0, stale: 100.0})
    _write_meta("SPLT", fetched=stale, req_start=_days_ago(12), req_end=stale)

    def fake_get(url: str):
        if "from=" + _days_ago(31) in url:  # tail + 21d overlap
            return 200, _rows({stale: 10.0, today: 10.3})
        return 500, None

    monkeypatch.setattr(fmp, "_get", fake_get)
    df = fmp.eod_prices("SPLT", _days_ago(12), today, allow_fetch=True)

    stored = pd.read_parquet(fmp._price_path("SPLT"))
    assert list(stored["close"]) == [100.0, 100.0], "cache must stay untouched"
    assert fmp._read_meta("SPLT")["req_end"] == stale, "coverage must not advance"
    assert df is not None and today not in df.index


def test_drain_cools_down_symbol_specific_http_errors(cache, monkeypatch):
    """A 404-ish symbol must get a cooldown and NOT stop the drain window; a 429
    (global throttle) must still stop it. Before 2026-12-29 any non-402 error
    stopped the window with no cooldown, so the offender wedged every run."""
    import datetime as dt
    import time

    from data import fmp_refresh as auto

    window = fmp.RequestWindow(10, time.monotonic() + 60, None)
    deferred: list[tuple[str, str]] = []
    monkeypatch.setattr(
        fmp, "defer_auto_retry", lambda key, until: deferred.append((key, str(until)))
    )

    def raise_404(symbol, kind, today):
        raise fmp.FMPNetworkError("HTTP 404")

    monkeypatch.setattr(auto, "update_one", raise_404)
    today = dt.date.today()
    assert auto._check(("BAD", "prices"), today, window) == "failed"
    assert deferred and deferred[0][0] == "BAD"
    assert not window.stop.is_set(), "a per-symbol 404 must not stop the drain"

    def raise_429(symbol, kind, today):
        raise fmp.FMPNetworkError("HTTP 429")

    monkeypatch.setattr(auto, "update_one", raise_429)
    with pytest.raises(fmp.FMPNetworkError):
        auto._check(("ANY", "prices"), today, window)
    assert window.stop.is_set(), "a global throttle must stop the drain"


def test_benign_drift_merges_incrementally(cache, monkeypatch):
    """Sub-tolerance drift (a new dividend) merges tail onto deep history as before."""
    today = fmp._today()
    stale = _days_ago(10)
    deep = _days_ago(400)
    _write_prices("DIV", {deep: 50.0, stale: 100.0})
    _write_meta("DIV", fetched=stale, req_start=deep, req_end=stale)

    calls: list[str] = []

    def fake_get(url: str):
        calls.append(url)
        return 200, _rows({stale: 99.6, today: 101.0})  # 0.4% re-base

    monkeypatch.setattr(fmp, "_get", fake_get)
    fmp.eod_prices("DIV", deep, today, allow_fetch=True)

    assert len(calls) == 1
    stored = pd.read_parquet(fmp._price_path("DIV"))
    assert deep in stored.index and today in stored.index
    assert float(stored.loc[stale, "close"]) == 99.6, "new bars win on overlap"
