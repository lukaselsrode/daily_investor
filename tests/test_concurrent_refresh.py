"""Exercise refresh wiring and publication with fake providers, no broker or HTTP calls."""

from threading import Event

import pandas as pd
import pytest

from data import cache, fundamentals, market, news


def test_parallel_refresh_waits_for_news_then_tops_up_fresh_scores(monkeypatch):
    started = Event()
    market_started = Event()
    scored = Event()
    scores = pd.DataFrame({"symbol": ["AAA"], "value_metric": [0.7]})
    original_news = pd.DataFrame({"symbol": ["AAA"], "news": ["[]"]})
    structure = pd.DataFrame({"symbol": ["AAA"], "market_cap": [12345]})

    def fake_news(tickers, refresh, *, cancel):
        assert tickers == ["AAA"] and refresh and not cancel.is_set()
        started.set()
        assert scored.wait(3), "news should overlap fundamentals"
        return original_news

    def fake_market(symbols, *, background):
        assert list(symbols) == ["AAA"] and background
        market_started.set()
        return structure

    def fake_fundamentals(tickers, refresh, *, portfolio_symbols, on_symbols_fetched):
        assert started.wait(3), "news should start before scoring completes"
        assert tickers == ["AAA"] and refresh and portfolio_symbols == {"AAA"}
        on_symbols_fetched(tickers)
        assert market_started.wait(3), "market structure should start before scoring completes"
        scored.set()
        return scores

    touched = []

    def fake_top_up(metrics, held):
        assert scores is metrics and held == {"AAA"}
        touched.append("top-up")
        return None  # A missing top-up result must not discard the prior news frame.

    monkeypatch.setattr(market, "get_news_df", fake_news)
    monkeypatch.setattr(market, "_market_structure_frame", fake_market)
    monkeypatch.setattr(market, "get_fundamentals_df", fake_fundamentals)
    monkeypatch.setattr(news, "top_up_priority_news", fake_top_up)
    result, headlines, task = market._refresh_in_parallel(["AAA"], {"AAA"})
    assert result is scores and headlines is original_news and task.result() is structure
    assert touched == ["top-up"]


def test_fundamental_error_cancels_only_its_own_news_task(monkeypatch):
    observed_cancel = []
    first = Event()

    def fake_news(*args, cancel, **kwargs):
        first.set()
        assert cancel.wait(3)
        observed_cancel.append(cancel)
        raise news.NewsFetchCancelled

    def failed_scores(*args, **kwargs):
        assert first.wait(3)
        raise RuntimeError("no usable price data")

    monkeypatch.setattr(market, "get_news_df", fake_news)
    monkeypatch.setattr(market, "get_fundamentals_df", failed_scores)
    with pytest.raises(RuntimeError, match="no usable price data"):
        market._refresh_in_parallel(["AAA"], set())
    assert len(observed_cancel) == 1 and not news._CANCEL.is_set()


def test_csv_cannot_replace_previous_snapshot_if_serialization_fails(tmp_path, monkeypatch):
    target = tmp_path / "agg_data_2026_12_23_16_00.csv"
    old = b"symbol,value_metric\nAAA,0.4\n"
    target.write_bytes(old)
    monkeypatch.setattr(cache, "_dated_filename", lambda _name: str(target))
    frame = pd.DataFrame({"symbol": ["BBB"], "value_metric": [0.81]})

    def interrupted(handle, **_kw):
        handle.write("symbol,value_metric\nBBB,")
        assert target.read_bytes() == old
        raise OSError("disk full")

    with monkeypatch.context() as mock:
        mock.setattr(frame, "to_csv", interrupted)
        with pytest.raises(OSError, match="disk full"):
            cache.store_data_as_csv("agg_data", [], frame)
    assert target.read_bytes() == old and not list(tmp_path.glob(".agg_data-*.tmp"))
    cache.store_data_as_csv("agg_data", [], frame)
    pd.testing.assert_frame_equal(pd.read_csv(target), frame)


def test_price_history_retries_only_missing_and_recovers(monkeypatch):
    monkeypatch.setenv("PRICE_HISTORY_THREADS", "1")
    monkeypatch.setattr(fundamentals, "_pause", lambda _s: None)
    monkeypatch.setattr(fundamentals, "_spy_reference", lambda: (dict.fromkeys(("1m", "3m", "6m", "5d")), None))
    calls = []
    data = {"AAA": {}, "BBB": {}}
    closes = pd.Series(range(100, 325), index=pd.bdate_range("2025-01-01", periods=225))

    def fake_closes(symbols, *, threaded):
        assert not threaded
        calls.append(tuple(symbols))
        return {"AAA" if len(calls) == 1 else "BBB": closes}

    monkeypatch.setattr(fundamentals, "_download_closes", fake_closes)
    fundamentals._enrich_with_momentum(list(data), data)
    assert calls == [("AAA", "BBB"), ("BBB",)]
    assert data["AAA"]["return_1m"] == data["BBB"]["return_1m"] > 0


def test_price_coverage_fails_closed_after_retries(monkeypatch):
    monkeypatch.setenv("PRICE_HISTORY_THREADS", "1")
    monkeypatch.setattr(fundamentals, "_pause", lambda _s: None)
    monkeypatch.setattr(fundamentals, "_spy_reference", lambda: (dict.fromkeys(("1m", "3m", "6m", "5d")), None))
    calls = []

    def empty_closes(symbols, *, threaded):
        calls.append(tuple(symbols))
        return {}

    monkeypatch.setattr(fundamentals, "_download_closes", empty_closes)
    data = {f"SYM_{i}": {} for i in range(60)}
    with pytest.raises(RuntimeError, match="0/60 symbols with usable 1-month returns"):
        fundamentals._enrich_with_momentum(list(data), data)
    assert sum(map(len, calls)) == len(data) * (1 + fundamentals._RETRY_ROUNDS)
    assert all(not feats for feats in data.values())
