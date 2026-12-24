"""market_structure cache: staleness is always checked, refreshes are capped,
and a failed fetch never overwrites good rows or gets stamped fresh."""

from __future__ import annotations

import datetime

import pandas as pd
import pytest

from data import market_structure as ms


def _iso(days_ago: int) -> str:
    return (datetime.date.today() - datetime.timedelta(days=days_ago)).isoformat()


def _row(sym: str, days_ago: int, **over) -> dict:
    row = dict.fromkeys(ms._SCHEMA_COLS)
    row.update(symbol=sym, fetched_date=_iso(days_ago), maintenance_ratio="0.25",
               instrument_type="stock", country="US", market_cap="1000")
    row.update(over)
    return row


@pytest.fixture
def cache(tmp_path, monkeypatch):
    path = tmp_path / "market_structure.csv"
    monkeypatch.setattr(ms, "_cache_path", lambda: path)

    def write(rows: list[dict]) -> None:
        pd.DataFrame(rows, columns=ms._SCHEMA_COLS).to_csv(path, index=False)

    def read() -> dict[str, dict]:
        df = pd.read_csv(path, dtype=str)
        return {r["symbol"]: r for r in df.to_dict("records")}

    return write, read


class _Fetcher:
    """Fake broker: records every request; `ok=False` simulates a failed login."""

    def __init__(self, monkeypatch, ok: bool = True, unknown: tuple[str, ...] = ()):
        self.ok, self.unknown = ok, set(unknown)
        self.instrument_calls: list[list[str]] = []
        self.rating_calls: list[str] = []
        monkeypatch.setattr(ms, "_fetch_instruments", self._instruments)
        monkeypatch.setattr(ms, "_fetch_fundamentals", self._fundamentals)
        monkeypatch.setattr(ms, "_fetch_ratings", self._ratings)

    def _instruments(self, symbols):
        self.instrument_calls.append(list(symbols))
        if not self.ok:
            return {}
        return {s: {"maintenance_ratio": "0.5", "day_trade_ratio": "0.25",
                    "instrument_type": "reit", "country": "CA",
                    "margin_initial_ratio": "0.5"}
                for s in symbols if s not in self.unknown}

    def _fundamentals(self, symbols):
        if not self.ok:
            return {}
        return {s: {"market_cap": "2000"} for s in symbols if s not in self.unknown}

    def _ratings(self, symbols):
        self.rating_calls.extend(symbols)
        return {}


def test_literal_na_is_a_cached_ticker_not_a_missing_row(cache, monkeypatch):
    write, _ = cache
    write([_row("NA", 0), _row("OLD", 100)])
    fake = _Fetcher(monkeypatch)
    ms.load_market_structure(["NA", "OLD"])
    assert fake.rating_calls == ["OLD"]
    assert ms._select_refresh(["NA", "OLD"], ms._load_cache()) == ([], 0)


def test_stale_rows_refresh_even_when_a_symbol_is_missing(cache, monkeypatch):
    write, read = cache
    write([_row("OLD", ms.STALE_DAYS + 200), _row("FRESH", 1)])
    fake = _Fetcher(monkeypatch)

    out = ms.load_market_structure(["OLD", "FRESH", "NEW"])

    # The old code fetched only NEW; OLD aged forever.
    assert sorted(fake.instrument_calls[0]) == ["NEW", "OLD"]
    rows = read()
    assert rows["OLD"]["fetched_date"] == _iso(0)
    assert rows["FRESH"]["fetched_date"] == _iso(1)
    assert out["OLD"]["instrument_type"] == "reit"
    assert out["FRESH"]["instrument_type"] == "stock"


def test_refresh_is_capped_oldest_first_and_missing_is_exempt(cache, monkeypatch, caplog):
    write, _ = cache
    monkeypatch.setattr(ms, "MAX_STALE_REFRESH_PER_RUN", 2)
    write([_row("S10", 10), _row("S40", 40), _row("S20", 20), _row("S30", 30),
           _row("BLANK", 0, fetched_date=None)])
    fake = _Fetcher(monkeypatch)

    with caplog.at_level("INFO", logger=ms.logger.name):
        ms.load_market_structure(["S10", "S40", "S20", "S30", "BLANK", "NEW1", "NEW2"])

    fetched = fake.instrument_calls[0]
    # Both missing symbols, plus the two oldest stale rows (a blank stamp is oldest).
    assert sorted(fetched) == ["BLANK", "NEW1", "NEW2", "S40"]
    assert len(fake.rating_calls) == 4
    assert any("3 stale symbols deferred" in r.getMessage() for r in caplog.records)


def test_failed_fetch_keeps_rows_and_does_not_stamp_fresh(cache, monkeypatch):
    write, read = cache
    stale_days = ms.STALE_DAYS + 30
    write([_row("OLD", stale_days)])
    _Fetcher(monkeypatch, ok=False)

    out = ms.load_market_structure(["OLD", "NEW"])

    rows = read()
    assert rows["OLD"]["fetched_date"] == _iso(stale_days)   # still stale → retried
    assert rows["OLD"]["instrument_type"] == "stock"         # not nulled
    assert rows["OLD"]["country"] == "US"
    assert "NEW" not in rows                                 # no all-null row cached
    assert out["OLD"]["maintenance_ratio"] == 0.25
    assert "NEW" not in out

    # Next run, with the broker back, both are picked up again.
    fake = _Fetcher(monkeypatch)
    ms.load_market_structure(["OLD", "NEW"])
    assert sorted(fake.instrument_calls[0]) == ["NEW", "OLD"]
    assert read()["NEW"]["fetched_date"] == _iso(0)


def test_null_field_never_erases_a_cached_value(cache, monkeypatch):
    write, read = cache
    write([_row("OLD", ms.STALE_DAYS + 1, description="A company")])
    _Fetcher(monkeypatch)   # returns no description

    ms.load_market_structure(["OLD"])

    row = read()["OLD"]
    assert row["description"] == "A company"
    assert row["market_cap"] == "2000"          # fresh value does replace the old one
    assert row["fetched_date"] == _iso(0)


def test_symbol_unknown_to_a_working_broker_is_negative_cached(cache, monkeypatch):
    write, read = cache
    write([_row("KNOWN", 1)])
    fake = _Fetcher(monkeypatch, unknown=("GHOST",))

    ms.load_market_structure(["KNOWN", "GHOST", "REAL"])
    assert read()["GHOST"]["fetched_date"] == _iso(0)

    fake.instrument_calls.clear()
    ms.load_market_structure(["KNOWN", "GHOST", "REAL"])
    assert fake.instrument_calls == []           # nothing stale, nothing re-requested


def test_auto_refresh_false_never_fetches(cache, monkeypatch):
    write, _ = cache
    write([_row("OLD", 400)])
    fake = _Fetcher(monkeypatch)
    out = ms.load_market_structure(["OLD", "NEW"], auto_refresh=False)
    assert fake.instrument_calls == []
    assert out["OLD"]["country"] == "US"
