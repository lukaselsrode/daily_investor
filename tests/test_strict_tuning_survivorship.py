"""Strict tuning must actually include historical delistings, not just survivors."""

import numpy as np
import pandas as pd
import pytest

from backtesting import data_loader, survivorship
from backtesting.regime_scope import FEATURE_WARMUP_DAYS
from data import fmp_client, pit_fundamentals

_DAYS = FEATURE_WARMUP_DAYS + 5
_DATES = pd.bdate_range("2024-01-02", periods=_DAYS).strftime("%Y-%m-%d")


@pytest.fixture
def cache(tmp_path, monkeypatch):
    prices = tmp_path / "prices"
    prices.mkdir()
    roster = tmp_path / "dead_universe.parquet"
    monkeypatch.setenv("FMP_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(survivorship, "_PRICE_DIR", str(prices))
    monkeypatch.setattr(survivorship, "_DEAD_PARQUET", str(roster))
    monkeypatch.setattr(data_loader, "ETFS", ["SPY"])
    monkeypatch.setattr(
        data_loader, "read_data_as_pd", lambda _: pd.DataFrame({"symbol": ["LIVE"]})
    )
    monkeypatch.setitem(data_loader.BACKTEST_PARAMS, "point_in_time_fundamentals", True)
    monkeypatch.setitem(data_loader.BACKTEST_PARAMS, "rebalance_frequency_days", 50)
    vix = pd.DataFrame({"close": 15.0}, index=_DATES)  # strict loads refuse a missing VIX
    monkeypatch.setattr(fmp_client, "eod_prices", lambda *a, **kw: vix)
    history = {"_fd": np.array(["2023-12-01"], dtype="datetime64[ns]")}
    monkeypatch.setattr(pit_fundamentals, "panel_history", lambda _: (history, None))

    frame = pd.DataFrame({"close": 40.0, "volume": 1e6}, index=_DATES)
    for sym in ("SPY", "LIVE"):
        frame.to_parquet(prices / f"{sym}.parquet")
    return roster, prices, frame


def _load(*, strict=True):
    return data_loader.load_and_precompute(
        _DAYS, survivorship_free=True, strict_tuning=strict, min_volume=500_000
    )


@pytest.mark.parametrize("artifact", ["missing", "empty", "unreadable", "missing-date"])
def test_strict_requires_delisted_artifact(cache, artifact):
    roster, _, _ = cache
    if artifact == "empty":
        pd.DataFrame(columns=["symbol", "delist_date"]).to_parquet(roster)
    elif artifact == "unreadable":
        roster.write_bytes(b"not parquet")
    elif artifact == "missing-date":
        pd.DataFrame({"symbol": ["DEAD"]}).to_parquet(roster)
    with pytest.raises(ValueError, match=r"dead_universe\.parquet"):
        _load()


def test_missing_artifact_fails_preflight_before_loading_survivors(cache, monkeypatch):
    monkeypatch.setattr(data_loader, "read_data_as_pd", lambda _: pytest.fail("loaded survivors"))
    with pytest.raises(ValueError, match=r"dead_universe\.parquet"):
        _load()


@pytest.mark.parametrize(
    "symbol, delist",
    [
        ("LIVE", _DATES[-1]),
        ("SPY", _DATES[-1]),
        ("ABCDW", _DATES[-1]),
        ("DEAD", "2023-01-01"),
        ("DEAD", "2026-01-01"),
        ("DEAD", "invalid"),
    ],
)
def test_strict_requires_a_distinct_historical_delisting(cache, symbol, delist):
    roster, prices, frame = cache
    pd.DataFrame({"symbol": [symbol], "delist_date": [delist]}).to_parquet(roster)
    frame.to_parquet(prices / f"{symbol}.parquet")
    with pytest.raises(ValueError, match="delisted"):
        _load()


@pytest.mark.parametrize(
    "case", ["no-file", "warmup-only", "invalid", "pre-listing", "post-delist", "illiquid"]
)
def test_strict_requires_tradeable_native_print_in_scored_span(cache, case):
    roster, prices, frame = cache
    first = _DATES[-2] if case == "pre-listing" else _DATES[0]
    pd.DataFrame(
        {"symbol": ["DEAD"], "first_date": [first], "delist_date": [_DATES[-2]]}
    ).to_parquet(roster)
    if case == "warmup-only":
        frame = frame.iloc[:FEATURE_WARMUP_DAYS]
    elif case == "invalid":
        frame.iloc[FEATURE_WARMUP_DAYS:, 0] = [0, -1, np.nan, np.inf, np.nan]
    elif case == "pre-listing":
        frame = frame.iloc[:-2]
    elif case == "post-delist":
        frame.iloc[FEATURE_WARMUP_DAYS:-1, 0] = np.nan
    elif case == "illiquid":
        frame["volume"] = 100
    if case != "no-file":
        frame.to_parquet(prices / "DEAD.parquet")
    with pytest.raises(ValueError, match="delisted"):
        _load()


def test_first_scored_native_print_counts_but_trailing_marks_are_not_tradeable(cache):
    roster, prices, frame = cache
    last = _DATES[FEATURE_WARMUP_DAYS]
    pd.DataFrame({"symbol": ["MISSING", "DEAD"], "delist_date": [last, last]}).to_parquet(roster)
    frame.loc[:last].to_parquet(prices / "DEAD.parquet")
    panel = _load()
    col = panel.symbols.index("DEAD")
    assert panel.prices[-1, col] == 40.0
    assert panel.tradeable_mask_daily[FEATURE_WARMUP_DAYS:, col].tolist() == [True] + [False] * 4
    assert "SURVIVORSHIP_FREE" in panel.lookahead_bias_level


def test_non_strict_can_still_load_without_delistings(cache):
    assert _load(strict=False).symbols == ["LIVE"]
