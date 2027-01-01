"""D19 — the dollar-volume gate multiplied past volume by a close already lowered by dividends
paid AFTER the date. Driven through the REAL loader and snapshot fill. Live must not change."""

import numpy as np
import pandas as pd
import pytest

from backtesting import data_loader, simulator
from data import fmp_client
from data.volume_features import DollarVolumeCache, compute_features_asof
from tests import test_pit_prefix as prefix

filings, local_history = prefix.filings, prefix.local_history  # shared fixtures
DV = 40.0 * 1e6  # the fixture's close x volume
LIFT = 1.0 + 8.0 / 40.0  # one dividend of 8 on a cached close of 40


@pytest.fixture
def payer(local_history, filings, monkeypatch, tmp_path):
    """Every name pays 8.0 once. 400+ quiet days after it ground the level close."""
    _, series, frame = local_history
    monkeypatch.setattr(fmp_client, "_PRICE_DIR", str(tmp_path / "prices"))
    bars = pd.bdate_range("2023-06-01", "2025-12-31").strftime("%Y-%m-%d")
    for symbol in ("A", "B"):
        pd.DataFrame({"close": 40.0, "volume": 1e6}, index=bars).to_parquet(
            tmp_path / "prices" / f"{symbol}.parquet")

    def load(*ex_dates, **kw):
        filings["dividends"] = [{"date": d, "adjDividend": 8.0} for d in ex_dates]
        return data_loader.load_and_precompute(len(frame), survivorship_free=True, **kw)

    return load, frame.index, series


def test_gate_reads_turnover_as_it_was_before_later_dividends(payer, monkeypatch):
    load, dates, _ = payer
    pc = load("2024-06-03")
    ready = slice(simulator._DV21_MIN_ROWS, None)
    assert pc.dollar_vol_21d_daily[ready] == pytest.approx(DV * LIFT)
    monkeypatch.setitem(simulator.RISK_LIMITS, "min_dollar_volume", DV * 1.1)
    assert simulator._liquidity_gate(pc, 20, 2).all()
    before = load("2024-06-03", level_dollar_volume=False)
    assert before.dollar_vol_21d_daily[ready] == pytest.approx(DV)
    assert not simulator._liquidity_gate(before, 20, 2).any()


def test_gate_matches_a_live_cache_around_an_ex_date(payer):
    """A window ending before the ex-date is undone; once it has passed, live's own cached
    close carries that dividend too, so nothing is undone. Row d reads sessions up to d-1."""
    load, dates, _ = payer
    got = load(dates[15]).dollar_vol_21d_daily[:, 0]
    assert got[12:16] == pytest.approx(DV * LIFT)
    assert got[16:] == pytest.approx(DV)


def test_gate_keeps_the_cached_close_without_a_dividend_basis(payer, caplog):
    load, dates, _ = payer
    recent = [str(d.date()) for d in pd.date_range("2024-06-03", "2025-12-01", freq="91D")]
    with caplog.at_level("INFO", logger=data_loader.logger.name):
        pc = load(*recent)
    assert pc.dollar_vol_21d_daily[12:] == pytest.approx(DV)
    assert "(2 names) left on the cached close" in caplog.text


def test_only_the_gate_moves(payer):
    load, _, _ = payer
    after, before = load("2024-06-03"), load("2024-06-03", level_dollar_volume=False)
    for key in ("prices", "dollar_volume_daily", "rel_volume_daily", "share_adv_mask_daily",
                "real_print_mask_daily", "quality_scores_daily", "market_caps_daily"):
        np.testing.assert_equal(getattr(after, key), getattr(before, key), err_msg=key)


def test_snapshot_fill_undoes_later_dividends_and_live_does_not(payer):
    load, dates, _ = payer
    load("2024-06-03")
    asof = dates[-1]
    live = compute_features_asof(["A"], asof, DollarVolumeCache()).loc["A"]
    past = compute_features_asof(["A"], asof, DollarVolumeCache(level_close=True)).loc["A"]
    for col in ("dollar_vol_5d", "dollar_vol_21d", "dollar_vol_63d"):
        assert live[col] == pytest.approx(DV)
        assert past[col] == pytest.approx(DV * LIFT)
    assert past["dollar_vol_cv_63d"] == live["dollar_vol_cv_63d"]


def test_snapshot_fill_reads_the_level_of_its_own_last_session(payer):
    """On the ex-date the cached close of the day already carries the dividend."""
    load, dates, _ = payer
    load(dates[15])
    cache = DollarVolumeCache(level_close=True)
    at = {d: compute_features_asof(["A"], d, cache).loc["A", "dollar_vol_21d"] for d in dates[14:16]}
    assert list(at.values()) == pytest.approx([DV * LIFT, DV])


def test_snapshot_migration_asks_for_the_level_close(monkeypatch, tmp_path):
    import data.volume_features as vf
    from strategy import snapshots

    asked = []
    real = vf.DollarVolumeCache
    monkeypatch.setattr(vf, "DollarVolumeCache", lambda *a, **kw: asked.append(kw) or real(*a, **kw))
    pd.DataFrame({"symbol": ["A"], "value_metric": [0.1]}).to_parquet(tmp_path / "2024-02-01.parquet")
    snapshots.rescore_snapshots(input_dir=tmp_path, dry_run=True)
    assert asked == [{"level_close": True}]
