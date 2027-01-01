"""Extending the cache must not rewrite an earlier historical decision."""

from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from backtesting import cluster_tracker as ct
from backtesting import data_loader, simulator, survivorship
from backtesting.pit_precompute import build_pit_factor_panels
from backtesting.regime_scope import slice_precomp
from data import fmp_client
from data import fundamental_features as ff
from data.pit_fundamentals import fundamentals_asof
from tests.test_pit_wiring import _loose_cs, _mk_precomp
from util import SCORING_PARAMS


@pytest.fixture
def filings(monkeypatch):
    rows = []
    for i, end in enumerate(pd.date_range("2022-03-31", periods=8, freq="QE")):
        rows.append(dict(
            date=str(end.date()), fiscalYear=end.year, period=f"Q{end.quarter}",
            filingDate=str((end + pd.Timedelta(days=30)).date()),
            reportedCurrency="USD", netIncome=10, epsDiluted=1, revenue=100, grossProfit=50,
            weightedAverageShsOutDil=100 + i, totalAssets=500,
            totalStockholdersEquity=200 + i, totalDebt=20,
            operatingCashFlow=30, freeCashFlow=20, commonDividendsPaid=-5,
        ))
    cache = {k: rows.copy() for k in (
        "income-statement", "balance-sheet-statement", "cash-flow-statement"
    )}

    def read(symbol, kind, *, allow_fetch):
        assert not allow_fetch
        if kind in cache:
            return pd.DataFrame(cache[kind][::-1])
        return None

    monkeypatch.setattr(ff, "statement", read)
    monkeypatch.setattr(fmp_client, "statement", read)
    return cache


def _panels(dates):
    return build_pit_factor_panels(
        ["A"], pd.DatetimeIndex(dates), np.full((len(dates), 1), 40.0),
        ["Tech"], ["Software"], None, None, 1, SCORING_PARAMS,
    )


def test_revisions_are_events_not_new_quarters(filings):
    dates = ["2024-02-01", "2024-02-05", "2024-02-06", "2024-02-07", "2024-02-08"]
    before = _panels(dates[:2])
    original = ff.FundamentalsCache().timeline("A")
    inc, bal, cf = filings.values()
    # An old amendment outside the TTM cannot displace a current quarter or balance.
    inc.append(dict(inc[0], filingDate=dates[1], epsDiluted=100, grossProfit=0))
    bal.append(dict(bal[0], filingDate=dates[1], totalStockholdersEquity=1))
    # An amendment inside the TTM replaces just that quarter, not the latest shares.
    inc.append(dict(inc[5], filingDate=dates[2], epsDiluted=-10, weightedAverageShsOutDil=1))
    # These arrive independently of any income filing.
    cf.append(dict(cf[6], filingDate=dates[3], freeCashFlow=0))
    bal.append(dict(bal[7], filingDate=dates[3], totalStockholdersEquity=400))
    after = _panels(dates)
    for name, panel in before.items():
        np.testing.assert_array_equal(after[name][:2], panel, err_msg=name)
    assert after["value_penalty_daily"][2, 0] == 0 < after["value_penalty_daily"][3, 0]
    timeline = ff.FundamentalsCache().timeline("A")
    pd.testing.assert_frame_equal(timeline.iloc[:len(original)], original)
    rows = [ff._timeline_row_asof(timeline, pd.Timestamp(d)) for d in dates]
    assert [r["ttm_eps"] for r in rows] == [4, 4, 4, -7, -7]
    assert rows[2]["gm_trend_yoy"] == pytest.approx(0.125)
    assert [r["book"] for r in rows] == [207, 207, 207, 207, 400]
    assert [r["ttm_fcf"] for r in rows] == [80, 80, 80, 80, 60]
    for d, row in zip(dates, rows, strict=True):
        scalar = fundamentals_asof("A", d, 40)
        assert scalar["ttm_eps"] == row["ttm_eps"]
        assert scalar["market_cap"] == 40 * row["shares"] == 40 * 107
        assert scalar["pb"] == pytest.approx(40 * 107 / row["book"])


def test_cadence_is_inferred_only_from_public_periods(filings):
    for kind, rows in filings.items():
        filings[kind] = [rows[1], rows[3]]
    cutoff = "2023-04-30"
    old = ff.FundamentalsCache().timeline("A")
    before = _panels([cutoff])
    for rows in filings.values():
        for i, end in enumerate(pd.date_range("2023-03-31", periods=4, freq="QE")):
            rows.append(dict(rows[0], date=str(end.date()), fiscalYear=2023, period=f"Q{i+1}",
                             filingDate=str((end + pd.Timedelta(days=30)).date())))
    new = ff.FundamentalsCache().timeline("A")
    pd.testing.assert_frame_equal(old, new.iloc[:2])
    assert fundamentals_asof("A", cutoff, 40)["ttm_eps"] == 2
    assert ff._timeline_row_asof(new, pd.Timestamp("2023-05-01")) is None
    assert new.iloc[-1]["ttm_eps"] == 4
    for name, panel in _panels([cutoff, "2024-02-01"]).items():
        np.testing.assert_array_equal(panel[:1], before[name])


def test_future_year_of_history_cannot_unlock_early_balance(filings):
    cutoff = "2022-12-01"
    assert ff._timeline_row_asof(ff.FundamentalsCache().timeline("A"), pd.Timestamp(cutoff)) is None
    with pytest.raises(RuntimeError, match="no symbol"):
        _panels([cutoff])


def test_late_correction_does_not_revive_stale_periods(filings):
    for rows in filings.values():
        rows.append(dict(rows[1], filingDate="2025-04-01"))
    assert fundamentals_asof("A", "2025-04-02", 40) is None
    with pytest.raises(RuntimeError, match="no symbol"):
        _panels(["2025-04-02"])


def test_cluster_fits_only_eligible_daily_rows_and_preserves_indices(monkeypatch):
    sklearn = pytest.importorskip("sklearn.preprocessing")
    fit = sklearn.StandardScaler.fit_transform
    seen = []

    def capture(self, x):
        seen.append(x.copy())
        return fit(self, x)

    monkeypatch.setattr(sklearn.StandardScaler, "fit_transform", capture)
    pc = _mk_precomp(4, 11, with_pit=True)
    pc.quality_scores_daily[1] = np.arange(11)
    pc.income_scores_daily[1] = np.arange(11) ** 2
    pc.prices[1, [1, 7, 9]] = [np.nan, 0, np.inf]
    mask = np.ones_like(pc.prices, bool)
    mask[1, 4] = False
    mask[2] = False
    adv = np.ones_like(mask)
    adv[1, 10] = False  # Native print, but outside the investable cluster fit.
    pc = pc._replace(
        tradeable_mask_daily=mask, share_adv_mask_daily=adv, excluded_mask=np.arange(11) == 5,
    )
    idx = np.array([0, 2, 3, 6, 8])
    labels = ct.precompute_cluster_labels(pc, [1, 2], 2)
    assert labels is ct.precompute_cluster_labels(pc, [1, 2], 2)
    assert labels.dtype == np.int32 and labels.shape == (2, 11)
    np.testing.assert_array_equal(np.flatnonzero(labels[0] >= 0), idx)
    assert (labels[1] == -1).all() and len(seen) == 1
    np.testing.assert_array_equal(seen[0], np.column_stack([idx, idx**2]))
    changed = slice_precomp(pc, slice(1, 2))._replace(
        quality_scores=np.arange(11)[::-1], income_scores=np.arange(11) * 10,
    )
    rows = {}
    with ct.cluster_window(changed, 1, rows):
        np.testing.assert_array_equal(ct.precompute_cluster_labels(changed, [0], 2), labels[:1])
    with ct.cluster_window(pc, 0, rows):
        np.testing.assert_array_equal(ct.precompute_cluster_labels(pc, [1], 2), labels[:1])
    assert len(seen) == 2
    np.testing.assert_array_equal(seen[0], seen[1])


def test_cluster_without_pit_uses_prices_only():
    pytest.importorskip("sklearn")
    pc = _mk_precomp(2, 10)._replace(quality_scores=np.arange(10), income_scores=np.arange(10))
    assert (ct.precompute_cluster_labels(pc, [0], 2) == -1).all()
    pc = pc._replace(rs_3m_daily=np.arange(20).reshape(2, 10))
    assert len(np.unique(ct.precompute_cluster_labels(pc, [0], 2))) == 2


def test_native_membership_does_not_look_for_next_quote(monkeypatch):
    frame = pd.DataFrame({"close": 20.0, "volume": 1e6}, index=["2024-01-01", "2024-01-02", "2024-01-03"])
    monkeypatch.setattr(survivorship, "_load_series", lambda s: frame if s == "SPY" else frame.iloc[::2])
    _, _, _, mask = survivorship.assemble(pd.DataFrame(), ["A"], [], "SPY", 3, add_dead=False)
    assert mask["A"].tolist() == [True, False, True]


@pytest.fixture
def local_history(monkeypatch, tmp_path, filings):
    (tmp_path / "prices").mkdir()
    monkeypatch.setenv("FMP_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(fmp_client, "eod_prices", lambda *a, **kw: None)
    monkeypatch.setattr(data_loader, "ETFS", ["ETF"])
    monkeypatch.setattr(survivorship, "dead_universe", pd.DataFrame)
    dates = pd.bdate_range("2024-02-01", periods=24).strftime("%Y-%m-%d")
    frame = pd.DataFrame({"close": 40.0, "volume": 1e6}, index=dates)
    series = {"B": frame.copy(), "ETF": frame.iloc[:16]}
    monkeypatch.setattr(survivorship, "_load_series", lambda s: series.get(s, frame))
    agg = pd.DataFrame({"symbol": ["A", "B"], "volume": [1, 1e7], "market_cap": 1e12,
                        "value_metric": 1.0, "dollar_vol_63d": 1e8, "dividend_yield": 0.5})
    monkeypatch.setattr(data_loader, "read_data_as_pd", lambda _: agg.copy())
    return agg, series, frame


def test_loader_uses_historical_liquidity_not_snapshot(local_history, filings, monkeypatch, tmp_path):
    agg, series, frame = local_history
    dates = frame.index
    series["B"].loc[dates[:16], "volume"] = 100
    filings["dividends"] = [{"date": dates[15], "adjDividend": 8.0}]
    # Price-level contract (data.price_levels): a payer's cached close needs a dividend
    # basis. The cached bars run 400+ days past the single ex-date with no further
    # dividend, so from dates[15] on the cached close is the as-traded close.
    monkeypatch.setattr(fmp_client, "_PRICE_DIR", str(tmp_path / "prices"))
    bars = pd.bdate_range("2023-06-01", "2025-06-30").strftime("%Y-%m-%d")
    for symbol in ("A", "B"):
        pd.DataFrame({"close": 40.0, "volume": 1e6}, index=bars).to_parquet(
            tmp_path / "prices" / f"{symbol}.parquet"
        )
    first = data_loader.load_and_precompute(len(dates), survivorship_free=True, min_volume=500_000)
    agg["volume"] = [1e7, 1]
    agg["market_cap"] = 1
    agg["dividend_yield"] = 0
    agg["value_metric"] = -2
    series["ETF"] = frame
    second = data_loader.load_and_precompute(len(dates), survivorship_free=True, min_volume=500_000)
    assert first.symbols == second.symbols == ["A", "B"]
    assert first.etf_symbols == second.etf_symbols == ["ETF"]
    np.testing.assert_array_equal(first.tradeable_mask_daily, second.tradeable_mask_daily)
    assert first.tradeable_mask_daily.all()
    np.testing.assert_array_equal(first.share_adv_mask_daily, second.share_adv_mask_daily)
    assert not first.share_adv_mask_daily[:12].any()
    np.testing.assert_array_equal(first.share_adv_mask_daily[12:], np.tile([True, False], (12, 1)))
    for key in ("yield_trap_mask", "market_caps", "volume_arr", "quality_scores_daily", "income_scores_daily",
                "yield_trap_mask_daily", "market_caps_daily", "baseline_scores"):
        np.testing.assert_equal(getattr(first, key), getattr(second, key))
    assert not first.yield_trap_mask_daily[15, 0] and first.yield_trap_mask_daily[20, 0]
    assert first.market_caps_daily[15, 0] == 40 * 107
    assert first.market_caps_daily[15, 1] == 40 * 107


def test_share_adv_drop_blocks_adds_not_held_scores_or_exits(local_history, monkeypatch):
    _, series, frame = local_history
    monkeypatch.setitem(simulator.RISK_LIMITS, "min_dollar_volume", 1_000_000)
    # A share or two of daily variation: an exact (close, volume) repeat is vendor padding (D11).
    series["B"]["volume"] = 500_000 + np.arange(len(frame))

    def load(floor):
        return data_loader.load_and_precompute(len(frame), survivorship_free=True, min_volume=floor)

    before = load(500_000)
    series["B"].loc[frame.index[15:], "volume"] = 100_000 + np.arange(9)  # Still clears the dollar floor.
    after = load(500_000)
    control = load(0)
    params = simulator.get_default_params()[:16].copy()
    params[:5] = [0, 1, 0, 0, 0]  # Quality only, no ETF allocation.
    params[7] = -1.0  # Isolate the hard quality exit from weak-value rules.
    # Rebalance after the drop: real PIT scores and cross-sectional ranks, not zombie floors.
    assert after.quality_scores_daily[20, 1] == control.quality_scores_daily[20, 1] > 0
    for score in (simulator._momentum_score_at_day, simulator.score_stocks_at_day):
        np.testing.assert_array_equal(score(after, params, 20), score(control, params, 20))
    assert control.share_adv_mask_daily is None
    np.testing.assert_array_equal(after.share_adv_mask_daily[:16], before.share_adv_mask_daily[:16])
    window = slice_precomp(after, slice(15, None))
    assert window.share_adv_mask_daily[:, 1].tolist() == [True] + [False] * 8
    assert window.tradeable_mask_daily.all()
    assert (window.dollar_vol_21d_daily > 1_000_000).all()

    # Open on the last eligible day. Only a subsequent real quality breach can force a sale.
    monkeypatch.setattr(simulator, "_SELL_LOW_QUALITY_BELOW", 0.1)
    quality = window.quality_scores_daily.copy()
    quality[7:, 1] = -1.0

    def trades_for_b(pc):
        result = simulator.run_simulation(
            pc._replace(quality_scores_daily=quality), params, weekly_contribution=5_000,
            rebalance_frequency_days=5, exit_check_frequency_days=1, cs_params=_loose_cs(0),
            archetype_aware=False, scope="active_sleeve_compounding",
        )
        return [t for t in result.trade_log if t.symbol == "B"]

    ungated = trades_for_b(window._replace(share_adv_mask_daily=None))
    assert [int(t.date) for t in ungated if t.side == "buy"] == [0, 5]
    trades = trades_for_b(window)
    assert [(t.side, int(t.date)) for t in trades] == [("buy", 0), ("sell", 7)]
    assert trades[-1].exit_type == "quality_floor"


def test_share_floor_admits_a_name_exactly_on_the_floor(local_history):
    """The floor is inclusive. Volume is constant and the close alternates, so no row is an
    exact (close, volume) repeat (vendor padding, D11) and the trailing mean is exact."""
    _, series, frame = local_history
    floor = 500_000
    series["B"]["close"] = np.where(np.arange(len(frame)) % 2, 40.5, 40.0)

    def eligible(volume):
        series["B"]["volume"] = float(volume)
        pc = data_loader.load_and_precompute(len(frame), survivorship_free=True, min_volume=floor)
        assert pc.real_print_mask_daily[:, 1].all()
        return pc.share_adv_mask_daily[simulator._DV21_MIN_ROWS:, 1]

    assert eligible(floor).all()
    assert not eligible(floor - 1).any()


def test_pit_consumers_ignore_poisoned_static_inputs(monkeypatch):
    from portfolio import position_archetypes as archetypes

    pc = _mk_precomp(4, 2, with_pit=True)._replace(
        yield_trap_mask=np.ones(2, bool), market_caps=np.full(2, 1e12), momentum_scores=np.ones(2),
        dollar_vol_21d_daily=np.full((4, 2), np.nan),
    )
    cs = dict(_loose_cs(0), min_conditional_momentum_score=0.5)
    monkeypatch.setitem(simulator.RISK_LIMITS, "min_dollar_volume", 0)
    mask, _ = simulator.select_candidates(0, np.ones(2), pc, np.zeros(16), cs, mom_scores=np.zeros(2))
    assert not mask.any()  # No daily trap flag => no exemption from the income gate.
    monkeypatch.setitem(simulator.RISK_LIMITS, "min_dollar_volume", 1)
    assert not simulator._liquidity_gate(pc, 0, 2).any()
    classify = Mock(wraps=archetypes.classify_archetype_full_from_scores)
    monkeypatch.setattr(archetypes, "classify_archetype_full_from_scores", classify)
    simulator._build_archetype_thresholds(pc, 1, -1, 0, arch_cfg_override={"enabled": True})
    call = classify.call_args.kwargs
    assert not call["yield_trap"] and call["market_cap"] is None and call["momentum_score"] == 0
    traps = np.zeros_like(pc.prices, bool)
    traps[2, 0] = True
    caps = np.arange(8).reshape(pc.prices.shape) * 1e8
    window = slice_precomp(pc._replace(yield_trap_mask_daily=traps, market_caps_daily=caps), slice(2, 4))
    simulator._build_archetype_thresholds(window, 1, -1, 0, arch_cfg_override={"enabled": True})
    call = classify.call_args_list[-2].kwargs
    assert call["yield_trap"] and call["market_cap"] == caps[2, 0]
