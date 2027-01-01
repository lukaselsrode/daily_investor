"""
tests/test_fundamental_features.py — PIT correctness of data.fundamental_features.

Covers:
  1. filingDate STRICTLY before as-of (a same-day filing is invisible).
  2. Restatement dedup by (fiscalYear, period) keeps the latest filing.
  3. Feature arithmetic sanity (ROE, margins, leverage, accruals, share shrink,
     dividend coverage/growth/streak) against hand-computed values.
  4. Staleness guard: a filing older than the max age scores as uncovered.
  5. add_fundamental_features merges in place and reports coverage.
  6. add_valuation_ratios_asof fills ONLY missing cells (fill_missing_only).
  7. Cache-only: symbols with no statement JSONs stay all-NaN.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest

from data import fmp_client
from data import fundamental_features as ff
from data.fundamental_features import (
    FUND_FEATURE_COLS,
    FundamentalsCache,
    add_fundamental_features,
    add_valuation_ratios_asof,
    compute_fundamental_features_asof,
)


@pytest.fixture
def stmt_dir(tmp_path, monkeypatch):
    d = tmp_path / "statements"
    for kind in ("income-statement", "balance-sheet-statement", "cash-flow-statement", "dividends"):
        (d / kind).mkdir(parents=True)
    monkeypatch.setattr(fmp_client, "_STMT_DIR", str(d))
    monkeypatch.setattr(fmp_client, "_PRICE_DIR", str(tmp_path / "prices"))
    (tmp_path / "prices").mkdir()
    return d


def _write(stmt_dir, kind: str, symbol: str, rows: list[dict]) -> None:
    with open(os.path.join(stmt_dir, kind, f"{symbol}.json"), "w") as fh:
        json.dump(rows, fh)


def _qdates(n: int, end: str = "2026-04-01") -> list[pd.Timestamp]:
    """n quarterly-spaced dates ending at `end`, ascending."""
    e = pd.Timestamp(end)
    return [e - pd.DateOffset(months=3 * i) for i in range(n)][::-1]


def _quarters(n: int):
    """(fiscalYear, period, filingDate) tuples, newest LAST, quarterly spacing."""
    return [(d.year, f"Q{d.quarter}", d.strftime("%Y-%m-%d")) for d in _qdates(n)]


def _period_end(filing_date: str) -> str:
    """Period end of a seeded row: 30 days before its filing date. Research caches form a
    trailing year only from rows whose period ends are consecutive (D07), so a row
    without a period end can no longer enter a TTM window there."""
    return (pd.Timestamp(filing_date) - pd.Timedelta(days=30)).strftime("%Y-%m-%d")


def _seed_symbol(
    stmt_dir,
    symbol: str = "TST",
    n: int = 12,
    ni: float = 100.0,
    rev: float = 1000.0,
    gp: float = 400.0,
    eps: float = 1.0,
    shares: float = 100.0,
    cfo: float = 120.0,
    fcf: float = 90.0,
    div_paid: float = 30.0,
    assets: float = 4000.0,
    equity: float = 2000.0,
    debt: float = 800.0,
) -> None:
    qs = _quarters(n)
    _write(stmt_dir, "income-statement", symbol, [
        {"fiscalYear": fy, "period": p, "filingDate": fd, "date": _period_end(fd),
         "reportedCurrency": "USD", "netIncome": ni, "revenue": rev,
         "grossProfit": gp, "epsDiluted": eps, "weightedAverageShsOutDil": shares}
        for fy, p, fd in qs
    ])
    _write(stmt_dir, "cash-flow-statement", symbol, [
        {"fiscalYear": fy, "period": p, "filingDate": fd, "date": _period_end(fd),
         "operatingCashFlow": cfo,
         "freeCashFlow": fcf, "commonDividendsPaid": -div_paid}
        for fy, p, fd in qs
    ])
    _write(stmt_dir, "balance-sheet-statement", symbol, [
        {"fiscalYear": fy, "period": p, "filingDate": fd, "date": _period_end(fd),
         "reportedCurrency": "USD", "totalAssets": assets,
         "totalStockholdersEquity": equity, "totalDebt": debt}
        for fy, p, fd in qs
    ])


def _seed_dividends(stmt_dir, symbol: str, ex_dates: list[str], amount: float = 0.25) -> None:
    _write(stmt_dir, "dividends", symbol, [
        {"date": d, "adjDividend": amount, "dividend": amount} for d in ex_dates
    ])


def test_feature_arithmetic(stmt_dir):
    _seed_symbol(stmt_dir)
    feats = compute_fundamental_features_asof(["TST"], "2026-06-01", FundamentalsCache())
    row = feats.loc["TST"]
    assert row["roe_ttm"] == pytest.approx(400.0 / 2000.0)          # ttm_ni / equity
    assert row["gross_margin_ttm"] == pytest.approx(1600.0 / 4000.0)
    assert row["gm_trend_yoy"] == pytest.approx(0.0)                # constant margins
    assert row["debt_to_assets"] == pytest.approx(800.0 / 4000.0)
    assert row["neg_accruals"] == pytest.approx(-(400.0 - 480.0) / 4000.0)
    assert row["fcf_to_assets"] == pytest.approx(360.0 / 4000.0)
    assert row["share_count_shrink_yoy"] == pytest.approx(0.0)      # constant shares
    assert row["div_fcf_coverage_ttm"] == pytest.approx(360.0 / 120.0)


def test_filing_strictly_before_asof(stmt_dir):
    _seed_symbol(stmt_dir, n=8)
    cache = FundamentalsCache()
    tl = cache.timeline("TST")
    last_filing = pd.Timestamp(tl["_fd"].iloc[-1])
    # As-of exactly the last filing date: that filing must be INVISIBLE.
    on_day = compute_fundamental_features_asof(["TST"], last_filing.date(), cache)
    after = compute_fundamental_features_asof(
        ["TST"], (last_filing + pd.Timedelta(days=1)).date(), cache
    )
    # Both resolve (earlier filings exist), but the on-day call must use the
    # PREVIOUS filing — verify via a field that differs per filing count.
    assert on_day.loc["TST"].notna().sum() >= 6
    assert after.loc["TST"].notna().sum() >= 6
    # Directly assert the boundary on the row selector.
    from data.fundamental_features import _timeline_row_asof
    row_on = _timeline_row_asof(tl, last_filing)
    assert pd.Timestamp(row_on["_fd"]) < last_filing


def test_restatement_dedup_keeps_latest_filing(stmt_dir):
    qs = _quarters(8)
    rows = [
        {"fiscalYear": fy, "period": p, "filingDate": fd, "netIncome": 100.0, "revenue": 1000.0,
         "grossProfit": 400.0, "epsDiluted": 1.0, "weightedAverageShsOutDil": 100.0}
        for fy, p, fd in qs
    ]
    # Restate the final quarter 10 days later with different net income.
    fy, p, fd = qs[-1]
    restated_fd = (pd.Timestamp(fd) + pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    rows.append({"fiscalYear": fy, "period": p, "filingDate": restated_fd, "netIncome": 200.0,
                 "revenue": 1000.0, "grossProfit": 400.0, "epsDiluted": 2.0,
                 "weightedAverageShsOutDil": 100.0})
    _write(stmt_dir, "income-statement", "RST", rows)

    tl = FundamentalsCache().timeline("RST")
    # Both vintages survive, but each TTM includes the quarter only once.
    assert len(tl) == 9
    on = ff._timeline_row_asof(tl, pd.Timestamp(restated_fd))
    after = ff._timeline_row_asof(tl, pd.Timestamp(restated_fd) + pd.Timedelta(days=1))
    assert (on["ttm_ni"], on["ttm_eps"]) == (400, 4)
    assert (after["ttm_ni"], after["ttm_eps"]) == (500, 5)
    assert pd.Timestamp(tl["_fd"].iloc[-1]).strftime("%Y-%m-%d") == restated_fd


def test_staleness_guard(stmt_dir):
    _seed_symbol(stmt_dir, n=8)
    cache = FundamentalsCache()
    last_filing = pd.Timestamp(cache.timeline("TST")["_fd"].iloc[-1])
    stale_asof = (last_filing + pd.Timedelta(days=500)).date()
    feats = compute_fundamental_features_asof(["TST"], stale_asof, cache)
    assert feats.loc["TST", list(FUND_FEATURE_COLS[:8])].isna().all()


def test_uncached_symbol_stays_nan(stmt_dir):
    feats = compute_fundamental_features_asof(["NOPE"], "2026-06-01", FundamentalsCache())
    assert feats.loc["NOPE"].isna().all()


def test_dividend_growth_and_streak(stmt_dir):
    # 8 quarterly payments: first 4 at 0.20, last 4 at 0.25 → growth = 0.25.
    ex = [d.strftime("%Y-%m-%d") for d in _qdates(8)]
    _write(stmt_dir, "dividends", "DIV", (
        [{"date": d, "adjDividend": 0.20, "dividend": 0.20} for d in ex[:4]]
        + [{"date": d, "adjDividend": 0.25, "dividend": 0.25} for d in ex[4:]]
    ))
    feats = compute_fundamental_features_asof(["DIV"], "2026-06-01", FundamentalsCache())
    assert feats.loc["DIV", "div_growth_1y"] == pytest.approx(0.25, rel=1e-6)
    assert feats.loc["DIV", "div_streak_quarters"] == 8.0


def test_dividend_streak_zero_after_stop(stmt_dir):
    # Payer whose last ex-div was ~2 years before as-of → streak 0, growth NaN.
    ex = [d.strftime("%Y-%m-%d") for d in _qdates(6, end="2024-04-01")]
    _seed_dividends(stmt_dir, "STP", ex)
    feats = compute_fundamental_features_asof(["STP"], "2026-06-01", FundamentalsCache())
    assert feats.loc["STP", "div_streak_quarters"] == 0.0
    assert np.isnan(feats.loc["STP", "div_growth_1y"])


def test_add_fundamental_features_merges_and_covers(stmt_dir):
    _seed_symbol(stmt_dir, "AAA")
    df = pd.DataFrame({"symbol": ["AAA", "ZZZ"]})
    coverage = add_fundamental_features(df, "2026-06-01")
    for col in FUND_FEATURE_COLS:
        assert col in df.columns
    assert coverage == pytest.approx(0.5)  # AAA covered, ZZZ not
    assert df.loc[df["symbol"] == "ZZZ", "roe_ttm"].isna().all()


def test_valuation_fill_missing_only(stmt_dir):
    _seed_symbol(stmt_dir, "VAL", eps=1.0, shares=100.0, equity=2000.0)
    _seed_dividends(
        stmt_dir, "VAL",
        [d.strftime("%Y-%m-%d") for d in _qdates(4)],
        amount=0.25,
    )
    df = pd.DataFrame({
        "symbol": ["VAL", "VAL2"],
        "current_price": [40.0, 40.0],
        "pe_ratio": [12.34, np.nan],       # present → must NOT be overwritten
    })
    _seed_symbol(stmt_dir, "VAL2", eps=2.0, shares=50.0, equity=1000.0)
    cov = add_valuation_ratios_asof(df, "2026-06-01")
    assert df.loc[0, "pe_ratio"] == pytest.approx(12.34)            # untouched
    assert df.loc[1, "pe_ratio"] == pytest.approx(40.0 / 8.0)       # filled: px / ttm_eps
    assert df.loc[1, "pb_ratio"] == pytest.approx(40.0 * 50.0 / 1000.0)
    assert df.loc[1, "market_cap"] == pytest.approx(2000.0)
    assert df.loc[0, "dividend_yield"] == pytest.approx(1.0 / 40.0)  # 4 × 0.25 TTM
    assert df.loc[1, "dividend_yield"] == 0.0                        # no dividend cache → non-payer
    assert cov == 1.0


# --- reporting cadence: half-year filers --------------------------------------
# FMP stores semiannual reporters as Q2/Q4 rows, each carrying six months of
# flows. Four such rows are TWO years; TTM must sum two.

def _seed_semiannual(stmt_dir, symbol: str = "SEMI", n: int = 8) -> None:
    ends = [pd.Timestamp("2025-12-31") - pd.DateOffset(months=6 * i) for i in range(n)][::-1]
    ends = [e + pd.offsets.MonthEnd(0) for e in ends]
    rows = []
    for i, e in enumerate(ends):
        rows.append({
            "date": e.strftime("%Y-%m-%d"), "fiscalYear": e.year,
            "period": "Q2" if e.month == 6 else "Q4",
            "filingDate": (e + pd.Timedelta(days=50)).strftime("%Y-%m-%d"),
            # six-month flows; shares shrink 1/half so YoY is distinguishable
            "netIncome": 200.0, "revenue": 2000.0, "grossProfit": 800.0 + 20.0 * i,
            "epsDiluted": 2.0, "weightedAverageShsOutDil": 100.0 - i,
            "operatingCashFlow": 240.0, "freeCashFlow": 180.0, "commonDividendsPaid": -60.0,
            "totalAssets": 4000.0, "totalStockholdersEquity": 2000.0, "totalDebt": 800.0,
        })
    for kind in ("income-statement", "cash-flow-statement", "balance-sheet-statement"):
        _write(stmt_dir, kind, symbol, rows)


def test_semiannual_filer_ttm_is_one_year_not_two(stmt_dir):
    from data.fundamental_features import _feature_timeline, _periods_per_year

    _seed_semiannual(stmt_dir)
    tl = _feature_timeline("SEMI")
    assert tl is not None
    last = tl.iloc[-1]
    # Two half-years = one year. The 4-row sum gave exactly double each of these.
    assert last["ttm_ni"] == pytest.approx(400.0)
    assert last["ttm_eps"] == pytest.approx(4.0)
    assert last["ttm_cfo"] == pytest.approx(480.0)
    assert last["ttm_fcf"] == pytest.approx(360.0)
    assert last["roe_ttm"] == pytest.approx(400.0 / 2000.0)
    assert last["fcf_to_assets"] == pytest.approx(360.0 / 4000.0)
    assert last["neg_accruals"] == pytest.approx(-(400.0 - 480.0) / 4000.0)
    assert last["div_fcf_coverage_ttm"] == pytest.approx(360.0 / 120.0)
    # Year-over-year looks back two rows (one year), not four (two years).
    assert last["share_count_shrink_yoy"] == pytest.approx(-(93.0 - 95.0) / 95.0)
    gm_now = (800.0 + 20 * 6 + 800.0 + 20 * 7) / 4000.0
    gm_prev = (800.0 + 20 * 4 + 800.0 + 20 * 5) / 4000.0
    assert last["gm_trend_yoy"] == pytest.approx(gm_now - gm_prev)
    # First TTM is available from the 2nd half-year, YoY from the 4th.
    assert np.isnan(tl["ttm_ni"].iloc[0]) and tl["ttm_ni"].iloc[1] == pytest.approx(400.0)
    assert tl["gm_trend_yoy"].notna().to_list() == [False] * 3 + [True] * 5

    inc = pd.DataFrame({"date": ["2024-06-30", "2024-12-31", "2025-06-30", "2025-12-31"]})
    assert _periods_per_year(inc) == 2


def test_semiannual_filer_with_one_year_of_history_is_scored(stmt_dir):
    from data.fundamental_features import _feature_timeline

    _seed_semiannual(stmt_dir, "NEWSEMI", n=2)   # 2 rows = a full year for this filer
    tl = _feature_timeline("NEWSEMI")
    assert tl is not None and tl["ttm_ni"].iloc[-1] == pytest.approx(400.0)


def test_quarterly_filer_is_bit_identical_to_four_row_windows(stmt_dir):
    from data.fundamental_features import _feature_timeline, _periods_per_year

    rng = np.random.default_rng(11)
    ends = pd.date_range("2021-03-31", periods=16, freq="QE")
    rows = [{
        "date": e.strftime("%Y-%m-%d"), "fiscalYear": int(e.year), "period": f"Q{e.quarter}",
        "filingDate": (e + pd.Timedelta(days=40)).strftime("%Y-%m-%d"),
        "netIncome": float(rng.normal(100, 30)), "revenue": float(rng.uniform(900, 1100)),
        "grossProfit": float(rng.uniform(300, 500)), "epsDiluted": float(rng.normal(1, 0.3)),
        "weightedAverageShsOutDil": float(rng.uniform(95, 105)),
        "operatingCashFlow": float(rng.normal(120, 30)), "freeCashFlow": float(rng.normal(90, 30)),
        "commonDividendsPaid": -float(rng.uniform(20, 40)),
        "totalAssets": 4000.0, "totalStockholdersEquity": 2000.0, "totalDebt": 800.0,
    } for e in ends]
    for kind in ("income-statement", "cash-flow-statement", "balance-sheet-statement"):
        _write(stmt_dir, kind, "QTR", rows)

    assert _periods_per_year(pd.DataFrame(rows)) == 4
    tl = _feature_timeline("QTR")
    df = pd.DataFrame(rows)
    gm = df["grossProfit"].rolling(4).sum() / df["revenue"].rolling(4).sum()
    shs = df["weightedAverageShsOutDil"]
    # Exact equality, not approx: the quarterly path must not move at all.
    np.testing.assert_array_equal(tl["ttm_ni"].to_numpy(), df["netIncome"].rolling(4).sum().to_numpy())
    np.testing.assert_array_equal(tl["ttm_eps"].to_numpy(), df["epsDiluted"].rolling(4).sum().to_numpy())
    np.testing.assert_array_equal(tl["ttm_fcf"].to_numpy(), df["freeCashFlow"].rolling(4).sum().to_numpy())
    np.testing.assert_array_equal(tl["gm_trend_yoy"].to_numpy(), (gm - gm.shift(4)).to_numpy())
    np.testing.assert_array_equal(
        tl["share_count_shrink_yoy"].to_numpy(), (-(shs - shs.shift(4)) / shs.shift(4)).to_numpy()
    )


def test_cadence_detection_leaves_ambiguous_spacing_on_the_quarterly_path():
    from data.fundamental_features import _periods_per_year

    # No period-end column (older cache rows / synthetic frames) → quarterly.
    assert _periods_per_year(pd.DataFrame({"filingDate": ["2025-01-01"]})) == 4
    # Quarterly filer with a missing quarter: median spacing stays ~91 days.
    gap = pd.DataFrame({"date": ["2024-03-31", "2024-06-30", "2024-12-31", "2025-03-31", "2025-06-30"]})
    assert _periods_per_year(gap) == 4
    # Annual-only history is not a half-year filer either.
    assert _periods_per_year(pd.DataFrame({"date": ["2023-12-31", "2024-12-31", "2025-12-31"]})) == 4


# ---------------------------------------------------------------------------
# Dividend-cache staleness guard, duplicate ex-date rows, statement staleness
# ---------------------------------------------------------------------------


def _payer_names(n: int | None = None) -> list[str]:
    n = n if n is not None else 2 * ff._DIVIDEND_FRESHNESS_MIN_PAYERS
    return [f"PAY{i}" for i in range(n)]


def _seed_payers(stmt_dir, names: list[str], newest: pd.Timestamp, spread_days: int) -> None:
    """Quarterly payers whose last ex-dates are spread evenly over `spread_days` ending at `newest`."""
    for i, sym in enumerate(names):
        last = newest - pd.Timedelta(days=int(spread_days * i / len(names)))
        ex = [(last - pd.Timedelta(days=91 * k)).strftime("%Y-%m-%d") for k in range(10)]
        _seed_dividends(stmt_dir, sym, ex)


def _div_frame(names: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"symbol": names, "div_growth_1y": 0.03, "div_streak_quarters": 10.0})


def test_dividend_guard_ignores_predeclared_future_ex_dates(stmt_dir, caplog):
    """One symbol with an ex-date AFTER asof must not make a 200-day-old cache look fresh."""
    assert 200 > ff._DIVIDEND_CACHE_STALE_DAYS
    asof = pd.Timestamp("2026-12-23")
    names = _payer_names()
    _seed_payers(stmt_dir, names, asof - pd.Timedelta(days=200), spread_days=0)
    future = (asof + pd.Timedelta(days=100)).strftime("%Y-%m-%d")
    last_real = (asof - pd.Timedelta(days=200)).strftime("%Y-%m-%d")
    _seed_dividends(stmt_dir, names[0], [last_real, future])
    df = _div_frame(names)

    with caplog.at_level("ERROR", logger="data.fundamental_features"):
        fired = ff._guard_stale_dividend_history(df, names, asof.date(), FundamentalsCache())

    assert fired is True
    assert df["div_growth_1y"].isna().all() and df["div_streak_quarters"].isna().all()
    assert "dividend cache is STALE" in caplog.text
    assert f"is {200} days before asof" in caplog.text


def test_dividend_guard_quiet_on_fresh_cache(stmt_dir, caplog):
    """Payers spread over a full quarter (median age ~45d, over the limit) are still FRESH."""
    asof = pd.Timestamp("2026-06-20")
    names = _payer_names()
    _seed_payers(stmt_dir, names, asof - pd.Timedelta(days=1), spread_days=91)
    df = _div_frame(names)

    with caplog.at_level("ERROR", logger="data.fundamental_features"):
        fired = ff._guard_stale_dividend_history(df, names, asof.date(), FundamentalsCache())

    assert fired is False
    assert (df["div_streak_quarters"] == 10.0).all() and (df["div_growth_1y"] == 0.03).all()
    assert "STALE" not in caplog.text


def test_dividend_guard_fires_just_past_the_threshold_only(stmt_dir):
    """Boundary on the live constant: every payer exactly N days stale."""
    asof = pd.Timestamp("2026-12-23")
    names = _payer_names()
    limit = ff._DIVIDEND_CACHE_STALE_DAYS
    for age, expected in ((limit, False), (limit + 1, True)):
        _seed_payers(stmt_dir, names, asof - pd.Timedelta(days=age), spread_days=0)
        df = _div_frame(names)
        assert (
            ff._guard_stale_dividend_history(df, names, asof.date(), FundamentalsCache())
            is expected
        )


def test_dividend_guard_abstains_below_minimum_payers(stmt_dir):
    """A lone quarterly payer 80 days past its ex-date is healthy, not a stale cache."""
    asof = pd.Timestamp("2026-06-20")
    names = _payer_names(ff._DIVIDEND_FRESHNESS_MIN_PAYERS - 1)
    _seed_payers(stmt_dir, names, asof - pd.Timedelta(days=80), spread_days=0)
    df = _div_frame(names)

    assert not ff._guard_stale_dividend_history(df, names, asof.date(), FundamentalsCache())
    assert df["div_streak_quarters"].notna().all()


def test_historical_rescore_is_not_blanked_by_the_guard(stmt_dir):
    """Scoring an old as-of against a cache that runs far past it leaves the columns alone."""
    names = _payer_names()
    _seed_payers(stmt_dir, names, pd.Timestamp("2026-06-01"), spread_days=91)
    df = pd.DataFrame({"symbol": names})

    add_fundamental_features(df, "2025-03-01")

    assert df["div_streak_quarters"].notna().all()


def test_duplicate_ex_date_rows_do_not_double_count(stmt_dir):
    clean = ["2024-07-01", "2024-10-01", "2025-01-02", "2025-04-01",
             "2025-07-01", "2025-10-01", "2026-01-02", "2026-04-01"]  # fmt: skip
    _seed_dividends(stmt_dir, "CLEAN", clean)
    # Same history, but the two newest payments are each repeated (as FMP does for A).
    _seed_dividends(stmt_dir, "DUPED", [*clean, "2026-01-02", "2026-04-01"])

    f = compute_fundamental_features_asof(["CLEAN", "DUPED"], "2026-06-01", FundamentalsCache())

    assert f.loc["CLEAN", "div_growth_1y"] == pytest.approx(0.0)
    assert f.loc["DUPED", "div_growth_1y"] == pytest.approx(f.loc["CLEAN", "div_growth_1y"])
    assert f.loc["DUPED", "div_streak_quarters"] == f.loc["CLEAN", "div_streak_quarters"] == 8.0

    df = pd.DataFrame({"symbol": ["CLEAN", "DUPED"], "current_price": [50.0, 50.0]})
    add_valuation_ratios_asof(df, "2026-06-01")
    assert df["dividend_yield"].iloc[1] == pytest.approx(df["dividend_yield"].iloc[0])


def test_same_day_special_dividend_is_not_deduped(stmt_dir):
    """Two payments on one ex-date with DIFFERENT amounts are both real (regular + special)."""
    _write(
        stmt_dir,
        "dividends",
        "SPEC",
        [
            {"date": "2026-04-17", "adjDividend": 0.10, "dividend": 0.10},
            {"date": "2026-04-17", "adjDividend": 0.085, "dividend": 0.085},
        ],
    )
    ex, amt = FundamentalsCache().dividends("SPEC")
    assert len(ex) == 2 and amt.sum() == pytest.approx(0.185)


def _seed_filers(stmt_dir, names: list[str], last_filing: str) -> None:
    for sym in names:
        _seed_symbol(stmt_dir, sym)
        for kind in ("income-statement", "balance-sheet-statement", "cash-flow-statement"):
            path = os.path.join(stmt_dir, kind, f"{sym}.json")
            with open(path) as fh:
                rows = json.load(fh)
            newest = max(pd.Timestamp(r["filingDate"]) for r in rows)
            shift = pd.Timestamp(last_filing) - newest
            for r in rows:
                r["filingDate"] = (pd.Timestamp(r["filingDate"]) + shift).strftime("%Y-%m-%d")
            with open(path, "w") as fh:
                json.dump(rows, fh)


def test_statement_staleness_quiet_when_fresh(stmt_dir, caplog):
    asof = pd.Timestamp("2026-06-01")
    fresh = (asof - pd.Timedelta(days=ff._STATEMENT_STALE_MEDIAN_AGE_DAYS)).strftime("%Y-%m-%d")
    _seed_filers(stmt_dir, ["AAA", "BBB", "CCC"], fresh)
    df = pd.DataFrame({"symbol": ["AAA", "BBB", "CCC", "ZZZ"]})

    with caplog.at_level("ERROR", logger="data.fundamental_features"):
        add_fundamental_features(df, asof.date())

    assert "statement cache is STALE" not in caplog.text


def test_statement_staleness_logs_error_with_numbers_and_changes_no_score(stmt_dir, caplog):
    asof = pd.Timestamp("2026-12-23")
    stale_age = ff._STATEMENT_STALE_MEDIAN_AGE_DAYS + 1
    dead_age = ff._MAX_FILING_AGE_DAYS + 50
    _seed_filers(stmt_dir, ["AAA", "BBB"], (asof - pd.Timedelta(days=stale_age)).strftime("%Y-%m-%d"))
    _seed_filers(stmt_dir, ["DEAD"], (asof - pd.Timedelta(days=dead_age)).strftime("%Y-%m-%d"))
    symbols = ["AAA", "BBB", "DEAD", "ZZZ"]
    expected = compute_fundamental_features_asof(symbols, asof.date(), FundamentalsCache())
    df = pd.DataFrame({"symbol": symbols})

    with caplog.at_level("ERROR", logger="data.fundamental_features"):
        add_fundamental_features(df, asof.date())

    errors = [r for r in caplog.records if "statement cache is STALE" in r.getMessage()]
    assert len(errors) == 1 and errors[0].levelname == "ERROR"
    msg = errors[0].getMessage()
    assert f"median filing age {stale_age} days" in msg
    assert "across 3 covered symbols" in msg
    assert f"1 already past the {ff._MAX_FILING_AGE_DAYS}-day cutoff" in msg
    # Logging only: the merged features are exactly what the PIT computation produced.
    pd.testing.assert_frame_equal(
        df.set_index("symbol")[list(FUND_FEATURE_COLS)].rename_axis(None), expected
    )
    assert df.loc[df["symbol"] == "AAA", "roe_ttm"].notna().all()
