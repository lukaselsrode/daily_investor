"""Cold PIT preparation: spawned workers must reproduce the serial panels bit for bit."""

import json

import numpy as np
import pandas as pd
import pytest

from backtesting import pit_precompute as pit
from data import fmp_client as fmp
from data.fundamental_features import FundamentalsCache
from util import SCORING_PARAMS


def _seed(root, symbol, months):
    rows = []
    for i in range(9):
        end = pd.Timestamp("2020-12-31") - pd.DateOffset(months=i * months)
        rows.append(
            {
                "date": str(end.date()),
                "filingDate": str((end + pd.Timedelta(days=32)).date()),
                "fiscalYear": str(end.year),
                "period": f"Q{end.quarter}",
                "reportedCurrency": "USD",
                "netIncome": 100 - i,
                "revenue": 700 + i,
                "grossProfit": 280 - i,
                "epsDiluted": -0.13 if months == 3 else 0.27,
                "weightedAverageShsOutDil": 110 + i,
                "totalStockholdersEquity": 500 + i,
                "totalAssets": 900 + i,
                "totalDebt": 80 + i,
                "operatingCashFlow": 130 + i,
                "freeCashFlow": 70 - i,
                "commonDividendsPaid": -30,
            }
        )
    rows.insert(0, dict(rows[0], filingDate="2021-02-10", epsDiluted=0.125))
    for kind, records in (
        ("income-statement", rows),
        ("balance-sheet-statement", rows[1:]),
        ("cash-flow-statement", rows[::2]),
        (
            "dividends",
            [
                {"date": "2021-02-10", "adjDividend": 0.1},
                {"date": "2021-02-10", "adjDividend": 0.1},
                {"date": "2021-02-10", "adjDividend": 0.02},
                {"date": "2020-02-11", "adjDividend": 0.08},
            ],
        ),
    ):
        directory = root / "statements" / kind
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{symbol}.json").write_text(json.dumps(records))
    # Price-level contract (data.price_levels): the cached close of a payer needs a
    # dividend basis. These bars run 400+ days past the last ex-date with no further
    # dividend, so from 2021-02-10 on the cached close is the as-traded close.
    bars = pd.bdate_range("2019-06-03", "2022-06-30").strftime("%Y-%m-%d")
    (root / "prices").mkdir(exist_ok=True)
    pd.DataFrame({"close": 12.0, "volume": 1e6}, index=bars).to_parquet(
        root / "prices" / f"{symbol}.parquet"
    )


def test_spawn_matches_serial_panels(tmp_path, monkeypatch):
    monkeypatch.setenv("FMP_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(fmp, "_STMT_DIR", str(tmp_path / "statements"))
    monkeypatch.setattr(fmp, "_META_DIR", str(tmp_path / "meta"))
    monkeypatch.setattr(fmp, "_PRICE_DIR", str(tmp_path / "prices"))
    _seed(tmp_path, "QTR", 3)
    _seed(tmp_path, "HALF", 6)
    symbols = ["QTR", "HALF", *[f"MISS{i}" for i in range(18)], "QTR"]
    dates = pd.Index(
        [
            "2021-02-10",  # exactly on filing and ex-date
            "2021-02-11",  # forward-filled, not rescored
            "2021-02-12",
            "2021-02-15",
            "2021-02-16",  # empty cross-section
            "2021-02-17",
            "2022-03-17",  # 400 days after filing
            "2022-03-18",
            "2022-03-21",  # stale, incomplete final interval
        ]
    )
    prices = np.full((len(dates), len(symbols)), 12.0)
    prices[2, 1] = np.nan
    mask = np.ones_like(prices, dtype=bool)
    mask[:, 4:-1] = False  # keep enough coverage for non-neutral quality scores
    mask[2, -1] = False
    mask[4] = False
    args = (symbols, dates, prices, ["S"] * len(symbols), ["I"] * len(symbols), None, None, 2)

    def build():
        return pit.build_pit_factor_panels(*args, SCORING_PARAMS, tradeable_mask_daily=mask)

    monkeypatch.setattr(pit, "_pit_workers", lambda n: 1)
    expected = build()
    penalty = expected["value_penalty_daily"]
    assert penalty[0, 0] > 0 and penalty[6, 0] > 0 and penalty[8, 0] == 0
    assert expected["quality_scores_daily"].any()
    assert expected["income_scores_daily"].any()
    for key, panel in expected.items():
        np.testing.assert_array_equal(panel[0], panel[1])
        if key == "market_caps_daily":
            assert np.isnan(panel[2, -1]) and np.isnan(panel[4:6]).all()
            assert panel[0, 0] == 12 * 110
        else:
            assert not panel[2, -1] and not panel[4:6].any()

    def parent_only(*args, **kwargs):
        pytest.fail("parallel test silently ran work in the parent")

    monkeypatch.setattr(pit, "_pit_workers", lambda n: 2)
    monkeypatch.setattr(FundamentalsCache, "timeline", parent_only)
    monkeypatch.setattr(pit, "_value_components", parent_only)
    actual = build()
    assert actual.keys() == expected.keys()
    for key, panel in actual.items():
        dtype = np.bool_ if key == "yield_trap_mask_daily" else np.float64
        assert panel.dtype == dtype and panel.shape == prices.shape
        assert panel.tobytes() == expected[key].tobytes(), key


def test_pool_is_only_used_for_large_spawn_safe_loads(monkeypatch):
    import multiprocessing as mp
    import os
    import sys
    from types import SimpleNamespace

    main = sys.modules["__main__"]
    monkeypatch.setattr(main, "__spec__", SimpleNamespace(name="cli.__main__"))
    monkeypatch.setattr(os, "process_cpu_count", lambda: 12, raising=False)
    monkeypatch.setattr(mp, "parent_process", lambda: None)
    assert 1 < pit._pit_workers(10_000) < 12
    assert pit._pit_workers(5) == 1
    with monkeypatch.context() as local:
        local.setattr(fmp, "_STMT_DIR", "only-known-to-parent")
        assert pit._pit_workers(10_000) == 1
    with monkeypatch.context() as local:
        local.setattr(main, "__spec__", None)
        local.setattr(main, "__file__", "<stdin>", raising=False)
        assert pit._pit_workers(10_000) == 1
    monkeypatch.setattr(mp, "parent_process", lambda: object())
    assert pit._pit_workers(10_000) == 1


@pytest.mark.parametrize(
    "failure", [OSError("no process resources"), ValueError("bad value(s) in fds_to_keep")]
)
def test_pool_unavailable_still_requires_real_statements(monkeypatch, failure):
    def unavailable(**kwargs):
        raise failure

    monkeypatch.setattr(pit, "_pit_workers", lambda n: 2)
    monkeypatch.setattr(pit, "ProcessPoolExecutor", unavailable)
    monkeypatch.setattr(FundamentalsCache, "timeline", lambda self, sym: None)
    monkeypatch.setattr(FundamentalsCache, "dividends", lambda self, sym: None)
    with pytest.raises(RuntimeError, match="no symbol"):
        pit.build_pit_factor_panels(
            ["MISS"], pd.Index(["2021-01-01"]), np.ones((1, 1)), ["S"], ["I"], None, None, 1, {}
        )
