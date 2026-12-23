"""
tests/test_trend_flag_coercion.py — a MISSING DMA flag is "not above trend", always.

Live frames carry None for a name with too little price history; the same frame
re-read from the agg_data CSV carries float NaN. `.astype(bool)` maps None → False
but NaN → True, so a CSV-reloaded frame (the backtest data loader) gave those names
the BEST trend bucket instead of the worst.
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest

from strategy.scoring.composite import _apply_falling_knife_guard
from strategy.scoring.momentum import _trend_structure_series, apply_momentum, flag_series

_MISSING = [None, np.nan, float("nan"), pd.NA, False, 0, 0.0, "False", "false", "", "nan"]
_PRESENT = [True, np.True_, 1, 1.0, "True", "true", "1", "1.0"]


@pytest.mark.parametrize("value", _MISSING, ids=repr)
def test_missing_or_false_flag_is_false(value):
    df = pd.DataFrame({"above_50dma": pd.Series([value], dtype=object)})
    assert flag_series(df, "above_50dma").tolist() == [False]


@pytest.mark.parametrize("value", _PRESENT, ids=repr)
def test_true_flag_is_true(value):
    df = pd.DataFrame({"above_50dma": pd.Series([value], dtype=object)})
    assert flag_series(df, "above_50dma").tolist() == [True]


def test_flag_series_dtypes_and_absent_column():
    df = pd.DataFrame(
        {"b": [True, False], "f": [1.0, np.nan], "n": pd.array([True, pd.NA], "boolean")}
    )
    for col in ("b", "f", "n"):
        out = flag_series(df, col)
        assert out.dtype == bool and out.tolist() == [True, False]
    assert flag_series(df, "missing").tolist() == [False, False]


def test_nan_none_and_false_share_the_worst_trend_bucket():
    worst = _trend_structure_series(
        pd.DataFrame({"above_50dma": [False], "above_200dma": [False]})
    ).iloc[0]
    best = _trend_structure_series(
        pd.DataFrame({"above_50dma": [True], "above_200dma": [True]})
    ).iloc[0]
    assert best > worst

    for missing in (None, np.nan, False):
        df = pd.DataFrame(
            {
                "above_50dma": pd.Series([missing], dtype=object),
                "above_200dma": pd.Series([missing], dtype=object),
            }
        )
        assert _trend_structure_series(df).iloc[0] == worst
    for present in (True, 1.0):
        df = pd.DataFrame({"above_50dma": [present], "above_200dma": [present]})
        assert _trend_structure_series(df).iloc[0] == best


def _live_frame(n: int = 60) -> pd.DataFrame:
    """A live-shaped frame: object flag columns holding True / False / None."""
    rng = np.random.default_rng(7)
    flags50 = [True, False, None, True, None, False]
    flags200 = [True, None, None, False, True, False]
    return pd.DataFrame(
        {
            "symbol": [f"S{i}" for i in range(n)],
            "sector": ["Tech", "Energy", "Health"] * (n // 3),
            "industry": ["A", "B", "C", "D"] * (n // 4),
            "above_50dma": pd.Series([flags50[i % 6] for i in range(n)], dtype=object),
            "above_200dma": pd.Series([flags200[i % 6] for i in range(n)], dtype=object),
            "rs_3m": rng.normal(0, 0.2, n),
            "rs_6m": rng.normal(0, 0.3, n),
            "risk_adj_momentum_3m": rng.normal(0, 1, n),
            "return_1m": rng.normal(0, 0.1, n),
            "return_5d": rng.normal(0, 0.05, n),
            "realized_vol_3m": rng.uniform(0.1, 0.8, n),
            "dollar_vol_5d": rng.uniform(1e6, 1e8, n),
            "dollar_vol_63d": rng.uniform(1e6, 1e8, n),
            "value_metric": rng.normal(0.3, 0.3, n).round(3),
        }
    )


def _csv_round_trip(df: pd.DataFrame) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(df.to_csv(index=False)))


def test_csv_round_trip_scores_the_same_trend_component_as_live():
    live = _live_frame()
    reloaded = _csv_round_trip(live)
    # The premise of the bug: the reloaded flags hold float NaN where live holds None.
    assert reloaded["above_200dma"].isna().any()
    assert reloaded["above_200dma"].astype(bool).sum() > live["above_200dma"].astype(bool).sum()

    trend_live = _trend_structure_series(live)
    pd.testing.assert_series_equal(_trend_structure_series(reloaded), trend_live)
    # Live behaviour is unchanged by the helper.
    old_live = live["above_50dma"].astype(bool) & live["above_200dma"].astype(bool)
    assert ((trend_live == trend_live.max()) == old_live).all()


def test_csv_round_trip_scores_the_same_momentum_and_knife_guard_as_live():
    live = _live_frame()
    reloaded = _csv_round_trip(live)

    apply_momentum(live)
    apply_momentum(reloaded)
    np.testing.assert_allclose(
        reloaded["momentum_score"].to_numpy(), live["momentum_score"].to_numpy(), atol=1e-9
    )

    _apply_falling_knife_guard(live)
    _apply_falling_knife_guard(reloaded)
    np.testing.assert_allclose(
        reloaded["value_metric"].to_numpy(), live["value_metric"].to_numpy(), atol=1e-9
    )
