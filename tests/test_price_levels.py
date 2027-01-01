"""D06 — the price-level rule in isolation (data.price_levels)."""

import numpy as np
import pandas as pd
import pytest

from data.price_levels import (
    ANCHOR_TOLERANCE,
    LEVEL_END_ANCHOR,
    LEVEL_LATER_ANCHORS,
    LEVEL_NO_DIVIDENDS,
    LEVEL_PAST_ANCHORS,
    LEVEL_REASONS,
    LEVEL_UNGROUNDED,
    MIN_AGREEING_ANCHORS,
    PRICE_AS_TRADED,
    PRICE_CACHED_CLOSE,
    STOPPED_PAYER_DAYS,
    check_price_basis,
    level_asof,
    level_counts,
    level_series,
)

BARS = pd.bdate_range("2018-01-01", "2026-12-24")


def _history(raw, ex_dates, amounts, *, window_days=330, bars=BARS):
    """(cached close, vendor yields in percent) for an as-traded series and its dividends."""
    raw = pd.Series(raw, index=bars, dtype=float)
    close = raw.copy()
    yields = []
    for k, (ex, amount) in enumerate(zip(ex_dates, amounts, strict=True)):
        pos = int(bars.searchsorted(ex, side="left"))
        if 0 < pos < len(bars):
            close.iloc[:pos] *= 1.0 - amount / raw.iloc[pos - 1]
        trailing = sum(a for d, a in zip(ex_dates[: k + 1], amounts[: k + 1], strict=True)
                       if ex - pd.Timedelta(days=window_days) < d)
        yields.append(100.0 * trailing / raw.iloc[min(pos, len(bars) - 1)])
    return raw, close, np.array(yields)


def _series(close, ex_dates, amounts, yields, bars=BARS):
    return level_series(bars.to_numpy(), close.to_numpy(), np.array(ex_dates, dtype="datetime64[D]"),
                        np.asarray(amounts, dtype=float), np.asarray(yields, dtype=float))


QUARTERS = list(pd.date_range("2018-02-15", "2026-11-15", freq="QS-FEB") + pd.Timedelta(days=14))


def test_no_dividend_means_the_cached_close_is_the_level():
    steps = level_series(BARS.to_numpy(), np.full(len(BARS), 40.0), np.array([], dtype="datetime64[D]"),
                         np.array([]), np.array([]))
    mult, basis = level_asof(steps, BARS.to_numpy())
    assert (mult == 1.0).all() and (basis == LEVEL_NO_DIVIDENDS).all()


def test_zero_amount_rows_are_not_dividends():
    steps = _series(pd.Series(40.0, index=BARS), QUARTERS, [0.0] * len(QUARTERS),
                    [np.nan] * len(QUARTERS))
    assert steps.basis.tolist() == [LEVEL_NO_DIVIDENDS]


def test_level_times_cached_close_is_the_as_traded_close_on_every_bar():
    wave = 80.0 + 10.0 * np.sin(np.arange(len(BARS)) / 23.0)
    amounts = [0.6 + 0.01 * k for k in range(len(QUARTERS))]
    raw, close, yields = _history(wave, QUARTERS, amounts)
    mult, basis = level_asof(_series(close, QUARTERS, amounts, yields), BARS.to_numpy())
    np.testing.assert_allclose(close.to_numpy() * mult, raw.to_numpy(), rtol=1e-9)
    assert set(basis) == {LEVEL_PAST_ANCHORS, LEVEL_LATER_ANCHORS}
    # past anchors as soon as MIN_AGREEING_ANCHORS ex-dates have gone by
    first_past = BARS[np.argmax(basis == LEVEL_PAST_ANCHORS)]
    assert first_past == BARS[BARS.searchsorted(QUARTERS[MIN_AGREEING_ANCHORS - 1])]


def test_an_ex_date_belongs_to_its_own_step():
    raw, close, yields = _history(100.0, QUARTERS, [1.0] * len(QUARTERS))
    steps = _series(close, QUARTERS, [1.0] * len(QUARTERS), yields)
    mult, _ = level_asof(steps, np.array(["2024-05-14", "2024-05-15"], dtype="datetime64[D]"))
    assert mult[0] - mult[1] == pytest.approx(1.0 / close[pd.Timestamp("2024-05-14")], rel=1e-9)
    assert mult[1] * close[pd.Timestamp("2024-05-15")] == pytest.approx(100.0, rel=1e-9)


def test_past_anchor_steps_ignore_everything_after_them():
    """Strict prefix invariance of `past_anchors` steps: later dividend rows and bars removed."""
    amounts = [1.0] * len(QUARTERS)
    raw, close, yields = _history(100.0, QUARTERS, amounts)
    full = _series(close, QUARTERS, amounts, yields)
    for cut in ("2021-01-04", "2023-07-03", "2025-06-04"):
        keep_bars = BARS[BARS <= cut]
        n = sum(ex <= pd.Timestamp(cut) for ex in QUARTERS)
        head = _series(close.reindex(keep_bars), QUARTERS[:n], amounts[:n], yields[:n], keep_bars)
        dates = keep_bars.to_numpy()
        m_full, b_full = level_asof(full, dates)
        m_head, b_head = level_asof(head, dates)
        past = b_full == LEVEL_PAST_ANCHORS
        assert past.any()
        np.testing.assert_array_equal(m_head[past], m_full[past])
        np.testing.assert_array_equal(b_head[past], b_full[past])


def test_later_dividends_change_the_cached_close_but_not_the_level():
    """Vendor vintages: the same bar fetched before and after three more dividends."""
    amounts = [1.0] * len(QUARTERS)
    raw, late_close, yields = _history(100.0, QUARTERS, amounts)
    n = len(QUARTERS) - 3
    _, early_close, _ = _history(100.0, QUARTERS[:n], amounts[:n])
    day = np.array(["2022-03-01"], dtype="datetime64[D]")
    early = level_asof(_series(early_close, QUARTERS[:n], amounts[:n], yields[:n]), day)[0][0]
    late = level_asof(_series(late_close, QUARTERS, amounts, yields), day)[0][0]
    stamp = pd.Timestamp("2022-03-01")
    assert late_close[stamp] < 0.98 * early_close[stamp]
    assert early * early_close[stamp] == pytest.approx(late * late_close[stamp], rel=1e-9)


def test_one_mis_windowed_yield_is_outvoted():
    amounts = [1.0] * len(QUARTERS)
    raw, close, yields = _history(100.0, QUARTERS, amounts)
    bad = yields.copy()
    bad[20] *= 1.25  # the vendor counted a fifth payment
    mult, basis = level_asof(_series(close, QUARTERS, amounts, bad), BARS.to_numpy())
    np.testing.assert_allclose(close.to_numpy() * mult, 100.0, rtol=1e-9)


def test_a_consistently_impossible_anchor_is_rejected():
    """Anchors that agree on an as-traded price BELOW the cached close are not a price."""
    amounts = [1.0] * len(QUARTERS)
    raw, close, yields = _history(100.0, QUARTERS, amounts)
    steps = _series(close, QUARTERS[-6:], amounts[-6:], yields[-6:] * 2.0)
    assert (steps.basis == LEVEL_UNGROUNDED).all() and np.isnan(steps.multiplier).all()


def test_too_few_anchors_and_still_paying_is_ungrounded():
    amounts = [1.0, 1.0]
    raw, close, yields = _history(100.0, QUARTERS[-2:], amounts)
    steps = _series(close, QUARTERS[-2:], amounts, yields)
    assert (steps.basis == LEVEL_UNGROUNDED).all()


def test_stopped_payer_is_anchored_at_the_end():
    ex = [pd.Timestamp("2020-03-16"), pd.Timestamp("2020-09-15")]
    raw, close, _ = _history(50.0, ex, [2.0, 3.0])
    steps = _series(close, ex, [2.0, 3.0], [np.nan, np.nan])
    assert steps.basis.tolist() == [LEVEL_END_ANCHOR] * 3
    mult, _ = level_asof(steps, BARS.to_numpy())
    np.testing.assert_allclose(close.to_numpy() * mult, 50.0, rtol=1e-9)
    assert steps.multiplier[-1] == 1.0


def test_a_recent_last_dividend_is_not_a_stopped_payer():
    last = BARS[-1] - pd.Timedelta(days=STOPPED_PAYER_DAYS - 30)
    raw, close, _ = _history(50.0, [last], [2.0])
    assert (_series(close, [last], [2.0], [np.nan]).basis == LEVEL_UNGROUNDED).all()


def test_a_declared_future_dividend_is_not_a_stopped_payer():
    ex = [pd.Timestamp("2020-03-16"), BARS[-1] + pd.Timedelta(days=20)]
    raw, close, _ = _history(50.0, ex, [2.0, 2.0])
    assert (_series(close, ex, [2.0, 2.0], [np.nan, np.nan]).basis == LEVEL_UNGROUNDED).all()


def test_dividends_outside_the_cached_bars_move_nothing():
    bars = BARS[BARS >= "2022-01-03"]
    ex = [pd.Timestamp("2019-05-15"), bars[-1] + pd.Timedelta(days=30)]
    steps = level_series(bars.to_numpy(), np.full(len(bars), 30.0),
                         np.array(ex, dtype="datetime64[D]"), np.array([1.0, 1.0]),
                         np.array([3.0, 3.0]))
    assert steps.basis.tolist() == [LEVEL_NO_DIVIDENDS] and steps.multiplier.tolist() == [1.0]


def test_payer_without_any_cached_bar_is_ungrounded():
    steps = level_series(np.array([], dtype="datetime64[D]"), np.array([]),
                         np.array(["2024-05-15"], dtype="datetime64[D]"), np.array([1.0]),
                         np.array([4.0]))
    assert steps.basis.tolist() == [LEVEL_UNGROUNDED]


def test_monthly_payer_uses_the_twelve_payment_window():
    months = list(pd.date_range("2018-02-01", "2026-11-01", freq="MS") + pd.Timedelta(days=9))
    amounts = [0.25] * len(months)
    raw, close, yields = _history(60.0, months, amounts, window_days=350)
    mult, basis = level_asof(_series(close, months, amounts, yields), BARS.to_numpy())
    settled = BARS >= "2019-06-03"
    np.testing.assert_allclose((close.to_numpy() * mult)[settled], 60.0, rtol=1e-9)
    assert (basis[settled] == LEVEL_PAST_ANCHORS).all()


def test_anchors_within_tolerance_agree_and_beyond_it_do_not():
    amounts = [1.0] * len(QUARTERS)
    raw, close, yields = _history(100.0, QUARTERS, amounts)
    near = yields * (1.0 + 0.4 * ANCHOR_TOLERANCE * np.tile([1.0, -1.0], len(yields) // 2 + 1)[: len(yields)])
    mult, basis = level_asof(_series(close, QUARTERS, amounts, near), BARS.to_numpy())
    assert (basis != LEVEL_UNGROUNDED).all()
    np.testing.assert_allclose(close.to_numpy() * mult, 100.0, rtol=ANCHOR_TOLERANCE)
    far = yields * np.tile([1.0, 1.06, 1.13, 1.2], len(yields) // 4 + 1)[: len(yields)]
    assert (_series(close, QUARTERS, amounts, far).basis == LEVEL_UNGROUNDED).mean() > 0.9


def test_unknown_series_and_counts():
    mult, basis = level_asof(None, np.array(["2024-01-02"], dtype="datetime64[D]"))
    assert np.isnan(mult[0]) and basis[0] == LEVEL_UNGROUNDED
    counts = level_counts(np.array([0, 1, 1, 4]), np.array([True, True, False, True]))
    assert counts == {"no_dividends": 1, "past_anchors": 1, "later_anchors": 0, "end_anchor": 0,
                      "ungrounded_dividend_basis": 1}
    assert set(counts) == set(LEVEL_REASONS.values())


def test_price_basis_names():
    assert check_price_basis(PRICE_CACHED_CLOSE) == PRICE_CACHED_CLOSE
    assert check_price_basis(PRICE_AS_TRADED) == PRICE_AS_TRADED
    with pytest.raises(ValueError):
        check_price_basis("adjusted")
