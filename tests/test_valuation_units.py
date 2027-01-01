"""Unit tests for data.valuation_units (the D01 unit contract) and its wiring."""

import numpy as np
import pandas as pd
import pytest

from data import valuation_units as vu


def test_currency_ids_are_stable_distinct_and_fail_closed():
    ids = vu.currency_ids(["USD", "usd", " Usd ", "CNY", "ARS", None, "", "US", "USDX", 1.0, "U$D"])
    assert ids[0] == ids[1] == ids[2] == vu.LISTING_CURRENCY_ID > 0
    assert len({ids[0], ids[3], ids[4]}) == 3
    assert (ids[5:] == 0).all()


def test_unit_reasons_cover_every_case():
    usd, cny, hkd = vu.currency_ids(["USD", "CNY", "HKD"])
    lo = [usd, cny, 0.0, min(usd, cny), min(cny, hkd), np.nan]
    hi = [usd, cny, usd, max(usd, cny), max(cny, hkd), usd]
    assert vu.unit_reasons(lo, hi).tolist() == [
        vu.UNIT_OK,
        vu.UNIT_FOREIGN_CURRENCY,
        vu.UNIT_UNKNOWN_CURRENCY,
        vu.UNIT_MIXED_CURRENCY,
        vu.UNIT_MIXED_CURRENCY,
        vu.UNIT_UNKNOWN_CURRENCY,
    ]


def test_absent_or_garbage_reason_column_is_unknown():
    assert vu.reasons_or_unknown(None, 3).tolist() == [vu.UNIT_UNKNOWN_CURRENCY] * 3
    got = vu.reasons_or_unknown(np.array([0, 1, 9, np.nan, "x"], dtype=object), 5)
    assert got.tolist() == [vu.UNIT_OK, vu.UNIT_FOREIGN_CURRENCY] + [vu.UNIT_UNKNOWN_CURRENCY] * 3


def test_grounded_is_bitwise_identity_for_listing_currency_cells():
    values = np.array([1.0 / 3.0, -7.25, 0.0, 5e12, np.nan])
    reasons = np.array([vu.UNIT_OK] * 5, dtype=np.int8)
    assert vu.grounded(values, reasons).tobytes() == values.tobytes()
    masked = vu.grounded(values, np.array([0, 1, 2, 3, 0], dtype=np.int8))
    assert masked[0] == values[0] and np.isnan(masked[1:]).all()


def test_loss_marker_needs_a_single_known_foreign_currency():
    eps = np.array([-1.0, -1.0, -1.0, -1.0, 1.0, np.nan])
    reasons = np.array([0, 1, 2, 3, 1, 1], dtype=np.int8)
    assert vu.loss_marker(eps, reasons).tolist() == [False, True, False, False, False, False]
    assert vu.NEGATIVE_EPS_PE < 0


def test_reason_counts_only_count_present_cells():
    reasons = np.array([[0, 1], [1, 3]], dtype=np.int8)
    present = np.array([[True, True], [False, True]])
    counts = vu.reason_counts(reasons, present)
    assert counts == {
        "grounded_listing_currency": 1,
        "foreign_reporting_currency_no_fx": 1,
        "unknown_reporting_currency": 0,
        "mixed_reporting_currencies": 1,
    }
    assert set(counts) == set(vu.UNIT_REASONS.values())


def test_contract_declares_the_data_a_full_conversion_needs():
    assert vu.CONVERSION_REQUIREMENTS["fx"] == ("pair", "date", "rate_local_per_usd", "source")
    assert "effective_date" in vu.CONVERSION_REQUIREMENTS["share_basis"]
    assert vu.FX_MAX_STALENESS_DAYS > 0


def _timeline(unit=None):
    frame = pd.DataFrame({
        "_fd": pd.to_datetime(["2023-01-15"]),
        "ttm_eps": [4.0], "shares": [1e6], "book": [1e7],
    })
    if unit is not None:
        frame["_pe_unit"] = unit
        frame["_pb_unit"] = unit
    return frame


def _build(monkeypatch, series):
    import data.fundamental_features as ff
    from backtesting import pit_precompute as pit
    from util import SCORING_PARAMS

    seen = []
    real = pit._value_components

    def capture(frame, cfg):
        seen.append(frame[["symbol", "pe_ratio", "pb_ratio"]].set_index("symbol"))
        return real(frame, cfg)

    monkeypatch.setattr(ff, "_feature_timeline", lambda s, *_policy: series.get(s))
    monkeypatch.setattr(ff.FundamentalsCache, "_load_dividends", staticmethod(lambda s: None))
    monkeypatch.setattr(pit, "_value_components", capture)
    symbols = list(series)
    dates = pd.bdate_range("2023-02-01", "2023-02-10")
    out = pit.build_pit_factor_panels(
        symbols, dates, np.full((len(dates), len(symbols)), 100.0),
        ["X"] * len(symbols), ["I"] * len(symbols), None, None, 5, SCORING_PARAMS,
    )
    return out, seen[-1]


def test_vector_usd_cells_are_bit_identical_to_the_uncontracted_arithmetic(monkeypatch):
    """USD identity: with every cell grounded, the contract is a no-op on the panels."""
    from backtesting import pit_precompute  # noqa: F401  (module under test)

    series = {f"S{i}": _timeline(vu.UNIT_OK).assign(ttm_eps=2.0 + i, book=1e7 + i)
              for i in range(8)}
    series["LOSS"] = _timeline(vu.UNIT_OK).assign(ttm_eps=-3.0)
    with monkeypatch.context() as patched:
        contracted, frame = _build(patched, series)
    with monkeypatch.context() as patched:
        patched.setattr(vu, "grounded", lambda values, reasons: np.asarray(values, dtype=float))
        patched.setattr(vu, "loss_marker", lambda eps, reasons: np.zeros(np.shape(eps), bool))
        bypassed, bypassed_frame = _build(patched, series)
    for key, panel in contracted.items():
        assert panel.tobytes() == bypassed[key].tobytes(), key
    pd.testing.assert_frame_equal(frame, bypassed_frame, check_exact=True)
    assert frame.loc["S0", "pe_ratio"] == 100.0 / 2.0
    assert frame.loc["LOSS", "pe_ratio"] == 100.0 / -3.0  # USD loss keeps its real ratio


@pytest.mark.parametrize("unit", [None, vu.UNIT_FOREIGN_CURRENCY, vu.UNIT_UNKNOWN_CURRENCY,
                                  vu.UNIT_MIXED_CURRENCY])
def test_vector_ungrounded_or_unlabelled_timeline_yields_no_ratio(monkeypatch, unit):
    """A timeline with no unit columns is unknown: never assumed to be USD."""
    series = {f"S{i}": _timeline(vu.UNIT_OK).assign(ttm_eps=2.0 + i) for i in range(8)}
    series["ODD"] = _timeline(unit)
    _, frame = _build(monkeypatch, series)
    assert np.isnan(frame.loc["ODD", "pe_ratio"]) and np.isnan(frame.loc["ODD", "pb_ratio"])
    assert frame.loc["S0", "pe_ratio"] == 50.0


def test_vector_counts_are_logged_by_reason(monkeypatch, caplog):
    series = {f"S{i}": _timeline(vu.UNIT_OK).assign(ttm_eps=2.0 + i) for i in range(8)}
    series["FX"] = _timeline(vu.UNIT_FOREIGN_CURRENCY)
    with caplog.at_level("INFO", logger="backtesting.pit_precompute"):
        _build(monkeypatch, series)
    line = next(r.getMessage() for r in caplog.records if "PIT valuation units" in r.getMessage())
    # 2 rebalance dates x (8 grounded, 1 foreign)
    assert "'grounded_listing_currency': 16" in line
    assert "'foreign_reporting_currency_no_fx': 2" in line
