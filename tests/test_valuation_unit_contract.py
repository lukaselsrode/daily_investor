"""D01 — price-over-statement valuation ratios must share a currency.

The PIT simulator, the scalar as-of helper and the historical snapshot fill divide a USD
listing price by `epsDiluted` / `totalStockholdersEquity` in the filer's own
`reportedCurrency`. A filer reporting 7 (CNY) or 1,000 (ARS) units per dollar therefore
looked 7x or 1,000x cheaper than an identical USD filer and ranked first on value.

No dated FX history and no ADR share-basis table exist in the local cache, so the fix is a
CONTAINMENT (data.valuation_units): a ratio whose statement rows are not all in the listing
currency is unavailable, counted by reason, and scored exactly like any other name with no
PE/PB. These tests drive the REAL vector, scalar and snapshot-fill paths from small
synthetic statement caches. Thresholds come from the live config, never literals.
"""

import json

import numpy as np
import pandas as pd
import pytest

from backtesting.pit_precompute import _value_components, build_pit_factor_panels
from data import fmp_client as fmp
from data.fundamental_features import FundamentalsCache, add_valuation_ratios_asof
from data.pit_fundamentals import fundamentals_asof
from strategy.scoring.value import apply_value
from util import SCORING_PARAMS

_VALUE = SCORING_PARAMS["factors"]["value"]
_DISTRESS_PE = float(_VALUE["distress"]["pe_threshold"])
_NEG_EPS_PENALTY = float(_VALUE["distress"]["negative_eps_penalty"])
_PE_W = float(_VALUE["pe_weight"])
_CLAMP = (
    float(SCORING_PARAMS["peer_standardization"]["clamp_low"]),
    float(SCORING_PARAMS["peer_standardization"]["clamp_high"]),
)

PRICE = 40.0
SHARES = 100.0
N_USD = 12
ASOF = "2024-06-03"
# Local units per dollar (powers of two, so scaling is exact in floating point and the
# twins' same-currency ratios are bit-identical). The CNY-like scale lands the mis-scaled
# PE just ABOVE the distress threshold (cheapest name in the book, no penalty); the
# ARS-like scale lands it far below.
TWIN = 10  # the foreign filers share U10's economics
SCALE_NEAR = 8.0
SCALE_FAR = 1024.0


def _usd_pe(i: int) -> float:
    return _DISTRESS_PE * (2.0 + i)


def _usd_pb(i: int) -> float:
    return 1.0 + 0.3 * i


_TWIN_PE = _usd_pe(TWIN)
_TWIN_PB = _usd_pb(TWIN)


def _quarters(n: int, last_end: str = "2024-03-31"):
    ends = pd.date_range(end=last_end, periods=n, freq="QE")
    return [
        (str(e.date()), str((e + pd.Timedelta(days=30)).date()), e.year, f"Q{e.quarter}")
        for e in ends
    ]


def _seed(root, symbol, *, pe, pb, currency="USD", scale=1.0, n=12, currencies=None,
          balance_currencies=None, drop_currency=False):
    """One filer whose USD economics give PE=`pe`, PB=`pb` at PRICE, reported in
    `currency` at `scale` local units per dollar. `currencies` overrides per quarter."""
    eps_q = PRICE / pe / 4.0  # USD per share per quarter (negative pe = a loss)
    equity = PRICE * SHARES / pb if pb else 0.0
    inc, bal, cf = [], [], []
    for k, (end, filed, fy, period) in enumerate(_quarters(n)):
        code = currencies[k] if currencies is not None else currency
        bal_code = balance_currencies[k] if balance_currencies is not None else code
        fx = 1.0 if code == "USD" else scale
        bal_fx = 1.0 if bal_code == "USD" else scale
        base = {"date": end, "filingDate": filed, "fiscalYear": fy, "period": period}
        inc.append({**base, "reportedCurrency": code, "netIncome": eps_q * SHARES * fx,
                    "revenue": 1000.0 * fx, "grossProfit": 400.0 * fx,
                    "epsDiluted": eps_q * fx, "weightedAverageShsOutDil": SHARES})
        bal.append({**base, "reportedCurrency": bal_code, "totalAssets": 4.0 * equity * bal_fx,
                    "totalStockholdersEquity": equity * bal_fx, "totalDebt": equity * bal_fx})
        cf.append({**base, "reportedCurrency": code, "operatingCashFlow": 120.0 * fx,
                   "freeCashFlow": 90.0 * fx, "commonDividendsPaid": -30.0 * fx})
    for kind, rows in (("income-statement", inc), ("balance-sheet-statement", bal),
                       ("cash-flow-statement", cf)):
        if drop_currency:
            rows = [{k: v for k, v in r.items() if k != "reportedCurrency"} for r in rows]
        directory = root / "statements" / kind
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{symbol}.json").write_text(json.dumps(rows))


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(fmp, "_STMT_DIR", str(tmp_path / "statements"))
    monkeypatch.setattr(fmp, "_META_DIR", str(tmp_path / "meta"))
    monkeypatch.setattr(fmp, "_PRICE_DIR", str(tmp_path / "prices"))
    return tmp_path


@pytest.fixture
def book(cache):
    """12 USD filers with a PE/PB spread, plus identical-economics foreign twins."""
    for i in range(N_USD):
        _seed(cache, f"U{i:02d}", pe=_usd_pe(i), pb=_usd_pb(i))
    twin = {"pe": _TWIN_PE, "pb": _TWIN_PB}
    _seed(cache, "FNEAR", currency="CNY", scale=SCALE_NEAR, **twin)
    _seed(cache, "FFAR", currency="ARS", scale=SCALE_FAR, **twin)
    _seed(cache, "BLANK", pe=float("inf"), pb=0.0)  # USD filer with no usable PE or PB
    _seed(cache, "ULOSS", pe=-_TWIN_PE, pb=_TWIN_PB)
    _seed(cache, "FLOSS", pe=-_TWIN_PE, pb=_TWIN_PB, currency="CNY", scale=SCALE_NEAR)
    return [f"U{i:02d}" for i in range(N_USD)] + ["FNEAR", "FFAR", "BLANK", "ULOSS", "FLOSS"]


def _panels(symbols, dates=None):
    dates = pd.bdate_range("2024-05-06", ASOF) if dates is None else dates
    prices = np.full((len(dates), len(symbols)), PRICE)
    return build_pit_factor_panels(
        symbols, dates, prices, ["S"] * len(symbols), ["I"] * len(symbols),
        None, None, 5, SCORING_PARAMS,
    )


def _value(panels, day=-1):
    raw = _PE_W * panels["pe_comp_daily"][day] + (1.0 - _PE_W) * panels["pb_comp_daily"][day]
    return np.clip(raw - panels["value_penalty_daily"][day], *_CLAMP)


# ── vector path (backtesting.pit_precompute) ────────────────────────────────────


def test_vector_misscaled_foreign_pe_does_not_rank_cheapest(book):
    """The defect: a USD price over CNY-scale EPS was the cheapest PE in the book."""
    value = dict(zip(book, _value(_panels(book)), strict=True))
    usd = [value[f"U{i:02d}"] for i in range(N_USD)]
    assert _DISTRESS_PE < _TWIN_PE / SCALE_NEAR < _usd_pe(0)  # fixture really is "cheapest"
    for foreign in ("FNEAR", "FFAR"):
        assert max(value, key=value.get) != foreign
        assert value[foreign] < max(usd)
        # Not attractive at all: below the median grounded name and not a positive tilt.
        assert value[foreign] < float(np.median(usd))
        assert value[foreign] <= 0.0


def test_vector_same_economics_in_two_currencies_score_identically(book):
    panels = _panels(book)
    near, far = book.index("FNEAR"), book.index("FFAR")
    for key in ("pe_comp_daily", "pb_comp_daily", "value_penalty_daily"):
        np.testing.assert_array_equal(panels[key][:, near], panels[key][:, far])


def test_vector_masked_cell_scores_exactly_like_a_name_with_no_ratios(book):
    """Containment adds no new scoring branch: masked == the existing neither-ratio floor."""
    panels = _panels(book)
    blank = book.index("BLANK")
    for foreign in ("FNEAR", "FFAR"):
        j = book.index(foreign)
        for key in ("pe_comp_daily", "pb_comp_daily", "value_penalty_daily"):
            np.testing.assert_array_equal(panels[key][:, j], panels[key][:, blank])
        assert not panels["value_penalty_daily"][:, j].any()


def test_vector_foreign_filer_stays_in_the_universe_on_other_factors(book):
    """Only PE/PB go missing. Quality, income and market cap are same-currency or USD."""
    panels = _panels(book)
    twin, near, far = book.index(f"U{TWIN:02d}"), book.index("FNEAR"), book.index("FFAR")
    assert panels["quality_scores_daily"].any()
    for j in (near, far):
        assert panels["market_caps_daily"][-1, j] == PRICE * SHARES
        # Same ROE, margins, leverage, cash generation and payout in any currency.
        for key in ("quality_scores_daily", "income_scores_daily"):
            assert panels[key][-1, j] == panels[key][-1, twin]


def test_vector_foreign_loss_keeps_the_negative_eps_penalty(book):
    """A loss is a loss in any currency: masking must not make a loss-maker look better."""
    assert _NEG_EPS_PENALTY > 0  # config must keep the penalty live for this test to bite
    panels = _panels(book)
    value = dict(zip(book, _value(panels), strict=True))
    for name in ("ULOSS", "FLOSS"):
        assert np.allclose(panels["value_penalty_daily"][:, book.index(name)], _NEG_EPS_PENALTY)
    # Scored as "no ratios" MINUS the penalty: strictly worse than the masked profitable twin
    # (before the fix its mis-scaled PB alone lifted it above every USD loss-maker).
    assert value["FLOSS"] == pytest.approx(value["FNEAR"] - _NEG_EPS_PENALTY)
    assert value["FLOSS"] < value["FNEAR"] <= 0.0


def test_vector_usd_ratios_feed_the_scorer_unchanged(cache, monkeypatch):
    """USD identity on the vector path: the frames scored are price/EPS, price*shares/book."""
    symbols = [f"U{i:02d}" for i in range(N_USD)]
    for i, sym in enumerate(symbols):
        _seed(cache, sym, pe=_usd_pe(i), pb=_usd_pb(i))
    seen = []
    import backtesting.pit_precompute as pit

    real = pit._value_components

    def capture(frame, cfg):
        seen.append(frame[["symbol", "pe_ratio", "pb_ratio"]].copy())
        return real(frame, cfg)

    monkeypatch.setattr(pit, "_value_components", capture)
    _panels(symbols)
    frame = seen[-1].set_index("symbol")
    for i, sym in enumerate(symbols):
        eps_q = PRICE / _usd_pe(i) / 4.0
        assert frame.loc[sym, "pe_ratio"] == PRICE / (eps_q + eps_q + eps_q + eps_q)
        assert frame.loc[sym, "pb_ratio"] == PRICE * SHARES / (PRICE * SHARES / _usd_pb(i))


def test_vector_prefix_invariance_across_a_currency_switch(cache):
    """Truncating the calendar never changes earlier cells: a currency change filed later
    (and the masking it brings) cannot reach back."""
    symbols = [f"U{i:02d}" for i in range(N_USD)] + ["SWITCH"]
    for i, sym in enumerate(symbols[:-1]):
        _seed(cache, sym, pe=_usd_pe(i), pb=_usd_pb(i))
    # USD for ten quarters, CNY for the last two (filed 2024-01-30 and 2024-04-30).
    _seed(cache, "SWITCH", pe=_usd_pe(0) * 0.9, pb=_usd_pb(0),
          currencies=["USD"] * 10 + ["CNY"] * 2, scale=SCALE_NEAR)
    dates = pd.bdate_range("2023-11-06", ASOF)
    full = _panels(symbols, dates)
    cut = int(dates.searchsorted(pd.Timestamp("2024-01-15")))
    cut -= cut % 5  # keep the same rebalance grid
    early = _panels(symbols, dates[:cut])
    for key, panel in early.items():
        np.testing.assert_array_equal(panel, full[key][:cut], err_msg=key)
    value_then, value_now = _value(full, 0), _value(full, -1)
    j = symbols.index("SWITCH")
    assert value_then[j] == max(value_then)  # grounded USD PE, genuinely cheapest
    assert value_now[j] < float(np.median(value_now))  # mixed-currency TTM: unavailable


# ── scalar path (data.pit_fundamentals) ─────────────────────────────────────────


def test_scalar_usd_identity_and_foreign_unavailable(book):
    usd = fundamentals_asof(f"U{TWIN:02d}", ASOF, PRICE)
    assert usd["pe"] == PRICE / usd["ttm_eps"]
    assert usd["pb"] == PRICE * SHARES / (PRICE * SHARES / _TWIN_PB)
    assert usd["pe"] == pytest.approx(_TWIN_PE)
    for foreign, scale in (("FNEAR", SCALE_NEAR), ("FFAR", SCALE_FAR)):
        row = fundamentals_asof(foreign, ASOF, PRICE)
        assert np.isnan(row["pe"]) and np.isnan(row["pb"])
        assert row["market_cap"] == PRICE * SHARES
        # Not converted, not rescaled: the statement value stays in its own currency.
        assert row["ttm_eps"] == usd["ttm_eps"] * scale
        assert row["roe"] == usd["roe"]
        assert row.get("pe_unit") == row.get("pb_unit") == "foreign_reporting_currency_no_fx"
    assert usd.get("pe_unit") == usd.get("pb_unit") == "grounded_listing_currency"


# ── snapshot fill (data.fundamental_features.add_valuation_ratios_asof) ─────────


def test_snapshot_fill_skips_ungrounded_ratios_and_preserves_broker_values(book):
    df = pd.DataFrame({
        "symbol": [f"U{TWIN:02d}", "FNEAR", "FFAR", "FFAR"],
        "current_price": [PRICE] * 4,
        "pe_ratio": [np.nan, np.nan, np.nan, 17.5],  # last row: broker-sourced, must survive
        "pb_ratio": [np.nan, np.nan, np.nan, 2.25],
    })
    add_valuation_ratios_asof(df, ASOF, FundamentalsCache())
    assert df.loc[0, "pe_ratio"] == pytest.approx(_TWIN_PE)
    assert df.loc[0, "pb_ratio"] == pytest.approx(_TWIN_PB)
    assert df.loc[[1, 2], ["pe_ratio", "pb_ratio"]].isna().all().all()
    assert (df.loc[3, "pe_ratio"], df.loc[3, "pb_ratio"]) == (17.5, 2.25)
    assert (df["market_cap"] == PRICE * SHARES).all()
    assert (df["dividend_yield"] == 0.0).all()


def test_snapshot_fill_counts_every_reconstructable_cell_by_reason(book, cache):
    _seed(cache, "BARE", pe=_TWIN_PE, pb=_TWIN_PB, drop_currency=True)
    df = pd.DataFrame({
        "symbol": [f"U{TWIN:02d}", "FNEAR", "FFAR", "BARE", "BLANK", "NOSUCH"],
        "current_price": PRICE,
    })
    report: dict = {}
    add_valuation_ratios_asof(df, ASOF, FundamentalsCache(), unit_report=report)
    for col in ("pe_ratio", "pb_ratio"):
        assert report[col] == {
            "grounded_listing_currency": 1,
            "foreign_reporting_currency_no_fx": 2,
            "unknown_reporting_currency": 1,
            "mixed_reporting_currencies": 0,
        }


def test_snapshot_fill_then_live_scorer_does_not_reward_the_masked_rows(book):
    """End to end on the rescore path: fill, then the PRODUCTION value scorer."""
    symbols = [f"U{i:02d}" for i in range(N_USD)] + ["FNEAR", "FFAR"]
    df = pd.DataFrame({"symbol": symbols, "current_price": PRICE,
                       "sector": "S", "industry": "I"})
    add_valuation_ratios_asof(df, ASOF, FundamentalsCache())
    apply_value(df, SCORING_PARAMS)
    score = df.set_index("symbol")["value_score"]
    usd = score[[f"U{i:02d}" for i in range(N_USD)]]
    assert score.idxmax() not in ("FNEAR", "FFAR")
    assert score["FNEAR"] == score["FFAR"] < usd.median()


# ── vintages, codes, signs ──────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("codes", "expected"),
    [
        (["CNY"] * 8 + ["USD"] * 4, "grounded_listing_currency"),  # a full USD year: usable
        (["CNY"] * 9 + ["USD"] * 3, "mixed_reporting_currencies"),  # TTM still spans CNY
        (["USD"] * 11 + ["CNY"], "mixed_reporting_currencies"),
        (["USD"] * 8 + ["CNY"] * 4, "foreign_reporting_currency_no_fx"),
        (["CNY"] * 10 + ["HKD"] * 2, "mixed_reporting_currencies"),
    ],
)
def test_reporting_currency_is_read_per_vintage_not_per_symbol(cache, codes, expected):
    _seed(cache, "MOVE", pe=_TWIN_PE, pb=_TWIN_PB, currencies=codes, scale=SCALE_NEAR)
    row = fundamentals_asof("MOVE", ASOF, PRICE)
    grounded = expected == "grounded_listing_currency"
    assert np.isfinite(row["pe"]) == grounded
    if grounded:
        assert row["pe"] == pytest.approx(_TWIN_PE)  # already USD: used as is, never rescaled
    assert row.get("pe_unit") == expected


def test_balance_currency_grounds_pb_independently_of_income(cache):
    _seed(cache, "SPLIT", pe=_TWIN_PE, pb=_TWIN_PB, currencies=["USD"] * 12,
          balance_currencies=["USD"] * 11 + ["EUR"], scale=SCALE_NEAR)
    row = fundamentals_asof("SPLIT", ASOF, PRICE)
    assert row["pe"] == pytest.approx(_TWIN_PE) and np.isnan(row["pb"])
    assert row.get("pb_unit") == "foreign_reporting_currency_no_fx"


@pytest.mark.parametrize("code", [None, "", "  ", "US", "US$", "DOLLARS", 840, float("nan")])
def test_missing_or_malformed_code_is_unknown_never_usd(cache, code):
    _seed(cache, "ODD", pe=_TWIN_PE, pb=_TWIN_PB, currencies=["USD"] * 11 + [code])
    row = fundamentals_asof("ODD", ASOF, PRICE)
    assert np.isnan(row["pe"]) and np.isnan(row["pb"])
    assert row.get("pe_unit") == row.get("pb_unit") == "unknown_reporting_currency"


def test_absent_currency_column_is_unknown_not_usd(cache):
    _seed(cache, "BARE", pe=_TWIN_PE, pb=_TWIN_PB, drop_currency=True)
    df = pd.DataFrame({"symbol": ["BARE"], "current_price": [PRICE]})
    add_valuation_ratios_asof(df, ASOF, FundamentalsCache())
    assert df[["pe_ratio", "pb_ratio"]].isna().all().all()
    assert df.loc[0, "market_cap"] == PRICE * SHARES


def test_code_spelling_is_normalised_not_guessed(cache):
    _seed(cache, "CASE", pe=_TWIN_PE, pb=_TWIN_PB, currencies=["USD"] * 11 + [" usd "])
    assert fundamentals_asof("CASE", ASOF, PRICE)["pe"] == pytest.approx(_TWIN_PE)


def test_unknown_or_mixed_window_claims_no_eps_sign(cache):
    """The loss marker needs ONE known currency: a sum across currencies has no sign."""
    symbols = [f"U{i:02d}" for i in range(N_USD)] + ["MIXLOSS", "ODDLOSS"]
    for i, sym in enumerate(symbols[:N_USD]):
        _seed(cache, sym, pe=_usd_pe(i), pb=_usd_pb(i))
    _seed(cache, "MIXLOSS", pe=-_TWIN_PE, pb=_TWIN_PB, scale=SCALE_NEAR,
          currencies=["USD"] * 10 + ["CNY"] * 2)
    _seed(cache, "ODDLOSS", pe=-_TWIN_PE, pb=_TWIN_PB, currencies=["USD"] * 11 + [None])
    penalty = _panels(symbols)["value_penalty_daily"][-1]
    assert penalty[symbols.index("MIXLOSS")] == 0.0
    assert penalty[symbols.index("ODDLOSS")] == 0.0


# ── downstream scorer treatment of an unavailable ratio ─────────────────────────


def test_value_components_treat_missing_ratios_as_the_floor_not_as_cheap():
    """Trace of the scorer: NaN PE and PB -> neither-ratio floor on the peer side, 0 on
    the anchor, no penalty. Never imputed to a median or a best rank."""
    n = 20
    frame = pd.DataFrame({
        "symbol": [f"N{i}" for i in range(n)], "sector": "S", "industry": "I",
        "pe_ratio": [_DISTRESS_PE * (2.0 + i) for i in range(n)],
        "pb_ratio": [1.0 + 0.2 * i for i in range(n)],
    })
    frame.loc[[3, 11], ["pe_ratio", "pb_ratio"]] = np.nan
    pe_c, pb_c, penalty = _value_components(frame, SCORING_PARAMS)
    present = np.ones(n, dtype=bool)
    present[[3, 11]] = False
    anchor_blend = float(_VALUE.get("anchor_blend", 0.0))
    for comp in (pe_c, pb_c):
        assert comp[3] == comp[11] <= 0.0
        assert comp[3] == pytest.approx((1.0 - anchor_blend) * -0.25)
        assert comp[3] < np.median(comp[present])
    assert penalty[3] == penalty[11] == 0.0
    # Removing them leaves the other names' ORDER untouched.
    kept = _value_components(frame[present].reset_index(drop=True), SCORING_PARAMS)[0]
    np.testing.assert_array_equal(np.argsort(kept), np.argsort(pe_c[present]))
