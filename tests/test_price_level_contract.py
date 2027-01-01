"""D06 — valuation LEVELS must not be formed on the dividend-adjusted close.

The price cache holds one close per day: the vendor's split-AND-dividend-adjusted close.
It is right for returns. The PIT simulator, the scalar as-of helpers and the snapshot fill
also divided it into as-reported EPS / book and into cash dividends, so every past payer
looked cheaper and higher-yielding than it was, by an amount set by dividends paid AFTER
the date.

These tests drive the REAL vector, scalar and snapshot-fill paths from a small synthetic
vendor: an as-traded history, the dividend records the vendor publishes (with its `yield`
field) and the back-adjusted close it would serve. Expected values are stated on the
as-traded price. Thresholds come from the live config, never literals.
"""

import json

import numpy as np
import pandas as pd
import pytest

from backtesting import pit_precompute as pit
from data import fmp_client as fmp
from data.fundamental_features import (
    FundamentalsCache,
    add_fundamental_features,
    add_valuation_ratios_asof,
)
from data.pit_fundamentals import dividend_yield_asof, fundamentals_asof
from util import SCORING_PARAMS

_VALUE = SCORING_PARAMS["factors"]["value"]
_PE_W = float(_VALUE["pe_weight"])
_NEG_EPS_PENALTY = float(_VALUE["distress"]["negative_eps_penalty"])
_DISTRESS_PE = float(_VALUE["distress"]["pe_threshold"])
_TRAP = float(SCORING_PARAMS.get("income_inputs", {}).get("yield_trap_threshold", 0.10))
_CLAMP = (
    float(SCORING_PARAMS["peer_standardization"]["clamp_low"]),
    float(SCORING_PARAMS["peer_standardization"]["clamp_high"]),
)

BARS = pd.bdate_range("2019-01-01", "2026-12-24")
EX_DATES = pd.DatetimeIndex(
    [pd.Timestamp(y, m, 15) for y in range(2019, 2027) for m in (2, 5, 8, 11)]
)
WINDOW = pd.bdate_range("2024-05-06", "2024-06-03")  # holds the 2024-05-15 ex-date
ASOF = "2024-06-03"
SHARES = 100.0
EPS_TTM = 5.0
BOOK_PER_SHARE = 50.0
REL = 1e-9


def _vendor_close(raw: pd.Series, dividends, basis=None) -> pd.Series:
    """The back-adjusted close a vendor serves when asked on `basis` (None = after the last bar)."""
    adj = raw.astype(float).copy()
    for ex, amount in dividends:
        pos = int(raw.index.searchsorted(ex, side="left"))
        if pos == 0 or pos >= len(raw) or (basis is not None and ex > pd.Timestamp(basis)):
            continue
        adj.iloc[:pos] *= 1.0 - amount / raw.iloc[pos - 1]
    return adj


def _records(raw: pd.Series, rows, *, with_yield=True, paid_ratio=None):
    """Vendor dividend records. `rows` = (ex, amount, frequency); several rows may share an ex."""
    per_date: dict = {}
    for ex, amount, _ in rows:
        per_date[ex] = per_date.get(ex, 0.0) + amount
    out = []
    for ex, amount, frequency in rows:
        trailing = sum(a for d, a in per_date.items() if ex - pd.Timedelta(days=330) < d <= ex)
        pos = min(int(raw.index.searchsorted(ex, side="left")), len(raw) - 1)
        rec = {"date": str(ex.date()), "adjDividend": amount, "frequency": frequency,
               "dividend": amount * (paid_ratio(ex) if paid_ratio else 1.0)}
        if with_yield:
            rec["yield"] = 100.0 * trailing / float(raw.iloc[pos])
        out.append(rec)
    return out[::-1]


def _statements(root, symbol, *, eps_ttm=EPS_TTM, book_per_share=BOOK_PER_SHARE, currency="USD"):
    inc, bal, cf = [], [], []
    for end in pd.date_range("2019-03-31", "2026-09-30", freq="QE"):
        base = {"date": str(end.date()), "filingDate": str((end + pd.Timedelta(days=30)).date()),
                "fiscalYear": end.year, "period": f"Q{end.quarter}", "reportedCurrency": currency}
        inc.append({**base, "netIncome": eps_ttm / 4 * SHARES, "revenue": 1000.0,
                    "grossProfit": 400.0, "epsDiluted": eps_ttm / 4,
                    "weightedAverageShsOutDil": SHARES})
        bal.append({**base, "totalAssets": 4 * book_per_share * SHARES,
                    "totalStockholdersEquity": book_per_share * SHARES, "totalDebt": 100.0})
        cf.append({**base, "operatingCashFlow": 120.0, "freeCashFlow": 90.0,
                   "commonDividendsPaid": -30.0})
    for kind, rows in (("income-statement", inc), ("balance-sheet-statement", bal),
                       ("cash-flow-statement", cf)):
        directory = root / "statements" / kind
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{symbol}.json").write_text(json.dumps(rows[::-1]))


class Vendor:
    """A synthetic price + dividend + statement cache under one root."""

    def __init__(self, root):
        self.root, self.raw, self.close = root, {}, {}
        (root / "prices").mkdir(parents=True, exist_ok=True)
        (root / "statements" / "dividends").mkdir(parents=True, exist_ok=True)

    def add(self, symbol, *, raw=None, rows=(), basis=None, with_yield=True, paid_ratio=None,
            bars=BARS, records_until=None, **statements):
        raw = pd.Series(100.0, index=bars) if raw is None else raw
        rows = [r for r in rows if records_until is None or r[0] <= pd.Timestamp(records_until)]
        per_date: dict = {}
        for ex, amount, _ in rows:
            per_date[ex] = per_date.get(ex, 0.0) + amount
        close = _vendor_close(raw, sorted(per_date.items()), basis)
        self.raw[symbol], self.close[symbol] = raw, close
        frame = pd.DataFrame({"close": close.to_numpy(), "volume": 1e6},
                             index=close.index.strftime("%Y-%m-%d"))
        frame.to_parquet(self.root / "prices" / f"{symbol}.parquet")
        if rows:
            recs = _records(raw, rows, with_yield=with_yield, paid_ratio=paid_ratio)
            (self.root / "statements" / "dividends" / f"{symbol}.json").write_text(json.dumps(recs))
        _statements(self.root, symbol, **statements)

    def prices(self, symbols, dates):
        return np.column_stack([self.close[s].reindex(dates).to_numpy() for s in symbols])

    def panels(self, symbols, dates=WINDOW):
        return pit.build_pit_factor_panels(
            symbols, dates, self.prices(symbols, dates), ["S"] * len(symbols),
            ["I"] * len(symbols), None, None, 5, SCORING_PARAMS,
        )


def _quarterly(amount=1.0, until=None):
    return [(ex, amount, "Quarterly") for ex in EX_DATES if until is None or ex <= pd.Timestamp(until)]


def _wavy(bars=BARS):
    return pd.Series(100.0 + 5.0 * np.sin(np.arange(len(bars)) / 17.0), index=bars)


@pytest.fixture
def vendor(tmp_path, monkeypatch):
    monkeypatch.setattr(fmp, "_STMT_DIR", str(tmp_path / "statements"))
    monkeypatch.setattr(fmp, "_META_DIR", str(tmp_path / "meta"))
    monkeypatch.setattr(fmp, "_PRICE_DIR", str(tmp_path / "prices"))
    return Vendor(tmp_path)


@pytest.fixture
def frames(monkeypatch):
    """The cross-sectional frames the vector path hands to the production scorers."""
    seen = []
    real = pit._score_rebalance

    def spy(frame, *, scoring_cfg):
        if frame is not None:
            seen.append(frame[1].copy())
        return real(frame, scoring_cfg=scoring_cfg)

    monkeypatch.setattr(pit, "_score_rebalance", spy)
    return seen


def _col(frames, symbol, column):
    return np.array([fr.loc[fr["symbol"] == symbol, column].iat[0] for fr in frames])


def _value(panels, day=-1):
    raw = _PE_W * panels["pe_comp_daily"][day] + (1.0 - _PE_W) * panels["pb_comp_daily"][day]
    return np.clip(raw - panels["value_penalty_daily"][day], *_CLAMP)


def _book(vendor):
    """Ten non-payers with a PE spread; PE of N4 == the payers' as-traded PE."""
    for k in range(10):
        vendor.add(f"N{k}", eps_ttm=100.0 / (12.0 + 2.0 * k))
    return [f"N{k}" for k in range(10)]


REBAL = WINDOW[::5]


# ── vector path (backtesting.pit_precompute) ────────────────────────────────────


def test_vector_payer_is_valued_on_the_as_traded_close(vendor, frames):
    """Flat as-traded 100, 1.00 a quarter, TTM EPS 5, book 50 a share: PE 20, PB 2, yield 4%.
    The cached close is ~10% lower in 2024 (eleven later dividends are already taken out)."""
    vendor.add("PAYER", rows=_quarterly())
    panels = vendor.panels(["PAYER"])
    assert vendor.close["PAYER"][WINDOW[0]] < 91.0  # the fixture really is adjusted
    np.testing.assert_allclose(_col(frames, "PAYER", "pe_ratio"), 100.0 / EPS_TTM, rtol=REL)
    np.testing.assert_allclose(_col(frames, "PAYER", "pb_ratio"), 100.0 / BOOK_PER_SHARE, rtol=REL)
    np.testing.assert_allclose(_col(frames, "PAYER", "dividend_yield"), 4.0 / 100.0, rtol=REL)
    np.testing.assert_allclose(panels["market_caps_daily"], 100.0 * SHARES, rtol=REL)


def test_vector_one_dividend_between_two_rebalances(vendor, frames):
    """The analyst's fixture: the cached close is 99.00 before the ex-date and 100.00 after.
    PE must be 20.00 on both sides (not 19.80), PB 2.00 (not 1.98)."""
    vendor.add("PAYER", rows=_quarterly(), basis="2024-05-20", records_until="2024-05-20")
    vendor.panels(["PAYER"])
    close = vendor.close["PAYER"]
    assert close[REBAL[0]] == pytest.approx(99.0) and close[REBAL[-1]] == pytest.approx(100.0)
    np.testing.assert_allclose(_col(frames, "PAYER", "pe_ratio"), 20.0, rtol=REL)
    np.testing.assert_allclose(_col(frames, "PAYER", "pb_ratio"), 2.0, rtol=REL)
    np.testing.assert_allclose(_col(frames, "PAYER", "dividend_yield"), 0.04, rtol=REL)


def test_vector_level_tracks_a_moving_as_traded_price(vendor, frames):
    vendor.add("PAYER", raw=_wavy(), rows=_quarterly(0.8))
    vendor.panels(["PAYER"])
    raw = vendor.raw["PAYER"].reindex(REBAL).to_numpy()
    np.testing.assert_allclose(_col(frames, "PAYER", "pe_ratio"), raw / EPS_TTM, rtol=REL)
    np.testing.assert_allclose(_col(frames, "PAYER", "dividend_yield"), 3.2 / raw, rtol=REL)


def test_vector_level_does_not_depend_on_dividends_paid_after_the_date(vendor, frames):
    """Two names with the same price, earnings and dividends up to the window. One raises
    its dividend tenfold afterwards. On the cached close it already looks far cheaper."""
    later = [(ex, 10.0 if ex > WINDOW[-1] else 1.0, "Quarterly") for ex in EX_DATES]
    symbols = [*_book(vendor), "STEADY", "RAISER"]
    vendor.add("STEADY", rows=_quarterly())
    vendor.add("RAISER", rows=later)
    value = _value(vendor.panels(symbols))
    assert vendor.close["RAISER"][WINDOW[0]] < 0.5 * vendor.close["STEADY"][WINDOW[0]]
    for column in ("pe_ratio", "pb_ratio", "dividend_yield"):
        np.testing.assert_allclose(_col(frames, "RAISER", column), _col(frames, "STEADY", column),
                                   rtol=REL)
    # both sit where an as-traded PE of 20 belongs: between N3 (PE 18) and N5 (PE 22)
    assert value[5] < value[-1] < value[3] and value[5] < value[-2] < value[3]


def test_vector_non_payers_are_bit_identical_to_the_cached_close_arithmetic(vendor, frames):
    for k in range(6):
        vendor.add(f"N{k}", raw=_wavy() + k, eps_ttm=2.0 + k)
    symbols = [f"N{k}" for k in range(6)]
    panels = vendor.panels(symbols)
    px = vendor.prices(symbols, REBAL)
    for k, sym in enumerate(symbols):
        np.testing.assert_array_equal(_col(frames, sym, "pe_ratio"), px[:, k] / (2.0 + k))
        np.testing.assert_array_equal(_col(frames, sym, "pb_ratio"),
                                      px[:, k] * SHARES / (BOOK_PER_SHARE * SHARES))
        assert (_col(frames, sym, "dividend_yield") == 0.0).all()
    np.testing.assert_array_equal(panels["market_caps_daily"][::5], px * SHARES)


def test_vector_non_payer_panels_do_not_need_a_price_file(vendor):
    """A name with no dividend on record is never looked up in the price cache."""
    symbols = [f"N{k}" for k in range(4)]
    for k, sym in enumerate(symbols):
        vendor.add(sym, eps_ttm=2.0 + k)
    with_files = vendor.panels(symbols)
    for sym in symbols:
        (vendor.root / "prices" / f"{sym}.parquet").unlink()
    without = vendor.panels(symbols)
    for key in with_files:
        np.testing.assert_array_equal(with_files[key], without[key])


def test_vector_split_basis_still_reconciles(vendor, frames):
    """A 2:1 split inside the dividend history. The cache is split-restated throughout
    (closes, adjDividend, EPS, shares); only the as-PAID `dividend` field is on the old
    basis before the split and must not be read."""
    split = pd.Timestamp("2024-05-20")
    vendor.add("SPLIT", rows=_quarterly(), paid_ratio=lambda ex: 2.0 if ex < split else 1.0)
    vendor.add("PLAIN", rows=_quarterly())
    vendor.panels(["SPLIT", "PLAIN"])
    for column in ("pe_ratio", "pb_ratio", "dividend_yield"):
        np.testing.assert_allclose(_col(frames, "SPLIT", column), _col(frames, "PLAIN", column),
                                   rtol=REL)
    np.testing.assert_allclose(_col(frames, "SPLIT", "pe_ratio"), 20.0, rtol=REL)


def test_vector_special_dividend_on_a_regular_ex_date(vendor, frames):
    """A 20.00 special paid with the regular 1.00 inside the window: the as-traded price
    falls from 121 to 100 that day, the cached close does not."""
    ex = pd.Timestamp("2024-05-15")
    raw = pd.Series(np.where(BARS < ex, 121.0, 100.0), index=BARS)
    rows = sorted(_quarterly() + [(ex, 20.0, "Special")], key=lambda r: r[0])
    vendor.add("SPECIAL", raw=raw, rows=rows)
    vendor.panels(["SPECIAL"])
    expected = raw.reindex(REBAL).to_numpy()
    np.testing.assert_allclose(_col(frames, "SPECIAL", "pe_ratio"), expected / EPS_TTM, rtol=REL)
    after = REBAL > ex  # the trailing year now holds the special
    np.testing.assert_allclose(_col(frames, "SPECIAL", "dividend_yield")[after], 24.0 / 100.0,
                               rtol=REL)
    assert (_col(frames, "SPECIAL", "dividend_yield")[~after] == pytest.approx(4.0 / 121.0))


def test_vector_equal_special_on_the_same_ex_date_is_not_collapsed(vendor, frames):
    """Regular 1.00 and special 1.00 on every ex-date (two records, different frequency
    labels). The vendor's close is adjusted for 2.00; the level must be too."""
    rows = [r for ex in EX_DATES for r in ((ex, 1.0, "Quarterly"), (ex, 1.0, "Special"))]
    vendor.add("TWICE", rows=rows)
    vendor.panels(["TWICE"])
    np.testing.assert_allclose(_col(frames, "TWICE", "pe_ratio"), 20.0, rtol=REL)


def test_vector_payer_no_longer_outranks_its_as_traded_twin(vendor):
    """Same as-traded price, EPS and book as non-payer N4 (PE 20). On the cached close the
    payer's PE was 17.6: cheaper than N3 (PE 18) and scored above it."""
    symbols = [*_book(vendor), "PAYER"]
    vendor.add("PAYER", rows=_quarterly(1.25), eps_ttm=100.0 / 20.0)
    assert vendor.close["PAYER"][WINDOW[-1]] / 5.0 < 18.0
    value = _value(vendor.panels(symbols))
    assert value[5] < value[-1] < value[3]  # between N5 (PE 22) and N3 (PE 18), like N4


def test_vector_high_yield_name_gains_no_income_rank_from_the_adjustment(vendor, frames):
    """Two payers with the same as-traded yield in the window; RAISER's later dividends are
    larger, so its cached close is lower and its cached-close yield higher."""
    symbols = _book(vendor)
    for k, amount in enumerate((0.5, 0.75, 1.0, 1.25, 1.5)):
        vendor.add(f"P{k}", rows=_quarterly(amount))
        symbols.append(f"P{k}")
    vendor.add("RAISER", rows=[(ex, 3.0 if ex > WINDOW[-1] else 1.0, "Quarterly") for ex in EX_DATES])
    symbols.append("RAISER")
    income = vendor.panels(symbols)["income_scores_daily"][-1]
    cached_yield = 4.0 / vendor.prices(["P2", "RAISER"], WINDOW[-1:])[0]
    assert cached_yield[1] > 1.1 * cached_yield[0]  # the old input would have ranked it higher
    assert income[symbols.index("RAISER")] == income[symbols.index("P2")]
    assert income[symbols.index("P3")] > income[symbols.index("P2")] > income[symbols.index("P1")]


# ── containment: a payer whose dividend basis cannot be grounded ────────────────


def test_vector_ungrounded_payer_has_no_ratio_no_cap_and_no_yield(vendor, frames):
    """Records without the vendor's yield field, still paying: nothing says how far the
    cached close sits below the as-traded one. No guess is made."""
    symbols = [*_book(vendor), "BLIND", "BLANK"]
    vendor.add("BLIND", rows=_quarterly(), with_yield=False)
    vendor.add("BLANK", eps_ttm=0.0, book_per_share=0.0)  # non-payer with neither ratio
    panels = vendor.panels(symbols)
    assert np.isnan(_col(frames, "BLIND", "pe_ratio")).all()
    assert np.isnan(_col(frames, "BLIND", "pb_ratio")).all()
    assert (_col(frames, "BLIND", "dividend_yield") == 0.0).all()
    assert np.isnan(panels["market_caps_daily"][:, -2]).all()
    value = _value(panels)
    # scored exactly like any name with neither ratio, below every name that has one
    assert value[-2] == value[-1]
    assert value[-2] < value[:10].max()
    assert (panels["income_scores_daily"][:, -2] == 0.0).all()
    assert not panels["yield_trap_mask_daily"][:, -2].any()


def test_vector_ungrounded_payer_cannot_score_as_cheap_as_its_cached_close(vendor):
    """The cheapest name in the book on its cached close; ungrounded, it must not win."""
    symbols = [*_book(vendor), "BLIND"]
    vendor.add("BLIND", rows=_quarterly(), with_yield=False, eps_ttm=100.0 / 8.0)
    value = _value(vendor.panels(symbols))
    assert value[-1] < value[0]  # N0 (PE 12) is the cheapest grounded name


def test_vector_ungrounded_loss_maker_keeps_the_negative_eps_penalty(vendor):
    symbols = [*_book(vendor), "BLINDLOSS", "BLIND"]
    vendor.add("BLINDLOSS", rows=_quarterly(), with_yield=False, eps_ttm=-5.0)
    vendor.add("BLIND", rows=_quarterly(), with_yield=False)
    panels = vendor.panels(symbols)
    assert (panels["value_penalty_daily"][:, -2] == _NEG_EPS_PENALTY).all()
    assert (panels["value_penalty_daily"][:, -1] == 0.0).all()
    assert _value(panels)[-2] < _value(panels)[-1]


def test_vector_ungrounded_payer_above_the_trap_line_stays_flagged(vendor):
    """Its cached-close yield is an upper bound of the true one: at or above the trap
    threshold the name may be a trap, and losing its yield must not clear the flag."""
    big = 100.0 * _TRAP / 4.0 * 1.5  # as-traded yield 1.5x the trap line
    symbols = [*_book(vendor), "BLINDTRAP", "TRAP"]
    vendor.add("BLINDTRAP", rows=_quarterly(big), with_yield=False)
    vendor.add("TRAP", rows=_quarterly(big))
    traps = vendor.panels(symbols)["yield_trap_mask_daily"]
    assert traps[:, -2].all() and traps[:, -1].all()
    assert not traps[:, :10].any()


def test_vector_disagreeing_anchors_are_ungrounded_not_averaged(vendor, frames):
    """Yield fields that imply three different as-traded prices: no consensus, no level."""
    vendor.add("NOISY", rows=_quarterly())
    path = vendor.root / "statements" / "dividends" / "NOISY.json"
    recs = json.loads(path.read_text())
    for k, rec in enumerate(recs):
        rec["yield"] *= 1.0 + 0.07 * (k % 5)
    path.write_text(json.dumps(recs))
    panels = vendor.panels(["NOISY"])
    assert np.isnan(_col(frames, "NOISY", "pe_ratio")).all()
    assert np.isnan(panels["market_caps_daily"]).all()


def test_vector_stopped_payer_is_grounded_from_the_end(vendor, frames):
    """No yield field, but the last dividend is years before the last bar: from there on the
    cached close is the as-traded close, and earlier steps follow from the dividends."""
    vendor.add("STOPPED", rows=_quarterly(until="2024-05-31"), with_yield=False)
    vendor.panels(["STOPPED"])
    assert vendor.close["STOPPED"][REBAL[0]] == pytest.approx(99.0)
    np.testing.assert_allclose(_col(frames, "STOPPED", "pe_ratio"), 20.0, rtol=REL)
    np.testing.assert_allclose(_col(frames, "STOPPED", "dividend_yield"), 0.04, rtol=REL)


def test_vector_foreign_payer_stays_masked_by_the_unit_contract(vendor, frames):
    """D01 interaction: a grounded price level does not unmask a foreign-currency ratio."""
    symbols = [*_book(vendor), "FPAYER"]
    vendor.add("FPAYER", rows=_quarterly(), currency="CNY")
    panels = vendor.panels(symbols)
    assert np.isnan(_col(frames, "FPAYER", "pe_ratio")).all()
    assert np.isnan(_col(frames, "FPAYER", "pb_ratio")).all()
    np.testing.assert_allclose(_col(frames, "FPAYER", "dividend_yield"), 0.04, rtol=REL)
    np.testing.assert_allclose(panels["market_caps_daily"][:, -1], 100.0 * SHARES, rtol=REL)


def test_vector_counts_level_bases_in_the_log(vendor, caplog):
    vendor.add("PAYER", rows=_quarterly())
    vendor.add("BLIND", rows=_quarterly(), with_yield=False)
    vendor.add("NONE")
    with caplog.at_level("INFO", logger="backtesting.pit_precompute"):
        vendor.panels(["PAYER", "BLIND", "NONE"])
    line = next(r.getMessage() for r in caplog.records if "PIT price levels" in r.getMessage())
    n = len(REBAL)
    assert f"'no_dividends': {n}" in line and f"'past_anchors': {n}" in line
    assert f"'ungrounded_dividend_basis': {n}" in line
    assert f"without a yield: {n}" in line


# ── returns and momentum inputs are not touched ─────────────────────────────────


def test_vector_never_writes_to_the_price_matrix(vendor):
    symbols = ["PAYER", "BLIND", "NONE"]
    vendor.add("PAYER", rows=_quarterly())
    vendor.add("BLIND", rows=_quarterly(), with_yield=False)
    vendor.add("NONE")
    prices = vendor.prices(symbols, WINDOW)
    before = prices.copy()
    pit.build_pit_factor_panels(symbols, WINDOW, prices, ["S"] * 3, ["I"] * 3, None, None, 5,
                                SCORING_PARAMS)
    np.testing.assert_array_equal(prices, before)


def test_cached_close_accessor_is_unchanged(vendor):
    """close_asof stays the total-return close: price features and returns read it."""
    vendor.add("PAYER", rows=_quarterly())
    cache = FundamentalsCache()
    assert cache.close_asof("PAYER", ASOF) == vendor.close["PAYER"][pd.Timestamp(ASOF)]
    level, basis = cache.level_close_asof("PAYER", ASOF)
    assert level == pytest.approx(100.0, rel=REL) and basis == 1
    assert level > cache.close_asof("PAYER", ASOF)


# ── prefix / vintage invariance ─────────────────────────────────────────────────


def test_vector_prefix_invariance_when_every_later_row_is_removed(vendor, frames):
    """Cut the dividend records AND the price bars at the last window date: an established
    payer's level is grounded by past anchors only, so nothing in the window moves."""
    vendor.add("PAYER", raw=_wavy(), rows=_quarterly(0.8))
    full = vendor.panels(["PAYER"])
    full_pe = _col(frames, "PAYER", "pe_ratio")
    frames.clear()
    cached = vendor.prices(["PAYER"], WINDOW)
    bars = BARS[BARS <= WINDOW[-1]]
    frame = pd.DataFrame({"close": vendor.close["PAYER"].reindex(bars).to_numpy(), "volume": 1e6},
                         index=bars.strftime("%Y-%m-%d"))
    frame.to_parquet(vendor.root / "prices" / "PAYER.parquet")
    path = vendor.root / "statements" / "dividends" / "PAYER.json"
    path.write_text(json.dumps([r for r in json.loads(path.read_text()) if r["date"] <= ASOF]))
    cut = pit.build_pit_factor_panels(["PAYER"], WINDOW, cached, ["S"], ["I"], None, None, 5,
                                      SCORING_PARAMS)
    np.testing.assert_array_equal(_col(frames, "PAYER", "pe_ratio"), full_pe)
    for key in full:
        np.testing.assert_array_equal(cut[key], full[key])


def test_vector_same_history_fetched_on_two_dates_gives_the_same_level(vendor, frames):
    """The cached close of 2024 differs between a fetch in 2024 and one in 2026 (later
    dividends re-base it). The level close does not."""
    vendor.add("EARLY", raw=_wavy(), rows=_quarterly(0.8), basis="2024-06-03",
               records_until="2024-06-03")
    vendor.add("LATE", raw=_wavy(), rows=_quarterly(0.8))
    vendor.panels(["EARLY", "LATE"])
    assert vendor.close["LATE"][WINDOW[0]] < 0.95 * vendor.close["EARLY"][WINDOW[0]]
    for column in ("pe_ratio", "pb_ratio", "dividend_yield"):
        np.testing.assert_allclose(_col(frames, "EARLY", column), _col(frames, "LATE", column),
                                   rtol=REL)


def test_vector_name_before_its_first_dividend_is_grounded_by_later_anchors(vendor, frames, caplog):
    """An initiator: no dividend on or before the window, yet its cached close already has
    the later ones taken out. Later rows are used only to divide that out."""
    rows = [(ex, 1.0, "Quarterly") for ex in EX_DATES if ex > WINDOW[-1]]
    vendor.add("INIT", rows=rows)
    with caplog.at_level("INFO", logger="backtesting.pit_precompute"):
        vendor.panels(["INIT"])
    assert vendor.close["INIT"][WINDOW[0]] < 91.0
    np.testing.assert_allclose(_col(frames, "INIT", "pe_ratio"), 20.0, rtol=REL)
    assert (_col(frames, "INIT", "dividend_yield") == 0.0).all()
    line = next(r.getMessage() for r in caplog.records if "PIT price levels" in r.getMessage())
    assert f"'later_anchors': {len(REBAL)}" in line


# ── scalar path (data.pit_fundamentals) ─────────────────────────────────────────


def test_scalar_ratios_use_the_level_of_the_cached_close(vendor):
    vendor.add("PAYER", rows=_quarterly())
    cached = float(vendor.close["PAYER"][pd.Timestamp(ASOF)])
    assert cached < 91.0
    out = fundamentals_asof("PAYER", ASOF, cached)
    assert out["pe"] == pytest.approx(20.0, rel=REL)
    assert out["pb"] == pytest.approx(2.0, rel=REL)
    assert out["market_cap"] == pytest.approx(100.0 * SHARES, rel=REL)
    assert dividend_yield_asof("PAYER", ASOF, cached) == pytest.approx(0.04, rel=REL)


def test_scalar_non_payer_is_bit_identical(vendor):
    vendor.add("NONE")
    out = fundamentals_asof("NONE", ASOF, 37.5)
    assert out["pe"] == 37.5 / EPS_TTM
    assert out["pb"] == 37.5 * SHARES / (BOOK_PER_SHARE * SHARES)
    assert out["market_cap"] == 37.5 * SHARES
    assert dividend_yield_asof("NONE", ASOF, 37.5) == 0.0


def test_scalar_ungrounded_payer_is_unavailable(vendor):
    vendor.add("BLIND", rows=_quarterly(), with_yield=False)
    cached = float(vendor.close["BLIND"][pd.Timestamp(ASOF)])
    out = fundamentals_asof("BLIND", ASOF, cached)
    assert np.isnan(out["pe"]) and np.isnan(out["pb"]) and np.isnan(out["market_cap"])
    assert out["ttm_eps"] == EPS_TTM  # the statement side is untouched
    assert dividend_yield_asof("BLIND", ASOF, cached) == 0.0


# ── snapshot fill (data.fundamental_features.add_valuation_ratios_asof) ─────────


def test_snapshot_fill_prices_a_cache_priced_row_on_the_level_close(vendor):
    vendor.add("PAYER", rows=_quarterly())
    df = pd.DataFrame({"symbol": ["PAYER"]})
    add_valuation_ratios_asof(df, ASOF, FundamentalsCache())
    assert df.loc[0, "pe_ratio"] == pytest.approx(20.0, rel=REL)
    assert df.loc[0, "pb_ratio"] == pytest.approx(2.0, rel=REL)
    assert df.loc[0, "dividend_yield"] == pytest.approx(0.04, rel=REL)
    assert df.loc[0, "market_cap"] == pytest.approx(100.0 * SHARES, rel=REL)


def test_snapshot_fill_preserves_reported_ratios_and_broker_prices(vendor):
    """Broker-sourced cells are never rewritten; a broker price is already as traded."""
    vendor.add("PAYER", rows=_quarterly())
    vendor.add("BLIND", rows=_quarterly(), with_yield=False)
    df = pd.DataFrame({
        "symbol": ["PAYER", "PAYER", "BLIND"],
        "current_price": [np.nan, 100.0, 100.0],
        "pe_ratio": [17.5, np.nan, np.nan],
        "pb_ratio": [2.25, np.nan, np.nan],
        "dividend_yield": [0.031, np.nan, np.nan],
        "market_cap": [9.9e9, np.nan, np.nan],
    })
    add_valuation_ratios_asof(df, ASOF, FundamentalsCache())
    assert tuple(df.loc[0, ["pe_ratio", "pb_ratio", "dividend_yield", "market_cap"]]) == (
        17.5, 2.25, 0.031, 9.9e9)
    for row in (1, 2):  # priced by the broker: no cached close involved, grounded or not
        assert df.loc[row, "pe_ratio"] == 100.0 / EPS_TTM
        assert df.loc[row, "dividend_yield"] == 4.0 / 100.0


def test_snapshot_fill_leaves_an_ungrounded_cache_priced_row_empty_and_counts_it(vendor):
    vendor.add("PAYER", rows=_quarterly())
    vendor.add("BLIND", rows=_quarterly(), with_yield=False)
    vendor.add("NONE")
    df = pd.DataFrame({"symbol": ["PAYER", "BLIND", "NONE", "NOSUCH"]})
    report: dict = {}
    add_valuation_ratios_asof(df, ASOF, FundamentalsCache(), unit_report=report)
    assert df.loc[1, ["pe_ratio", "pb_ratio", "dividend_yield", "market_cap"]].isna().all()
    assert df.loc[2, "pe_ratio"] == 100.0 / EPS_TTM and df.loc[2, "dividend_yield"] == 0.0
    assert report["price_level"] == {
        "no_dividends": 1, "past_anchors": 1, "later_anchors": 0, "end_anchor": 0,
        "ungrounded_dividend_basis": 1,
    }


# ── live path ───────────────────────────────────────────────────────────────────


def test_live_feature_path_never_asks_for_a_price_level(vendor, monkeypatch):
    """Live scoring takes PE/PB/yield from the broker; its feature builder must not touch
    the level series or the cached closes."""
    vendor.add("PAYER", rows=_quarterly())

    def boom(*_a, **_k):
        raise AssertionError("live feature path read a price level")

    monkeypatch.setattr(FundamentalsCache, "level", boom, raising=False)
    monkeypatch.setattr(FundamentalsCache, "_load_closes", staticmethod(boom))
    df = pd.DataFrame({"symbol": ["PAYER"]})
    add_fundamental_features(df, ASOF, FundamentalsCache())
    assert np.isfinite(df.loc[0, "roe_ttm"])


def test_live_etl_does_not_import_the_price_level_contract():
    import inspect

    from data import fundamentals

    source = inspect.getsource(fundamentals)
    assert "price_levels" not in source
    assert "level_close_asof" not in source and "add_valuation_ratios_asof" not in source
