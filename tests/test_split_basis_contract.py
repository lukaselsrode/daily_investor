"""D15 — share counts, EPS and dividends must be on the split basis of the cached price.

The cached close is adjusted for every split. Some old statements keep the share count and EPS
as filed, and some dividend rows keep the amount as paid, so PE, PB, market cap or the yield are
off by the whole split factor. Driven through the REAL vector, scalar and snapshot-fill paths
with the synthetic vendor of test_price_level_contract (flat level price 100).
"""

import json

import numpy as np
import pandas as pd
import pytest

from backtesting import pit_precompute as pit
from data.fundamental_features import FundamentalsCache, add_valuation_ratios_asof
from data.pit_fundamentals import dividend_yield_asof, fundamentals_asof
from data.split_basis import never_split, recorded_splits
from tests import test_price_level_contract as levels
from tests.test_price_level_contract import (
    ASOF,
    BARS,
    BOOK_PER_SHARE,
    EPS_TTM,
    EX_DATES,
    SHARES,
    WINDOW,
    _col,
    _quarterly,
)

vendor, frames = levels.vendor, levels.frames  # shared fixtures

SPLIT = pd.Timestamp("2025-09-02")
JUMP_AT = pd.Timestamp("2025-03-31")  # first restated quarter: later than every window cell
REL = 1e-3
PE, PB, DY = 100.0 / EPS_TTM, 100.0 / BOOK_PER_SHARE, 0.04


def _edit(vendor, symbol, kind, change):
    path = vendor.root / f"statements/{kind}/{symbol}.json"
    rows = json.loads(path.read_text())
    for row in rows:
        change(row, pd.Timestamp(row["date"]))
    path.write_text(json.dumps(rows))


def _company(vendor, symbol, *, k=None, as_filed=None, until=JUMP_AT, since=None, payer=True,
             paid=1.0, equity=1.0, raw=None, eps_ttm=EPS_TTM):
    """k: plain split after SPLIT, on record (raw / adjusted dividend). as_filed: quarters in
    [since, until) show SHARES / as_filed shares and EPS x as_filed. paid: cash dividends per share
    the cash-flow statement shows, a number or a function of the period end."""
    vendor.add(symbol, rows=_quarterly() if payer else (), raw=raw, eps_ttm=eps_ttm,
               paid_ratio=lambda ex: k if k and ex < SPLIT else 1.0)

    def old(end):
        return as_filed and end < until and (since is None or end >= since)

    def income(row, end):
        f = as_filed if old(end) else 1.0
        row["epsDiluted"] *= f
        row["weightedAverageShsOutDil"] = row["weightedAverageShsOut"] = SHARES / f

    def cash(row, end):
        row["commonDividendsPaid"] = -SHARES * (paid(end) if callable(paid) else paid)

    def balance(row, end):
        row["totalStockholdersEquity"] *= equity if old(end) else 1.0

    _edit(vendor, symbol, "income-statement", income)
    _edit(vendor, symbol, "cash-flow-statement", cash)
    _edit(vendor, symbol, "balance-sheet-statement", balance)


def _ratios(frames, symbol):
    return tuple(_col(frames, symbol, c) for c in ("pe_ratio", "pb_ratio", "dividend_yield"))


def _right(vendor, frames, symbol, *, dates=WINDOW):
    panels = vendor.panels([symbol], dates)
    pe, pb, dy = _ratios(frames, symbol)
    assert pe == pytest.approx(PE, rel=REL)
    assert pb == pytest.approx(PB, rel=REL)
    assert dy == pytest.approx(DY, rel=REL)
    assert panels["market_caps_daily"][::5, 0] == pytest.approx(100.0 * SHARES, rel=REL)


def _hidden(vendor, frames, symbol, *, dates=WINDOW):
    panels = vendor.panels([symbol], dates)
    pe, pb, _ = _ratios(frames, symbol)
    assert np.isnan(pe).all() and np.isnan(pb).all()
    assert np.isnan(panels["market_caps_daily"][::5, 0]).all()


# ── valuation levels: repaired ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("k", [1.5, 2.0, 0.1])
def test_statements_as_filed_before_a_recorded_split_are_repaired(vendor, frames, k):
    _company(vendor, "OLD", k=k, as_filed=k)
    _right(vendor, frames, "OLD")


def test_two_recorded_splits_restated_together(vendor, frames):
    _company(vendor, "TWICE", k=1.5, as_filed=2.25)
    first = pd.Timestamp("2025-04-15")

    def row(r, ex):
        r["dividend"] *= 1.5 if ex < first else 1.0

    _edit(vendor, "TWICE", "dividends", row)
    _right(vendor, frames, "TWICE")


def test_scalar_and_snapshot_paths_agree(vendor):
    _company(vendor, "OLD", k=1.5, as_filed=1.5)
    out = fundamentals_asof("OLD", ASOF, float(vendor.close["OLD"][ASOF]))
    assert (out["pe"], out["pb"], out["market_cap"]) == pytest.approx((PE, PB, 1e4), rel=REL)
    assert out["split_basis"] == "split_repaired"
    df, report = pd.DataFrame({"symbol": ["OLD"]}), {}
    add_valuation_ratios_asof(df, ASOF, FundamentalsCache("research"), unit_report=report)
    assert df.loc[0, ["pe_ratio", "pb_ratio"]].tolist() == pytest.approx([PE, PB], rel=REL)
    assert report["split_basis"]["split_repaired"] == 1


def test_a_price_as_traded_goes_with_the_figures_as_filed(vendor):
    """A broker quote of that day is not split-adjusted: 150 against EPS 7.5 is already right."""
    _company(vendor, "OLD", k=1.5, as_filed=1.5)
    df = pd.DataFrame({"symbol": ["OLD"], "current_price": [150.0]})
    add_valuation_ratios_asof(df, ASOF, FundamentalsCache("research"))
    assert df.loc[0, "pe_ratio"] == pytest.approx(PE, rel=REL)


def test_quarters_on_two_bases_inside_one_trailing_year(vendor, frames):
    """Two unrestated quarters in the middle: each quarter's EPS is put right on its own."""
    _company(vendor, "MIX", k=0.1, as_filed=0.1, since=pd.Timestamp("2023-09-30"),
             until=pd.Timestamp("2024-01-31"))
    _right(vendor, frames, "MIX")


# ── valuation levels: contained ─────────────────────────────────────────────────────────


def test_a_non_payer_whose_count_falls_to_one_tenth_is_hidden(vendor, frames):
    _company(vendor, "QUIET", payer=False, as_filed=0.1)
    _hidden(vendor, frames, "QUIET")


def test_a_jump_against_the_recorded_split_is_hidden(vendor, frames):
    _company(vendor, "AGAINST", k=3.0, as_filed=1 / 3)
    _hidden(vendor, frames, "AGAINST")


def test_an_inverse_jump_hides_both_sides(vendor, frames):
    """The count rises twelvefold where the record says one for twelve."""
    _company(vendor, "TURN", k=1 / 12, as_filed=12.0, until=pd.Timestamp("2023-03-31"))
    _hidden(vendor, frames, "TURN")


def test_a_broken_count_between_two_equal_ones_is_hidden(vendor, frames):
    _company(vendor, "SPIKE", payer=False, as_filed=1 / 500, since=pd.Timestamp("2024-03-31"),
             until=pd.Timestamp("2024-04-30"))
    _hidden(vendor, frames, "SPIKE")


def test_a_recorded_split_and_a_jump_across_missing_quarters_is_hidden(vendor, frames):
    _company(vendor, "HOLE", k=1 / 6, as_filed=0.27, equity=2.7, until=pd.Timestamp("2025-06-30"))
    for kind in ("income-statement", "balance-sheet-statement", "cash-flow-statement"):
        path = vendor.root / f"statements/{kind}/HOLE.json"
        rows = [r for r in json.loads(path.read_text())
                if r["date"] not in ("2024-12-31", "2025-03-31")]
        path.write_text(json.dumps(rows))
    _hidden(vendor, frames, "HOLE")


def test_a_hidden_loss_maker_keeps_its_loss_marker(vendor, frames):
    _company(vendor, "LOSS", payer=False, as_filed=0.1, eps_ttm=-EPS_TTM)
    vendor.panels(["LOSS"])
    assert (_ratios(frames, "LOSS")[0] < 0).all()


# ── dividend yield ──────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("k", [3.0, 0.1])
def test_dividend_rows_that_missed_the_split_are_repaired(vendor, frames, k):
    """adjDividend = amount as paid up to mid-2024, adjusted afterwards: the statements'
    cash per share shows the gap, and the later rows carry the right factor."""
    missed = pd.Timestamp("2024-08-01")
    _company(vendor, "MISS", k=k)

    def row(r, ex):
        if ex < missed:
            r["adjDividend"] = r["dividend"]

    _edit(vendor, "MISS", "dividends", row)
    vendor.panels(["MISS"])
    fix = FundamentalsCache("research").dividend_correction("MISS")
    ex, amount = FundamentalsCache("research").dividends("MISS")
    assert amount * fix == pytest.approx(np.ones(len(ex)), rel=1e-6)
    px = _ratios(frames, "MISS")[0] * EPS_TTM
    assert _ratios(frames, "MISS")[2] * px == pytest.approx(4.0, rel=REL)
    close = float(vendor.close["MISS"][ASOF])
    scalar = dividend_yield_asof("MISS", ASOF, close)
    df = pd.DataFrame({"symbol": ["MISS"]})
    add_valuation_ratios_asof(df, ASOF, FundamentalsCache("research"))
    assert df.loc[0, "dividend_yield"] == pytest.approx(scalar, rel=1e-9)
    assert FundamentalsCache().dividend_correction("MISS") is None  # live never corrects


def test_an_inverted_dividend_record_gives_no_yield(vendor, frames):
    """Every row before the event is off by the split and none shows the right factor."""
    _company(vendor, "INV", k=8.0, paid=lambda end: 8.0 if end < SPLIT else 1.0)
    vendor.panels(["INV"])
    pe, _, dy = _ratios(frames, "INV")
    assert np.isnan(dy).all()
    assert pe == pytest.approx(PE, rel=REL)


# ── guards: each test fails when its condition is removed ───────────────────────────────


def _as_served(vendor, frames, symbol, factor=1.0):
    """PE and market cap exist and are the vendor's figures; old counts were divided by `factor`."""
    panels = vendor.panels([symbol])
    assert _ratios(frames, symbol)[0] == pytest.approx(PE / factor, rel=REL)
    assert panels["market_caps_daily"][::5, 0] == pytest.approx(1e4 / factor, rel=REL)


def _basic_count_steady(vendor, symbol):
    _edit(vendor, symbol, "income-statement",
          lambda row, end: row.update(weightedAverageShsOut=SHARES))


def _old_split(vendor, symbol, ratio, before):
    """A further plain split on record, older than every statement quarter in use."""
    def row(r, ex):
        r["dividend"] *= ratio if ex < before else 1.0

    _edit(vendor, symbol, "dividends", row)


def test_a_repair_uses_the_recorded_ratio_not_the_measured_jump(vendor, frames):
    _company(vendor, "NEAR", k=2.0, as_filed=2.1)
    panels = vendor.panels(["NEAR"])
    assert panels["market_caps_daily"][::5, 0] == pytest.approx(1e4 * 2.0 / 2.1, rel=REL)


def test_a_recorded_split_the_price_shows_is_not_repaired(vendor, frames):
    """The cached close halves that day: it was never adjusted, so the old count fits it."""
    raw = pd.Series(np.where(BARS < SPLIT, 100.0, 50.0), index=BARS)
    _company(vendor, "SHOWN2", k=2.0, as_filed=2.0, raw=raw)
    _as_served(vendor, frames, "SHOWN2", 2.0)


def test_a_jump_with_moving_equity_is_an_issue_not_the_recorded_split(vendor, frames):
    _company(vendor, "RAISED", k=2.0, as_filed=2.0, equity=0.5)
    _as_served(vendor, frames, "RAISED", 2.0)


def test_a_count_too_small_for_one_quarter_is_hidden(vendor, frames):
    _company(vendor, "DIP", payer=False, as_filed=500.0, since=pd.Timestamp("2024-03-31"),
             until=pd.Timestamp("2024-04-30"))
    _hidden(vendor, frames, "DIP")


def test_a_split_before_the_older_quarter_explains_nothing(vendor, frames):
    _company(vendor, "PAST", as_filed=2.0)
    _old_split(vendor, "PAST", 2.0, pd.Timestamp("2022-01-31"))
    _as_served(vendor, frames, "PAST", 2.0)


def test_a_product_may_not_borrow_a_split_from_before_the_older_quarter(vendor, frames):
    """An old 2:1 and a recent 1:20 multiply to the 1:10 the count shows. Only the recent one
    can lie inside the jump and it does not fit: hidden, never repaired tenfold."""
    _company(vendor, "BORROW", k=0.05, as_filed=0.1)
    _old_split(vendor, "BORROW", 2.0, pd.Timestamp("2022-01-31"))
    _hidden(vendor, frames, "BORROW")


QUARTER = {"since": pd.Timestamp("2024-03-31"), "until": pd.Timestamp("2024-04-30")}


@pytest.mark.parametrize("case", [
    {"as_filed": 0.1},  # a drop
    {"as_filed": 6.0, **QUARTER},  # one quarter without the units
    {"as_filed": 1 / 6, **QUARTER},  # one quarter with them
    {"as_filed": 1 / 3, "k": 3.0},  # against a recorded split
], ids=["drop", "dip", "spike", "recorded"])
def test_a_move_of_the_diluted_count_alone_hides_nothing(vendor, frames, case):
    """Partnership units or convertibles counted in some quarters only."""
    _company(vendor, "UNITS2", payer="k" in case, **case)
    _basic_count_steady(vendor, "UNITS2")
    panels = vendor.panels(["UNITS2"])
    assert np.isfinite(_ratios(frames, "UNITS2")[0]).all()
    assert panels["market_caps_daily"][::5, 0] == pytest.approx(1e4 / case["as_filed"], rel=REL)


def test_a_basic_count_that_does_not_come_back_is_no_spike(vendor, frames):
    """Both counts rise after the quarter; before it only the diluted one was high."""
    _company(vendor, "UPC", payer=False, as_filed=6.0, **QUARTER)

    def income(row, end):
        row["weightedAverageShsOut"] = SHARES / 6.0 if end < QUARTER["until"] else SHARES

    _edit(vendor, "UPC", "income-statement", income)
    vendor.panels(["UPC"])
    assert np.isfinite(_ratios(frames, "UPC")[0]).all()


@pytest.mark.parametrize("split_evenly", [True, False])
def test_a_yearly_payer_with_half_year_cash_keeps_its_yield(vendor, frames, split_evenly):
    """One dividend of 4 a year; the vendor spreads the half-year's cash over two quarters, so
    the paying quarter shows half of it before AND after the 2:1 split. Only one payment
    follows the split: too few quarters to see that the gap is always there."""
    _company(vendor, "YEARLY", k=2.0)
    months = (3, 6) if split_evenly else (6,)

    def row(r, ex):
        r.update(dividend=4 * r["dividend"], adjDividend=4.0, frequency="Annual")

    path = vendor.root / "statements/dividends/YEARLY.json"
    _edit(vendor, "YEARLY", "dividends", row)
    rows = json.loads(path.read_text())
    path.write_text(json.dumps([{**r, "yield": 4.0} for r in rows if r["date"][5:7] == "05"]))
    _edit(vendor, "YEARLY", "cash-flow-statement", lambda r, end: r.update(
        commonDividendsPaid=-SHARES * (4.0 / len(months) if end.month in months else 0.0)))
    vendor.panels(["YEARLY"])
    assert FundamentalsCache("research").dividend_correction("YEARLY") is None
    assert np.isfinite(_ratios(frames, "YEARLY")[2]).all()


# ── dividend rows older than a split and its exact inverse (D21) ────────────────────────

MISSED = pd.Timestamp("2024-08-01")


def _never_adjusted(vendor, symbol, k, *, as_filed=None, adjusted=1.0):
    """A split of k after SPLIT. Rows before MISSED are served as paid (F = 1), the later ones
    adjusted (F = k): on record, the split is undone and made again. No cash dividends on file."""
    _company(vendor, symbol, k=k, as_filed=as_filed)
    _edit(vendor, symbol, "cash-flow-statement", lambda r, end: r.update(commonDividendsPaid=None))

    def row(r, ex):
        if ex < MISSED:
            r["dividend"] = r["adjDividend"] = adjusted * r["dividend"]

    _edit(vendor, symbol, "dividends", row)


def _yield(vendor, frames, symbol, **arms):
    frames.clear()
    pit.build_pit_factor_panels([symbol], WINDOW, vendor.prices([symbol], WINDOW), ["S"], ["I"],
                                None, None, 5, levels.SCORING_PARAMS, **arms)
    return _ratios(frames, symbol)[2]


@pytest.mark.parametrize("k, as_filed", [(3.0, 3.0), (10.0, None)], ids=["statements", "amounts"])
def test_dividends_older_than_a_split_and_its_inverse_give_no_yield(vendor, frames, k, as_filed):
    """Confirmed by a statement repair of that ratio, or, for a large one, by the amounts."""
    _never_adjusted(vendor, "OLDDIV", k, as_filed=as_filed)
    assert np.isnan(_yield(vendor, frames, "OLDDIV")).all()
    assert np.isfinite(_ratios(frames, "OLDDIV")[0]).all()  # only the yield is withheld
    assert dividend_yield_asof("OLDDIV", ASOF, float(vendor.close["OLDDIV"][ASOF])) == 0.0
    df = pd.DataFrame({"symbol": ["OLDDIV"]})
    add_valuation_ratios_asof(df, ASOF, FundamentalsCache("research"))
    assert np.isnan(df.loc[0, "dividend_yield"])
    fix = FundamentalsCache("research").dividend_correction("OLDDIV")
    np.testing.assert_array_equal(np.isnan(fix), EX_DATES < MISSED)
    assert FundamentalsCache().dividend_correction("OLDDIV") is None  # live never corrects


def test_the_before_arm_serves_the_old_dividends(vendor, frames):
    _never_adjusted(vendor, "OLDDIV", 10.0)
    assert np.isfinite(_yield(vendor, frames, "OLDDIV", never_adjusted_dividends=False)).all()


def test_a_small_split_that_nothing_confirms_is_left(vendor, frames):
    """A dividend can halve by itself: below 4:1 the amounts alone prove nothing."""
    _never_adjusted(vendor, "SMALL", 3.0)
    assert np.isfinite(_yield(vendor, frames, "SMALL")).all()


def test_a_true_split_and_its_later_inverse_are_left(vendor, frames):
    """1:10 and later 10:1, every row adjusted: the amounts run through without a gap."""
    _never_adjusted(vendor, "TRUE", 10.0, adjusted=0.1)
    assert np.isfinite(_yield(vendor, frames, "TRUE")).all()
    assert FundamentalsCache("research").dividend_correction("TRUE") is None


def test_two_ordinary_splits_in_a_row_are_left(vendor):
    """2:1 and then 3:1: the oldest rows carry both, unlike the rows after the second."""
    _company(vendor, "CHAIN", k=3.0, as_filed=3.0)
    _old_split(vendor, "CHAIN", 2.0, pd.Timestamp("2022-01-31"))
    assert FundamentalsCache("research").dividend_correction("CHAIN") is None


def test_still_older_rows_that_carry_the_split_are_kept(vendor):
    _never_adjusted(vendor, "PARTLY", 10.0)
    adjusted = pd.Timestamp("2022-01-31")

    def row(r, ex):
        if ex < adjusted:
            r["adjDividend"] = r["dividend"] / 10.0

    _edit(vendor, "PARTLY", "dividends", row)
    fix = FundamentalsCache("research").dividend_correction("PARTLY")
    np.testing.assert_array_equal(np.isnan(fix), (EX_DATES >= adjusted) & (EX_DATES < MISSED))


def test_amounts_that_come_back_after_the_split_are_left(vendor):
    """Rows before and after agree and only those between differ: they are the odd ones."""
    _never_adjusted(vendor, "MIDDLE", 10.0)

    def row(r, ex):
        if ex >= SPLIT:
            r["dividend"] = r["adjDividend"] = 10.0

    _edit(vendor, "MIDDLE", "dividends", row)
    assert FundamentalsCache("research").dividend_correction("MIDDLE") is None


def test_a_statement_repair_of_another_split_confirms_nothing(vendor):
    """One odd row in 2020 looks like a 3:1 and its inverse; the repaired 3:1 came in 2025."""
    _company(vendor, "ODD", k=3.0, as_filed=3.0)

    def row(r, ex):
        if ex == pd.Timestamp("2020-05-15"):
            r["dividend"] *= 3.0

    _edit(vendor, "ODD", "dividends", row)
    assert FundamentalsCache("research").dividend_correction("ODD") is None


def test_older_rows_that_carry_the_split_survive_a_real_cut(vendor, frames):
    """A later 1:10 is in every row but one, and the dividend is cut to a tenth just there.
    The odd row lacks the split; the older ones carry it and keep their yield."""
    _company(vendor, "CUT", k=0.1)
    _edit(vendor, "CUT", "cash-flow-statement", lambda r, end: r.update(commonDividendsPaid=None))

    def row(r, ex):
        if ex >= MISSED:
            r["dividend"], r["adjDividend"] = 0.1 * r["dividend"], 0.1 * r["adjDividend"]
        if ex == EX_DATES[EX_DATES >= MISSED][0]:
            r["dividend"] = r["adjDividend"]

    _edit(vendor, "CUT", "dividends", row)
    assert FundamentalsCache("research").dividend_correction("CUT") is None
    assert np.isfinite(_yield(vendor, frames, "CUT")).all()


def _stretches(before, between, after, *, split=10.0, carried=1.0, repaired=None):
    """never_split on bare rows: amounts before, between and after; F = carried, split, 1."""
    factor = np.array([carried] * len(before) + [split] * len(between) + [1.0] * len(after))
    ex = np.datetime64("2015-01-01") + np.timedelta64(90, "D") * np.arange(len(factor))
    amount = np.array([*before, *between, *after])
    return never_split(factor, amount, recorded_splits(ex, factor), ex, repaired or {})


@pytest.mark.parametrize("split, withheld", [(3.0, False), (4.0, True)])
def test_amounts_confirm_from_four_to_one(split, withheld):
    assert bool(_stretches([split] * 4, [1.0] * 4, [1.0] * 4, split=split)) is withheld


@pytest.mark.parametrize("share, withheld", [(0.4, False), (0.6, True)])
def test_the_gap_must_exceed_half_the_split(share, withheld):
    assert bool(_stretches([10.0**share] * 4, [1.0] * 4, [1.0] * 4)) is withheld


@pytest.mark.parametrize("share, withheld", [(0.4, True), (0.6, False)])
def test_the_amounts_may_come_back_by_less_than_half(share, withheld):
    assert bool(_stretches([10.0] * 4, [1.0] * 4, [10.0**share] * 4)) is withheld


def test_only_the_nearest_rows_are_compared():
    """A higher dividend years before or after is not a gap at the split."""
    assert not _stretches([10.0] * 12 + [1.0] * 4, [1.0] * 4, [1.0] * 4)
    assert _stretches([10.0] * 4, [1.0] * 4, [1.0] * 4 + [10.0] * 12)


@pytest.mark.filterwarnings("error")  # the median of no rows would be a NaN, not an answer
def test_amounts_need_a_row_after_the_split():
    assert not _stretches([10.0] * 4, [1.0] * 4, [])


def test_rows_on_another_factor_than_the_rows_after_are_left():
    """F = 2, 10, 1: not a split and its inverse, so the older rows are on a third basis."""
    assert not _stretches([10.0] * 4, [1.0] * 4, [1.0] * 4, carried=2.0)


@pytest.mark.parametrize("ratio, withheld", [(2.0, True), (1.5, False)])
def test_a_statement_repair_must_have_the_size_of_the_split(ratio, withheld):
    repaired = {ratio: np.datetime64("2016-06-30")}
    found = _stretches([1.0] * 4, [1.0] * 4, [1.0] * 4, split=2.0, repaired=repaired)
    assert bool(found) is withheld


# ── what must not change (these hold on the prior tree too) ─────────────────────────────


def test_restated_statements_are_left_alone(vendor, frames):
    _company(vendor, "CLEAN", k=2.0)
    _right(vendor, frames, "CLEAN")


def test_a_gap_that_is_the_same_before_and_after_is_not_a_split(vendor, frames):
    """Partnership units, preferred dividends: cash per share is twice the dividend, always."""
    _company(vendor, "UNITS", k=2.0, paid=2.0)
    _right(vendor, frames, "UNITS")


def test_evidence_that_wanders_settles_nothing(vendor, frames):
    _company(vendor, "PREF", k=1.5, paid=lambda end: {3: 1.0, 6: 1.5, 9: 2.6, 12: 3.4}[end.month])
    _right(vendor, frames, "PREF")


def test_a_share_issue_without_a_recorded_split_is_left_alone(vendor, frames):
    _company(vendor, "ISSUE", as_filed=2.0, equity=0.5)
    vendor.panels(["ISSUE"])
    assert _ratios(frames, "ISSUE")[0] == pytest.approx(PE / 2.0, rel=REL)


def test_a_drop_the_price_shows_is_not_a_hidden_split(vendor, frames):
    """The cached close moves by the same factor: price and statements are on one basis."""
    day = pd.Timestamp("2025-02-03")
    raw = pd.Series(np.where(BARS < day, 10.0, 100.0), index=BARS)
    _company(vendor, "SHOWN", payer=False, as_filed=0.1, raw=raw)
    vendor.panels(["SHOWN"])
    assert np.isfinite(_ratios(frames, "SHOWN")[0]).all()


def test_before_arm_serves_the_vendors_figures(vendor, frames):
    _company(vendor, "OLD", k=1.5, as_filed=1.5)
    dates = WINDOW
    pit.build_pit_factor_panels(["OLD"], dates, vendor.prices(["OLD"], dates), ["S"], ["I"], None,
                                None, 5, levels.SCORING_PARAMS, split_basis=False)
    assert _ratios(frames, "OLD")[0] == pytest.approx(PE / 1.5, rel=REL)


def test_cells_are_counted_by_reason(vendor, caplog):
    _company(vendor, "OLD", k=1.5, as_filed=1.5)
    _company(vendor, "QUIET", payer=False, as_filed=0.1)
    with caplog.at_level("INFO", logger=pit.logger.name):
        vendor.panels(["OLD", "QUIET"])
    line = next(m for m in caplog.messages if "PIT split basis" in m)
    n = len(range(0, len(WINDOW), 5))
    assert f"'split_repaired': {n}" in line and f"'unrecorded_reverse_split': {n}" in line


def test_live_timeline_and_dividends_are_untouched(vendor):
    _company(vendor, "OLD", k=1.5, as_filed=1.5)
    live = FundamentalsCache()
    assert not [c for c in live.timeline("OLD") if c.startswith("_split")]
    assert live.dividend_correction("OLD") is None
    assert len(live.dividends("OLD")[0]) == len(EX_DATES)
