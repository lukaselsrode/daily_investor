"""D04 — a vendor placeholder filing date must not serve a statement before it was public.

The FMP statement cache stamps `filingDate` with the fiscal period end for periods it
has no filing record for (29.7% of rows to 2025-06-04, 86.9% of non-USD rows). The
research paths read that stamp as a publication date and served the statement on the day
after the period closed. `data.filing_availability` is the contract that replaces it on
every historical path; live scoring keeps the vendor stamp.

These tests drive the REAL vector (build_pit_factor_panels), scalar (fundamentals_asof)
and snapshot (add_valuation_ratios_asof, rescore_snapshots) paths from small synthetic
statement caches. Every quarter k carries shares 1000+k and EPS 1+k, so the market cap
names the newest visible period and the TTM EPS names the four quarters behind it.
Floors and limits are read from the contract module, never written as literals.
"""

import json
import logging

import numpy as np
import pandas as pd
import pytest

from backtesting.pit_precompute import build_pit_factor_panels
from data import fmp_client as fmp
from data import fundamental_features as ff
from data.fundamental_features import FundamentalsCache, add_valuation_ratios_asof
from data.pit_fundamentals import fundamentals_asof
from util import SCORING_PARAMS

PRICE = 40.0
DAY = pd.Timedelta(days=1)
ENDS = list(pd.date_range("2021-03-31", periods=12, freq="QE"))  # k = 0..11
HALF_ENDS = list(pd.date_range("2021-06-30", periods=8, freq="2QE"))
CREDIBLE_LAG = 30


def _contract():
    import data.filing_availability as fa

    return fa


def _row(k, end, filed, accepted=None, *, period=None, fiscal_year=None, currency="USD", fx=1.0):
    base = {
        "date": str(end.date()),
        "filingDate": None if filed is None else str(pd.Timestamp(filed).date()),
        "fiscalYear": fiscal_year or end.year,
        "period": period or f"Q{end.quarter}",
        "reportedCurrency": currency,
    }
    if accepted is not None:
        base["acceptedDate"] = accepted
    elif filed is not None:
        base["acceptedDate"] = f"{pd.Timestamp(filed).date()} 00:00:00"
    income = {**base, "netIncome": (100.0 + k) * fx, "revenue": 1000.0 * fx,
              "grossProfit": 400.0 * fx, "epsDiluted": (1.0 + k) * fx,
              "weightedAverageShsOutDil": 1000.0 + k}
    balance = {**base, "totalAssets": 8000.0 * fx, "totalStockholdersEquity": 2000.0 * fx,
               "totalDebt": 800.0 * fx}
    cash = {**base, "operatingCashFlow": 120.0 * fx, "freeCashFlow": 90.0 * fx,
            "commonDividendsPaid": -30.0 * fx}
    return income, balance, cash


def _write(root, symbol, rows):
    """`rows` = [(income, balance, cash)], oldest first; the cache stores newest first."""
    for kind, pick in (("income-statement", 0), ("balance-sheet-statement", 1),
                       ("cash-flow-statement", 2)):
        directory = root / "statements" / kind
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{symbol}.json").write_text(json.dumps([r[pick] for r in rows][::-1]))


def _credible(root, symbol, ends=ENDS, lag=CREDIBLE_LAG, **kw):
    _write(root, symbol, [_row(k, e, e + lag * DAY, **kw) for k, e in enumerate(ends)])


def _placeholder(root, symbol, ends=ENDS, **kw):
    """The vendor's signature: filingDate == period end, midnight acceptance."""
    _write(root, symbol, [_row(k, e, e, **kw) for k, e in enumerate(ends)])


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(fmp, "_STMT_DIR", str(tmp_path / "statements"))
    monkeypatch.setattr(fmp, "_META_DIR", str(tmp_path / "meta"))
    monkeypatch.setattr(fmp, "_PRICE_DIR", str(tmp_path / "prices"))
    _credible(tmp_path, "CTL")  # keeps every vector build non-empty; must never move
    return tmp_path


def _panels(symbols, dates):
    dates = pd.DatetimeIndex(dates)
    n = len(symbols)
    return build_pit_factor_panels(
        list(symbols), dates, np.full((len(dates), n), PRICE), ["S"] * n, ["I"] * n,
        None, None, 1, SCORING_PARAMS,
    )


def _period(market_cap):
    return None if not np.isfinite(market_cap) else round(market_cap / PRICE - 1000.0)


def _vector_periods(symbol, dates):
    """Newest income period (k) the simulator panel serves for `symbol` on each date."""
    caps = _panels(["CTL", symbol], dates)["market_caps_daily"]
    return [_period(v) for v in caps[:, 1]]


def _scalar_period(symbol, date):
    out = fundamentals_asof(symbol, str(pd.Timestamp(date).date()), PRICE)
    return None if out is None else _period(out["market_cap"])


def _fill_period(symbol, date):
    df = pd.DataFrame({"symbol": [symbol], "current_price": [PRICE]})
    add_valuation_ratios_asof(df, str(pd.Timestamp(date).date()))
    return _period(df.loc[0, "market_cap"])


def _mixed(root, symbol="PH"):
    """Eight credible quarters, then a ninth stamped at its own period end."""
    rows = [_row(k, e, e + CREDIBLE_LAG * DAY) for k, e in enumerate(ENDS[:8])]
    rows.append(_row(8, ENDS[8], ENDS[8]))
    _write(root, symbol, rows)
    return ENDS[8]


# ── RED on the pre-D04 tree: the three research paths ────────────────────────────


def test_vector_placeholder_row_is_not_visible_the_day_after_period_end(cache):
    end = _mixed(cache)
    assert _vector_periods("PH", [end + DAY, end + 5 * DAY]) == [7, 7]


def test_scalar_placeholder_row_is_not_visible_the_day_after_period_end(cache):
    end = _mixed(cache)
    assert _scalar_period("PH", end + DAY) == 7
    # The TTM behind the cell is the four credible quarters 4..7, not 5..8.
    assert fundamentals_asof("PH", str((end + DAY).date()), PRICE)["ttm_eps"] == 5 + 6 + 7 + 8


def test_snapshot_fill_placeholder_row_is_not_visible_the_day_after_period_end(cache):
    end = _mixed(cache)
    assert _fill_period("PH", end + DAY) == 7


def test_vector_filer_with_only_placeholder_dates_is_unserved_until_the_floor(cache):
    _placeholder(cache, "ALL")
    fourth = ENDS[3]  # first date a year of periods exists; a Q4 row
    assert _vector_periods("ALL", [fourth + DAY, fourth + 45 * DAY]) == [None, None]
    assert _scalar_period("ALL", fourth + DAY) is None
    assert _fill_period("ALL", fourth + DAY) is None


def test_rescore_backfill_uses_the_research_contract(cache):
    """The snapshot back-fill of a historical vintage must not read a placeholder row."""
    from strategy.snapshots import rescore_snapshots
    from tests.test_snapshot_migration_peer3 import _full_universe, _seed_prices

    (cache / "prices").mkdir()
    universe = _full_universe()
    for symbol in universe["symbol"]:
        _placeholder(cache, symbol)
        _seed_prices(cache / "prices", symbol, last_date="2024-02-01")
    snap_dir = cache / "snaps"
    snap_dir.mkdir()
    # 15 days after the last period end (k=11, a Q4): only k<=10 can be public.
    stem = ENDS[11] + 15 * DAY
    universe.to_parquet(snap_dir / f"{stem:%Y_%m_%d}.parquet", index=False)
    rescore_snapshots(input_dir=snap_dir, in_place_with_backup=True)
    out = pd.read_parquet(snap_dir / f"{stem:%Y_%m_%d}.parquet")
    # share_count_shrink_yoy = -(shares_k - shares_{k-4}) / shares_{k-4} names k.
    assert out["share_count_shrink_yoy"].to_numpy() == pytest.approx(-4.0 / 1006.0)


# ── the floors ───────────────────────────────────────────────────────────────────


def test_interim_row_becomes_visible_the_day_after_the_interim_floor(cache):
    fa = _contract()
    end = _mixed(cache)  # k=8 is a Q1 with a credible previous quarter
    floor = end + fa.INTERIM_FLOOR_DAYS * DAY
    assert _vector_periods("PH", [floor, floor + DAY]) == [7, 8]
    assert (_scalar_period("PH", floor), _scalar_period("PH", floor + DAY)) == (7, 8)
    assert (_fill_period("PH", floor), _fill_period("PH", floor + DAY)) == (7, 8)


def test_annual_row_waits_for_the_long_floor(cache):
    fa = _contract()
    rows = [_row(k, e, e + CREDIBLE_LAG * DAY) for k, e in enumerate(ENDS[:11])]
    rows.append(_row(11, ENDS[11], ENDS[11]))  # k=11 ends 2023-12-31: a Q4
    _write(cache, "ANN", rows)
    end = ENDS[11]
    assert fa.LONG_FLOOR_DAYS > fa.INTERIM_FLOOR_DAYS
    dates = [end + DAY, end + (fa.INTERIM_FLOOR_DAYS + 1) * DAY,
             end + fa.LONG_FLOOR_DAYS * DAY, end + (fa.LONG_FLOOR_DAYS + 1) * DAY]
    assert _vector_periods("ANN", dates) == [10, 10, 10, 11]
    assert [_scalar_period("ANN", d) for d in dates] == [10, 10, 10, 11]


def test_half_year_filer_gets_the_long_floor_on_its_interim_row(cache):
    """The vendor labels a first-half row Q2; the label alone must not earn the short floor."""
    rows = [_row(k, e, e, period="Q2" if e.month == 6 else "Q4")
            for k, e in enumerate(HALF_ENDS)]
    _write(cache, "SEMI", rows)
    end = HALF_ENDS[6]  # k=6, 2024-06-30, labelled Q2
    assert rows[6][0]["period"] == "Q2"
    assert _vector_periods("SEMI", [end + DAY]) == [5]
    fa = _contract()
    dates = [end + DAY, end + (fa.INTERIM_FLOOR_DAYS + 1) * DAY,
             end + fa.LONG_FLOOR_DAYS * DAY, end + (fa.LONG_FLOOR_DAYS + 1) * DAY]
    assert _vector_periods("SEMI", dates) == [5, 5, 5, 6]
    assert [_scalar_period("SEMI", d) for d in dates] == [5, 5, 5, 6]


def test_first_year_of_an_all_placeholder_quarterly_filer(cache):
    fa = _contract()
    _placeholder(cache, "ALL")
    q4, q1 = ENDS[3], ENDS[4]
    q4_avail = q4 + fa.LONG_FLOOR_DAYS * DAY
    q1_avail = q1 + fa.INTERIM_FLOOR_DAYS * DAY
    assert q4_avail < q1_avail  # the floors keep fiscal order
    assert _vector_periods("ALL", [q4_avail, q4_avail + DAY, q1_avail, q1_avail + DAY]) == [
        None, 3, 3, 4,
    ]


@pytest.mark.parametrize("offset", [-40, -1, 0, 1, None])
def test_negative_short_and_missing_lags_are_floored(cache, offset):
    """Stamps before the period end, within days of it, or absent are not publication dates."""
    rows = [_row(k, e, e + CREDIBLE_LAG * DAY) for k, e in enumerate(ENDS[:8])]
    end = ENDS[8]
    rows.append(_row(8, end, None if offset is None else end + offset * DAY))
    _write(cache, "ODD", rows)
    assert _vector_periods("ODD", [end + 2 * DAY]) == [7]
    fa = _contract()
    if offset == 1:  # the longest stamp that is still not credible
        rows[8] = _row(8, end, end + (fa.MIN_CREDIBLE_LAG_DAYS - 1) * DAY)
        _write(cache, "ODD", rows)
    floor = end + fa.INTERIM_FLOOR_DAYS * DAY
    dates = [end + DAY, end + fa.MIN_CREDIBLE_LAG_DAYS * DAY, floor, floor + DAY]
    assert _vector_periods("ODD", dates) == [7, 7, 7, 8]
    assert [_scalar_period("ODD", d) for d in dates] == [7, 7, 7, 8]


def test_shortest_credible_lag_is_left_alone(cache):
    fa = _contract()
    rows = [_row(k, e, e + CREDIBLE_LAG * DAY) for k, e in enumerate(ENDS[:8])]
    end = ENDS[8]
    filed = end + fa.MIN_CREDIBLE_LAG_DAYS * DAY
    rows.append(_row(8, end, filed))
    _write(cache, "FAST", rows)
    assert _vector_periods("FAST", [filed, filed + DAY]) == [7, 8]


def test_accepted_date_later_than_filing_date_delays_the_row(cache):
    rows = [_row(k, e, e + CREDIBLE_LAG * DAY) for k, e in enumerate(ENDS[:8])]
    end = ENDS[8]
    filed, accepted = end + CREDIBLE_LAG * DAY, end + (CREDIBLE_LAG + 2) * DAY
    rows.append(_row(8, end, filed, accepted=f"{accepted.date()} 09:11:30"))
    _write(cache, "LATE", rows)
    dates = [filed + DAY, accepted, accepted + DAY]
    assert _vector_periods("LATE", dates) == [7, 7, 8]
    assert [_scalar_period("LATE", d) for d in dates] == [7, 7, 8]


@pytest.mark.parametrize("stamp", ["00:00:00", "20:00:00", "17:41:35"])
def test_accepted_date_at_or_before_filing_date_changes_nothing(cache, stamp):
    """Timezone-shifted placeholders and after-close acceptances: filingDate stands."""
    rows = [_row(k, e, e + CREDIBLE_LAG * DAY) for k, e in enumerate(ENDS[:8])]
    end = ENDS[8]
    filed = end + CREDIBLE_LAG * DAY
    accepted = filed if stamp == "17:41:35" else filed - DAY
    rows.append(_row(8, end, filed, accepted=f"{accepted.date()} {stamp}"))
    _write(cache, "TZ", rows)
    assert _vector_periods("TZ", [filed, filed + DAY]) == [7, 8]


# ── never earlier, credible rows untouched ───────────────────────────────────────


def _book(root):
    """Every date pathology next to credible filers."""
    _credible(root, "US30")
    _credible(root, "US45", lag=45)
    _credible(root, "US90", lag=90)
    _placeholder(root, "ALL")
    _mixed(root, "PH")
    _write(root, "SEMI", [_row(k, e, e, period="Q2" if e.month == 6 else "Q4")
                          for k, e in enumerate(HALF_ENDS)])
    _interleaved(root)
    return ["CTL", "US30", "US45", "US90", "ALL", "PH", "SEMI", "ILV"]


def _interleaved(root, symbol="ILV", q4_lag=115):
    """Foreign filer: interim rows stamped at period end, the annual row at its real date."""
    rows = [_row(k, e, e + q4_lag * DAY if e.quarter == 4 else e) for k, e in enumerate(ENDS)]
    _write(root, symbol, rows)


def test_credible_filer_timeline_is_bit_identical_to_live(cache):
    fa = _contract()
    for symbol in _book(cache)[:4]:
        live = FundamentalsCache().timeline(symbol)
        research = FundamentalsCache(fa.AVAILABILITY_RESEARCH).timeline(symbol)
        assert (research["_income_basis"] == fa.BASIS_FILED).all()
        # D07 adds two research-only diagnostics; on consecutive quarters both are 0.
        assert (research[["_ttm_gap", "_cf_gap"]] == 0).all().all()
        # D15 adds the two ratio inputs on the price's split basis; without a split, the same.
        np.testing.assert_array_equal(research["_split_ttm_eps"], live["ttm_eps"])
        np.testing.assert_array_equal(research["_split_shares"], live["shares"])
        assert (research["_split_why"] == 0).all()
        np.testing.assert_array_equal(
            research["_split_filed_share_growth"], live["share_count_shrink_yoy"])
        extra = ["_income_basis", "_ttm_gap", "_cf_gap", "_split_ttm_eps", "_split_shares", "_split_why",
                 "_split_filed_share_growth"]
        pd.testing.assert_frame_equal(research.drop(columns=extra), live)


def test_credible_only_universe_panels_are_bit_identical_to_the_raw_stamp(cache, monkeypatch):
    fa = _contract()
    symbols = _book(cache)[:4]
    dates = pd.date_range(ENDS[3], ENDS[-1] + 200 * DAY, freq="19D")
    patched = _panels(symbols, dates)
    monkeypatch.setattr(fa, "AVAILABILITY_RESEARCH", fa.AVAILABILITY_LIVE)
    raw = _panels(symbols, dates)
    assert set(patched) == set(raw)
    for name in raw:
        np.testing.assert_array_equal(patched[name], raw[name], err_msg=name)


def test_credible_filers_keep_their_cells_next_to_floored_filers(cache, monkeypatch):
    """Per-name inputs of a credible filer do not depend on anyone else's dates."""
    fa = _contract()
    symbols = _book(cache)
    dates = pd.date_range(ENDS[3], ENDS[-1] + 200 * DAY, freq="19D")
    patched = _panels(symbols, dates)["market_caps_daily"]
    monkeypatch.setattr(fa, "AVAILABILITY_RESEARCH", fa.AVAILABILITY_LIVE)
    raw = _panels(symbols, dates)["market_caps_daily"]
    np.testing.assert_array_equal(patched[:, :4], raw[:, :4])
    assert not np.array_equal(patched[:, 4:], raw[:, 4:], equal_nan=True)


def test_information_never_arrives_earlier_than_the_raw_stamp(cache, monkeypatch):
    fa = _contract()
    symbols = _book(cache)
    dates = pd.date_range(ENDS[0], ENDS[-1] + 400 * DAY, freq="13D")
    patched = _panels(symbols, dates)["market_caps_daily"]
    monkeypatch.setattr(fa, "AVAILABILITY_RESEARCH", fa.AVAILABILITY_LIVE)
    raw = _panels(symbols, dates)["market_caps_daily"]
    # The first served date under the contract is never before the raw first date,
    # and while both serve, the contract's newest period is never ahead of the raw one.
    for j, symbol in enumerate(symbols):
        seen_p, seen_r = np.isfinite(patched[:, j]), np.isfinite(raw[:, j])
        assert seen_p.any() and seen_r.any(), symbol
        assert seen_p.argmax() >= seen_r.argmax(), symbol
        both = seen_p & seen_r
        assert (patched[both, j] <= raw[both, j]).all(), symbol
    for symbol in symbols:
        rows = ff._statement_events(symbol, "income-statement", fa.AVAILABILITY_RESEARCH)
        stamp = pd.to_datetime(rows["filingDate"])
        assert (rows["_fd"] >= stamp).all(), symbol


# ── TTM windows with mixed vintages ──────────────────────────────────────────────


def _ttm_is_contiguous(symbol, dates):
    seen = set()
    for date in dates:
        out = fundamentals_asof(symbol, str(date.date()), PRICE)
        if out is None:
            continue
        k = _period(out["market_cap"])
        assert out["ttm_eps"] == sum(1.0 + q for q in range(k - 3, k + 1)), (symbol, date, k)
        seen.add(k)
    return seen


def test_interleaved_placeholder_interims_never_build_a_non_contiguous_ttm(cache):
    """Interim rows stamped at period end sort AHEAD of the prior Q4's real filing date, so the
    4-row window used to be prior-year Q1-Q3 + the new Q1 until the annual report landed."""
    _interleaved(cache)
    seen = _ttm_is_contiguous("ILV", pd.date_range(ENDS[3], ENDS[-1] + 200 * DAY, freq="5D"))
    assert seen == set(range(3, 12))


def test_mixed_credible_and_floored_vintages_inside_one_window(cache):
    # Alternate credible and placeholder stamps quarter by quarter (Q2 and Q4 floored).
    rows = [_row(k, e, e if k % 2 else e + CREDIBLE_LAG * DAY) for k, e in enumerate(ENDS)]
    _write(cache, "ALT", rows)
    seen = _ttm_is_contiguous("ALT", pd.date_range(ENDS[3], ENDS[-1] + 200 * DAY, freq="5D"))
    # The floored Q4s of 2021 and 2022 (k=3, 7) arrive together with the next Q1, so
    # they are never the newest period; the last one (k=11) is, after its long floor.
    assert seen == {4, 5, 6, 8, 9, 10, 11}
    fa = _contract()
    # Q2 rows wait for the interim floor; a Q4 row is public once the next Q1 credibly
    # is (the fiscal-order cap); the last Q4 has no later period and waits the long floor.
    rows = ff._statement_events("ALT", "income-statement", fa.AVAILABILITY_RESEARCH)
    assert set(rows["_avail_basis"]) == {
        fa.BASIS_FILED, fa.BASIS_FLOOR_INTERIM, fa.BASIS_FLOOR_LONG, fa.BASIS_ORDER_CAP,
    }
    # In THIS fixture a capped row is never the newest period of a cell (its evidence is
    # the next fiscal period and arrives with it). That is not general: see
    # tests/test_served_state_contract.py for a capped row that is.
    tl = FundamentalsCache(fa.AVAILABILITY_RESEARCH).timeline("ALT")
    assert set(tl["_income_basis"].dropna().astype(int)) == {
        fa.BASIS_FILED, fa.BASIS_FLOOR_INTERIM, fa.BASIS_FLOOR_LONG,
    }
    assert tl["_fd"].is_monotonic_increasing


def test_floored_annual_row_arrives_with_a_credible_next_quarter(cache):
    """A floor must not hold a Q4 back past a next Q1 that was filed on a real date:
    the annual numbers were public by then, and the TTM needs them."""
    rows = [_row(k, e, e + CREDIBLE_LAG * DAY) for k, e in enumerate(ENDS[:9])]
    rows[7] = _row(7, ENDS[7], ENDS[7])  # k=7 is the Q4 of 2022, stamped at period end
    _write(cache, "CAP", rows)
    q1_filed = ENDS[8] + CREDIBLE_LAG * DAY
    dates = [ENDS[7] + DAY, q1_filed, q1_filed + DAY]
    assert _vector_periods("CAP", dates) == [6, 6, 8]
    assert [_scalar_period("CAP", d) for d in dates] == [6, 6, 8]
    assert q1_filed < ENDS[7] + _contract().LONG_FLOOR_DAYS * DAY  # the cap, not the floor
    after = fundamentals_asof("CAP", str((q1_filed + DAY).date()), PRICE)
    assert after["ttm_eps"] == 6 + 7 + 8 + 9  # quarters 5..8, the capped Q4 included


# ── no look-ahead: prefix invariance ─────────────────────────────────────────────


def test_calendar_prefix_invariance(cache):
    symbols = _book(cache)
    dates = pd.date_range(ENDS[3], ENDS[-1] + 200 * DAY, freq="11D")
    full = _panels(symbols, dates)
    for cut in (len(dates) // 3, 2 * len(dates) // 3):
        head = _panels(symbols, dates[:cut])
        for name, panel in head.items():
            np.testing.assert_array_equal(full[name][:cut], panel, err_msg=f"{name}@{cut}")


def _truncate_statements(root, symbol, cutoff, policy):
    """Keep only the statement rows already available before `cutoff`."""
    for kind in ("income-statement", "balance-sheet-statement", "cash-flow-statement"):
        events = ff._statement_events(symbol, kind, policy)
        keep = set(events.loc[events["_fd"] < cutoff, "date"])
        path = root / "statements" / kind / f"{symbol}.json"
        path.write_text(json.dumps([r for r in json.loads(path.read_text()) if r["date"] in keep]))


def test_statement_prefix_invariance_under_the_contract(cache):
    """Dropping every row not yet available at d leaves the timeline before d unchanged,
    including for a filer whose cadence only becomes clear from later rows."""
    fa = _contract()
    symbols = _book(cache)
    # Quarterly placeholder filer whose k=5 quarter turns up 200 days late: at the time
    # k=6 is dated, nothing public says the filer is quarterly.
    rows = [_row(k, e, e + 200 * DAY if k == 5 else e) for k, e in enumerate(ENDS)]
    _write(cache, "GAP", rows)
    symbols.append("GAP")
    policy = fa.AVAILABILITY_RESEARCH
    full = {s: FundamentalsCache(policy).timeline(s) for s in symbols}
    originals = {p: p.read_text() for p in (cache / "statements").rglob("*.json")}
    for cutoff in pd.date_range(ENDS[4], ENDS[-1] + 160 * DAY, freq="29D"):
        for path, text in originals.items():
            path.write_text(text)
        for symbol in symbols:
            _truncate_statements(cache, symbol, cutoff, policy)
        for symbol in symbols:
            head = full[symbol][full[symbol]["_fd"] < cutoff].reset_index(drop=True)
            cut = FundamentalsCache(policy).timeline(symbol)
            if cut is None:
                assert not head["_covered"].any(), (symbol, cutoff)
                continue
            pd.testing.assert_frame_equal(cut, head, obj=f"{symbol}@{cutoff.date()}")


def test_vector_prefix_invariance_under_statement_truncation(cache):
    fa = _contract()
    symbols = _book(cache)
    dates = pd.date_range(ENDS[3], ENDS[-1] + 200 * DAY, freq="17D")
    full = _panels(symbols, dates)
    cut = 2 * len(dates) // 3
    for symbol in symbols:
        _truncate_statements(cache, symbol, dates[cut], fa.AVAILABILITY_RESEARCH)
    head = _panels(symbols, dates[: cut + 1])
    for name, panel in head.items():
        np.testing.assert_array_equal(full[name][: cut + 1], panel, err_msg=name)


# ── staleness clock ──────────────────────────────────────────────────────────────


def test_freshness_is_judged_on_the_availability_date(cache):
    """A filer that stops reporting ages out _MAX_FILING_AGE_DAYS after its last statement
    became AVAILABLE: the floor shifts the clock with the arrival, it does not eat the slack."""
    fa = _contract()
    _placeholder(cache, "DARK")
    last_avail = ENDS[-1] + fa.LONG_FLOOR_DAYS * DAY  # k=11 is a Q4
    limit = last_avail + ff._MAX_FILING_AGE_DAYS * DAY
    dates = [last_avail + DAY, limit, limit + DAY]
    assert _vector_periods("DARK", dates) == [11, 11, None]
    assert [_scalar_period("DARK", d) for d in dates] == [11, 11, None]
    # A credible filer's clock is where it always was.
    last_filed = ENDS[-1] + CREDIBLE_LAG * DAY
    limit = last_filed + ff._MAX_FILING_AGE_DAYS * DAY
    assert [_scalar_period("CTL", d) for d in (limit, limit + DAY)] == [11, None]


# ── interaction with the D01 currency mask ───────────────────────────────────────


def test_unserved_foreign_cell_is_not_counted_as_a_currency_mask(cache):
    """Before its floor a foreign placeholder filer has no cell at all: one reason, not two."""
    _placeholder(cache, "FPH", currency="CNY", fx=8.0)
    fourth = ENDS[3]

    def fill(date):
        df = pd.DataFrame({"symbol": ["FPH"], "current_price": [PRICE]})
        report: dict = {}
        add_valuation_ratios_asof(df, str(date.date()), unit_report=report)
        return df.loc[0], report

    row, report = fill(fourth + DAY)
    assert np.isnan(row["pe_ratio"]) and np.isnan(row["pb_ratio"]) and np.isnan(row["market_cap"])
    assert sum(report["pe_ratio"].values()) == sum(report["pb_ratio"].values()) == 0

    fa = _contract()
    served_from = fourth + (fa.LONG_FLOOR_DAYS + 1) * DAY
    row, report = fill(served_from)
    assert np.isnan(row["pe_ratio"]) and np.isnan(row["pb_ratio"])  # D01: still masked
    assert row["market_cap"] == PRICE * 1003.0
    assert report["pe_ratio"]["foreign_reporting_currency_no_fx"] == 1
    assert sum(report["pe_ratio"].values()) == sum(report["pb_ratio"].values()) == 1

    scalar = fundamentals_asof("FPH", str(served_from.date()), PRICE)
    assert np.isnan(scalar["pe"]) and scalar["pe_unit"] == "foreign_reporting_currency_no_fx"
    assert scalar["availability_basis"] == fa.BASIS_NAMES[fa.BASIS_FLOOR_LONG]
    assert fundamentals_asof("FPH", str((fourth + DAY).date()), PRICE) is None


def test_vector_counts_each_served_cell_once_per_contract(cache, caplog):
    fa = _contract()
    _placeholder(cache, "FPH", currency="CNY", fx=8.0)
    fourth = ENDS[3]
    served_from = fourth + (fa.LONG_FLOOR_DAYS + 1) * DAY
    with caplog.at_level(logging.INFO, logger="backtesting.pit_precompute"):
        panels = _panels(["CTL", "FPH"], [fourth + DAY, served_from])
    units = next(r.args for r in caplog.records if "PIT valuation units" in r.msg)
    basis = next(r.args for r in caplog.records if "PIT filing availability" in r.msg)
    # CTL: one grounded cell on a real date (its first year is public by the second
    # date only). FPH: one cell, masked for currency AND floored: one count in each log.
    assert units[0]["grounded_listing_currency"] == 1
    assert units[0]["foreign_reporting_currency_no_fx"] == 1
    assert sum(units[0].values()) == sum(units[1].values()) == 2
    assert basis == {
        fa.BASIS_NAMES[fa.BASIS_FILED]: 1,
        fa.BASIS_NAMES[fa.BASIS_ACCEPTED_LATER]: 0,
        fa.BASIS_NAMES[fa.BASIS_FLOOR_INTERIM]: 0,
        fa.BASIS_NAMES[fa.BASIS_FLOOR_LONG]: 1,
        fa.BASIS_NAMES[fa.BASIS_ORDER_CAP]: 0,
    }
    caps = panels["market_caps_daily"][:, 1]
    assert np.isnan(caps[0]) and caps[1] == PRICE * 1003.0


# ── live scoring is not touched ──────────────────────────────────────────────────


def _shrink(k):
    return -((1000.0 + k) - (1000.0 + k - 4)) / (1000.0 + k - 4)


def test_live_policy_is_the_default_and_keeps_the_vendor_stamp(cache):
    """Live asks what the vendor has today: a row in the cache is already public."""
    end = _mixed(cache)
    live = FundamentalsCache()
    tl = live.timeline("PH")
    assert "_income_basis" not in tl
    raw = pd.to_datetime([r["filingDate"] for r in json.loads(
        (cache / "statements" / "income-statement" / "PH.json").read_text())])
    assert set(tl["_fd"]) == set(raw)
    feats = ff.compute_fundamental_features_asof(["PH"], (end + DAY).date(), live)
    assert feats.loc["PH", "share_count_shrink_yoy"] == pytest.approx(_shrink(8))
    df = pd.DataFrame({"symbol": ["PH"]})
    ff.add_fundamental_features(df, (end + DAY).date())
    assert df.loc[0, "share_count_shrink_yoy"] == pytest.approx(_shrink(8))


def test_research_policy_on_the_same_call_sees_one_period_less(cache):
    fa = _contract()
    end = _mixed(cache)
    research = FundamentalsCache(fa.AVAILABILITY_RESEARCH)
    feats = ff.compute_fundamental_features_asof(["PH"], (end + DAY).date(), research)
    assert feats.loc["PH", "share_count_shrink_yoy"] == pytest.approx(_shrink(7))


def test_live_etl_builds_a_live_policy_cache(cache):
    fa = _contract()
    from data.fundamentals import _warm_feature_caches

    end = _mixed(cache)
    (cache / "prices").mkdir()
    _volume, statements = _warm_feature_caches(["PH"], (end + DAY).date())
    assert statements.availability == fa.AVAILABILITY_LIVE
    feats = ff.compute_fundamental_features_asof(["PH"], (end + DAY).date(), statements)
    assert feats.loc["PH", "share_count_shrink_yoy"] == pytest.approx(_shrink(8))


def test_unknown_policy_is_refused(cache):
    with pytest.raises(ValueError, match="availability policy"):
        FundamentalsCache("filing")
