"""D07 — a trailing-twelve-month figure is the sum of CONSECUTIVE fiscal periods, or nothing.

`_history` summed the newest four (or two) known fiscal rows whatever their period ends.
A quarter missing from the vendor's history, an annual report filed after the next
quarter's, one period end keyed twice, a stub period after a change of fiscal year end
and a yearly-row filer all produced a "TTM" that was not twelve months of anything.

Research caches (simulator panels, `fundamentals_asof`, the snapshot back-fill) now form
the sum only over consecutive period ends and otherwise keep the last consecutive state
until it goes stale. Live keeps the old assembly. Every row k of a fixture reports
epsDiluted = 1 + k and shares = 1000 + k, so the served window can be read off the output.
"""

import inspect
import json

import numpy as np
import pandas as pd
import pytest

import data.fundamental_features as ff
from backtesting import pit_precompute as pit
from data import fmp_client as fmp
from data.filing_availability import AVAILABILITY_RESEARCH
from data.fundamental_features import _MAX_FILING_AGE_DAYS, FundamentalsCache
from data.pit_fundamentals import fundamentals_asof
from util import SCORING_PARAMS

DAY = pd.Timedelta(days=1)
LAG = 30  # days from period end to a credible filing date
ENDS = list(pd.date_range("2020-03-31", periods=16, freq="QE"))
KINDS = ("income-statement", "balance-sheet-statement", "cash-flow-statement")
PRICE = 40.0


def _row(k, end, *, filed=None, fy=None, period=None, **over):
    filed = end + LAG * DAY if filed is None else filed
    row = {"date": None if end is None else str(end.date()),
           "filingDate": str(pd.Timestamp(filed).date()),
           "acceptedDate": f"{pd.Timestamp(filed).date()} 16:30:00",
           "fiscalYear": end.year if fy is None else fy,
           "period": f"Q{end.quarter}" if period is None else period,
           "reportedCurrency": "USD", "_k": k,
           "netIncome": 100.0 + k, "revenue": 1000.0, "grossProfit": 400.0 + k,
           "epsDiluted": 1.0 + k, "weightedAverageShsOutDil": 1000.0 + k,
           "totalAssets": 8000.0, "totalStockholdersEquity": 2000.0, "totalDebt": 800.0,
           "operatingCashFlow": 120.0 + k, "freeCashFlow": 90.0 + k, "commonDividendsPaid": -30.0}
    row.update(over)
    return row


def _write(root, symbol, rows, *, skip=None):
    """`skip` = {kind: set of k} drops rows from one statement only."""
    for kind in KINDS:
        drop = (skip or {}).get(kind, set())
        kept = [{c: v for c, v in r.items() if c != "_k"} for r in rows if r["_k"] not in drop]
        directory = root / "statements" / kind
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{symbol}.json").write_text(json.dumps(kept[::-1]))


def _quarterly(skip=(), ends=ENDS, lag=lambda k, end: LAG):
    return [_row(k, end, filed=end + lag(k, end) * DAY) for k, end in enumerate(ends) if k not in skip]


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(fmp, "_STMT_DIR", str(tmp_path / "statements"))
    monkeypatch.setattr(fmp, "_META_DIR", str(tmp_path / "meta"))
    monkeypatch.setattr(fmp, "_PRICE_DIR", str(tmp_path / "prices"))
    return tmp_path


def _served(symbol, start=ENDS[3], end=ENDS[-1] + 500 * DAY, freq="5D"):
    """[(date, k of the newest served row, ttm_eps, ttm_window)] wherever the cell is served."""
    out = []
    for date in pd.date_range(start, end, freq=freq):
        got = fundamentals_asof(symbol, str(date.date()), PRICE)
        if got is not None:
            out.append((date, round(got["market_cap"] / PRICE - 1000.0), got["ttm_eps"],
                        got.get("ttm_window")))
    return out


def _year(k, n=4):
    """Sum of epsDiluted over the n rows ending at row k."""
    return sum(1.0 + q for q in range(k - n + 1, k + 1))


def _research(symbol):
    return FundamentalsCache(AVAILABILITY_RESEARCH).timeline(symbol)


def _no_gap(research):
    """Every window consecutive (trees without the diagnostics have nothing to report)."""
    return all((research[c] == 0).all() for c in ("_ttm_gap", "_cf_gap") if c in research)


def _same_values(research, live):
    split = ("_split_ttm_eps", "_split_shares", "_split_why", "_split_filed_share_growth")
    extra = [c for c in ("_income_basis", "_ttm_gap", "_cf_gap", *split) if c in research]
    if "_split_shares" in research:  # D15: no split on file, so the same two figures
        np.testing.assert_array_equal(research["_split_ttm_eps"], live["ttm_eps"])
        np.testing.assert_array_equal(research["_split_shares"], live["shares"])
        # D19b: the filed comparison is kept beside the (here identical) split-basis one.
        np.testing.assert_array_equal(
            research["_split_filed_share_growth"], research["share_count_shrink_yoy"])
    pd.testing.assert_frame_equal(research.drop(columns=extra), live)


# ── consecutive periods: nothing changes ────────────────────────────────────────


def test_consecutive_quarters_are_bit_identical_to_the_old_assembly(cache):
    _write(cache, "PLAIN", _quarterly())
    research = _research("PLAIN")
    assert _no_gap(research)
    _same_values(research, FundamentalsCache().timeline("PLAIN"))
    served = _served("PLAIN")
    assert served and all(eps == _year(k) for _, k, eps, _ in served)
    assert {why for _, _, _, why in served} <= {None, "consecutive"}


def test_52_53_week_calendars_are_consecutive(cache):
    """16-12-12-12 week quarters (112 / 84 days) with a 53rd week every few years."""
    ends, end = [], pd.Timestamp("2020-02-01")
    for year in range(4):
        for weeks in (16, 12, 12, 13 if year == 2 else 12):
            end += pd.Timedelta(weeks=weeks)
            ends.append(end)
    rows = [_row(k, e, fy=2020 + k // 4, period=f"Q{k % 4 + 1}") for k, e in enumerate(ends)]
    _write(cache, "RETAIL", rows)
    research = _research("RETAIL")
    assert _no_gap(research)
    _same_values(research, FundamentalsCache().timeline("RETAIL"))


def test_half_year_filer_sums_two_consecutive_halves(cache):
    ends = list(pd.date_range("2020-06-30", periods=10, freq="2QE"))
    rows = [_row(k, e, filed=e + 60 * DAY) for k, e in enumerate(ends)]
    _write(cache, "HALF", rows)
    research = _research("HALF")
    assert _no_gap(research)
    _same_values(research, FundamentalsCache().timeline("HALF"))
    served = _served("HALF", start=ends[1])
    assert served and all(eps == _year(k, 2) for _, k, eps, _ in served)


def test_amended_quarter_under_the_same_key_is_still_one_period(cache):
    """A restatement filed later under the same (fiscalYear, period): the window stays
    consecutive and uses the amended value once it is filed."""
    rows = _quarterly()
    amended = _row(6, ENDS[6], filed=ENDS[8] + 45 * DAY, epsDiluted=50.0)
    _write(cache, "AMEND", sorted([*rows, amended], key=lambda r: r["filingDate"]))
    research = _research("AMEND")
    assert _no_gap(research)
    _same_values(research, FundamentalsCache().timeline("AMEND"))
    after = fundamentals_asof("AMEND", str((ENDS[8] + 50 * DAY).date()), PRICE)
    assert after["ttm_eps"] == _year(8) - 7.0 + 50.0
    assert after.get("ttm_window") in (None, "consecutive")


# ── a gap produces no wrong sum ─────────────────────────────────────────────────


def test_quarter_missing_from_the_cache_is_never_summed_across(cache):
    """Quarter 6 was never delivered. No served figure may straddle it: the state through
    quarter 5 is held, goes stale, and service resumes when 7-10 form a full year."""
    _write(cache, "HOLE", _quarterly(skip={6}))
    served = _served("HOLE")
    assert all(eps == _year(k) for _, k, eps, _ in served)
    ks = {k for _, k, _, _ in served}
    assert ks == {3, 4, 5, 10, 11, 12, 13, 14, 15}
    held = [(d, why) for d, k, _, why in served if k == 5 and d > ENDS[7] + LAG * DAY]
    assert held and {why for _, why in held} == {"gap_in_window"}
    # the held state ages out under the staleness clock of ITS newest period
    last_held = max(d for d, _ in held)
    assert (last_held - (ENDS[5] + LAG * DAY)).days <= _MAX_FILING_AGE_DAYS
    stale = ENDS[5] + (LAG + _MAX_FILING_AGE_DAYS + 3) * DAY
    assert stale < ENDS[10] + LAG * DAY
    assert fundamentals_asof("HOLE", str(stale.date()), PRICE) is None
    assert all(why == "consecutive" for _, k, _, why in served if k >= 10)


def test_annual_report_filed_after_the_next_quarter(cache):
    """20-F style, both dates credible: Q4 filed 140 days after its period end, the next
    Q1 after 30. Until the Q4 lands, prior-year Q1-Q3 + the new Q1 is not a year."""
    _write(cache, "LATEQ4", _quarterly(lag=lambda k, end: 140 if end.quarter == 4 else LAG))
    served = _served("LATEQ4")
    assert served and all(eps == _year(k) for _, k, eps, _ in served)
    for q1 in (8, 12):  # each new Q1 arrives before the prior Q4
        q1_filed, q4_filed = ENDS[q1] + LAG * DAY, ENDS[q1 - 1] + 140 * DAY
        waiting = [(k, why) for d, k, _, why in served if q1_filed < d <= q4_filed]
        assert waiting and set(waiting) == {(q1 - 2, "gap_in_window")}  # the Q3 state, held
        before = [(k, why) for d, k, _, why in served if q1_filed - 60 * DAY < d <= q1_filed]
        assert set(before) == {(q1 - 2, "consecutive")}
    # a Q4 that lands after the next Q1 completes that Q1's year; it is never the newest row
    assert {k for _, k, _, _ in served} == set(range(4, 16)) - {7, 11}


def test_half_year_filer_with_a_missing_half(cache):
    ends = list(pd.date_range("2018-06-30", periods=14, freq="2QE"))
    rows = [_row(k, e, filed=e + 60 * DAY) for k, e in enumerate(ends) if k != 8]
    _write(cache, "HALFHOLE", rows)
    served = _served("HALFHOLE", start=ends[1], end=ends[-1] + 300 * DAY)
    assert served and all(eps == _year(k, 2) for _, k, eps, _ in served)
    assert 9 not in {k for _, k, _, _ in served}  # 7+9 is not a year
    assert {7, 10} <= {k for _, k, _, _ in served}


def test_yearly_rows_are_not_summed_as_quarters(cache, caplog):
    """A filer with one row a year (labelled Q4). Four of them were summed as a 'TTM':
    four YEARS of earnings. There is no annual fallback; the cell is unavailable."""
    ends = list(pd.date_range("2012-12-31", periods=12, freq="YE"))
    _write(cache, "YEARLY", [_row(k, e, filed=e + 80 * DAY, period="Q4") for k, e in enumerate(ends)])
    assert _served("YEARLY", start=ends[3], end=ends[-1] + 300 * DAY, freq="30D") == []
    research = _research("YEARLY")  # kept, never served: its cells are counted by reason
    assert not research["_covered"].any() and research["ttm_eps"].isna().all()
    assert set(research["_ttm_gap"].iloc[3:]) == {ff.TTM_GAP}
    symbols = [*_book(cache), "YEARLY"]
    with caplog.at_level("INFO", logger="backtesting.pit_precompute"):
        panels = _panels(symbols, pd.DatetimeIndex([ENDS[-1] + 60 * DAY]))
    assert np.isnan(panels["market_caps_daily"][0, -1])
    assert panels["quality_scores_daily"][0, -1] == 0
    line = next(r.getMessage() for r in caplog.records if "PIT TTM windows" in r.getMessage())
    assert "unserved={'gap_in_window': 1," in line
    live = FundamentalsCache().timeline("YEARLY")  # live keeps the old assembly, unchanged
    assert live["_covered"].iloc[-1] and live["ttm_eps"].iloc[-1] == _year(11)


# ── duplicated periods, stubs, missing period ends ──────────────────────────────


def test_one_period_end_keyed_twice_is_never_counted_twice(cache):
    """The vendor relabels fiscal years midway: the quarter ended 2021-12-31 appears as
    (2021, Q4) and again as (2022, Q1), and every later label is shifted by one."""
    rows = []
    for k, end in enumerate(ENDS):
        if k <= 7:
            rows.append(_row(k, end))
        if k >= 7:
            shifted = ENDS[k] + pd.offsets.QuarterEnd(1)
            rows.append(_row(k, end, fy=shifted.year, period=f"Q{shifted.quarter}"))
    _write(cache, "TWICE", rows)
    served = _served("TWICE")
    assert served and all(eps == _year(k) for _, k, eps, _ in served)
    reasons = {why for _, _, _, why in served}
    assert "duplicate_or_stub_period" in reasons
    ks = {k for _, k, _, _ in served}
    assert not {7, 8, 9, 10} & ks  # a window holding either copy next to the other
    assert {6, 11, 12} <= ks


def test_stub_period_after_a_fiscal_year_end_change(cache):
    """Calendar quarters, then a two-month stub, then quarters on the new calendar."""
    old = list(pd.date_range("2020-03-31", periods=8, freq="QE"))  # .. 2021-12-31
    stub = pd.Timestamp("2022-02-28")
    new = [pd.Timestamp("2022-02-28") + pd.offsets.MonthEnd(3 * i) for i in range(1, 9)]
    ends = [*old, stub, *new]
    rows = [_row(k, e, fy=2020 + k // 4, period=f"Q{k % 4 + 1}") for k, e in enumerate(ends)]
    _write(cache, "STUB", rows)
    served = _served("STUB", end=ends[-1] + 300 * DAY)
    assert served and all(eps == _year(k) for _, k, eps, _ in served)
    ks = {k for _, k, _, _ in served}
    assert not {8, 9, 10, 11} & ks  # any window holding the 59-day stub is not a year
    assert {7, 12} <= ks
    assert {why for _, k, _, why in served if k == 7} >= {"duplicate_or_stub_period"}


def test_row_without_a_period_end_cannot_enter_a_window(cache):
    rows = _quarterly()
    rows[6]["date"] = None
    _write(cache, "NOEND", rows)
    served = _served("NOEND")
    assert all(eps == _year(k) for _, k, eps, _ in served)
    assert not {6, 7, 8, 9} & {k for _, k, _, _ in served}
    assert {5, 10} <= {k for _, k, _, _ in served}
    assert ff.TTM_NO_PERIOD_END in set(_research("NOEND")["_ttm_gap"])


# ── other statement streams and year-over-year features ─────────────────────────


def test_cash_flow_gap_blanks_only_the_cash_flow_sums(cache):
    _write(cache, "CFHOLE", _quarterly(), skip={"cash-flow-statement": {6}})
    research = _research("CFHOLE").set_index("_fd")
    assert (research.get("_ttm_gap", pd.Series([0])) == 0).all()  # income is complete
    at = lambda k: research.loc[ENDS[k] + LAG * DAY]  # noqa: E731
    for k in (7, 8, 9):
        assert at(k)["_cf_gap"] == ff.TTM_GAP
        assert np.isnan(at(k)["ttm_fcf"]) and np.isnan(at(k)["fcf_to_assets"])
        assert np.isnan(at(k)["neg_accruals"]) and np.isnan(at(k)["div_fcf_coverage_ttm"])
        assert at(k)["ttm_eps"] == _year(k) and np.isfinite(at(k)["roe_ttm"])
    assert at(10)["_cf_gap"] == 0 and at(10)["ttm_fcf"] == sum(90.0 + q for q in range(7, 11))
    live = FundamentalsCache().timeline("CFHOLE").set_index("_fd")
    assert live.loc[ENDS[7] + LAG * DAY, "ttm_fcf"] == sum(90.0 + q for q in (3, 4, 5, 7))


def test_year_over_year_features_need_the_row_exactly_one_year_back(cache):
    _write(cache, "HOLE", _quarterly(skip={6}))
    research = _research("HOLE").set_index("_fd")
    at = lambda k: research.loc[ENDS[k] + LAG * DAY]  # noqa: E731
    # first consecutive year after the hole: 7-10. Row 10 has no row one year back (6).
    assert at(10)["ttm_eps"] == _year(10)
    assert np.isnan(at(10)["share_count_shrink_yoy"]) and np.isnan(at(10)["gm_trend_yoy"])
    assert at(11)["share_count_shrink_yoy"] == pytest.approx(-4.0 / 1007.0)
    assert np.isnan(at(13)["gm_trend_yoy"]) and np.isfinite(at(14)["gm_trend_yoy"])


# ── prefix invariance ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("build", ["hole", "late", "twice"])
def test_statement_prefix_invariance(cache, build):
    """Deleting every statement row filed on or after a date leaves the research timeline
    before that date unchanged: holding a state never looks ahead."""
    if build == "hole":
        rows = _quarterly(skip={6})
    elif build == "late":
        rows = _quarterly(lag=lambda k, end: 140 if end.quarter == 4 else LAG)
    else:
        rows = _quarterly() + [_row(7, ENDS[7], fy=2022, period="Q1", filed=ENDS[9] + 40 * DAY)]
    _write(cache, "FULL", rows)
    full = _research("FULL")
    cuts = sorted({pd.Timestamp(r["filingDate"]) for r in rows})[5:]
    for n, cut in enumerate(cuts):
        head_rows = [r for r in rows if pd.Timestamp(r["filingDate"]) < cut]
        _write(cache, f"HEAD{n}", head_rows)
        head = _research(f"HEAD{n}")
        expected = full[full["_fd"] < cut].reset_index(drop=True)
        pd.testing.assert_frame_equal(head, expected)


# ── live path ───────────────────────────────────────────────────────────────────


def test_live_assembly_is_unchanged_for_a_gapped_filer(cache):
    """Live scoring keeps the four newest known rows (documented sim != live difference)."""
    _write(cache, "HOLE", _quarterly(skip={6}))
    live = FundamentalsCache().timeline("HOLE")
    assert "_ttm_gap" not in live and "_cf_gap" not in live
    row = live.set_index("_fd").loc[ENDS[7] + LAG * DAY]
    assert row["ttm_eps"] == sum(1.0 + q for q in (3, 4, 5, 7)) and row["_covered"]


def test_live_etl_builds_a_cache_without_the_contiguity_rule():
    from data import fundamentals

    assert "AVAILABILITY_RESEARCH" not in inspect.getsource(fundamentals)
    assert FundamentalsCache().availability != AVAILABILITY_RESEARCH


# ── vector path: counted, and neutral downstream ────────────────────────────────


def _panels(symbols, dates):
    prices = np.full((len(dates), len(symbols)), PRICE)
    return pit.build_pit_factor_panels(symbols, dates, prices, ["S"] * len(symbols),
                                       ["I"] * len(symbols), None, None, 1, SCORING_PARAMS)


def _book(cache, n=8):
    for i in range(n):
        rows = [_row(k, e, netIncome=60.0 + 15.0 * i + k, epsDiluted=0.5 + 0.2 * i,
                     totalDebt=400.0 + 300.0 * i, freeCashFlow=40.0 + 20.0 * i)
                for k, e in enumerate(ENDS)]
        _write(cache, f"B{i}", rows)
    return [f"B{i}" for i in range(n)]


def test_vector_unserved_gap_scores_like_a_name_without_statements(cache):
    """Once the held state is stale the gapped filer has no fundamentals: neutral quality,
    the neither-ratio value floor, no penalty. It gains nothing over a blank name."""
    symbols = [*_book(cache), "HOLE", "BLANK"]
    _write(cache, "HOLE", _quarterly(skip={6}))
    stale = ENDS[5] + (LAG + _MAX_FILING_AGE_DAYS + 3) * DAY
    panels = _panels(symbols, pd.DatetimeIndex([stale]))
    for key in ("pe_comp_daily", "pb_comp_daily", "value_penalty_daily", "quality_scores_daily",
                "income_scores_daily"):
        assert panels[key][0, -2] == panels[key][0, -1], key
    assert panels["quality_scores_daily"][0, -2] == 0.0
    assert np.isnan(panels["market_caps_daily"][0, -2])
    assert panels["quality_scores_daily"][0, :8].any()  # the book itself is scored


def test_vector_held_state_equals_the_last_consecutive_year(cache):
    """While held, the gapped filer is scored on exactly the inputs it had before the gap:
    a twin whose statements simply stop at quarter 5 gets the same panels."""
    symbols = [*_book(cache), "HOLE", "TWIN"]
    _write(cache, "HOLE", _quarterly(skip={6}))
    _write(cache, "TWIN", _quarterly()[:6])  # same history, stops at quarter 5
    held = ENDS[7] + (LAG + 10) * DAY
    panels = _panels(symbols, pd.DatetimeIndex([held]))
    for key in ("pe_comp_daily", "pb_comp_daily", "value_penalty_daily", "income_scores_daily",
                "market_caps_daily"):
        assert panels[key][0, -2] == panels[key][0, -1], key
    assert panels["market_caps_daily"][0, -2] == PRICE * 1005.0


def test_vector_blank_cash_flow_year_scores_like_no_cash_flow_statement(cache):
    """A broken cash-flow window blanks three quality inputs. The name then scores exactly
    like one whose cash-flow statement is absent (the scorer's existing missing-input path)."""
    symbols = [*_book(cache), "CFHOLE", "NOCF"]
    _write(cache, "CFHOLE", _quarterly(), skip={"cash-flow-statement": {6}})
    _write(cache, "NOCF", _quarterly(), skip={"cash-flow-statement": set(range(16))})
    panels = _panels(symbols, pd.DatetimeIndex([ENDS[8] + (LAG + 10) * DAY]))
    for key in ("quality_scores_daily", "pe_comp_daily", "income_scores_daily"):
        assert panels[key][0, -2] == panels[key][0, -1], key


def test_vector_counts_held_and_unserved_cells_by_reason(cache, caplog):
    symbols = [*_book(cache), "HOLE"]
    _write(cache, "HOLE", _quarterly(skip={6}))
    held = ENDS[7] + (LAG + 10) * DAY
    stale = ENDS[5] + (LAG + _MAX_FILING_AGE_DAYS + 3) * DAY
    with caplog.at_level("INFO", logger="backtesting.pit_precompute"):
        _panels(symbols, pd.DatetimeIndex([held, stale]))
    line = next(r.getMessage() for r in caplog.records if "PIT TTM windows" in r.getMessage())
    assert "held on the last consecutive state={'gap_in_window': 1," in line
    assert "unserved={'gap_in_window': 1," in line


def test_vector_consecutive_universe_is_bit_identical_to_the_old_assembly(cache, monkeypatch):
    symbols = _book(cache)
    dates = pd.date_range(ENDS[3], ENDS[-1] + 200 * DAY, freq="23D")
    new = _panels(symbols, dates)
    real = ff._history
    off = {"contiguous": False} if "contiguous" in inspect.signature(real).parameters else {}
    monkeypatch.setattr(ff, "_history", lambda *a, **k: real(*a, **{**k, **off}))
    old = _panels(symbols, dates)
    for key in old:
        np.testing.assert_array_equal(new[key], old[key], err_msg=key)


# ── the rule in isolation ───────────────────────────────────────────────────────


def _ends(*days):
    base = pd.Timestamp("2020-03-31")
    return pd.Series([base + pd.Timedelta(days=int(d)) if d is not None else pd.NaT
                      for d in np.cumsum([0, *days])])


def test_window_contiguity_bands():
    run, reason = ff._window_contiguity(_ends(91, 92, 91, 84, 112, 98, 70, 115), 4)
    assert run.tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 8] and not reason.any()
    # a 69-day stub (row 4) spoils every window that holds it, also as the oldest row
    _, reason = ff._window_contiguity(_ends(91, 91, 91, 69, 91, 91, 91, 91), 4)
    assert reason.tolist() == [0, 0, 0, 0, *[ff.TTM_OVERLAP] * 4, 0]
    _, reason = ff._window_contiguity(_ends(91, 91, 91, 116, 91, 91, 91), 4)
    assert reason.tolist() == [0, 0, 0, 0, ff.TTM_GAP, ff.TTM_GAP, ff.TTM_GAP, 0]
    _, reason = ff._window_contiguity(_ends(91, 91, 0, 182, 91, 91, 91), 4)
    assert reason[3] == ff.TTM_OVERLAP and reason[4] == ff.TTM_GAP and reason[7] == 0
    run, reason = ff._window_contiguity(_ends(182, 184, 150, 215, 216, 181), 2)
    assert reason.tolist() == [0, 0, 0, 0, 0, ff.TTM_GAP, 0]
    assert run.tolist() == [0, 1, 2, 3, 4, 0, 1]


def test_window_contiguity_without_period_ends():
    ends = _ends(91, 91, 91, 91, 91)
    ends.iloc[2] = pd.NaT
    _, reason = ff._window_contiguity(ends, 4)
    assert reason.tolist() == [0, 0, 0, ff.TTM_NO_PERIOD_END, ff.TTM_NO_PERIOD_END, ff.TTM_NO_PERIOD_END]
    assert set(ff.TTM_REASONS) == {ff.TTM_CONSECUTIVE, ff.TTM_GAP, ff.TTM_OVERLAP, ff.TTM_NO_PERIOD_END}
