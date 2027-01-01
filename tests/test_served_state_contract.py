"""D09 — one served-state rule for every consumer of a statement timeline.

A timeline row is served at a date iff it is the latest event strictly before the date,
it is `_covered`, and the newest income period OF THE SERVED STATE (`_income_fd`) is at
most 400 days old. Under the research policy the contiguity rule (D07) keeps the last
consecutive year in force and re-stamps it at every later event, so a consumer that ages
the EVENT (`_fd`) instead never retires a held year.

`scripts/pit_factor_ic_peer3.py` did exactly that. The panel builder and the scalar
lookup did not. These tests pin the three to one rule, and pin two reporting contracts
parity asked for: the availability-basis log counts every served cell, and the
threshold recalibration script stays on the LIVE policy, because its thresholds gate
live scores (the one exception among the offline scripts).
"""

import ast
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import data.fundamental_features as ff
from data import fmp_client as fmp
from data.filing_availability import (
    AVAILABILITY_LIVE,
    AVAILABILITY_RESEARCH,
    BASIS_NAMES,
    BASIS_ORDER_CAP,
)
from data.fundamental_features import _MAX_FILING_AGE_DAYS, FundamentalsCache
from tests.test_ttm_contiguity import DAY, ENDS, LAG, PRICE, _panels, _quarterly, _row, _write

ROOT = Path(__file__).resolve().parents[1]
# Two missing quarters: every income event from quarter 7 to quarter 13 fails to close a
# consecutive year, so the year ending at quarter 5 is held across seven later filings.
HELD_K, GAPS = 5, {6, 10}


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(fmp, "_STMT_DIR", str(tmp_path / "statements"))
    monkeypatch.setattr(fmp, "_META_DIR", str(tmp_path / "meta"))
    monkeypatch.setattr(fmp, "_PRICE_DIR", str(tmp_path / "prices"))
    return tmp_path


def _scalar(tl, grid):
    """(served mask, roe_ttm) per date through the scalar lookup, one date at a time."""
    served, roe = [], []
    for date in grid:
        row = ff._timeline_row_asof(tl, pd.Timestamp(date))
        served.append(row is not None)
        roe.append(np.nan if row is None else float(row["roe_ttm"]))
    return np.array(served), np.array(roe)


def _capped_newest(cache):
    """A placeholder-stamped newest quarter whose cap comes from an OLD fiscal key that
    the vendor re-dated to a later period end: the capped row is the newest period."""
    rows = [_row(k, e) for k, e in enumerate(ENDS[:9])]
    rows[8] = _row(8, ENDS[8], filed=ENDS[8])
    rows.append(_row(0, ENDS[8] + 5 * DAY, filed=ENDS[8] + 40 * DAY,
                     fy=ENDS[0].year, period="Q1"))
    _write(cache, "CAPN", rows)
    return ENDS[8] + 40 * DAY  # the cap date


# ── the vector lookup is the scalar lookup ──────────────────────────────────────


@pytest.mark.parametrize("policy", [AVAILABILITY_LIVE, AVAILABILITY_RESEARCH])
@pytest.mark.parametrize("skip", [(), (6,), tuple(GAPS)])
def test_vector_lookup_equals_the_scalar_lookup_on_every_date(cache, policy, skip):
    _write(cache, "SYM", _quarterly(skip=set(skip)))
    tl = FundamentalsCache(policy).timeline("SYM")
    grid = pd.date_range(ENDS[0], ENDS[-1] + 500 * DAY, freq="D").to_numpy()
    served, pos = ff.timeline_rows_asof(tl, grid)
    want, roe = _scalar(tl, grid)
    np.testing.assert_array_equal(served, want)
    assert served.any() and (~served).any()
    np.testing.assert_array_equal(tl["roe_ttm"].to_numpy()[pos[served]], roe[served])


def test_vector_lookup_on_a_missing_timeline_serves_nothing():
    grid = pd.date_range("2021-01-01", periods=5).to_numpy()
    for tl in (None, pd.DataFrame()):
        served, pos = ff.timeline_rows_asof(tl, grid)
        assert not served.any() and len(pos) == len(grid)


def test_held_year_is_aged_from_its_own_income_period_not_from_the_event(cache):
    _write(cache, "HOLE", _quarterly(skip=GAPS))
    tl = FundamentalsCache(AVAILABILITY_RESEARCH).timeline("HOLE")
    held_from = ENDS[HELD_K] + LAG * DAY
    expiry = held_from + _MAX_FILING_AGE_DAYS * DAY
    # Later events exist inside and after the clock, each re-stamping the held state.
    later = tl.loc[(tl["_fd"] > held_from) & (tl["_income_fd"] == held_from), "_fd"]
    assert len(later) >= 4 and later.max() > expiry
    grid = pd.DatetimeIndex([expiry, expiry + DAY, later.max() + DAY]).to_numpy()
    served, _ = ff.timeline_rows_asof(tl, grid)
    assert served.tolist() == [True, False, False]


# ── the IC script's feature matrix ──────────────────────────────────────────────


def test_ic_script_never_reads_a_held_year_past_its_clock(cache):
    from scripts import pit_factor_ic_peer3 as ic

    _write(cache, "HOLE", _quarterly(skip=GAPS))
    _write(cache, "PLAIN", _quarterly())
    tl = FundamentalsCache(AVAILABILITY_RESEARCH).timeline("HOLE")
    grid = pd.date_range(ENDS[3], ENDS[-1] + 500 * DAY, freq="7D").to_numpy()
    mats = ic.build_feature_matrix(["HOLE", "PLAIN"], grid)

    want, roe = _scalar(tl, grid)
    got = mats["roe_ttm"][:, 0]
    np.testing.assert_array_equal(np.isfinite(got), want)
    np.testing.assert_array_equal(got[want], roe[want])
    # The defect: dates after the held year's clock ran out, with a newer event inside
    # 400 days. The old event-age test served the held year on every one of them.
    expiry = ENDS[HELD_K] + (LAG + _MAX_FILING_AGE_DAYS) * DAY
    reconnect = ENDS[14] + LAG * DAY  # quarters 11..14: the next consecutive year
    dark = (grid > np.datetime64(expiry)) & (grid <= np.datetime64(reconnect))
    assert dark.sum() >= 20 and not np.isfinite(got[dark]).any()
    # A regular filer is untouched by the rule.
    plain_tl = FundamentalsCache(AVAILABILITY_RESEARCH).timeline("PLAIN")
    plain_want, plain_roe = _scalar(plain_tl, grid)
    np.testing.assert_array_equal(mats["roe_ttm"][plain_want, 1], plain_roe[plain_want])
    assert not np.isfinite(mats["roe_ttm"][~plain_want, 1]).any()


def test_ic_script_matches_the_panel_builder_served_cells(cache):
    """Same grid, same cache policy: the IC matrix and the simulator panels agree on
    which cells of a gapped filer carry statements."""
    from scripts import pit_factor_ic_peer3 as ic

    _write(cache, "HOLE", _quarterly(skip=GAPS))
    grid = pd.date_range(ENDS[3], ENDS[-1] + 500 * DAY, freq="11D")
    mats = ic.build_feature_matrix(["HOLE"], grid.to_numpy())
    caps = _panels(["HOLE"], grid)["market_caps_daily"][:, 0]
    np.testing.assert_array_equal(np.isfinite(mats["roe_ttm"][:, 0]), np.isfinite(caps))


# ── the availability-basis log counts every served cell ─────────────────────────


def test_basis_log_counts_a_capped_newest_period(cache, caplog):
    cap_date = _capped_newest(cache)
    tl = FundamentalsCache(AVAILABILITY_RESEARCH).timeline("CAPN")
    assert int(tl["_income_basis"].iloc[-1]) == BASIS_ORDER_CAP  # the premise
    dates = pd.DatetimeIndex([cap_date - 20 * DAY, cap_date + DAY, cap_date + 30 * DAY])
    with caplog.at_level(logging.INFO, logger="backtesting.pit_precompute"):
        panels = _panels(["CAPN"], dates)
    basis = next(r.args for r in caplog.records if "PIT filing availability" in r.msg)
    if isinstance(basis, tuple):
        basis = basis[0]
    served = int(np.isfinite(panels["market_caps_daily"][:, 0]).sum())
    assert served == 3
    assert set(basis) == set(BASIS_NAMES.values())
    assert basis[BASIS_NAMES[BASIS_ORDER_CAP]] == 2
    assert sum(basis.values()) == served
    assert panels["market_caps_daily"][-1, 0] == PRICE * 1008.0  # the capped quarter


# ── the recalibration script scores what live scores ────────────────────────────


def _calls(tree, name):
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call)
            and getattr(n.func, "id", getattr(n.func, "attr", None)) == name]


def test_recalibration_script_names_the_live_policy():
    """Its thresholds gate live scores, so it must score with live's statement rows. The
    policy is spelled out: a bare default would not show that the choice is deliberate."""
    tree = ast.parse((ROOT / "scripts" / "recalibrate_peer3_thresholds.py").read_text())
    calls = _calls(tree, "add_fundamental_features")
    assert len(calls) == 1
    cache_arg = calls[0].args[2] if len(calls[0].args) > 2 else next(
        (k.value for k in calls[0].keywords if k.arg == "cache"), None)
    assert cache_arg is not None, "name the policy explicitly"
    assert ast.unparse(cache_arg) == "FundamentalsCache(AVAILABILITY_LIVE)"


# The one script whose output gates live scores.
_LIVE_POLICY_SCRIPTS = {"recalibrate_peer3_thresholds.py"}


def test_every_offline_script_that_builds_a_statement_cache_names_its_policy():
    """Research, except the listed live-gating script; a bare `FundamentalsCache()` never."""
    offenders = []
    for path in sorted((ROOT / "scripts").glob("*.py")):
        policy = "LIVE" if path.name in _LIVE_POLICY_SCRIPTS else "RESEARCH"
        for call in _calls(ast.parse(path.read_text()), "FundamentalsCache"):
            if ast.unparse(call) != f"FundamentalsCache(AVAILABILITY_{policy})":
                offenders.append(f"{path.name}: {ast.unparse(call)}")
        for call in _calls(ast.parse(path.read_text()), "add_fundamental_features"):
            if len(call.args) < 3 and not any(k.arg == "cache" for k in call.keywords):
                offenders.append(f"{path.name}: {ast.unparse(call)}")
    assert offenders == []
