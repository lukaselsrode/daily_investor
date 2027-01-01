"""D13 — PE, PB and market cap must use a price on the STATEMENTS' share basis.

The vendor divides past prices and dividends by a spin-off factor but leaves old share
counts and EPS as filed, so every cell before the spin-off looked too cheap by that factor.

The tests drive the REAL vector, scalar and snapshot-fill paths on the synthetic vendor of
test_price_level_contract: its `raw` close is the price on today's share basis, so before an
event of size k the price that traded was raw × k. Expected values are stated on that price.
"""

import json

import numpy as np
import pandas as pd
import pytest

from backtesting import pit_precompute as pit
from data.fundamental_features import (
    FundamentalsCache,
    add_fundamental_features,
    add_valuation_ratios_asof,
)
from data.pit_fundamentals import dividend_yield_asof, fundamentals_asof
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
from util import SCORING_PARAMS

vendor, frames = levels.vendor, levels.frames  # shared fixtures

K = 1.25
EVENT = pd.Timestamp("2024-09-03")  # between the 2024-08-15 and 2024-11-15 ex-dates
BETWEEN = pd.bdate_range("2024-09-02", "2024-09-30")
AFTER = pd.bdate_range("2024-12-02", "2024-12-30")
REL = 1e-3  # the anchors are read off rounded vendor yields


def _spin(vendor, symbol, *, k=K, event=EVENT, restated=False, evidence=True, raw=None,
          currency="USD", eps_ttm=EPS_TTM, rows=None, carried=None):
    """A payer whose share event of size k is in prices and adjDividend.

    carried: the factor the statements lack, where it is neither 1 nor k.
    restated=False: statements as filed (a spin-off). True: the vendor multiplied the old
    share counts by k (a restated event), so per-share figures are already on the price basis.
    """
    vendor.add(symbol, rows=_quarterly() if rows is None else rows, raw=raw, currency=currency,
               eps_ttm=eps_ttm, paid_ratio=lambda ex: k if ex < event else 1.0)
    root = vendor.root / "statements"
    inc_path, cf_path = (root / f"{kind}/{symbol}.json"
                         for kind in ("income-statement", "cash-flow-statement"))
    inc, cf = json.loads(inc_path.read_text()), json.loads(cf_path.read_text())
    for i, c in zip(inc, cf, strict=True):
        before = pd.Timestamp(i["date"]) < event
        i["weightedAverageShsOut"] = SHARES
        # one adjusted dollar a quarter; as paid, k dollars per as-filed share before the event
        per_share = (carried or (1.0 if restated else k)) if before else 1.0
        c["commonDividendsPaid"] = -per_share * SHARES if evidence else None
    inc_path.write_text(json.dumps(inc))
    cf_path.write_text(json.dumps(cf))


def _ratios(frames, symbol):
    return tuple(_col(frames, symbol, c) for c in ("pe_ratio", "pb_ratio", "dividend_yield"))


def _caps(panels, rows=slice(None, None, 5)):
    return panels["market_caps_daily"][rows, 0]


# ── the defect ──────────────────────────────────────────────────────────────────────────


def test_ratios_before_a_spin_off_use_the_price_that_traded(vendor, frames):
    _spin(vendor, "SPIN")
    panels = vendor.panels(["SPIN"])
    pe, pb, _ = _ratios(frames, "SPIN")
    assert pe == pytest.approx(100.0 * K / EPS_TTM, rel=REL)
    assert pb == pytest.approx(100.0 * K / BOOK_PER_SHARE, rel=REL)
    assert _caps(panels) == pytest.approx(100.0 * K * SHARES, rel=REL)


def test_scalar_helper_agrees_with_the_vector_path(vendor):
    _spin(vendor, "SPIN")
    out = fundamentals_asof("SPIN", ASOF, float(vendor.close["SPIN"][ASOF]))
    assert out["pe"] == pytest.approx(100.0 * K / EPS_TTM, rel=REL)
    assert out["pb"] == pytest.approx(100.0 * K / BOOK_PER_SHARE, rel=REL)
    assert out["market_cap"] == pytest.approx(100.0 * K * SHARES, rel=REL)


def test_snapshot_fill_repairs_cache_priced_rows_and_leaves_broker_prices(vendor):
    _spin(vendor, "SPIN")
    df = pd.DataFrame({"symbol": ["SPIN", "SPIN"], "current_price": [np.nan, 100.0 * K]})
    add_valuation_ratios_asof(df, ASOF, FundamentalsCache("research"))
    want = 100.0 * K / EPS_TTM
    assert df["pe_ratio"].to_numpy() == pytest.approx([want, want], rel=REL)


def test_two_events_are_settled_one_by_one(vendor, frames):
    """A spin-off followed by a restated 2:1 split: only the spin-off factor is put back."""
    split = pd.Timestamp("2025-09-02")
    _spin(vendor, "BOTH")
    path = vendor.root / "statements/dividends/BOTH.json"
    rows = json.loads(path.read_text())
    for r in rows:
        r["dividend"] *= 2.0 if pd.Timestamp(r["date"]) < split else 1.0
    path.write_text(json.dumps(rows))
    vendor.panels(["BOTH"])
    assert _ratios(frames, "BOTH")[0] == pytest.approx(100.0 * K / EPS_TTM, rel=REL)


def test_the_repaired_value_is_what_a_cache_fetched_that_day_gives(vendor, frames):
    """Hindsight is only a unit correction: the same company without the event on record
    (prices and dividends as they stood then) has the same PE, PB and yield."""
    _spin(vendor, "LATER")
    vendor.add("THEN", raw=pd.Series(100.0 * K, index=BARS), rows=_quarterly(amount=K))
    vendor.panels(["LATER", "THEN"])
    for later, then in zip(_ratios(frames, "LATER"), _ratios(frames, "THEN"), strict=True):
        assert later == pytest.approx(then, rel=REL)


# ── cells whose basis cannot be settled ─────────────────────────────────────────────────


def test_between_the_two_ex_dates_the_ratios_are_unavailable(vendor, frames):
    _spin(vendor, "SPIN")
    panels = vendor.panels(["SPIN"], BETWEEN)
    pe, pb, _ = _ratios(frames, "SPIN")
    assert np.isnan(pe).all() and np.isnan(pb).all() and np.isnan(_caps(panels)).all()


def test_no_evidence_masks_an_odd_factor(vendor, frames):
    _spin(vendor, "BLIND", evidence=False)
    vendor.panels(["BLIND"])
    assert np.isnan(_ratios(frames, "BLIND")[0]).all()


@pytest.mark.parametrize("split,spin", [(0.5, 1.908), (0.1, 10.7), (2.0, 0.515)])
def test_a_split_and_a_spin_off_that_cancel_are_not_a_small_event(vendor, frames, split, spin):
    """The recorded factor is the product. The statements carry the split only, so the ratios
    are off by the whole spin-off factor although the net step looks small."""
    assert abs(np.log(split * spin)) < 0.10
    _spin(vendor, "NET", k=split * spin, carried=spin)
    panels = vendor.panels(["NET"])
    pe, pb, _ = _ratios(frames, "NET")
    assert np.isnan(pe).all() and np.isnan(pb).all() and np.isnan(_caps(panels)).all()


def test_a_price_that_shows_the_drop_is_never_multiplied(vendor, frames):
    """adjDividend carries the factor but the cached close falls by it on the day: the
    price was not adjusted, so multiplying it would invent a premium."""
    raw = pd.Series(np.where(BARS < EVENT, 100.0 * K, 100.0), index=BARS)
    _spin(vendor, "DROP", raw=raw)
    vendor.panels(["DROP"])
    assert np.isnan(_ratios(frames, "DROP")[0]).all()


def test_a_masked_loss_maker_keeps_its_loss_marker(vendor, frames):
    _spin(vendor, "LOSS", evidence=False, eps_ttm=-EPS_TTM)
    vendor.panels(["LOSS"])
    assert (_ratios(frames, "LOSS")[0] < 0).all()


# ── what must not change (these hold on the prior tree too) ─────────────────────────────


def _unchanged(vendor, frames, symbol, dates=WINDOW):
    vendor.panels([symbol], dates)
    pe, pb, _ = _ratios(frames, symbol)
    assert pe == pytest.approx(100.0 / EPS_TTM, rel=REL)
    assert pb == pytest.approx(100.0 / BOOK_PER_SHARE, rel=REL)


def test_restated_statements_are_left_alone(vendor, frames):
    _spin(vendor, "RESTATED", restated=True)
    _unchanged(vendor, frames, "RESTATED")


@pytest.mark.parametrize("k", [2.0, 1.5, 0.1])
@pytest.mark.parametrize("restated", [True, False])
def test_plain_splits_are_left_alone_whatever_the_dividends_say(vendor, frames, k, restated):
    """On splits the vendor's adjDividend is itself wrong for some names (applied twice, or
    not at all), so the evidence must not move a price."""
    _spin(vendor, "SPLIT", k=k, restated=restated)
    _unchanged(vendor, frames, "SPLIT")


def test_after_the_event_nothing_changes(vendor, frames):
    _spin(vendor, "SPIN")
    _unchanged(vendor, frames, "SPIN", AFTER)


def test_a_small_unsettled_event_does_not_hide_the_ratio(vendor, frames):
    _spin(vendor, "SMALL", k=1.07, evidence=False)
    _unchanged(vendor, frames, "SMALL")


def test_a_small_event_inside_the_evidence_noise_does_not_hide_the_ratio(vendor, frames):
    """Evidence 9% away from the nearest basis settles nothing and contradicts nothing."""
    _spin(vendor, "NOISY", k=1.07, carried=1.17)
    _unchanged(vendor, frames, "NOISY")


def test_an_event_long_after_the_last_dividend_does_not_hide_the_ratio(vendor, frames):
    """Nothing dates such an event, so it says nothing about this window."""
    rows = [(ex, 1.0, "Quarterly") for ex in EX_DATES if ex < pd.Timestamp("2022-01-01")]
    _spin(vendor, "STALE", evidence=False, rows=rows)
    _unchanged(vendor, frames, "STALE")


def test_the_dividend_yield_carries_the_factor_on_both_sides(vendor, frames):
    _spin(vendor, "SPIN")
    vendor.add("PLAIN", rows=_quarterly())
    vendor.panels(["SPIN", "PLAIN"])
    assert _ratios(frames, "SPIN")[2] == pytest.approx(_ratios(frames, "PLAIN")[2], rel=REL)
    assert dividend_yield_asof("PLAIN", ASOF, float(vendor.close["PLAIN"][ASOF])) > 0


def test_live_features_never_read_the_statement_basis(vendor, monkeypatch):
    _spin(vendor, "SPIN")
    cache = FundamentalsCache()
    df = pd.DataFrame({"symbol": ["SPIN"]})
    monkeypatch.setattr(FundamentalsCache, "level", lambda *a: pytest.fail("live read a level"))
    if hasattr(FundamentalsCache, "statement_basis"):
        monkeypatch.setattr(
            FundamentalsCache, "statement_basis", lambda *a: pytest.fail("live read the basis"))
    add_fundamental_features(df, ASOF, cache)
    assert df["roe_ttm"].notna().all()


# ── the before arm and the log ──────────────────────────────────────────────────────────


def test_before_arm_reproduces_the_level_close_ratios(vendor, frames):
    _spin(vendor, "SPIN")
    pit.build_pit_factor_panels(
        ["SPIN"], WINDOW, vendor.prices(["SPIN"], WINDOW), ["S"], ["I"], None, None, 5,
        SCORING_PARAMS, statement_basis=False)
    assert _ratios(frames, "SPIN")[0] == pytest.approx(100.0 / EPS_TTM, rel=REL)


def test_cells_are_counted_by_reason(vendor, caplog):
    _spin(vendor, "SPIN")
    _spin(vendor, "BLIND", evidence=False)
    report: dict = {}
    with caplog.at_level("INFO", logger=pit.logger.name):
        vendor.panels(["SPIN", "BLIND"])
    line = next(m for m in caplog.messages if "statement share basis" in m)
    n = len(range(0, len(WINDOW), 5))
    assert f"'as_filed_repaired': {n}" in line and f"'undetermined': {n}" in line
    assert line.endswith(f"without PE/PB/market cap: {n}")
    df = pd.DataFrame({"symbol": ["SPIN", "BLIND"]})
    add_valuation_ratios_asof(df, ASOF, FundamentalsCache("research"), unit_report=report)
    assert report["statement_basis"]["as_filed_repaired"] == 1


def test_foreign_reporter_is_counted_not_changed(vendor, frames):
    """PE/PB are already unavailable for it; its market cap stays as it was."""
    _spin(vendor, "ADR", currency="EUR")
    panels = vendor.panels(["ADR"])
    assert np.isnan(_ratios(frames, "ADR")[0]).all()
    assert _caps(panels) == pytest.approx(100.0 * SHARES, rel=REL)
