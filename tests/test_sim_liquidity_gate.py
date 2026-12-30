"""
tests/test_sim_liquidity_gate.py — the simulator refuses buys the live liquidity gate refuses.

Live refuses a buy when trailing 21-day dollar volume (`dollar_vol_21d`) is below
`risk.min_dollar_volume` (portfolio/manager pre-filter + portfolio/risk). The simulator
had no such gate, so backtests bought names the account can never hold.

The floor is read from the live config; nothing here hardcodes it.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pytest

import backtesting.simulator as sim
from backtesting.regime_scope import slice_precomp
from backtesting.simulator import (
    _liquidity_gate,
    run_simulation,
    select_candidates,
    trailing_dollar_volume_panel,
)
from tests.test_regime_derisk_overlay import _N_STOCKS, _OPEN_CS, _make_precomp, _no_exit_params
from util import RISK_LIMITS

N_DAYS = 80
THIN = 0                 # stock index that never clears the floor
LATE = 1                 # stock index that turns liquid on _LIQUID_FROM
_LIQUID_FROM = 30        # a rebalance day (30 % 5 == 0) — where same-day lookahead would bite


@pytest.fixture
def floor(monkeypatch):
    """The live risk.min_dollar_volume; forced on only if the config has it off."""
    live = float(RISK_LIMITS.get("min_dollar_volume", 0.0))
    if live <= 0:
        live = 2_000_000.0
        monkeypatch.setitem(sim.RISK_LIMITS, "min_dollar_volume", live)
    return live


def _dollar_volume(floor: float) -> np.ndarray:
    dv = np.full((N_DAYS, _N_STOCKS), 5.0 * floor)
    dv[:, THIN] = 0.5 * floor
    dv[:_LIQUID_FROM, LATE] = 0.1 * floor
    # One day of this lifts the trailing-21 mean over the floor — but only from the NEXT row.
    dv[_LIQUID_FROM:, LATE] = 100.0 * floor
    return dv


def _precomp(floor: float, *, with_panel: bool = True):
    pc = _make_precomp(N_DAYS, np.linspace(300.0, 330.0, N_DAYS))
    dv = _dollar_volume(floor)
    # Static ADV (shares) — the warm-up fallback is ADV x price, so the two names that
    # start thin must be thin on that measure too.
    adv = pc.volume_arr.copy()
    adv[[THIN, LATE]] = 0.1 * floor / pc.prices[0, [THIN, LATE]]
    return pc._replace(
        volume_arr=adv,
        dollar_volume_daily=dv,
        dollar_vol_21d_daily=trailing_dollar_volume_panel(dv) if with_panel else None,
    )


def _bought(res) -> dict[str, int]:
    """symbol -> first day bought."""
    first: dict[str, int] = {}
    for t in res.trade_log:
        if t.side == "buy":
            first.setdefault(t.symbol, int(t.date))
    return first


def _run(pc):
    return run_simulation(
        pc, _no_exit_params(), starting_capital=5000.0, slippage_bps=0.0,
        weekly_contribution=100.0, rebalance_frequency_days=5,
        cs_params=_OPEN_CS, archetype_aware=False, scope="active_sleeve_compounding",
    )


class TestTrailingPanel:

    def test_window_constants_match_the_live_feature(self):
        from data.volume_features import _HORIZON_ROWS, _MIN_ROWS
        assert sim._DV21_WINDOW == _HORIZON_ROWS["dollar_vol_21d"]
        assert sim._DV21_MIN_ROWS == _MIN_ROWS["dollar_vol_21d"]

    def test_row_is_the_mean_of_the_prior_window_only(self):
        rng = np.random.default_rng(0)
        dv = rng.uniform(1e5, 1e7, size=(60, 3))
        panel = trailing_dollar_volume_panel(dv)
        w = sim._DV21_WINDOW
        for d in (w, 40, 59):
            np.testing.assert_allclose(panel[d], dv[d - w:d].mean(axis=0))

    def test_no_same_day_or_future_lookahead(self):
        rng = np.random.default_rng(1)
        dv = rng.uniform(1e5, 1e7, size=(60, 3))
        d = 40
        poisoned = dv.copy()
        poisoned[d:] *= 1e6          # change day d and everything after it
        np.testing.assert_array_equal(
            trailing_dollar_volume_panel(dv)[:d + 1],
            trailing_dollar_volume_panel(poisoned)[:d + 1],
        )

    def test_warmup_rows_are_nan(self):
        panel = trailing_dollar_volume_panel(np.ones((40, 2)))
        assert np.isnan(panel[:sim._DV21_MIN_ROWS]).all()
        assert np.isfinite(panel[sim._DV21_MIN_ROWS:]).all()


class TestGate:

    def test_share_adv_does_not_crowd_out_eligible_entry_percentile(self, floor, monkeypatch):
        pc = _precomp(floor)
        adv = np.ones_like(pc.prices, dtype=bool)
        adv[40, 2] = False
        pc = pc._replace(share_adv_mask_daily=adv)
        monkeypatch.setitem(sim.RISK_LIMITS, "min_dollar_volume", 0.0)
        scores = np.array([0.1, 0.2, 1.0, 0.6])
        cs = dict(_OPEN_CS, top_percentile=0.1, max_candidates=1)
        mask, diag = select_candidates(40, scores, pc, _no_exit_params(), cs)
        assert mask.tolist() == [False, False, False, True]
        assert diag.score_cutoff == pytest.approx(np.percentile([0.1, 0.2, 0.6], 90))

    def test_thin_name_fails_liquid_names_pass(self, floor):
        gate = _liquidity_gate(_precomp(floor), _LIQUID_FROM - 1, _N_STOCKS)
        assert not gate[THIN] and not gate[LATE]
        assert gate[2:].all()

    def test_gate_turns_on_the_day_after_volume_arrives(self, floor):
        pc = _precomp(floor)
        assert not _liquidity_gate(pc, _LIQUID_FROM, _N_STOCKS)[LATE], "same-day lookahead"
        assert _liquidity_gate(pc, _LIQUID_FROM + 1, _N_STOCKS)[LATE]

    def test_missing_panel_skips_the_gate(self, floor):
        pc = _precomp(floor)._replace(dollar_volume_daily=None, dollar_vol_21d_daily=None)
        assert _liquidity_gate(pc, 40, _N_STOCKS).all()

    def test_zero_floor_disables_the_gate(self, floor, monkeypatch):
        monkeypatch.setitem(sim.RISK_LIMITS, "min_dollar_volume", 0.0)
        assert _liquidity_gate(_precomp(floor), 40, _N_STOCKS).all()

    def test_warmup_rows_fall_back_to_static_adv_times_price(self, floor):
        # Day 0 of a full load has no trailing history; the day-0 deployment of starting
        # capital must still be gated, on the live ETL's ADV x price fallback.
        pc = _precomp(floor)
        assert np.isnan(pc.dollar_vol_21d_daily[0]).all()
        assert list(_liquidity_gate(pc, 0, _N_STOCKS)) == [False, False, True, True]

    def test_name_with_no_volume_data_fails_closed(self, floor):
        pc = _precomp(floor)
        dv = pc.dollar_volume_daily.copy()
        dv[:, 2:] = np.nan
        adv = pc.volume_arr.copy()
        adv[2] = np.nan                      # neither trailing volume nor ADV: unknown
        pc = pc._replace(volume_arr=adv, dollar_vol_21d_daily=trailing_dollar_volume_panel(dv))
        gate = _liquidity_gate(pc, 40, _N_STOCKS)
        assert not gate[2], "unknown liquidity must fail closed"
        assert gate[3], "missing trailing volume falls back to ADV x price"

    def test_sliced_window_keeps_pre_window_history(self, floor):
        """The panel is built on the full load, so window day 0 is already gated."""
        win = slice_precomp(_precomp(floor), slice(40, 70))
        gate = _liquidity_gate(win, 0, _N_STOCKS)
        assert not gate[THIN] and gate[LATE] and gate[2:].all()

    def test_select_candidates_applies_the_gate(self, floor):
        pc = _precomp(floor)
        scores = np.full(_N_STOCKS, 0.6)
        mask, _ = select_candidates(_LIQUID_FROM, scores, pc, _no_exit_params(), _OPEN_CS)
        assert list(mask) == [False, False, True, True]


class TestSimulationBuyPath:

    def test_buys_require_both_share_and_dollar_volume(self, floor):
        pc = _precomp(floor)
        adv = np.ones_like(pc.prices, dtype=bool)
        adv[:, 2] = False  # STK2 clears dollars only; STK0 clears shares only.
        assert "STK2" in _bought(_run(pc))
        first = _bought(_run(pc._replace(share_adv_mask_daily=adv)))
        assert "STK3" in first
        assert "STK2" not in first and "STK0" not in first

    def test_thin_name_is_never_bought(self, floor):
        first = _bought(_run(_precomp(floor)))
        assert "STK0" not in first
        assert {"STK2", "STK3"} <= set(first)

    def test_late_name_is_bought_only_after_its_volume_is_known(self, floor):
        first = _bought(_run(_precomp(floor)))
        assert first.get("STK1", N_DAYS) > _LIQUID_FROM

    def test_run_derives_the_panel_when_only_raw_volume_is_present(self, floor):
        first = _bought(_run(_precomp(floor, with_panel=False)))
        assert "STK0" not in first
        assert first.get("STK1", N_DAYS) > _LIQUID_FROM

    def test_without_dollar_volume_everything_is_buyable(self, floor):
        pc = _precomp(floor)._replace(dollar_volume_daily=None, dollar_vol_21d_daily=None)
        assert set(_bought(_run(pc))) == {"STK0", "STK1", "STK2", "STK3"}
