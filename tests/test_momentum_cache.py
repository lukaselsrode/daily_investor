"""Exact raw momentum reuse across simulations, never across searches."""

from dataclasses import asdict
from unittest.mock import patch

import numpy as np
import pytest

from backtesting import search_workspace as workspace
from backtesting import simulator as sim
from backtesting.regime_scope import slice_precomp
from tests.test_backtest_fixes import _make_precomp, _sim_kwargs
from tuning.constants import _current_params


def _panel():
    rng = np.random.default_rng(11)
    shape = (12, 8)
    pc = _make_precomp(
        *shape,
        prices=rng.uniform(80, 120, shape),
        rs_3m_daily=rng.normal(size=shape),
        rs_6m_daily=rng.normal(size=shape),
        ret_3m_daily=rng.normal(size=shape),
        vol_3m_daily=rng.random(shape),
        return_1m_daily=rng.normal(size=shape),
        ret_5d_daily=rng.normal(size=shape),
        position_52w_daily=rng.random(shape),
        above_50dma_daily=rng.random(shape) > 0.5,
        above_200dma_daily=rng.random(shape) > 0.5,
        rel_volume_daily=rng.random(shape),
        tradeable_mask_daily=np.ones(shape, bool),
        has_position_52w_daily=np.ones(shape, bool),
    )
    pc.rs_3m_daily[:, :2] = 0.3  # ties
    pc.vol_3m_daily[:, 2] = np.nan
    pc.rel_volume_daily[:, 3] = np.nan
    pc.tradeable_mask_daily[:, -1] = False
    return pc


def _params():
    params = _current_params().copy()
    params[102] = 0.25
    return params


def _track_multifactor():
    return patch.object(
        sim, "_momentum_score_multifactor_vec", wraps=sim._momentum_score_multifactor_vec
    )


def test_raw_reuse_is_scoped_immutable_and_excludes_residual_blend():
    pc, p = _panel(), _params()
    p[:4] = [0, 0, 0, 1]
    p[47:50] = 0
    expected = sim._momentum_score_at_day(pc, p, 0)
    assert expected[-1] == -1.0
    with _track_multifactor() as scorer:
        with pytest.raises(RuntimeError, match="search aborted"), workspace.reuse_ranks():
            raw = sim._momentum_score_at_day(pc, p, 0)
            with workspace.reuse_ranks():
                p[49] = 0.5  # residual is zero before its formation window
                composite = sim.score_stocks_at_day(pc, p, 0)
                np.testing.assert_array_equal(composite, expected * 0.5)
                assert scorer.call_count == 1
            with pytest.raises(ValueError):
                raw[0] = 42
            with pytest.raises(ValueError):
                raw.setflags(write=True)
            np.testing.assert_array_equal(sim._momentum_score_at_day(pc, p, 0), expected)
            raise RuntimeError("search aborted")
        assert sim._momentum_score_at_day(pc, p, 0).flags.writeable
        with workspace.reuse_ranks():
            np.testing.assert_array_equal(sim._momentum_score_at_day(pc, p, 0), expected)
        assert scorer.call_count == 3


def test_exact_weight_penalty_and_clamp_invalidation(monkeypatch):
    pc, p = _panel(), _params()
    cfg = sim.MOMENTUM_INPUT_PARAMS
    with workspace.reuse_ranks(), _track_multifactor() as scorer:

        def check_miss():
            before = scorer.call_count
            actual = sim._momentum_score_at_day(pc, p, 0)
            assert scorer.call_count == before + 1
            np.testing.assert_array_equal(sim._momentum_score_at_day(pc, p.copy(), 0), actual)
            assert scorer.call_count == before + 1

        check_miss()
        for slot in (10, 11, 12, 13, 14, 15, 102):
            p[slot] = np.nextafter(p[slot], np.inf)
            check_miss()
        for key in (*cfg["penalties"], "clamp_low", "clamp_high"):
            block = cfg if key.startswith("clamp") else cfg["penalties"]
            monkeypatch.setitem(block, key, float(np.nextafter(block[key], np.inf)))
            check_miss()


def test_window_rows_mutations_and_missing_panels_match_uncached():
    pc, p = _panel(), _params()
    windows = [slice_precomp(pc, slice(i, i + 4)) for i in (0, 3)]
    reference = sim._momentum_score_multifactor_vec
    with workspace.reuse_ranks(), _track_multifactor() as scorer:

        def check(view):
            expected = reference(0, view, sim._mom_weights_with_rel_volume(p))
            before = scorer.call_count
            for _ in range(2):
                actual = sim._momentum_score_at_day(view, p, 0)
                assert actual.tobytes() == expected.tobytes()
            assert scorer.call_count == before + 1

        for window in windows:
            check(window)
        # The same source day at another window offset needs no new calculation.
        sim._momentum_score_at_day(windows[0], p, 3)
        assert scorer.call_count == 2
        for name in (
            "rs_3m_daily",
            "rs_6m_daily",
            "ret_3m_daily",
            "vol_3m_daily",
            "return_1m_daily",
            "ret_5d_daily",
            "position_52w_daily",
            "above_50dma_daily",
            "above_200dma_daily",
            "rel_volume_daily",
            "tradeable_mask_daily",
        ):
            panel = getattr(pc, name)
            panel[3, 0] = not panel[3, 0] if panel.dtype == bool else np.nan
            check(windows[1])  # mutation through an alias of the same view
        missing = pc._replace(rs_3m_daily=None, rel_volume_daily=None, tradeable_mask_daily=None)
        check(missing)
        check(missing._replace(rs_3m_daily=np.full(pc.prices.shape, np.nan)))


def test_warmup_uses_its_own_inputs_and_settings(monkeypatch):
    pc, p = _panel()._replace(ret_3m_daily=None), _params()
    mp = sim.MOMENTUM_WARMUP_PARAMS
    monkeypatch.setattr(sim, "_MBIN_SCORES", sim._MBIN_SCORES.copy())
    reference = sim._momentum_score_warmup_vec
    with (
        workspace.reuse_ranks(),
        patch.object(sim, "_momentum_score_warmup_vec", wraps=reference) as scorer,
    ):

        def check():
            expected = reference(
                pc.bin_indices_daily[0],
                pc.has_position_52w_daily[0],
                pc.position_52w_daily[0],
                pc.return_1m_daily[0],
                sim._MBIN_SCORES,
            )
            before = scorer.call_count
            np.testing.assert_array_equal(sim._momentum_score_at_day(pc, p, 0), expected)
            p[10:16] += 1  # not a warm-up input
            np.testing.assert_array_equal(sim._momentum_score_at_day(pc, p, 0), expected)
            assert scorer.call_count == before + 1

        check()
        pc.bin_indices_daily[0, 0] = 2
        check()
        sim._MBIN_SCORES[2] += 0.5
        check()
        pc.has_position_52w_daily[0, 1] = False
        check()
        pc.position_52w_daily[0, 0] = 0.01
        check()
        pc.return_1m_daily[0, 0] = 0.3
        check()
        for key in mp:
            if key.startswith("return_1m_"):
                monkeypatch.setitem(mp, key, mp[key] + 0.1)
                check()


def test_cache_byte_bound_counts_input_snapshots(monkeypatch):
    pc, p = _panel(), _params()
    # One output alone fits; its immutable input snapshot must count too.
    monkeypatch.setattr(workspace, "_MOMENTUM_LIMIT", pc.prices[0].nbytes)
    with workspace.reuse_ranks(), _track_multifactor() as scorer:
        for _ in range(2):
            sim._momentum_score_at_day(pc, p, 0)
        assert scorer.call_count == 2


def test_cache_stops_admitting_at_entry_bound(monkeypatch):
    pc, p = _panel(), _params()
    monkeypatch.setattr(workspace, "_MOMENTUM_ENTRIES", 1)
    with workspace.reuse_ranks(), _track_multifactor() as scorer:
        for day in (0, 1, 1, 0):
            sim._momentum_score_at_day(pc, p, day)
        assert [c.args[0] for c in scorer.call_args_list] == [0, 1, 1]


def test_cached_rebalances_preserve_full_simulation():
    pc, p = _panel(), sim.get_default_params()  # legacy vector, no slot 102
    kwargs = _sim_kwargs(rebalance_frequency_days=3, weekly_contribution=250)
    expected = sim.run_simulation(pc, p, **kwargs)
    assert expected.trades_made > 0
    with workspace.reuse_ranks(), _track_multifactor() as scorer:
        for _ in range(2):
            actual = sim.run_simulation(pc, p, **kwargs)
            np.testing.assert_equal(asdict(actual), asdict(expected))
        assert [c.args[0] for c in scorer.call_args_list] == [0, 3, 6, 9]
