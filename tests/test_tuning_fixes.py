"""
tests/test_tuning_fixes.py — regression coverage for the tuning-layer bug fixes.

Covers:
  1. apply_config_params round-trips EVERY tuned slot (the writer previously dropped
     candidate-filter / exit-floor / opportunity-cost / rebalance slots, so a tuned
     preset vector validated one config and persisted another).
  1b. random_tune._IDX_TO_CONFIG_PATH covers every slot, so best_weights_yaml emits
     real nested config paths instead of invalid flat keys.
  2. Score-weight normalization is gate-equivalent without threshold rescaling,
     because the simulator itself normalizes raw weights before composing the score.
  3. run_auto_tune / ParameterTuner.auto_tune gate the OOS report at the scope the
     parameters were tuned at (previously always "overall_strategy").
  4. Legacy random-tune path evaluates all candidates AND the current-config baseline
     on one shared seed (identical windows — paired comparison).
  5. Staged tune trains on the leading segment only, accepts a stage only when it
     improves on BOTH the tuning windows and a disjoint-seed re-evaluation, and
     validate_full_windowed scans tuning-disjoint windows (terminal holdout + offset
     seeds), with an honest residual-overlap note when no horizon fits the holdout.
  6. a) crashing configs are penalized (not scored 0.0, which outranked valid
        negative robust scores); b) _effective_bounds clamps config bounds on BOTH
        sides; c) AutoTuneResult.config_written mirrors the actual write predicate.
"""

import importlib
import os
import shutil
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pytest
import yaml

from backtesting.types import SimResult


def _sim(total_return=0.12, sharpe=0.80, calmar=1.2, max_drawdown=-0.08, trades=40) -> SimResult:
    return SimResult(
        final_value=11_200.0,
        total_return=total_return,
        sharpe=sharpe,
        calmar=calmar,
        max_drawdown=max_drawdown,
        trades_made=trades,
    )


# ---------------------------------------------------------------------------
# Fix 1 — apply_config_params round-trips every tuned slot
# ---------------------------------------------------------------------------

def _perturbed_full_vector(tc):
    """A full params vector with EVERY slot perturbed from the live config, built to
    be a fixed point of the writer's coercions (normalized weight groups, 4-decimal
    floats, ints for count/day slots, 0/1 booleans, harvest > trim + 0.01)."""
    cur = tc._current_params().copy()
    target = cur.copy()
    by_path = dict(tc._CONFIG_PATH_TO_PARAM_IDX)

    explicit = {
        # normalized score-weight group (sums to 1.0 — fixed point of normalization)
        "score_weights.value":    0.30,
        "score_weights.quality":  0.30,
        "score_weights.income":   0.20,
        "score_weights.momentum": 0.20,
        "index_pct":        0.70,   # above risk.min_index_pct so the clamp is a no-op
        "metric_threshold": 1.00,
        "sell_rules.take_profit_pct":       0.90,
        "sell_rules.sell_weak_value_below": 0.20,
        "sell_rules.trailing_stop_pct":    -0.20,
        "scoring.factors.value.pe_weight":  0.60,
        # normalized momentum sub-weight group (sums to 1.0 INCLUDING the appended
        # peer-2 rel_volume slot — the writer normalizes all 7 together)
        "scoring.momentum_inputs.weights.rs_3m":           0.25,
        "scoring.momentum_inputs.weights.rs_6m":           0.25,
        "scoring.momentum_inputs.weights.risk_adj_3m":     0.15,
        "scoring.momentum_inputs.weights.trend_structure": 0.10,
        "scoring.momentum_inputs.weights.return_1m":       0.05,
        "scoring.momentum_inputs.weights.return_5d":       0.10,
        "scoring.momentum_inputs.weights.rel_volume":      0.10,
        # peer-2 value sector-benchmark blend (generic tail writer, 4-dec float)
        "scoring.factors.value.benchmark_blend":           0.20,
        # candidate-filter slots 40-42
        "candidate_selection.top_percentile":     0.25,
        "candidate_selection.min_quality_score":  0.50,
        "candidate_selection.min_momentum_score": 0.20,
        # position-sizing slots 43-45 (counts are ints)
        "risk.max_single_position_pct":       0.13,
        "risk.max_buys_per_rebalance":        6.0,
        "candidate_selection.max_candidates": 15.0,
        # regime / scoring blend slots 46-49
        "regime.bullish.momentum_tilt":          0.20,
        "regime.defensive.mean_reversion_blend": 0.10,
        "scoring.quality_low_vol_blend":         0.15,
        "scoring.momentum_residual_blend":       0.25,
        # DAE soft-exit floor slots 50-53
        "exit_decision.hard_exit_score_below":          0.30,
        "exit_decision.positive_momentum_review_floor": 0.05,
        "exit_decision.strong_quality_review_floor":    0.60,
        "exit_decision.thesis_intact_review_floor":     0.50,
        # opportunity-cost slots 54-56 (stall days is an int)
        "exit_decision.opportunity_cost.stall_max_days":          90.0,
        "exit_decision.opportunity_cost.reclaim_band":            0.05,
        "exit_decision.opportunity_cost.progress_momentum_floor": 0.20,
        # rebalance / cooldown slots 57-59 (all ints)
        "backtest.rebalance_frequency_days":    7.0,
        "backtest.cooldown_days_after_sell":    4.0,
        "backtest.cooldown_days_after_stopout": 10.0,
        # contribution-timing slots 72-79 (last group)
        "contribution_timing.multiplier.dip_sensitivity":      1.50,
        "contribution_timing.multiplier.neutral_dip_score":    0.40,
        "contribution_timing.multiplier.min_multiplier":       0.60,
        "contribution_timing.multiplier.max_multiplier":       2.50,
        "contribution_timing.dip_signal.weights.return_1w":    0.30,
        "contribution_timing.dip_signal.weights.return_1m":    0.30,
        "contribution_timing.dip_signal.weights.drawdown_20d": 0.25,
        "contribution_timing.dip_signal.weights.drawdown_60d": 0.10,
    }
    for path, val in explicit.items():
        target[by_path[path]] = val

    # archetype lifecycle + policy-switch boolean slots
    for arch in tc._ARCH_KEYS:
        trim_i = by_path[f"archetype_management.{arch}.trim_profit_threshold"]
        harv_i = by_path[f"archetype_management.{arch}.harvest_profit_threshold"]
        trail_i = by_path[f"archetype_management.{arch}.trailing_stop_pct"]
        hold_i = by_path[f"archetype_management.{arch}.minimum_hold_days"]
        target[trim_i] = round(float(cur[trim_i]) + 0.02, 4)
        target[harv_i] = round(float(target[trim_i]) + 0.30, 4)  # > trim + 0.01 sanity
        target[trail_i] = -0.15 if abs(float(cur[trail_i]) + 0.15) > 1e-9 else -0.16
        target[hold_i] = float(round(float(cur[hold_i])) + 3)
        for bfield, _suffix in tc._ARCH_BOOL_FIELDS:
            bi = by_path[f"archetype_management.{arch}.{bfield}"]
            target[bi] = 1.0 - round(float(cur[bi]))
    return cur, target


def test_apply_config_params_round_trips_every_slot(tmp_path):
    import core.paths
    import tuning.constants as tc
    import util
    from tuning import reports

    src_cfg = str(core.paths.CONFIG_FILE)
    tmp_cfg = tmp_path / "config.yaml"
    shutil.copy(src_cfg, tmp_cfg)

    cur, target = _perturbed_full_vector(tc)
    names = list(tc.PARAM_NAMES)
    # ETF-allocation slots are written by apply_etf_allocation_params (NOT this generic
    # active-stock writer), so exclude them from this round-trip — they have their own test.
    _etf_idx = tc._etf_weight_slot_indices() | {tc._ETF_ENABLED_SLOT}
    unperturbed = [
        names[i] for i in range(len(target))
        if i not in _etf_idx and abs(target[i] - cur[i]) < 1e-9
    ]
    assert not unperturbed, (
        f"test setup must perturb every slot to detect drops; equal to current config: "
        f"{unperturbed} — adjust _perturbed_full_vector"
    )

    orig_reports_cfg = reports.CONFIG_FILE
    reports.CONFIG_FILE = str(tmp_cfg)
    try:
        reports.apply_config_params(target)
    finally:
        reports.CONFIG_FILE = orig_reports_cfg

    # Reload the written config through the SAME loader chain the tuner uses to BUILD
    # vectors: util module constants → tuning.constants._current_params().
    core.paths.CONFIG_FILE = str(tmp_cfg)
    try:
        importlib.reload(util)
        importlib.reload(tc)
        reloaded = tc._current_params()
        reloaded_names = list(tc.PARAM_NAMES)
    finally:
        core.paths.CONFIG_FILE = src_cfg
        importlib.reload(util)
        importlib.reload(tc)

    assert reloaded_names == names
    assert len(reloaded) == len(target)
    mismatches = {
        names[i]: {"written": float(target[i]), "reloaded": float(reloaded[i])}
        for i in range(len(target))
        if i not in _etf_idx and abs(float(reloaded[i]) - float(target[i])) > 1e-6
    }
    assert not mismatches, f"slots dropped or mangled by apply_config_params: {mismatches}"


# ---------------------------------------------------------------------------
# Fix 1b — best_weights_yaml emits real nested config paths for every slot
# ---------------------------------------------------------------------------

def test_best_weights_yaml_nests_extended_slots():
    from backtesting.random_walk import RandomWindowSummary
    from tuning.constants import _CONFIG_PATH_TO_PARAM_IDX, PARAM_NAMES
    from tuning.random_tune import _IDX_TO_CONFIG_PATH, RandomTuneResult, WeightCandidate

    # The export mapping covers EVERY slot with its canonical config path.
    assert set(_IDX_TO_CONFIG_PATH) == set(range(len(PARAM_NAMES)))
    assert set(_IDX_TO_CONFIG_PATH.values()) == set(_CONFIG_PATH_TO_PARAM_IDX)

    paths = [
        "candidate_selection.top_percentile",
        "exit_decision.hard_exit_score_below",
        "backtest.rebalance_frequency_days",
    ]
    idxs = [_CONFIG_PATH_TO_PARAM_IDX[p] for p in paths]
    names = [PARAM_NAMES[i] for i in idxs]
    values = np.array([0.25, 0.31, 7.0])
    full = np.zeros(len(PARAM_NAMES))
    for i, v in zip(idxs, values):
        full[i] = v
    cand = WeightCandidate(
        sample_id=0,
        active_values=values,
        active_names=names,
        full_params=full,
        summary=RandomWindowSummary(n_windows=3, window_days=20, params_used=full.copy()),
        robust_score=0.1,
    )
    res = RandomTuneResult(
        n_samples=1, n_windows=3, window_days=20, seed=1,
        active_param_names=names, candidates=[cand], best_candidate=cand,
    )
    parsed = yaml.safe_load(res.best_weights_yaml())
    assert parsed["candidate_selection"]["top_percentile"] == pytest.approx(0.25)
    assert parsed["exit_decision"]["hard_exit_score_below"] == pytest.approx(0.31)
    assert parsed["backtest"]["rebalance_frequency_days"] == pytest.approx(7.0)
    # No invalid flat top-level keys (the old behavior emitted e.g. `cs_top_percentile:`).
    assert all(not k.startswith(("cs_", "ef_", "rb_", "oc_", "ps_")) for k in parsed)


# ---------------------------------------------------------------------------
# Fix 2 — weight normalization is gate-equivalent without threshold rescaling
# ---------------------------------------------------------------------------

def test_score_weight_normalization_is_gate_equivalent(tmp_path, monkeypatch):
    """The simulator normalizes raw score weights before composing the score, so the
    gate the optimizer validates is normalized_weights·scores >= raw_threshold. The
    writer persists normalized weights with the UNSCALED threshold — and that written
    config reproduces the exact buy-gate decisions of the validated raw vector."""
    import tuning.constants as tc
    from backtesting.simulator import _regime_tilted_weights
    from tuning import reports

    raw = np.array([0.20, 0.10, 0.12, 0.08])  # raw weights summing to 0.5 — NOT normalized
    sum_raw = float(raw.sum())
    assert sum_raw == pytest.approx(0.5)

    base = tc._current_params().copy()
    base[:4] = raw
    threshold = float(base[5])

    # 1. The simulator's weight pipeline normalizes (precomp untouched for len<=46 vectors).
    sim_w = _regime_tilted_weights(raw, base[:16], None, 0)
    np.testing.assert_allclose(sim_w, raw / sum_raw)

    # 2. The writer persists normalized weights and the threshold UNCHANGED.
    src_cfg = os.path.join(os.path.dirname(__file__), "..", "cfg", "config.yaml")
    tmp_cfg = tmp_path / "config.yaml"
    shutil.copy(src_cfg, tmp_cfg)
    monkeypatch.setattr(reports, "CONFIG_FILE", str(tmp_cfg))
    reports.apply_config_params(base)
    with open(tmp_cfg) as f:
        written = yaml.safe_load(f)
    w = written["score_weights"]
    written_w = np.array([w["value"], w["quality"], w["income"], w["momentum"]])
    np.testing.assert_allclose(written_w, raw / sum_raw, atol=1e-4)
    assert written["metric_threshold"] == pytest.approx(threshold, abs=1e-4)

    # 3. Gate equivalence on an arbitrary factor-score cross-section: the simulator
    #    re-normalizes the written weights (a no-op), so composite >= threshold
    #    decisions match the validated raw-vector run exactly.
    rng = np.random.default_rng(0)
    scores = rng.normal(loc=threshold, scale=1.0, size=(4, 256))
    relived_w = _regime_tilted_weights(written_w, base[:16], None, 0)
    validated_gate = (sim_w @ scores) >= threshold
    written_gate = (relived_w @ scores) >= threshold
    assert np.array_equal(validated_gate, written_gate)


# ---------------------------------------------------------------------------
# Fix 3 — OOS gating happens at the scope the parameters were tuned at
# ---------------------------------------------------------------------------

def test_run_auto_tune_gates_at_tuned_scope(monkeypatch):
    import tuning.constants as tc
    import tuning.tuner as tt

    captured = {}

    def fake_report(precomp, params, train_sl, val_sl, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(validation_result=_sim(), validation_benchmark_return=0.0)

    p = tc._current_params()
    monkeypatch.setattr(tt, "run_backtest_report", fake_report)
    monkeypatch.setattr(tt, "_run_single", lambda *a, **k: (p.copy(), _sim()))
    monkeypatch.setattr(tt, "run_simulation", lambda *a, **k: _sim())
    # The paired random-window and multi-horizon gates would need real precomps;
    # this test only checks the scope plumbing of the split-gate report calls.
    monkeypatch.setattr(tt, "paired_random_window_gate", lambda *a, **k: (True, [], {}))
    monkeypatch.setattr(tt, "multi_horizon_confirm", lambda *a, **k: (True, [], []))
    fake_precomp = MagicMock()
    fake_precomp.mode = "test"
    fake_precomp.lookahead_bias_level = "low"
    monkeypatch.setattr(tt, "load_and_precompute", lambda *a, **k: fake_precomp)

    tt.run_auto_tune(n_days=90, scope="active_sleeve_compounding", apply=False)
    assert captured.get("scope") == "active_sleeve_compounding"

    captured.clear()
    tt.run_auto_tune(n_days=90, apply=False)  # plain run keeps the default scope
    assert captured.get("scope") == "overall_strategy"


def _patch_auto_tune_revalidation(monkeypatch, validator_result=(True, [])):
    """Patch ParameterTuner.auto_tune's collaborator: a run_auto_tune that, like the
    real one, stashes its gate outcome. Returns (tuner_module, captured)."""
    import tuning.constants as tc
    import tuning.tuner as tt

    p = tc._current_params()
    raw = (p, _sim(), _sim(), _sim(), p, p + 0.01)

    def fake_run_auto_tune(**k):
        tt._LAST_GATE_OUTCOME = validator_result
        return raw

    monkeypatch.setattr(tt, "run_auto_tune", fake_run_auto_tune)
    monkeypatch.setattr(tt, "_LAST_GATE_OUTCOME", None)  # restored after the test
    return tt, {}


# ---------------------------------------------------------------------------
# Fix 4 — legacy random tune: shared windows for all candidates + baseline
# ---------------------------------------------------------------------------

def test_legacy_random_tune_shares_windows_across_candidates_and_baseline(monkeypatch):
    import tuning.constants as tc
    import tuning.random_tune as rt
    from backtesting.random_walk import RandomWindowSummary

    seeds = []

    def fake_rwb(precomp, params, **kwargs):
        seeds.append(kwargs["seed"])
        return RandomWindowSummary(
            n_windows=kwargs["n_windows"],
            window_days=kwargs["window_days"],
            params_used=np.asarray(params).copy(),
            median_excess_return=0.01,
            pct_beating_benchmark=0.5,
            robust_score=0.1,
        )

    monkeypatch.setattr(rt, "random_window_backtest", fake_rwb)
    precomp = SimpleNamespace(prices=np.zeros((300, 4)))
    res = rt.run_random_weight_tune(
        precomp,
        base_params=tc._current_params().copy(),
        n_samples=4,
        n_windows=3,
        window_days=30,
        seed=123,
    )
    assert len(seeds) == 5, "4 candidates + the current-config baseline"
    assert set(seeds) == {123}, (
        "all candidates AND the baseline must share one seed (identical windows) so "
        "ranking deltas are paired, not window luck"
    )
    assert res.current_summary is not None


# ---------------------------------------------------------------------------
# Fix 5 — staged tune: leading-segment training + disjoint-seed acceptance,
#          validation on tuning-disjoint windows
# ---------------------------------------------------------------------------

def _staged_tune_scaffold(monkeypatch, cand_check_score):
    import tuning.constants as tc
    import tuning.interaction_screen as iscr
    import tuning.robust_scan as rs
    import tuning.staged_tune as st
    from tuning.interaction_screen import MarginalResult

    train_obj = SimpleNamespace(tag="train")
    slices = []
    monkeypatch.setattr(
        st, "_slice_window_precomp",
        lambda precomp, s: (slices.append(s), train_obj)[1],
    )

    cand = tc._current_params().copy()
    cand[6] = round(float(cand[6]) + 0.05, 4)

    def fake_scan(precomp, params=None, run_matrix=None, scope="active_sleeve_compounding",
                  regime_scope="all", **kwargs):
        assert precomp is train_obj, "tuning + acceptance checks must only see the train segment"
        shifted = int(run_matrix[0]["seed"]) >= st._VALIDATION_SEED_OFFSET
        is_cand = abs(float(params[6]) - float(cand[6])) < 1e-9
        table = {
            (False, False): 0.10,             # baseline on the tuning windows
            (True, False):  0.10,             # baseline on the disjoint-seed windows
            (False, True):  0.50,             # candidate looks great on tuning windows
            (True, True):   cand_check_score,  # candidate on the disjoint-seed windows
        }
        return SimpleNamespace(overall_robust_score=table[(shifted, is_cand)])

    monkeypatch.setattr(rs, "run_robust_scan", fake_scan)

    calls: list[str] = []

    def fake_tune_subset(precomp, preset, run_matrix, scope, maxiter, popsize,
                         seed=42, baseline=None, regime_scope="all",
                         checkpoint_cb=None, x0=None, max_seconds=None, **_kw):
        assert precomp is train_obj
        calls.append(preset)
        if checkpoint_cb is not None:      # exercise the generation-level hook
            checkpoint_cb(1, np.array([float(cand[6])]), -0.5)
        if _boom.get(preset):
            raise RuntimeError(f"simulated kill during {preset}")
        return MarginalResult(name=preset, score=0.5, params=cand.copy(), active=[6])

    _boom: dict[str, bool] = {}
    monkeypatch.setattr(iscr, "_tune_subset", fake_tune_subset)
    return st, tc, cand, slices, calls, _boom


def test_run_staged_tune_rejects_stage_that_fails_disjoint_seed_check(monkeypatch):
    st, tc, cand, slices, _calls, _boom = _staged_tune_scaffold(monkeypatch, cand_check_score=0.05)
    precomp = SimpleNamespace(prices=np.zeros((100, 2)))
    run_matrix = [{"horizon_days": 20, "seed": 1, "n_windows": 3}]

    out = st.run_staged_tune(precomp, ["active_exit_ladder"], run_matrix)
    # tuning restricted to the leading train_frac (70%) of the history
    assert slices[0] == slice(0, 70)
    # improvement on the tuning windows alone (0.5 > 0.1) is NOT enough: the
    # disjoint-seed re-evaluation regressed (0.05 < 0.1) → seed noise → rejected.
    assert out.stages and out.stages[0].accepted is False
    assert out.accepted_clusters == []
    np.testing.assert_allclose(out.final_params, tc._current_params())


def test_run_staged_tune_accepts_stage_confirmed_on_disjoint_seeds(monkeypatch):
    st, tc, cand, slices, _calls, _boom = _staged_tune_scaffold(monkeypatch, cand_check_score=0.40)
    precomp = SimpleNamespace(prices=np.zeros((100, 2)))
    run_matrix = [{"horizon_days": 20, "seed": 1, "n_windows": 3}]

    out = st.run_staged_tune(precomp, ["active_exit_ladder"], run_matrix)
    assert out.stages and out.stages[0].accepted is True
    assert out.accepted_clusters == ["active_exit_ladder"]
    np.testing.assert_allclose(out.final_params, cand)


# ---------------------------------------------------------------------------
# Fix 7 — staged tune checkpoint / resume (a 39h standard-profile run was killed
#         on 2026-08-06 having persisted nothing; a single cluster can outlast a day)
# ---------------------------------------------------------------------------

def _ckpt_env(monkeypatch, tmp_path):
    """Redirect the checkpoint store to a temp dir."""
    import tuning.checkpoint as ck
    monkeypatch.setattr(ck, "checkpoint_dir", lambda: tmp_path)
    return ck


def test_checkpoint_written_per_stage_and_resume_skips_completed(monkeypatch, tmp_path):
    st, tc, cand, _slices, calls, boom = _staged_tune_scaffold(monkeypatch, cand_check_score=0.40)
    ck = _ckpt_env(monkeypatch, tmp_path)
    precomp = SimpleNamespace(prices=np.zeros((100, 2)))
    run_matrix = [{"horizon_days": 20, "seed": 1, "n_windows": 3}]
    clusters = ["active_momentum_engine", "active_exit_ladder"]

    # First attempt dies inside the SECOND cluster (simulating the kill).
    boom["active_exit_ladder"] = True
    with pytest.raises(RuntimeError):
        st.run_staged_tune(precomp, clusters, run_matrix, checkpoint="t1")

    saved = ck.load("t1")
    assert saved is not None
    assert saved.stage_index == 1                     # first marginal completed
    # Mid-run the checkpoint carries MARGINALS; accept/reject stages are only decided
    # once every cluster has run and the noise band can be measured.
    assert list(saved.marginals) == ["active_momentum_engine"]
    assert saved.stages == []
    assert calls == ["active_momentum_engine", "active_exit_ladder"]

    # Resume: the completed cluster must NOT be re-tuned.
    boom["active_exit_ladder"] = False
    calls.clear()
    out = st.run_staged_tune(precomp, clusters, run_matrix, checkpoint="t1", resume=True)
    # The completed marginal must NOT be re-tuned; the only extra call is the joint
    # pass over the promoted clusters (a combined "a+b" preset), which is not a marginal.
    assert "active_momentum_engine" not in calls, "resume re-ran a completed marginal"
    assert calls[0] == "active_exit_ladder"
    assert all("+" in c for c in calls[1:]), f"unexpected extra marginal(s): {calls[1:]}"
    assert [s.cluster for s in out.stages] == clusters
    np.testing.assert_allclose(out.final_params, cand)


def test_resume_matches_uninterrupted_run(monkeypatch, tmp_path):
    clusters = ["active_momentum_engine", "active_exit_ladder"]
    run_matrix = [{"horizon_days": 20, "seed": 1, "n_windows": 3}]
    precomp = SimpleNamespace(prices=np.zeros((100, 2)))

    st, _tc, _cand, _sl, _calls, _boom = _staged_tune_scaffold(monkeypatch, cand_check_score=0.40)
    _ckpt_env(monkeypatch, tmp_path)
    straight = st.run_staged_tune(precomp, clusters, run_matrix)

    st2, _tc2, _c2, _s2, _calls2, boom2 = _staged_tune_scaffold(monkeypatch, cand_check_score=0.40)
    _ckpt_env(monkeypatch, tmp_path)
    boom2["active_exit_ladder"] = True
    with pytest.raises(RuntimeError):
        st2.run_staged_tune(precomp, clusters, run_matrix, checkpoint="t2")
    boom2["active_exit_ladder"] = False
    resumed = st2.run_staged_tune(precomp, clusters, run_matrix, checkpoint="t2", resume=True)

    np.testing.assert_allclose(resumed.final_params, straight.final_params)
    assert resumed.final_score == pytest.approx(straight.final_score)
    assert resumed.accepted_clusters == straight.accepted_clusters


def test_generation_level_de_state_is_persisted(monkeypatch, tmp_path):
    st, _tc, cand, _sl, _calls, boom = _staged_tune_scaffold(monkeypatch, cand_check_score=0.40)
    ck = _ckpt_env(monkeypatch, tmp_path)
    precomp = SimpleNamespace(prices=np.zeros((100, 2)))
    run_matrix = [{"horizon_days": 20, "seed": 1, "n_windows": 3}]

    # Die mid-stage: the only state that can exist is the generation-level DE snapshot
    # the scaffold's fake _tune_subset emits through checkpoint_cb.
    boom["active_momentum_engine"] = True
    with pytest.raises(RuntimeError):
        st.run_staged_tune(precomp, ["active_momentum_engine"], run_matrix, checkpoint="t3")

    saved = ck.load("t3")
    assert saved is not None and saved.stage_index == 0     # no stage completed
    assert saved.de_state is not None
    assert saved.de_state["cluster"] == "active_momentum_engine"
    assert saved.de_state["generation"] == 1
    assert saved.de_state["best_x"] == [pytest.approx(float(cand[6]))]


def test_stale_checkpoint_raises_rather_than_reindexing(monkeypatch, tmp_path):
    import json
    ck = _ckpt_env(monkeypatch, tmp_path)
    good = ck.new_checkpoint("t4", "identity-A", np.array([1.0, 2.0, 3.0]))
    ck.save(good)

    # Same run, different code revision → param indices no longer mean the same thing.
    raw = json.loads((tmp_path / "t4.json").read_text())
    raw["code_fingerprint"] = "999:deadbeefcafe"
    (tmp_path / "t4.json").write_text(json.dumps(raw))
    with pytest.raises(ck.CheckpointMismatch, match="param layout"):
        ck.load("t4")

    # Right code, different run configuration (matrix/clusters/baseline changed).
    ck.save(ck.new_checkpoint("t5", "identity-A", np.array([1.0])))
    with pytest.raises(ck.CheckpointMismatch, match="different run configuration"):
        ck.load("t5", expected_identity="identity-B")


def test_checkpoint_write_is_atomic_and_leaves_no_tmp(monkeypatch, tmp_path):
    ck = _ckpt_env(monkeypatch, tmp_path)
    ck.save(ck.new_checkpoint("t6", "id", np.array([0.5, 0.25])))
    assert (tmp_path / "t6.json").exists()
    assert not list(tmp_path.glob(".*tmp*")), "atomic write left a tmp sibling behind"
    again = ck.load("t6")
    np.testing.assert_allclose(again.baseline, [0.5, 0.25])
    assert ck.clear("t6") and not (tmp_path / "t6.json").exists()


def _patch_validate_scan(monkeypatch):
    import tuning.robust_scan as rs
    import tuning.staged_tune as st

    holdout_obj = SimpleNamespace(tag="holdout")
    slices = []
    monkeypatch.setattr(
        st, "_slice_window_precomp",
        lambda precomp, s: (slices.append(s), holdout_obj)[1],
    )
    calls = []

    def fake_scan(precomp, params=None, run_matrix=None, scope="active_sleeve_compounding", **kw):
        calls.append((
            precomp,
            [int(c["seed"]) for c in run_matrix],
            [int(c["horizon_days"]) for c in run_matrix],
        ))
        return SimpleNamespace(
            overall_robust_score=0.2,
            overfit_warning_score=lambda: 0.0,
            horizon_heatmap_df=lambda: None,
        )

    monkeypatch.setattr(rs, "run_robust_scan", fake_scan)
    return st, holdout_obj, slices, calls


def test_validate_full_windowed_scans_disjoint_holdout_windows(monkeypatch):
    st, holdout_obj, slices, calls = _patch_validate_scan(monkeypatch)
    precomp = SimpleNamespace(prices=np.zeros((100, 2)))
    run_matrix = [
        {"horizon_days": 20, "seed": 7, "n_windows": 3},
        {"horizon_days": 80, "seed": 8, "n_windows": 3},  # too long for the 30d holdout
    ]
    out = st.validate_full_windowed(precomp, np.zeros(16), run_matrix=run_matrix)
    assert slices == [slice(70, 100)], "scan must run on the terminal holdout segment"
    pre, seeds_used, horizons = calls[0]
    assert pre is holdout_obj
    assert seeds_used == [7 + st._VALIDATION_SEED_OFFSET], "validation seeds must be disjoint"
    assert horizons == [20], "horizons that do not fit the holdout are dropped"
    assert "terminal holdout" in out["validation_note"]
    assert out["robust_score"] == pytest.approx(0.2)


def test_validate_full_windowed_falls_back_with_residual_overlap_note(monkeypatch):
    st, holdout_obj, slices, calls = _patch_validate_scan(monkeypatch)
    precomp = SimpleNamespace(prices=np.zeros((100, 2)))
    run_matrix = [{"horizon_days": 80, "seed": 7, "n_windows": 3}]  # no horizon fits
    out = st.validate_full_windowed(precomp, np.zeros(16), run_matrix=run_matrix)
    assert slices == [], "no holdout slice possible — full history fallback"
    pre, seeds_used, horizons = calls[0]
    assert pre is precomp
    assert seeds_used == [7 + st._VALIDATION_SEED_OFFSET], "seeds still disjoint in fallback"
    assert horizons == [80]
    assert "RESIDUAL OVERLAP" in out["validation_note"]


# ---------------------------------------------------------------------------
# Fix 9 — Tier 3 noise band + anti-ratchet (2026-08-14 promotion ladder)
#
# Promoting "any cluster that beats the incumbent" takes a max over N noisy draws, so
# with effect sizes at the noise floor it promotes noise nearly every round. The
# non-replicating clusters from the SAME run measure how big noise is; a winner must
# clear that. And a run's final vector must beat the ORIGINAL incumbent, not a
# re-baselined one, or repeated rounds ratchet uphill on noise.
# ---------------------------------------------------------------------------

def _band_scaffold(monkeypatch, per_cluster):
    """per_cluster: {name: (tuning_score, disjoint_check_score)}; baseline scores 0.10."""
    import tuning.constants as tc
    import tuning.interaction_screen as iscr
    import tuning.robust_scan as rs
    import tuning.staged_tune as st
    from tuning.interaction_screen import MarginalResult

    base = tc._current_params().copy()
    train_obj = SimpleNamespace(tag="train")
    monkeypatch.setattr(st, "_slice_window_precomp", lambda precomp, s: train_obj)

    # Each cluster gets its own signature slot value so fake_scan can identify it.
    sigs = {name: 6 + i for i, name in enumerate(per_cluster)}

    def fake_scan(precomp, params=None, run_matrix=None, scope="active_sleeve_compounding",
                  regime_scope="all", **kw):
        shifted = int(run_matrix[0]["seed"]) >= st._VALIDATION_SEED_OFFSET
        for name, slot in sigs.items():
            if abs(float(params[slot]) - 99.0) < 1e-9:
                tune_s, check_s = per_cluster[name]
                return SimpleNamespace(overall_robust_score=check_s if shifted else tune_s)
        return SimpleNamespace(overall_robust_score=0.10)      # the incumbent

    monkeypatch.setattr(rs, "run_robust_scan", fake_scan)

    def fake_tune_subset(precomp, preset, run_matrix, scope, maxiter, popsize,
                         seed=42, baseline=None, regime_scope="all",
                         checkpoint_cb=None, x0=None, max_seconds=None, **_kw):
        p = np.asarray(baseline, dtype=float).copy()
        if preset in sigs:                       # a marginal
            p[sigs[preset]] = 99.0
            return MarginalResult(name=preset, score=per_cluster[preset][0],
                                  params=p, active=[sigs[preset]])
        # joint pass: mark every member, score as the best member
        members = [m for m in preset.split("+") if m in sigs]
        for m in members:
            p[sigs[m]] = 99.0
        return MarginalResult(name=preset,
                              score=max(per_cluster[m][0] for m in members),
                              params=p, active=[sigs[m] for m in members])

    monkeypatch.setattr(iscr, "_tune_subset", fake_tune_subset)
    return st, base


def test_noise_band_blocks_a_win_inside_the_measured_band(monkeypatch):
    """A cluster that replicates but only matches what noise produces is NOT promoted."""
    st, _base = _band_scaffold(monkeypatch, {
        # winner: replicates (check 0.16 > 0.10) but gain 0.04 == the noise draw below
        "active_momentum_engine": (0.14, 0.16),
        # noise: big tuning gain (+0.20) that does NOT replicate (check 0.05 < 0.10)
        "active_exit_ladder":     (0.30, 0.05),
    })
    out = st.run_staged_tune(
        SimpleNamespace(prices=np.zeros((100, 2))),
        ["active_momentum_engine", "active_exit_ladder"],
        [{"horizon_days": 20, "seed": 1, "n_windows": 3}],
    )
    assert out.noise_band == pytest.approx(0.20), "band = largest non-replicating gain"
    mom = next(s for s in out.stages if s.cluster == "active_momentum_engine")
    assert mom.delta == pytest.approx(0.04)
    assert mom.cleared_band is False
    assert mom.accepted is False, "a gain inside the measured noise band must not promote"
    assert out.accepted_clusters == []


def test_noise_band_allows_a_win_that_clears_it(monkeypatch):
    st, _base = _band_scaffold(monkeypatch, {
        "active_momentum_engine": (0.60, 0.55),   # gain +0.50, replicates
        "active_exit_ladder":     (0.15, 0.05),   # gain +0.05, noise
    })
    out = st.run_staged_tune(
        SimpleNamespace(prices=np.zeros((100, 2))),
        ["active_momentum_engine", "active_exit_ladder"],
        [{"horizon_days": 20, "seed": 1, "n_windows": 3}],
    )
    assert out.noise_band == pytest.approx(0.05)
    assert out.accepted_clusters == ["active_momentum_engine"]
    assert out.beats_original is True
    assert out.promotable is True


def test_marginals_are_tuned_against_the_frozen_incumbent(monkeypatch):
    """No path dependence: every cluster sees the SAME baseline, not an evolving one."""
    import tuning.constants as tc
    st, _base = _band_scaffold(monkeypatch, {
        "active_momentum_engine": (0.60, 0.55),
        "active_exit_ladder":     (0.50, 0.45),
    })
    seen_baselines = []
    import tuning.interaction_screen as iscr
    inner = iscr._tune_subset

    def spy(precomp, preset, *a, baseline=None, **kw):
        if "+" not in preset:
            seen_baselines.append(np.asarray(baseline, dtype=float).copy())
        return inner(precomp, preset, *a, baseline=baseline, **kw)

    monkeypatch.setattr(iscr, "_tune_subset", spy)
    st.run_staged_tune(
        SimpleNamespace(prices=np.zeros((100, 2))),
        ["active_momentum_engine", "active_exit_ladder"],
        [{"horizon_days": 20, "seed": 1, "n_windows": 3}],
    )
    assert len(seen_baselines) == 2
    np.testing.assert_allclose(seen_baselines[0], seen_baselines[1],
                               err_msg="second marginal saw a MUTATED baseline (path bias)")
    np.testing.assert_allclose(seen_baselines[0], tc._current_params())


def test_anti_ratchet_blocks_promotion_that_loses_to_the_original(monkeypatch):
    """A stage can clear replication + band and STILL fail to beat the starting config."""
    import tuning.robust_scan as rs
    st, _base = _band_scaffold(monkeypatch, {
        "active_momentum_engine": (0.60, 0.55),
        "active_exit_ladder":     (0.15, 0.05),
    })
    # Re-point the disjoint-seed scan so the FINAL vector scores below the incumbent's
    # 0.10 when it is re-checked at the end (simulating a gain that does not survive).
    real = rs.run_robust_scan
    calls = {"n": 0}

    def late_fail(precomp, params=None, run_matrix=None, **kw):
        shifted = int(run_matrix[0]["seed"]) >= st._VALIDATION_SEED_OFFSET
        if shifted:
            calls["n"] += 1
            if calls["n"] >= 3:            # 1: baseline, 2: marginal check, 3+: final
                return SimpleNamespace(overall_robust_score=0.01)
        return real(precomp, params=params, run_matrix=run_matrix, **kw)

    monkeypatch.setattr(rs, "run_robust_scan", late_fail)
    out = st.run_staged_tune(
        SimpleNamespace(prices=np.zeros((100, 2))),
        ["active_momentum_engine", "active_exit_ladder"],
        [{"horizon_days": 20, "seed": 1, "n_windows": 3}],
    )
    assert out.beats_original is False
    assert out.accepted_clusters == [], "promotion must be withdrawn"
    assert out.promotable is False
    assert "ORIGINAL incumbent" in out.promotion_blocked_reason
    np.testing.assert_allclose(out.final_params, _base,
                               err_msg="a blocked run must return the incumbent unchanged")


# ---------------------------------------------------------------------------
# Fix 10 — resuming a COMPLETED staged tune must return the stored winner, not the
#          incumbent. The final result was never persisted: on resume `best` stayed
#          at the incumbent, so the anti-ratchet compared incumbent-vs-incumbent and
#          printed a FALSE "promotion blocked" while discarding the finished winner.
# ---------------------------------------------------------------------------

def test_resume_of_completed_run_returns_stored_winner_not_incumbent(monkeypatch, tmp_path):
    # Two clusters that BOTH replicate → joint path (the single-marginal shortcut
    # masked the bug, which lives in the skipped joint branch).
    st, base = _band_scaffold(monkeypatch, {
        "active_momentum_engine": (0.60, 0.55),
        "active_quality_stack":   (0.50, 0.45),
    })
    ck = _ckpt_env(monkeypatch, tmp_path)
    precomp = SimpleNamespace(prices=np.zeros((100, 2)))
    run_matrix = [{"horizon_days": 20, "seed": 1, "n_windows": 3}]
    clusters = ["active_momentum_engine", "active_quality_stack"]

    first = st.run_staged_tune(precomp, clusters, run_matrix, checkpoint="tdone")
    assert first.accepted_clusters, "sanity: the first run must promote something"
    assert first.beats_original is True
    assert not np.allclose(first.final_params, base), "sanity: winner differs from incumbent"

    saved = ck.load("tdone")
    assert saved.joint_done is True
    assert saved.final_params is not None, "a completed run must persist its final vector"
    assert saved.final_score == pytest.approx(first.final_score)

    # A resume of a COMPLETED run must not re-tune anything.
    import tuning.interaction_screen as iscr

    def _no_tune(*a, **kw):
        raise AssertionError("resume of a completed run must not re-run any tune")

    monkeypatch.setattr(iscr, "_tune_subset", _no_tune)

    resumed = st.run_staged_tune(precomp, clusters, run_matrix, checkpoint="tdone", resume=True)
    np.testing.assert_allclose(
        resumed.final_params, first.final_params,
        err_msg="resume of a COMPLETED run returned the incumbent instead of the stored winner",
    )
    assert resumed.final_score == pytest.approx(first.final_score)
    assert resumed.accepted_clusters == first.accepted_clusters
    assert resumed.beats_original is True
    assert resumed.promotion_blocked_reason == "", "anti-ratchet must not false-block on resume"


def test_resume_of_legacy_checkpoint_without_final_result_warns(monkeypatch, tmp_path, caplog):
    import json
    import logging

    st, _base = _band_scaffold(monkeypatch, {
        "active_momentum_engine": (0.60, 0.55),
        "active_quality_stack":   (0.50, 0.45),
    })
    _ckpt_env(monkeypatch, tmp_path)
    precomp = SimpleNamespace(prices=np.zeros((100, 2)))
    run_matrix = [{"horizon_days": 20, "seed": 1, "n_windows": 3}]
    clusters = ["active_momentum_engine", "active_quality_stack"]
    first = st.run_staged_tune(precomp, clusters, run_matrix, checkpoint="tlegacy")

    # Simulate a checkpoint written before final-result persistence existed.
    raw = json.loads((tmp_path / "tlegacy.json").read_text())
    raw.pop("final_params", None)
    raw.pop("final_score", None)
    (tmp_path / "tlegacy.json").write_text(json.dumps(raw))

    with caplog.at_level(logging.WARNING, logger="tuning.staged_tune"):
        resumed = st.run_staged_tune(
            precomp, clusters, run_matrix, checkpoint="tlegacy", resume=True
        )
    assert "predates final-result persistence" in caplog.text

    # The legacy fallback must rebuild the winner from the TOP ACCEPTED MARGINAL —
    # with >=2 accepted clusters it previously kept the incumbent, false-blocked the
    # promotion, and then PERSISTED final_params=incumbent, so every later resume
    # silently restored the incumbent as "the stored final vector".
    top = max(
        (raw["marginals"][c] for c in first.accepted_clusters),
        key=lambda v: v["score"],
    )
    np.testing.assert_allclose(
        resumed.final_params,
        np.asarray(top["params"], dtype=float),
        err_msg="legacy resume returned the incumbent instead of the top marginal",
    )
    assert resumed.promotion_blocked_reason == "", "legacy resume must not false-block"

    # And the checkpoint must now hold the REBUILT winner, not the incumbent.
    healed = json.loads((tmp_path / "tlegacy.json").read_text())
    np.testing.assert_allclose(
        np.asarray(healed["final_params"], dtype=float),
        np.asarray(top["params"], dtype=float),
        err_msg="legacy resume poisoned the checkpoint with the incumbent",
    )


# ---------------------------------------------------------------------------
# Fix 11 — run_identity must cover the search box: a resume after a cfg change to
#          tuning.parameter_bounds or tuning.frozen_parameters was silently accepted,
#          mixing marginals searched in different spaces.
# ---------------------------------------------------------------------------

def test_run_identity_changes_when_bounds_or_freezes_change(monkeypatch):
    import tuning.checkpoint as ck
    import tuning.constants as tc

    kw = dict(
        run_matrix=[{"horizon_days": 20, "seed": 1, "n_windows": 3}],
        clusters=["active_momentum_engine"],
        scope="active_sleeve_compounding",
        regime_scope="all",
        maxiter=4,
        popsize=3,
        train_frac=0.7,
        baseline=np.zeros(4),
    )
    base = ck.run_identity(**kw)
    assert ck.run_identity(**kw) == base, "identity must be deterministic"

    # Tightening a bound on an ACTIVE slot of the cluster must invalidate a resume.
    pb = dict(tc.TUNING_PARAMS.get("parameter_bounds", {}) or {})
    pb["score_weights.momentum"] = {"min": 0.05, "max": 0.55}
    monkeypatch.setitem(tc.TUNING_PARAMS, "parameter_bounds", pb)
    bounds_changed = ck.run_identity(**kw)
    assert bounds_changed != base, "a changed parameter bound must change the identity"

    # Freezing an active slot must invalidate it too (and differs from the bound change).
    frozen = list(tc.TUNING_PARAMS.get("frozen_parameters", []) or [])
    monkeypatch.setitem(
        tc.TUNING_PARAMS,
        "frozen_parameters",
        frozen + ["scoring.momentum_inputs.weights.rs_3m"],
    )
    freeze_changed = ck.run_identity(**kw)
    assert freeze_changed != base, "a changed freeze set must change the identity"
    assert freeze_changed != bounds_changed


# ---------------------------------------------------------------------------
# Fix 8 — equal-weight control: a proposed WEIGHTING must beat the naive baseline
#         (2026-08-13: the live incumbent scored 0.2387 vs equal-weight 0.2379 — a
#          draw — while every DE-tuned weighting scored strictly below both)
# ---------------------------------------------------------------------------

def _patch_control_scan(monkeypatch, cand_score, control_score):
    """Scan returning one score for the candidate weighting and another for uniform.

    The OOS gate is stubbed to PASS so `confirmed` reflects the weight control alone —
    otherwise a real run_backtest_report failure makes confirmed False for an unrelated
    reason and the test passes vacuously.
    """
    import backtesting.simulator as bsim
    import backtesting.validator as bval
    import tuning.robust_scan as rs
    import tuning.staged_tune as st

    monkeypatch.setattr(st, "_slice_window_precomp", lambda precomp, s: precomp)
    monkeypatch.setattr(bsim, "run_backtest_report", lambda *a, **k: SimpleNamespace(tag="rep"))
    monkeypatch.setattr(
        bval, "WalkForwardValidator",
        lambda: SimpleNamespace(validate_report=lambda rep, bp: (True, [])),
    )

    scanned = []   # one entry per robust scan: the normalized weight vector it saw

    def fake_scan(precomp, params=None, run_matrix=None, scope="active_sleeve_compounding", **kw):
        w = np.asarray(params[:4], dtype=float)
        norm = w / max(w.sum(), 1e-9)
        scanned.append(norm)
        is_uniform = float(np.max(np.abs(norm - 0.25))) <= 1e-9
        return SimpleNamespace(
            overall_robust_score=control_score if is_uniform else cand_score,
            overfit_warning_score=lambda: 0.0,
            horizon_heatmap_df=lambda: None,
        )

    monkeypatch.setattr(rs, "run_robust_scan", fake_scan)
    return st, scanned


def _tilted(n=16):
    p = np.zeros(n)
    p[:4] = [0.25, 0.40, 0.25, 0.10]      # the live incumbent's tilt
    return p


def test_weighting_that_loses_to_equal_weight_fails_confirmation(monkeypatch):
    st, scanned = _patch_control_scan(monkeypatch, cand_score=0.10, control_score=0.20)
    out = st.validate_full_windowed(
        SimpleNamespace(prices=np.zeros((100, 2))), _tilted(),
        run_matrix=[{"horizon_days": 20, "seed": 7, "n_windows": 3}],
    )
    assert len(scanned) == 2, "candidate AND equal-weight control must both be scored"
    assert out["weight_control_passed"] is False
    assert out["confirmed"] is False, "a weighting that loses to uniform must not confirm"
    assert any("equal weights" in r for r in out["oos_reasons"])
    assert out["control_robust_score"] == pytest.approx(0.20)


def test_weighting_that_beats_equal_weight_confirms(monkeypatch):
    st, scanned = _patch_control_scan(monkeypatch, cand_score=0.30, control_score=0.20)
    out = st.validate_full_windowed(
        SimpleNamespace(prices=np.zeros((100, 2))), _tilted(),
        run_matrix=[{"horizon_days": 20, "seed": 7, "n_windows": 3}],
    )
    assert len(scanned) == 2
    assert out["weight_control_passed"] is True
    assert out["confirmed"] is True
    assert "beats" in out["weight_control"]


def test_uniform_candidate_skips_the_control(monkeypatch):
    """Nothing to justify — don't burn a full robust scan on it."""
    st, scanned = _patch_control_scan(monkeypatch, cand_score=0.30, control_score=0.20)
    p = np.zeros(16)
    p[:4] = 0.25
    out = st.validate_full_windowed(
        SimpleNamespace(prices=np.zeros((100, 2))), p,
        run_matrix=[{"horizon_days": 20, "seed": 7, "n_windows": 3}],
    )
    assert len(scanned) == 1, "uniform candidate must not trigger a second (control) scan"
    assert out["weight_control_passed"] is True
    assert "skipped" in out["weight_control"]


def test_control_isolates_the_weighting_only(monkeypatch):
    """The control differs from the candidate ONLY in slots 0-3."""
    import tuning.staged_tune as st

    p = np.arange(60, dtype=float)
    ctrl = st._uniform_weight_variant(p)
    np.testing.assert_allclose(ctrl[4:], p[4:], err_msg="control altered a non-weight slot")
    np.testing.assert_allclose(ctrl[:4], [0.25] * 4)


# ---------------------------------------------------------------------------
# Fix 6a — crashing configs must rank below valid (often negative) scores
# ---------------------------------------------------------------------------

def test_staged_robust_score_penalizes_crashes(monkeypatch):
    import tuning.robust_scan as rs
    import tuning.staged_tune as st

    def boom(*a, **k):
        raise RuntimeError("crash")

    monkeypatch.setattr(rs, "run_robust_scan", boom)
    score = st._robust_score(object(), np.zeros(16), [], "active_sleeve_compounding")
    assert score <= -1e6


def test_interaction_screen_objective_penalizes_crashes(monkeypatch):
    import tuning.robust_scan as rs
    from tuning.interaction_screen import _tune_subset

    def boom(*a, **k):
        raise RuntimeError("crash")

    monkeypatch.setattr(rs, "run_robust_scan", boom)
    # Tiny real DE run over a crashing objective: every eval returns the +1e6 penalty
    # (DE minimizes), so the reported best score is -1e6 — below any valid config.
    m = _tune_subset(None, "active_exit_floors", [], "active_sleeve_compounding", 1, 4)
    assert m is not None
    assert m.score <= -1e6


# ---------------------------------------------------------------------------
# Fix 6b — _effective_bounds clamps config bounds on both sides
# ---------------------------------------------------------------------------

def test_effective_bounds_clamps_config_min_and_max(monkeypatch):
    import tuning.constants as tc

    idx = tc._CONFIG_PATH_TO_PARAM_IDX["metric_threshold"]
    eng_lo, eng_hi = tc.BOUNDS[idx]

    monkeypatch.setattr(tc, "TUNING_PARAMS", {
        "frozen_parameters": [],
        "parameter_bounds": {"metric_threshold": {"min": eng_lo - 5.0, "max": eng_hi + 5.0}},
    })
    lo, hi = tc._effective_bounds()[idx]
    assert lo == eng_lo, "config min may only TIGHTEN, never widen below the engineered floor"
    assert hi == eng_hi, "config max may only TIGHTEN, never widen above the engineered cap"

    width = eng_hi - eng_lo
    monkeypatch.setattr(tc, "TUNING_PARAMS", {
        "frozen_parameters": [],
        "parameter_bounds": {"metric_threshold": {
            "min": eng_lo + width * 0.25, "max": eng_hi - width * 0.25,
        }},
    })
    lo2, hi2 = tc._effective_bounds()[idx]
    assert lo2 == pytest.approx(eng_lo + width * 0.25), "tighter config min is preserved"
    assert hi2 == pytest.approx(eng_hi - width * 0.25), "tighter config max is preserved"


# ---------------------------------------------------------------------------
# Fix 6c — config_written mirrors the predicate the write actually uses
# ---------------------------------------------------------------------------

def test_config_written_flag_matches_write_predicate(monkeypatch):
    from util import BACKTEST_PARAMS

    tt, _ = _patch_auto_tune_revalidation(monkeypatch, validator_result=(True, []))
    auto_apply = bool(BACKTEST_PARAMS.get("auto_apply_if_valid", False))

    res = tt.ParameterTuner().auto_tune(n_days=90, apply=True)
    assert res.validation_passed is True
    assert res.config_written is True, "apply + passing validation writes config"

    res = tt.ParameterTuner().auto_tune(n_days=90, apply=False)
    assert res.config_written is auto_apply, (
        "without --apply the write happens iff backtest.auto_apply_if_valid — the old "
        "flag ignored that branch"
    )


def test_config_written_flag_true_on_force_apply_despite_failed_validation(monkeypatch):
    tt, _ = _patch_auto_tune_revalidation(monkeypatch, validator_result=(False, ["nope"]))
    res = tt.ParameterTuner().auto_tune(n_days=90, apply=False, force_apply=True)
    assert res.validation_passed is False
    assert res.config_written is True, "force_apply writes unconditionally"


# ---------------------------------------------------------------------------
# Wave-3/4 — crash policy at the CONFIRMATION tier (906bd64 + follow-ups):
#   a) a crashed confirmation scan scores the crash penalty, never 0.0 (which
#      outranked valid negative-scoring incumbents in gauntlet_compare);
#   b) a crashed equal-weight CONTROL fails Tier 5 closed, with the reason
#      surfaced in oos_reasons (the UI verdict reads only that list);
#   c) an invalid on_cell_error mode raises instead of silently survivor-scoring.
# ---------------------------------------------------------------------------

def test_validate_full_windowed_crash_scores_crash_penalty_not_zero(monkeypatch):
    import tuning.robust_scan as rs

    st, _holdout, _slices, _calls = _patch_validate_scan(monkeypatch)
    monkeypatch.setattr(
        rs, "run_robust_scan",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("cell failed")),
    )
    precomp = SimpleNamespace(prices=np.zeros((100, 2)))
    out = st.validate_full_windowed(
        precomp, np.zeros(16), run_matrix=[{"horizon_days": 20, "seed": 7, "n_windows": 3}]
    )
    assert out["robust_score"] == -1e6, "crash must rank below any valid negative score"
    assert out["overfit_score"] == 1.0
    assert "scan_error" in out
    assert out["confirmed"] is False


def test_control_scan_crash_fails_tier5_closed_with_visible_reason(monkeypatch):
    import tuning.robust_scan as rs

    st, _holdout, _slices, _calls = _patch_validate_scan(monkeypatch)
    n_calls = {"n": 0}

    def scan_then_crash(*a, **kw):
        n_calls["n"] += 1
        if n_calls["n"] == 1:  # candidate confirmation scan succeeds
            return SimpleNamespace(
                overall_robust_score=0.2,
                overfit_warning_score=lambda: 0.0,
                horizon_heatmap_df=lambda: None,
            )
        raise RuntimeError("control cell failed")  # equal-weight control crashes

    monkeypatch.setattr(rs, "run_robust_scan", scan_then_crash)
    precomp = SimpleNamespace(prices=np.zeros((100, 2)))
    params = np.zeros(16)
    params[:4] = [0.4, 0.3, 0.2, 0.1]  # non-uniform weights -> the control must run
    out = st.validate_full_windowed(
        precomp, params, run_matrix=[{"horizon_days": 20, "seed": 7, "n_windows": 3}]
    )
    assert n_calls["n"] == 2, "the equal-weight control scan must have been attempted"
    assert out["weight_control_passed"] is False, "an unmeasurable control cannot be beaten"
    assert any("control scan failed" in r for r in out.get("oos_reasons", []))
    assert out["confirmed"] is False


def test_invalid_on_cell_error_mode_raises():
    from tuning.robust_scan import run_robust_scan

    with pytest.raises(ValueError, match="on_cell_error"):
        run_robust_scan(None, params=None, run_matrix=[], on_cell_error="skp")


# ---------------------------------------------------------------------------
# OC force-enable (2026-12-29): tuning the active_opportunity_cost preset with the
# exit disabled in config force-enables it for the run — the slots are live, not
# theater. The flag follows config when the exit is already enabled, and stays
# None for presets that never touch slots 54-56.
# ---------------------------------------------------------------------------

def test_oc_force_enable_for_fires_only_on_oc_slots_with_feature_off(monkeypatch):
    import tuning.constants as tc

    oc_slots = [tc._OC_SLOT_OFFSET + i for i in range(len(tc._OC_FIELDS))]

    monkeypatch.setattr(
        tc, "EXIT_DECISION_PARAMS", {"opportunity_cost": {"enabled": False}}
    )
    assert tc.oc_force_enable_for(oc_slots) is True
    assert tc.oc_force_enable_for([oc_slots[0]]) is True
    assert tc.oc_force_enable_for([0, 1, 2, 3]) is None, "non-OC presets follow config"
    assert tc.oc_force_enable_for([]) is None

    monkeypatch.setattr(
        tc, "EXIT_DECISION_PARAMS", {"opportunity_cost": {"enabled": True}}
    )
    assert tc.oc_force_enable_for(oc_slots) is None, "already enabled: nothing to force"


def test_robust_scan_forwards_oc_override_to_every_cell(monkeypatch):
    import backtesting.random_walk as rw
    from tuning.robust_scan import run_robust_scan

    seen = []

    def fake_rw(precomp, params, **kw):
        seen.append(kw.get("oc_enabled_override"))
        return SimpleNamespace(
            summary_dict=lambda: {}, window_results=[], n_windows=0,
        )

    monkeypatch.setattr(rw, "random_window_backtest", fake_rw)
    run_matrix = [
        {"horizon_days": 20, "seed": 1, "n_windows": 2},
        {"horizon_days": 40, "seed": 2, "n_windows": 2},
    ]
    run_robust_scan(
        SimpleNamespace(prices=np.zeros((100, 2))),
        params=np.zeros(16),
        run_matrix=run_matrix,
        oc_enabled_override=True,
        on_cell_error="skip",
    )
    assert seen == [True, True], "every cell must simulate under the forced OC env"
