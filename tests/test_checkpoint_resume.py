"""Checkpoint identity and restore contracts; no optimizer or external data."""

import json
from dataclasses import asdict
from unittest.mock import Mock

import numpy as np
import pytest

import util
from backtesting import random_walk
from tests.test_backtest_fixes import _make_precomp
from tests.test_tuning_fixes import _staged_tune_scaffold
from tuning import checkpoint as ck
from tuning import constants, interaction_screen, staged_tune


@pytest.fixture
def inputs(monkeypatch, tmp_path):
    monkeypatch.setattr(ck, "checkpoint_dir", lambda: tmp_path)
    return dict(
        precomp=_make_precomp(
            1250, 3,
            dates=tuple(str(d) for d in np.datetime64("2021-01-01") + np.arange(1250).astype("timedelta64[D]")),
            quality_scores_daily=np.ones((1250, 3)),
            regime_labels_daily=np.full(1250, "neutral", dtype=object),
        ),
        clusters=["active_momentum_engine"],
        run_matrix=[{"horizon_days": 10, "seed": 1, "n_windows": 2}],
        checkpoint="resume",
    )


@pytest.mark.parametrize("change", [
    "price", "holdout", "pit", "benchmark", "dates", "mode", "symbols", "labels", "dtype",
    "min_improve", "train_frac", "max_seconds", "capital", "contributions", "objective",
    "risk", "config", "slot_path", "bounds", "baseline", "replication_seeds",
])
def test_changed_inputs_refused_before_using_saved_results(inputs, monkeypatch, change):
    st, tc, _, _, calls, _ = _staged_tune_scaffold(monkeypatch, 0.4)
    st.run_staged_tune(**inputs)
    calls.clear()
    path = ck.checkpoint_path("resume")
    before = path.read_bytes()
    pc = inputs["precomp"]
    if change == "price":
        pc.prices[13, 1] += 0.01
    elif change == "holdout":
        pc.prices[1100, 1] += 0.01
    elif change == "pit":
        pc.quality_scores_daily[12, 1] += 0.01
    elif change == "benchmark":
        pc.benchmark_prices[12] += 0.01
    elif change == "dates":
        inputs["precomp"] = pc._replace(dates=(*pc.dates[:13], "changed", *pc.dates[14:]))
    elif change == "mode":
        inputs["precomp"] = pc._replace(mode="walk_forward_price_only_test")
    elif change == "symbols":
        pc.symbols.reverse()
    elif change == "labels":
        pc.regime_labels_daily[13] = "bullish"
    elif change == "dtype":
        inputs["precomp"] = pc._replace(prices=pc.prices.astype(np.float32))
    elif change == "min_improve":
        inputs["min_improve"] = 0.01
    elif change == "train_frac":
        inputs["train_frac"] = 0.70000001
    elif change == "max_seconds":
        inputs["max_seconds"] = 60
    elif change in ("capital", "contributions"):
        key = "starting_capital" if change == "capital" else "weekly_contribution"
        monkeypatch.setitem(util.BACKTEST_PARAMS, key, util.BACKTEST_PARAMS[key] + 1)
    elif change == "objective":
        monkeypatch.setattr(random_walk, "ROBUST_W_TURNOVER", 0.123)
    elif change == "risk":
        monkeypatch.setitem(util.RISK_LIMITS, "min_order_amount", 12.34)
    elif change == "config":
        monkeypatch.setitem(util._app, "index_pct", 0.123)
    elif change == "slot_path":
        monkeypatch.setitem(tc._CONFIG_PATH_TO_PARAM_IDX, "new.path", 2)
    elif change == "bounds":
        bounds = tc._effective_bounds()
        lo, hi = bounds[3]
        bounds[3] = (lo, np.nextafter(hi, lo))
        monkeypatch.setattr(tc, "_effective_bounds", lambda *a, **k: bounds)
    elif change == "baseline":
        base = tc._current_params().copy()
        base[1] = np.nextafter(base[1], 1.0)
        monkeypatch.setattr(tc, "_current_params", lambda: base)
    elif change == "replication_seeds":
        shifted = st._shifted_run_matrix
        monkeypatch.setattr(st, "_shifted_run_matrix", lambda m: shifted(m, 20_000))
    else:
        pytest.fail(change)
    monkeypatch.setattr(st, "_robust_score", lambda *a, **k: pytest.fail("scored stale inputs"))
    with pytest.raises(ck.CheckpointMismatch):
        st.run_staged_tune(**inputs, resume=True)
    assert not calls
    assert path.read_bytes() == before


def test_code_fingerprint_binds_head_and_dirty_source(tmp_path, monkeypatch):
    src = tmp_path / "src"
    (src / "tuning").mkdir(parents=True)
    (src / "backtesting").mkdir()
    monkeypatch.setattr(ck, "__file__", str(src / "tuning" / "checkpoint.py"))
    head = Mock(return_value="a" * 40)
    monkeypatch.setattr("subprocess.check_output", head)
    engine = src / "backtesting" / "simulator.py"
    engine.write_text("version = 1")
    original = ck.code_fingerprint()
    head.return_value = "b" * 40
    revised = ck.code_fingerprint()
    assert revised != original
    engine.write_text("version = 2")
    assert ck.code_fingerprint() != revised
    engine.write_text("version = 1")
    assert ck.code_fingerprint() == revised


@pytest.mark.parametrize("stage_zero", [False, True])
@pytest.mark.parametrize("anchor", ["orig_score", "baseline_check"])
@pytest.mark.parametrize("fresh", [0.100000000000001, -1e6, np.nan, np.inf, RuntimeError("failed")])
def test_resume_refuses_changed_or_failed_anchors(inputs, monkeypatch, stage_zero, anchor, fresh):
    st, _, _, _, calls, boom = _staged_tune_scaffold(monkeypatch, 0.4)
    if stage_zero:
        boom[inputs["clusters"][0]] = True
        with pytest.raises(RuntimeError, match="simulated kill"):
            st.run_staged_tune(**inputs)
        boom.clear()
    else:
        st.run_staged_tune(**inputs)
    calls.clear()
    path = ck.checkpoint_path("resume")
    if fresh == -1e6:
        # Even matching crash penalties are not evidence of a valid incumbent.
        raw = json.loads(path.read_text())
        raw[anchor] = fresh
        path.write_text(json.dumps(raw))
    before = path.read_bytes()
    original = st._robust_score

    def rescore(pc, params, matrix, *args, **kwargs):
        if np.array_equal(params, constants._current_params()):
            if (matrix == inputs["run_matrix"]) == (anchor == "orig_score"):
                if isinstance(fresh, Exception):
                    raise fresh
                return fresh
        return original(pc, params, matrix, *args, **kwargs)

    monkeypatch.setattr(st, "_robust_score", rescore)
    with pytest.raises(ck.CheckpointMismatch, match="anchor"):
        st.run_staged_tune(**inputs, resume=True)
    assert not calls
    assert path.read_bytes() == before


def test_legacy_schema_rejected(inputs, monkeypatch):
    st, *_ = _staged_tune_scaffold(monkeypatch, 0.4)
    st.run_staged_tune(**inputs)
    path = ck.checkpoint_path("resume")
    raw = json.loads(path.read_text())
    raw["schema_version"] = 1
    path.write_text(json.dumps(raw))
    with pytest.raises(ck.CheckpointMismatch, match="schema"):
        st.run_staged_tune(**inputs, resume=True)


@pytest.mark.parametrize(
    "damage", ["baseline", "stage_index", "final_params", "marginal", "replicated", "missing"]
)
def test_corrupt_restore_state_is_not_used(inputs, monkeypatch, damage):
    st, *_ = _staged_tune_scaffold(monkeypatch, 0.4)
    st.run_staged_tune(**inputs)
    path = ck.checkpoint_path("resume")
    raw = json.loads(path.read_text())
    marginal = raw["marginals"][inputs["clusters"][0]]
    if damage == "baseline":
        raw["baseline"][1] += 0.1
    elif damage == "stage_index":
        raw["stage_index"] += 1
    elif damage == "final_params":
        raw["final_params"].pop()
    elif damage == "marginal":
        marginal["params"].pop()
    elif damage == "missing":
        raw["marginals"].clear()
    else:
        marginal["replicated"] = False
    path.write_text(json.dumps(raw))
    with pytest.raises(ck.CheckpointMismatch):
        st.run_staged_tune(**inputs, resume=True)


@pytest.mark.parametrize("damage", [None, "cluster", "dimension", "nan"])
def test_generation_resume_requires_exact_warm_start(inputs, monkeypatch, damage):
    st, _, _, _, _, boom = _staged_tune_scaffold(monkeypatch, 0.4)
    boom[inputs["clusters"][0]] = True
    with pytest.raises(RuntimeError, match="simulated kill"):
        st.run_staged_tune(**inputs)
    boom.clear()
    tune = Mock(wraps=interaction_screen._tune_subset)
    monkeypatch.setattr(interaction_screen, "_tune_subset", tune)
    path = ck.checkpoint_path("resume")
    raw = json.loads(path.read_text())
    state = raw["de_state"]
    if damage is None:
        st.run_staged_tune(**inputs, resume=True)
        assert tune.call_args.kwargs["x0"] == state["best_x"]
        return
    if damage == "cluster":
        state["cluster"] = "active_buy_gate"
    elif damage == "dimension":
        state["best_x"].pop()
    else:
        state["best_x"][0] = np.nan
    path.write_text(json.dumps(raw))
    with pytest.raises(ck.CheckpointMismatch):
        st.run_staged_tune(**inputs, resume=True)
    tune.assert_not_called()


def test_failed_initial_anchor_cannot_seed_a_checkpoint(inputs, monkeypatch):
    st, _, _, _, calls, _ = _staged_tune_scaffold(monkeypatch, 0.4)
    monkeypatch.setattr(st, "_robust_score", lambda *a, **k: -1e6)
    with pytest.raises(ck.CheckpointMismatch, match="anchor"):
        st.run_staged_tune(**inputs)
    assert not calls and not ck.checkpoint_path("resume").exists()


def test_exact_resume_rescores_both_anchors_once_without_reoptimizing(inputs, monkeypatch):
    # Exercise real local window scans, but no DE. A completed no-op still has two anchors.
    tune = Mock(return_value=None)
    monkeypatch.setattr(interaction_screen, "_tune_subset", tune)
    first = staged_tune.run_staged_tune(**inputs)
    assert first.baseline_score != -1e6
    pc = inputs["precomp"]
    inputs["precomp"] = pc._replace(
        prices=np.asfortranarray(pc.prices),
        regime_labels_daily=np.array(["".join("neutral") for _ in pc.dates], dtype=object),
    )
    scores = Mock(wraps=staged_tune._robust_score)
    monkeypatch.setattr(staged_tune, "_robust_score", scores)
    resumed = staged_tune.run_staged_tune(**inputs, resume=True)
    assert tune.call_count == 1
    np.testing.assert_equal(asdict(resumed), asdict(first))
    assert [call.args[2] for call in scores.call_args_list] == [
        inputs["run_matrix"], staged_tune._shifted_run_matrix(inputs["run_matrix"]),
    ]


def test_identity_work_only_once_and_only_with_checkpoint(inputs, monkeypatch):
    st, *_ = _staged_tune_scaffold(monkeypatch, 0.4)
    code = Mock(wraps=ck.code_fingerprint)
    identity = Mock(wraps=ck.run_identity)
    monkeypatch.setattr(ck, "code_fingerprint", code)
    monkeypatch.setattr(ck, "run_identity", identity)
    st.run_staged_tune(**{**inputs, "checkpoint": None})
    assert code.call_count == identity.call_count == 0
    st.run_staged_tune(**inputs)
    assert code.call_count == identity.call_count == 1
    st.run_staged_tune(**inputs, resume=True)
    assert code.call_count == identity.call_count == 2
