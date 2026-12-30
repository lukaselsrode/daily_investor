"""Exercise staged diagnostics without loading data, searching, or simulating."""

import asyncio
from types import SimpleNamespace as NS

import numpy as np
import pytest

from cli.run_dashboard import RunState
from core import progress
from tests.test_backtest_fixes import _make_precomp
from tuning import interaction_screen, robust_scan, staged_tune
from tuning.telemetry import Study

MOM = "active_momentum_engine"
BUY = "active_buy_gate"
EXIT = "active_exit_ladder"
QUALITY = "active_quality_stack"
DATA = _make_precomp(1250, 2)
MATRIX = [{"seed": 7, "horizon_days": 15, "n_windows": 2}]


def observations(monkeypatch, scores):
    """Drive the real staged flow with fixed (search, replication) observations."""
    calls = []
    names = list(scores)
    monkeypatch.setattr(staged_tune, "_window_keys", lambda *a: [])

    def tune(pc, preset, *args, baseline, **kwargs):
        params = baseline.copy()
        params[0] = 100 + names.index(preset)
        return NS(score=scores[preset][0], params=params)

    def scan(pc, params, run_matrix, **kwargs):
        shifted = run_matrix[0]["seed"] != MATRIX[0]["seed"]
        name = names[int(params[0]) - 100] if params[0] >= 100 else "baseline"
        calls.append((name, shifted))
        score = scores.get(name, (0.1, -0.3))[int(shifted)]
        if score is None:
            raise RuntimeError("check unavailable")
        return NS(overall_robust_score=score, cells=[])

    monkeypatch.setattr(interaction_screen, "_tune_subset", tune)
    monkeypatch.setattr(robust_scan, "run_robust_scan", scan)
    return calls


def test_staged_gains_use_their_own_baselines_and_strict_floor(monkeypatch):
    from tuning.reports import staged_lines

    scores = {MOM: (0.5, -0.1), QUALITY: (0.28, -0.2), BUY: (0.24, -0.4), EXIT: (0.15, -0.3)}
    calls = observations(monkeypatch, scores)
    result = staged_tune.run_staged_tune(DATA, list(scores), MATRIX, min_improve=0.05)
    assert result.accepted_clusters == [MOM]
    assert result.noise_count == 2
    assert result.noise_band == pytest.approx(0.14)
    assert result.min_improve == 0.05
    mom, quality, buy, _ = result.stages
    assert mom.replication_delta == pytest.approx(0.2)
    assert mom.clearance == pytest.approx(0.21)
    assert quality.replicated is True and quality.clearance == pytest.approx(-0.01)
    assert buy.replicated is False and buy.replication_delta == pytest.approx(-0.1)
    assert result.joint_delta is None
    lines = "\n".join(staged_lines(result))
    assert "min_improve 0.0500" in lines and "Clearance -0.0100" in lines
    assert "replicated, at or below floor" in lines and "did not replicate" in lines
    assert calls == [("baseline", False), ("baseline", True)] + [
        (name, True) for name in [*scores, MOM]
    ]


@pytest.mark.parametrize("failed", [None, np.nan])
def test_failed_checks_are_not_noise_or_fake_replication_gains(monkeypatch, failed):
    scores = {MOM: (0.8, failed), BUY: (0.5, -0.1), EXIT: (0.25, -0.35)}
    observations(monkeypatch, scores)
    with pytest.raises((RuntimeError, ValueError), match=r"unavailable|invalid robust score"):
        staged_tune.run_staged_tune(DATA, list(scores), MATRIX)


def test_joint_delta_includes_losing_search_and_survives_resume(monkeypatch, tmp_path):
    from tuning import checkpoint

    monkeypatch.setattr(checkpoint, "checkpoint_dir", lambda: tmp_path)
    calls = observations(
        monkeypatch, {MOM: (0.5, -0.1), BUY: (0.4, -0.2), f"{MOM}+{BUY}": (0.32, None)}
    )
    for resume in (False, True):
        result = staged_tune.run_staged_tune(
            DATA, [MOM, BUY], MATRIX, checkpoint="joint", resume=resume
        )
        assert result.final_score == 0.5
        assert result.joint_delta == pytest.approx(-0.18)
        assert result.noise_count == 0
        assert result.trace_df().iloc[0]["noise band"] == "UNMEASURED"
    assert (f"{MOM}+{BUY}", True) not in calls

    # A missing check for a positive gain is not an intentional skip.
    saved = checkpoint.load("joint")
    saved.marginals[BUY].update(replicated=None, check=None)
    checkpoint.save(saved)
    with pytest.raises(checkpoint.CheckpointMismatch):
        staged_tune.run_staged_tune(DATA, [MOM, BUY], MATRIX, checkpoint="joint", resume=True)


def test_staged_cli_and_small_reliability_view(monkeypatch, capsys):
    from backtesting import data_loader, simulator
    from cli.commands import cmd_auto_tune_all
    from cli.tuning_chart import TuningChart
    from tests.test_tuning_tui import sim
    from tuning import profiles

    observations(
        monkeypatch,
        {MOM: (0.5, -0.1), BUY: (0.4, -0.2), EXIT: (0.25, -0.4), f"{MOM}+{BUY}": (0.57, -0.2)},
    )
    report = NS(n_days=3, train_result=sim([10, 12, 11]), validation_result=sim([10, 11, 13]))
    monkeypatch.setattr(data_loader, "load_and_precompute", lambda *a, **kw: DATA)
    monkeypatch.setattr(profiles, "expand_run_matrix", lambda *a: MATRIX)
    for result in (report.train_result, report.validation_result):
        result.active_excess_return = 0.01
    monkeypatch.setattr(simulator, "run_backtest_report", lambda *a, **kw: report)
    monkeypatch.setattr(
        staged_tune,
        "validate_full_windowed",
        lambda *a, **kw: {
            "report": report, "incumbent_report": report,
            "verdict": "REJECT", "oos_passed": False, "validation_note": "",
            "incumbent_robust_score": 0.1, "incumbent_overfit_score": 0.1,
            "confirmed": False,
            "oos_reasons": ["Holdout gate reason"],
            "overfit_score": 0.1,
            "robust_score": 0.2,
        },
    )
    state = RunState()
    state.study = Study()
    with progress.reporting_to(state):
        cmd_auto_tune_all(clusters=[MOM, BUY, EXIT])
    output = capsys.readouterr().out
    expected = [
        "Noise band: 0.1500",
        "measured n=1",
        MOM,
        "Search +0.4000",
        "Replication +0.2000",
        "Clearance +0.2500",
        "Replication -0.1000",
        "Joint search Δ vs best marginal: +0.0700",
        "Holdout gate reason",
    ]
    for label in expected:
        assert label in output
    assert state.study.staged.joint_delta == pytest.approx(0.07)

    async def inspect():
        app = TuningChart(state.study)
        async with app.run_test(size=(64, 15)) as pilot:
            await pilot.press("4")
            frames = [app.frame.plain]
            for key in ("pagedown", "pagedown", "end"):
                await pilot.press(key)
                frames.append(app.frame.plain)
            for label in [*expected, "Validation portfolio", "No paired windows"]:
                assert label in "\n".join(frames)
            assert all(len(frame.splitlines()) <= 15 for frame in frames)
            assert "Holdout gate reason" in frames[-1].splitlines()[-2]
            await pilot.press("home", "2")
            assert "Validation" in app.frame.plain
            assert "research only" in app.frame.plain
            await pilot.press("q")

    asyncio.run(inspect())


def test_unmeasured_cli_does_not_claim_zero_band(monkeypatch, capsys):
    from backtesting import data_loader
    from cli.commands import cmd_auto_tune_all

    observations(monkeypatch, {MOM: (0.5, -0.1)})
    monkeypatch.setattr(data_loader, "load_and_precompute", lambda *a, **kw: DATA)
    monkeypatch.setattr(
        staged_tune,
        "validate_full_windowed",
        lambda *a, **kw: {"confirmed": False, "scan_error": "unavailable", "verdict": "INCONCLUSIVE"},
    )
    cmd_auto_tune_all(clusters=[MOM])
    output = capsys.readouterr().out
    assert "Noise band: UNMEASURED" in output and "Noise band: 0." not in output
    assert "INCONCLUSIVE" in output and "1000000" not in output
    assert "inside noise band" not in output


def test_dashboard_replays_staged_evidence_without_search_or_comparison(monkeypatch):
    """A completed resume can have no live evaluations and no validation report."""
    from cli import run_dashboard
    from cli.tuning_chart import TuningChart

    observations(monkeypatch, {MOM: (0.5, -0.1)})
    charts = []
    monkeypatch.setattr(run_dashboard, "dashboard_enabled", lambda: True)
    monkeypatch.setattr(TuningChart, "run", lambda self: charts.append(self))

    def job():
        staged_tune.run_staged_tune(DATA, [MOM], MATRIX)

    run_dashboard.run_with_dashboard(job, title="daily-investor auto-tune-all", grace_s=2)
    assert len(charts) == 1

    async def inspect():
        app = charts[0]
        async with app.run_test(size=(64, 15)) as pilot:
            await pilot.press("4")
            assert "Noise band: UNMEASURED" in app.frame.plain
            assert "promotion blocked" in app.frame.plain
            assert "INCONCLUSIVE" in app.frame.plain
            assert "Clearance +0.4000" in app.frame.plain
            await pilot.press("q")

    asyncio.run(inspect())


def test_no_gain_is_not_noise_even_on_resume(monkeypatch, tmp_path):
    from tuning import checkpoint

    monkeypatch.setattr(checkpoint, "checkpoint_dir", lambda: tmp_path)
    calls = observations(monkeypatch, {MOM: (0.1, None)})
    for resume in (False, True):
        result = staged_tune.run_staged_tune(DATA, [MOM], MATRIX, checkpoint="skip", resume=resume)
        assert result.noise_count == 0
        assert result.stages[0].replicated is None
        assert result.stages[0].replication_delta is None
        assert "NOT TESTED" in result.trace_df().iloc[0]["result"]
    assert (MOM, True) not in calls
