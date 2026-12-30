"""Promotion uses real seeded window selection and aggregation; never run an optimizer here."""

import json
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from backtesting import data_loader, random_walk, simulator, validator
from backtesting.regime_scope import slice_precomp
from cli.commands import cmd_auto_tune_all
from tests.test_backtest_fixes import _make_precomp
from tests.test_fast_validation import _simulate
from tuning import interaction_screen, robust_scan, staged_tune, tuner
from tuning.constants import _current_params
from tuning.profiles import expand_run_matrix

QUICK = expand_run_matrix("quick", "short")


@pytest.fixture
def paired(monkeypatch):
    pc = _make_precomp(1250, 2)
    original = _current_params().copy()
    original[:4] = [0.15, 0.35, 0.25, 0.25]
    candidate = original.copy()
    candidate[0] = 0.4
    monkeypatch.setattr(random_walk, "run_simulation", _simulate)
    monkeypatch.setattr(simulator, "run_simulation", _simulate)
    monkeypatch.setattr(validator.WalkForwardValidator, "validate_report", lambda *a: (True, []))
    return pc, original, candidate


@pytest.mark.parametrize("days", [730, 1243])
def test_incomplete_holdout_stops_before_de(monkeypatch, capsys, days):
    monkeypatch.setattr(data_loader, "load_and_precompute", lambda *a, **k: _make_precomp(days, 2))
    de = Mock(return_value=None)
    monkeypatch.setattr(interaction_screen, "_tune_subset", de)
    monkeypatch.setattr(random_walk, "run_simulation", _simulate)
    monkeypatch.setattr(simulator, "run_simulation", _simulate)
    cmd_auto_tune_all(profile="quick", n_days=2000, clusters=["active_buy_gate"])
    text = capsys.readouterr().out
    assert de.call_count == 0
    assert "INCONCLUSIVE" in text and "365" in text and "holdout" in text


def test_confirmation_uses_one_complete_warmed_standard_plan(paired, monkeypatch):
    pc, original, candidate = paired
    scans = []
    real_scan = robust_scan.run_robust_scan

    def capture(precomp, **kw):
        scan = real_scan(precomp, **kw)
        offset = np.searchsorted(pc.benchmark_prices, precomp.benchmark_prices[0])
        scans.append(
            [
                (c.horizon_days, c.seed, w.start_day + offset, w.end_day + offset)
                for c in scan.cells
                for w in c.summary.window_results
            ]
        )
        return scan

    monkeypatch.setattr(robust_scan, "run_robust_scan", capture)
    report = Mock(wraps=simulator.run_backtest_report)
    monkeypatch.setattr(simulator, "run_backtest_report", report)
    v = staged_tune.validate_full_windowed(pc, candidate, QUICK, original=original)
    assert v["verdict"] == "PASS" and v["confirmed"]
    assert len(scans) == 3 and scans[0] == scans[1] == scans[2]
    assert len(scans[0]) == 180
    assert {h for h, *_ in scans[0]} == {30, 60, 90, 120, 180, 365}
    assert all(875 <= a < b <= 1250 for _, _, a, b in scans[0])
    assert report.call_count == 2
    assert all(c.args[2:4] == (slice(200, 875), slice(875, 1250)) for c in report.call_args_list)
    assert v["robust_score"] > v["control_robust_score"] > v["incumbent_robust_score"]


@pytest.mark.parametrize("fault", ["tie", "loss", "uniform", "overfit", "oos", "deployed"])
def test_rejection_is_not_a_scan_error(paired, monkeypatch, fault):
    pc, original, candidate = paired
    real = robust_scan.run_robust_scan
    flags = []

    def scan(*a, **kw):
        flags.append(kw["oc_enabled_override"])
        result = real(*a, **kw)
        if fault == "overfit":
            result.overfit_warning_score = lambda: 0.51
        if kw["oc_enabled_override"] is False:
            np.testing.assert_array_equal(kw["params"], original)
            result.overall_robust_score = 0.99
        return result

    monkeypatch.setattr(robust_scan, "run_robust_scan", scan)
    if fault == "tie":
        candidate[:] = original
        candidate[6] += 0.01
    if fault == "loss":
        candidate[0] = 0.1
    if fault == "uniform":
        candidate[:4] = 0.25  # changed weights: a tie against the control still loses
    if fault == "oos":
        monkeypatch.setattr(
            validator.WalkForwardValidator, "validate_report", lambda *a: (False, ["drawdown"])
        )
    v = staged_tune.validate_full_windowed(
        pc,
        candidate,
        QUICK,
        original=original,
        oc_enabled_override=True if fault == "deployed" else None,
    )
    assert v["verdict"] == "REJECT" and not v["confirmed"] and v["oos_reasons"]
    if fault == "tie":
        assert len(flags) == 2 and "control_robust_score" not in v
    if fault == "deployed":
        assert flags.count(True) == 3 and flags.count(False) == 1
        assert v["deployed_robust_score"] == 0.99


@pytest.mark.parametrize(
    "fault", ["incumbent", "candidate", "control", "truncated", "unpaired", "nan", "oos"]
)
def test_never_rank_failed_or_unpaired_scans(paired, monkeypatch, fault):
    pc, original, candidate = paired
    real = robust_scan.run_robust_scan

    def scan(*a, **kw):
        result = real(*a, **kw)
        p = kw["params"]
        if fault == "incumbent" and np.array_equal(p, original):
            result.overall_robust_score = -1e6
        if fault == "control" and np.all(p[:4] == 0.25):
            raise RuntimeError("control crashed")
        if np.array_equal(p, candidate):
            if fault == "truncated":
                result.cells[-1].summary.window_results.pop()
            if fault == "unpaired":
                result.cells[0].summary.window_results[0].start_day += 1
                result.cells[0].summary.window_results[0].end_day += 1
            if fault == "candidate":
                raise RuntimeError("candidate crashed")
            if fault == "nan":
                result.overall_robust_score = np.nan
        return result

    monkeypatch.setattr(robust_scan, "run_robust_scan", scan)
    if fault == "oos":
        monkeypatch.setattr(simulator, "run_backtest_report", Mock(side_effect=ValueError("bad")))
    v = staged_tune.validate_full_windowed(pc, candidate, QUICK, original=original)
    assert v["verdict"] == "INCONCLUSIVE" and not v["confirmed"] and v["scan_error"]


@pytest.mark.parametrize("failure", [0, 1, 2, 3])
def test_search_comparison_errors_are_not_noise_or_wins(monkeypatch, capsys, failure):
    monkeypatch.setattr(random_walk, "run_simulation", _simulate)
    monkeypatch.setattr(simulator, "run_simulation", _simulate)
    monkeypatch.setattr(data_loader, "load_and_precompute", lambda *a, **k: _make_precomp(1250, 2))
    scores = [0.1, 0.1, 0.3, 0.3]
    scores[failure] = -1e6
    monkeypatch.setattr(staged_tune, "_robust_score", Mock(side_effect=scores))
    p = _current_params().copy()
    p[6] += 0.05
    de = Mock(return_value=interaction_screen.MarginalResult("active_buy_gate", 0.5, p, [6]))
    monkeypatch.setattr(interaction_screen, "_tune_subset", de)
    cmd_auto_tune_all(profile="quick", clusters=["active_buy_gate"])
    assert de.call_count == int(failure >= 2)
    assert "INCONCLUSIVE" in capsys.readouterr().out


def test_script_preflight_before_search(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["gauntlet_tune_peer3.py", "730"])
    from scripts import gauntlet_tune_peer3

    monkeypatch.setattr(data_loader, "load_and_precompute", lambda *a, **k: _make_precomp(730, 2))
    monkeypatch.setattr(
        interaction_screen, "_tune_subset", lambda *a, **k: pytest.fail("DE started")
    )
    monkeypatch.setattr(gauntlet_tune_peer3, "CHECKPOINT", None)
    monkeypatch.setattr(np, "save", lambda *a, **k: pytest.fail("saved a proposal"))
    gauntlet_tune_peer3.main()
    assert "INCONCLUSIVE" in capsys.readouterr().out


def test_frozen_regime_eligibility_not_longest_active_block(paired, monkeypatch):
    pc, original, candidate = paired
    pc = pc._replace(regime_labels_daily=np.full(len(pc.prices), "neutral", dtype=object))
    # Frozen labels are bullish for this rising benchmark. Active labels must survive
    # slicing without determining eligibility or moving the chronological split.
    simulation = Mock(side_effect=_simulate)
    monkeypatch.setattr(random_walk, "run_simulation", simulation)
    v = staged_tune.validate_full_windowed(pc, candidate, original=original, regime_scope="bullish")
    assert v["verdict"] == "PASS" and v["report"].n_days == 675
    assert all(set(c.args[0].regime_labels_daily) == {"neutral"} for c in simulation.call_args_list)
    v = staged_tune.validate_full_windowed(pc, candidate, original=original, regime_scope="neutral")
    assert v["verdict"] == "INCONCLUSIVE" and "neutral" in v["scan_error"]


def _dated(pc):
    dates = np.datetime64("2020-01-01") + np.arange(len(pc.prices), dtype="timedelta64[D]")
    return pc._replace(dates=tuple(map(str, dates)))


def _refused_comparison(pc, original, monkeypatch, capsys):
    from scripts import gauntlet_compare as compare

    monkeypatch.setattr(sys, "argv", ["gauntlet_compare.py"])
    monkeypatch.setattr(compare, "load_and_precompute", lambda *a, **k: pc)
    monkeypatch.setattr(compare, "_current_params", lambda: original.copy())
    confirm = Mock(wraps=compare.validate_full_windowed)
    monkeypatch.setattr(compare, "validate_full_windowed", confirm)
    compare.main()
    text = capsys.readouterr().out
    assert text.count("VERDICT:") == 1 and "VERDICT: INCONCLUSIVE" in text, text
    confirm.assert_not_called()
    return text


@pytest.mark.parametrize("same_endpoint", [True, False], ids=["same_endpoint", "boundary"])
def test_compare_refuses_overlapping_selection(paired, monkeypatch, capsys, same_endpoint):
    pc, original, candidate = paired
    pc = _dated(pc)
    split, _, _ = staged_tune.confirmation_preflight(pc)
    stop = len(pc.prices) if same_endpoint else split + 1
    selection = slice_precomp(pc, slice(stop - 365, stop))
    tuner._save_selected_lead(candidate, 365, selection)
    text = _refused_comparison(pc, original, monkeypatch, capsys)
    assert pc.dates[split] in text and selection.dates[-1] in text


@pytest.mark.parametrize("fault", ["short", "stacked", "nan", "unpinned"])
def test_compare_never_repairs_a_bound_vector(paired, monkeypatch, capsys, fault):
    pc, original, candidate = paired
    pc = _dated(pc)
    if fault == "short":
        candidate = candidate[:-1]
    elif fault == "stacked":
        candidate = np.stack([original, candidate])
    elif fault == "nan":
        candidate[4] = np.nan
    elif fault == "unpinned":
        candidate[4] = 0.8
    tuner._save_selected_lead(candidate, 365, slice_precomp(pc, slice(365)))
    _refused_comparison(pc, original, monkeypatch, capsys)


@pytest.mark.parametrize(
    "fault",
    [
        "legacy", "vector", "layout", "date_edit", "undated_save", "missing_dates",
        "short_dates", "unordered_dates", "bad_metadata",
    ],
)
def test_compare_refuses_unverified_lead_before_confirmation(
    paired, monkeypatch, tmp_path, capsys, fault
):
    from tuning import constants

    pc, original, candidate = paired
    pc = _dated(pc)
    path = tmp_path / "leads_selected_365d.npy"
    sidecar = path.with_suffix(".json")
    selection = slice_precomp(pc, slice(365))
    tuner._save_selected_lead(candidate, 365, selection)
    assert sidecar.is_file()
    if fault == "legacy":
        sidecar.unlink()
        loaded = tuner._load_lead_vectors([str(path)])
        np.testing.assert_array_equal(loaded["lead:leads_selected_365d"], candidate)
    elif fault == "vector":
        candidate[0] = np.nextafter(candidate[0], 0)
        np.save(path, candidate)
    elif fault == "layout":
        monkeypatch.setattr(constants, "PARAM_NAMES", constants.PARAM_NAMES[::-1])
    elif fault == "date_edit":
        metadata = json.loads(sidecar.read_text())
        metadata["selection_end"] = selection.dates[-2]
        sidecar.write_text(json.dumps(metadata))
    elif fault == "undated_save":
        # Re-saving even identical bytes must invalidate an old selection date.
        tuner._save_selected_lead(candidate, 365, selection._replace(dates=None))
        np.testing.assert_array_equal(np.load(path), candidate)
    elif fault == "missing_dates":
        pc = pc._replace(dates=None)
    elif fault == "short_dates":
        pc = pc._replace(dates=pc.dates[:-1])
    elif fault == "unordered_dates":
        pc = pc._replace(dates=(*pc.dates[:-1], pc.dates[0]))
    elif fault == "bad_metadata":
        sidecar.write_text("{")

    _refused_comparison(pc, original, monkeypatch, capsys)


@pytest.mark.parametrize("entry", ["cli", "peer3", "compare"])
def test_entry_points_share_oc_environment_and_one_verdict(paired, monkeypatch, capsys, entry):
    from scripts import gauntlet_compare, gauntlet_tune_peer3

    from tuning import constants

    pc, original, _ = paired
    candidate = original.copy()
    candidate[54] += 1
    preset = "active_opportunity_cost"
    monkeypatch.setattr(data_loader, "load_and_precompute", lambda *a, **k: pc)
    monkeypatch.setattr(constants, "_current_params", lambda: original.copy())
    monkeypatch.setattr(constants, "EXIT_DECISION_PARAMS", {"opportunity_cost": {"enabled": False}})
    flags = []

    def simulate(window, params, **kw):
        flags.append(kw["oc_enabled_override"])
        proxy = params.copy()
        proxy[0] += 0.1 * (params[54] - original[54])
        return _simulate(window, proxy, **kw)

    def propose(data, name, matrix, *a, **kw):
        assert matrix == QUICK and len(data.prices) == 875
        assert kw["oc_enabled_override"] is True
        np.testing.assert_array_equal(kw["baseline"], original)
        # No re-reading the incumbent after discovery.
        monkeypatch.setattr(constants, "_current_params", lambda: candidate.copy())
        return interaction_screen.MarginalResult(name, 0.5, candidate, [54])

    monkeypatch.setattr(interaction_screen, "_tune_subset", propose)
    monkeypatch.setattr(random_walk, "run_simulation", simulate)
    monkeypatch.setattr(simulator, "run_simulation", simulate)
    if entry == "compare":
        pc = _dated(pc)
        # Selection ends immediately before the first scored row, not before warm-up.
        tuner._save_selected_lead(candidate, 365, slice_precomp(pc, slice(875 - 365, 875)))
    save = Mock()
    monkeypatch.setattr(np, "save", save)
    if entry == "cli":
        cmd_auto_tune_all(profile="quick", n_days=1250, clusters=[preset])
    elif entry == "peer3":
        monkeypatch.setattr(sys, "argv", ["gauntlet_tune_peer3.py", "1250", preset])
        monkeypatch.setattr(gauntlet_tune_peer3, "CHECKPOINT", None)
        gauntlet_tune_peer3.main()
    else:
        monkeypatch.setattr(sys, "argv", ["gauntlet_compare.py", "quick", "1250"])
        monkeypatch.setattr(gauntlet_compare, "load_and_precompute", lambda *a, **k: pc)
        monkeypatch.setattr(gauntlet_compare, "_current_params", lambda: original.copy())
        gauntlet_compare.main()
    text = capsys.readouterr().out
    assert text.count("VERDICT:") == 1 and "VERDICT: PASS" in text
    assert "180 windows per arm" in text and text.count("excess-vs-SPY") == 6
    assert "Deployed OC-off incumbent" in text and "ORIGINAL incumbent" in text
    assert flags[0] is True and flags[-1] is False and None not in flags
    assert flags == sorted(flags, reverse=True)
    assert save.call_count == int(entry == "peer3")


def test_partial_replication_is_not_evidence(paired, monkeypatch, capsys):
    pc, _, candidate = paired
    real = robust_scan.run_robust_scan

    def scan(*a, **kw):
        result = real(*a, **kw)
        if len(result.cells) == 3 and np.array_equal(kw["params"], candidate):
            result.cells[-1].summary.n_failed_windows = 1
        return result

    monkeypatch.setattr(robust_scan, "run_robust_scan", scan)
    monkeypatch.setattr(data_loader, "load_and_precompute", lambda *a, **k: pc)
    preset = "active_buy_gate"
    proposal = interaction_screen.MarginalResult(preset, 0.5, candidate, [0])
    monkeypatch.setattr(interaction_screen, "_tune_subset", Mock(return_value=proposal))
    cmd_auto_tune_all(profile="quick", n_days=1250, clusters=[preset])
    assert "VERDICT: INCONCLUSIVE" in capsys.readouterr().out

def test_staged_defaults_can_fit_standard_holdout(monkeypatch):
    import cli.commands
    from cli.main import _cmd_auto_tune_all

    calls = Mock()
    monkeypatch.setattr(cli.commands, "cmd_auto_tune_all", calls)
    _cmd_auto_tune_all([])
    days = calls.call_args.kwargs["n_days"]
    staged_tune.confirmation_preflight(_make_precomp(days, 2))
    _cmd_auto_tune_all(["--days", "730"])
    assert calls.call_args.kwargs["n_days"] == 730

def test_strict_confirmation_never_falls_back_to_static(monkeypatch, tmp_path):
    monkeypatch.setenv("FMP_CACHE_DIR", str(tmp_path))
    with pytest.raises(ValueError, match="requires"):
        data_loader.load_and_precompute(1300, strict_tuning=True)


@pytest.mark.parametrize("force_oc,expected", [(None, 1), (True, 2)])
def test_retained_incumbent_reuses_report_and_scan_but_not_deployed_control(
    paired, monkeypatch, force_oc, expected
):
    pc, original, _ = paired
    scan = Mock(wraps=robust_scan.run_robust_scan)
    report = Mock(wraps=simulator.run_backtest_report)
    monkeypatch.setattr(robust_scan, "run_robust_scan", scan)
    monkeypatch.setattr(simulator, "run_backtest_report", report)
    result = staged_tune.validate_full_windowed(
        pc, original.copy(), original=original, oc_enabled_override=force_oc
    )
    assert result["verdict"] == "REJECT"
    assert report.call_count == scan.call_count == expected
    assert result["scan"] is result["incumbent_scan"]
    assert result["report"] is result["incumbent_report"]
