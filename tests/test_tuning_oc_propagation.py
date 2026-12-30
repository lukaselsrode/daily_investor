"""A tuning comparison must use one OC setting, including its diagnostic baseline."""

from unittest.mock import Mock

import numpy as np
import pytest

from backtesting import random_walk, simulator
from tests.test_backtest_fixes import _make_precomp
from tuning import constants, interaction_screen, random_tune, telemetry, tuner

SCOPE = "active_sleeve_compounding"
OC = "active_opportunity_cost"


@pytest.mark.parametrize("matrix", [None, [{"horizon_days": 10, "seed": 7, "n_windows": 1}]])
@pytest.mark.parametrize(
    ("preset", "enabled", "expected"),
    [(OC, False, True), (OC, True, None), ("active_core_weights", False, None)],
)
def test_random_samples_and_incumbent_share_oc_and_full_config(
    monkeypatch, matrix, preset, enabled, expected
):
    monkeypatch.setitem(constants.EXIT_DECISION_PARAMS, "opportunity_cost", {"enabled": enabled})
    simulate = Mock(wraps=simulator.run_simulation)
    monkeypatch.setattr(random_walk, "run_simulation", simulate)
    result = random_tune.run_random_weight_tune(
        _make_precomp(230, 2),
        n_samples=2,
        n_windows=1,
        window_days=10,
        scope=SCOPE,
        preset=preset,
        run_matrix=matrix,
    )
    assert result.n_samples == 2 and result.current_summary is not None, result.warnings
    assert simulate.call_count == 3
    calls = simulate.call_args_list
    assert all(c.kwargs["oc_enabled_override"] is expected for c in calls)
    incumbent = constants._current_params()
    np.testing.assert_array_equal(calls[-1].args[1], incumbent)
    active = constants._get_active_indices(SCOPE, preset)
    for call in calls[:-1]:
        assert np.flatnonzero(call.args[1] != incumbent).tolist() == active
    assert constants.EXIT_DECISION_PARAMS["opportunity_cost"] == {"enabled": enabled}


def test_random_search_skips_fully_frozen_preset(monkeypatch):
    monkeypatch.setattr(constants, "TUNING_PARAMS", {"frozen_parameters": []})
    evaluate = Mock()
    monkeypatch.setattr(random_tune, "random_window_backtest", evaluate)
    result = random_tune.run_random_weight_tune(
        _make_precomp(230, 2), preset="active_value_benchmark", n_samples=1
    )
    assert not result.candidates and result.n_samples == 0 and result.warnings
    evaluate.assert_not_called()


@pytest.mark.parametrize(("preset", "override"), [("active_core_weights", True), (OC, False)])
def test_random_source_respects_explicit_oc_setting(monkeypatch, preset, override):
    monkeypatch.setattr(constants, "EXIT_DECISION_PARAMS", {})
    simulate = Mock(wraps=simulator.run_simulation)
    monkeypatch.setattr(random_walk, "run_simulation", simulate)
    result = random_tune.run_random_weight_tune(
        _make_precomp(230, 2),
        n_samples=1,
        n_windows=1,
        window_days=10,
        scope=SCOPE,
        preset=preset,
        oc_enabled_override=override,
    )
    assert result.n_samples == 1 and result.current_summary is not None, result.warnings
    assert [c.kwargs["oc_enabled_override"] for c in simulate.call_args_list] == [override] * 2


def test_full_history_random_search_uses_oc_policy(monkeypatch):
    from ui.components.weight_tuner import _run_full_history_weight_search

    monkeypatch.setattr(constants, "EXIT_DECISION_PARAMS", {})
    simulate = Mock(wraps=simulator.run_simulation)
    monkeypatch.setattr(simulator, "run_simulation", simulate)
    rows = _run_full_history_weight_search(_make_precomp(20, 2), 2, 7, True, None, SCOPE, OC)
    assert len(rows) == 2
    assert [c.kwargs.get("oc_enabled_override") for c in simulate.call_args_list] == [True, True]


def test_interaction_marginals_and_joint_share_composed_oc_setting(monkeypatch):
    monkeypatch.setattr(constants, "EXIT_DECISION_PARAMS", {})
    marginal = interaction_screen.MarginalResult("test", 0.0, constants._current_params(), [])
    subset = Mock(return_value=marginal)
    monkeypatch.setattr(interaction_screen, "_tune_subset", subset)
    interaction_screen.screen_interactions(None, [], ["active_core_weights", OC])
    assert [c.kwargs.get("oc_enabled_override") for c in subset.call_args_list] == [True] * 3


@pytest.mark.parametrize("override", [True, False, None])
def test_telemetry_replays_the_report_oc_setting_and_split(monkeypatch, override):
    data = _make_precomp(30, 2)
    proposed = constants._current_params()
    proposed[54] += 1
    simulate = Mock(wraps=simulator.run_simulation)
    monkeypatch.setattr(simulator, "run_simulation", simulate)
    report = simulator.run_backtest_report(
        data, proposed, slice(0, 20), slice(20, 30), scope=SCOPE, oc_enabled_override=override
    )
    study = telemetry.Study()
    study.report(data, proposed, report, "Staged", True, [], note="paired")
    assert len(study.cases) == 1
    calls = simulate.call_args_list
    assert [len(c.args[0].prices) for c in calls] == [20, 10, 20, 10]
    assert [c.kwargs["oc_enabled_override"] for c in calls] == [override] * 4
    assert all(c.kwargs["scope"] == SCOPE for c in calls)
    for call in calls[2:]:
        np.testing.assert_array_equal(call.args[1], constants._current_params())


def test_telemetry_accepts_explicit_incumbent_setting_without_forwarding_to_compare(monkeypatch):
    data = _make_precomp(20, 2)
    params = constants._current_params()
    report = simulator.run_backtest_report(
        data, params, slice(0, 20), None, oc_enabled_override=True
    )
    replay = Mock(wraps=simulator.run_backtest_report)
    monkeypatch.setattr(simulator, "run_backtest_report", replay)
    study = telemetry.Study()
    study.report(data, params, report, "Control", None, [], oc_enabled_override=False)
    assert len(study.cases) == 1
    assert replay.call_args.kwargs["oc_enabled_override"] is False


def test_tournament_cannot_reintroduce_nonportable_slots():
    incumbent = constants._current_params()
    frozen = [47, 49, 103]
    proposal = incumbent.copy()
    proposal[[46, *frozen]] = 0.321
    pool = tuner.assemble_candidate_pool(
        proposal,
        proposal,
        incumbent,
        {"random": proposal},
        {"lead": proposal},
        {"manual": proposal},
    )
    assert {"random", "lead", "manual"} <= pool.keys()
    for entry in pool.values():
        np.testing.assert_array_equal(entry["params"][frozen], incumbent[frozen])
    assert pool["manual"]["params"][46] == proposal[46]
    assert np.all(proposal[frozen] == 0.321)  # never mutate the caller's vector
