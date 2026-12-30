"""Exercise the robust Streamlit DE path without downloading or simulating market data."""

from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
from scipy import optimize

from tuning import constants, robust_scan
from tuning.profiles import projected_tune_cost
from ui.components import weight_tuner
from ui.services import backtest_service

SCOPE = "active_sleeve_compounding"


@pytest.fixture
def ui(monkeypatch):
    st = MagicMock(session_state={})
    st.columns.side_effect = lambda n: [MagicMock() for _ in range(n)]
    st.radio.return_value = "🎲 Random Windows"
    st.number_input.side_effect = lambda *a, key, value, **kw: (
        4 if key in {"sp_maxiter", "sp_popsize"} else value
    )
    st.button.return_value = True
    monkeypatch.setattr(weight_tuner, "st", st)
    monkeypatch.setattr(weight_tuner, "profile_selectors", lambda *_: ("quick", "short"))
    monkeypatch.setattr(backtest_service, "load_precomp", Mock(return_value=object()))
    monkeypatch.setattr(constants, "EXIT_DECISION_PARAMS", {})
    return st


@pytest.mark.parametrize(
    ("preset", "oc"), [("active_opportunity_cost", True), ("active_core_weights", None)]
)
def test_robust_de_only_searches_active_slots(ui, monkeypatch, preset, oc):
    # Freeze the middle OC slot to exercise non-contiguous, non-prefix indices.
    monkeypatch.setattr(
        constants,
        "TUNING_PARAMS",
        {"frozen_parameters": ["exit_decision.opportunity_cost.reclaim_band"]},
    )
    active = constants._get_active_indices(SCOPE, preset)
    incumbent = constants._current_params()
    bounds = constants._effective_bounds(SCOPE, preset)
    frozen = np.setdiff1d(np.arange(len(incumbent)), active)
    assert any(bounds[i][0] < bounds[i][1] for i in frozen)

    de = Mock(wraps=optimize.differential_evolution)
    monkeypatch.setattr(optimize, "differential_evolution", de)
    scans = []

    def score(precomp, **kwargs):
        scans.append(kwargs)
        if len(scans) == 1:
            raise ValueError("failed cell must lose even against negative scores")
        return robust_scan.RobustScanResult(
            kwargs["run_matrix"],
            [],
            kwargs["scope"],
            overall_robust_score=-1.0 - float(np.sum(kwargs["params"][active] ** 2)),
        )

    monkeypatch.setattr(robust_scan, "run_robust_scan", score)
    weight_tuner._render_scipy_mode(SCOPE, preset, "neutral")
    ui.error.assert_not_called()
    assert de.call_args.args[1] == [bounds[i] for i in active]
    result = ui.session_state["sp_result"]
    assert result["active_params"] == [constants.PARAM_NAMES[i] for i in active]
    assert result["n_evals"] == len(scans) - 1 > 1
    assert np.all(np.ptp([s["params"][active] for s in scans[:-1]], axis=0) > 0)
    for scan in scans:
        np.testing.assert_array_equal(scan["params"][frozen], incumbent[frozen])
        assert scan["scope"] == SCOPE and scan["regime_scope"] == "neutral"
        assert scan["oc_enabled_override"] is oc
        assert scan["run_matrix"] == result["run_matrix"]
    assert all(s.get("on_cell_error", "raise") == "raise" for s in scans[:-1])
    assert scans[-1]["on_cell_error"] == "skip"
    np.testing.assert_array_equal(result["params"], scans[-1]["params"])
    assert result["score"] == pytest.approx(result["scan_result"].overall_robust_score)
    assert result["score"] < 0
    assert len(ui.dataframe.call_args_list[0].args[0]) == len(incumbent)
    cost = projected_tune_cost(result["run_matrix"], maxiter=4, popsize=4, n_params=len(active))
    assert f"{cost['sims_total']:,} simulations" in str(ui.caption.call_args_list)


def test_robust_de_no_active_slots_skips_load_and_search(ui, monkeypatch):
    monkeypatch.setattr(constants, "_get_active_indices", lambda **kw: [])
    monkeypatch.setattr(optimize, "differential_evolution", Mock())
    weight_tuner._render_scipy_mode(SCOPE, "active_core_weights")
    backtest_service.load_precomp.assert_not_called()
    optimize.differential_evolution.assert_not_called()
    ui.warning.assert_called_once()
    assert "sp_result" not in ui.session_state
