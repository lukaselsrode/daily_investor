"""D18 — the general take-profit and trailing stop, when each holding's type has its own.

With archetype_management on, a stock sells on its type's levels. So the tuner must not search
the two general ones, and a name that cannot be classified must be counted."""

import logging

import numpy as np
import pytest

import backtesting.simulator as sim
import portfolio.manager as mg
import tuning.constants as tc
from tests.test_active_sleeve_accounting import _make_precomp
from tests.test_live_path_audit_fixes import _holding, quiet_manager  # noqa: F401 - shared fixture
from tests.test_tuning_promotion import panel, target  # noqa: F401 - shared fixtures
from tuning.presets import _PRESETS

GENERAL = {"sell_rules.take_profit_pct", "sell_rules.trailing_stop_pct"}
SLOTS = {tc._CONFIG_PATH_TO_PARAM_IDX[p] for p in GENERAL}
SEARCHING = [n for n, spec in _PRESETS.items() if GENERAL & set(spec.get("unfreeze", []))]
SCOPES = ["overall_strategy", "active_sleeve_compounding"]


def _set_types(monkeypatch, on):
    """In the dict each module holds: a test that reloads util gives util a new one."""
    for module in (tc, sim, mg):
        monkeypatch.setitem(module.ARCHETYPE_PARAMS, "enabled", on)


@pytest.fixture
def typed(monkeypatch):
    _set_types(monkeypatch, True)


@pytest.fixture
def untyped(monkeypatch):
    _set_types(monkeypatch, False)


# ── tuner ───────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("scope", SCOPES)
@pytest.mark.parametrize("preset", [None, *SEARCHING])
def test_dead_general_levels_are_frozen_loudly(typed, caplog, scope, preset):
    with caplog.at_level(logging.WARNING, logger=tc.logger.name):
        active = set(tc._get_active_indices(scope, preset=preset))
    assert not active & SLOTS and active, "only the two dead slots may go"
    said = " ".join(caplog.messages)
    wanted = GENERAL if preset is None else GENERAL & set(_PRESETS[preset]["unfreeze"])
    assert "FROZEN" in said and all(path in said for path in wanted)


@pytest.mark.parametrize("scope", SCOPES)
@pytest.mark.parametrize("preset", SEARCHING)
def test_general_levels_stay_searchable_without_types(untyped, caplog, scope, preset):
    wanted = {tc._CONFIG_PATH_TO_PARAM_IDX[p] for p in GENERAL & set(_PRESETS[preset]["unfreeze"])}
    assert wanted <= set(tc._get_active_indices(scope, preset=preset))
    assert not [m for m in caplog.messages if "FROZEN" in m and any(p in m for p in GENERAL)]


def test_nothing_else_is_frozen(monkeypatch):
    surfaces, names = [], [p for p, s in _PRESETS.items() if "stopped" not in s]
    for on in (True, False):
        _set_types(monkeypatch, on)
        surfaces.append({p: set(tc._get_active_indices(preset=p)) for p in (None, *names)})
    with_types, without = surfaces
    assert {p: without[p] - with_types[p] for p in without} == {
        p: without[p] & SLOTS for p in without
    }


def test_saved_vectors_cannot_carry_a_general_level_into_the_tournament(typed):
    from tuning.tuner import assemble_candidate_pool

    base = tc._current_params()
    lead = base.copy()
    lead[list(SLOTS)] = [0.20, -0.06]
    pool = assemble_candidate_pool(base, base, base, lead_vectors={"old": lead})
    for entry in pool.values():
        assert entry["params"][list(SLOTS)] == pytest.approx(base[list(SLOTS)])


@pytest.mark.parametrize("path", sorted(GENERAL))
def test_promotion_refuses_a_general_level(typed, target, panel, path):  # noqa: F811
    from tuning.promotion import prepare

    vector = tc._current_params()
    slot = tc._CONFIG_PATH_TO_PARAM_IDX[path]
    vector[slot] = np.mean(tc.BOUNDS[slot])
    with pytest.raises(PermissionError, match=f"frozen or out-of-scope parameter: {path}"):
        prepare(vector, panel)


# ── classification failures ─────────────────────────────────────────────────────────────


@pytest.fixture
def one_name_fails(typed, monkeypatch):
    from portfolio import position_archetypes as pa

    real, calls = pa.classify_archetype_full_from_scores, []

    def classify(**kw):
        calls.append(1)
        if len(calls) == 1:
            raise ValueError("bad input")
        return real(**kw)

    monkeypatch.setattr(pa, "classify_archetype_full_from_scores", classify)
    return calls


def test_classification_failures_are_counted_and_reported(one_name_fails, caplog):
    precomp = _make_precomp(n_days=40)
    with caplog.at_level(logging.WARNING, logger=sim.logger.name):
        report = sim.run_backtest_report(precomp, None, slice(0, 40), None)
    assert one_name_fails, "the fixture must classify a name"
    assert report.train_result.archetype_classification_failures == 1
    assert any("1 name(s) could not be classified in the train window" in n for n in report.notes)
    assert "CLASSIFICATION FAILED for 1 name(s)" in caplog.text and "bad input" in caplog.text


def test_windows_carry_the_count(one_name_fails):
    from backtesting.random_walk import random_window_backtest

    precomp = _make_precomp(n_days=300)
    out = random_window_backtest(precomp, tc._current_params(), n_windows=2, window_days=40, seed=1)
    counts = [w.archetype_classification_failures for w in out.window_results]
    assert sum(counts) == 1 == out.archetype_classification_failures
    assert out.summary_dict()["archetype_classification_failures"] == 1


def test_no_failure_no_note(typed, caplog):
    report = sim.run_backtest_report(_make_precomp(n_days=40), None, slice(0, 40), None)
    assert report.train_result.archetype_classification_failures == 0
    assert "could not be classified" not in " ".join(report.notes)
    assert "CLASSIFICATION FAILED" not in caplog.text


def test_live_logs_a_classification_failure_at_warning(typed, monkeypatch, caplog, quiet_manager):  # noqa: F811
    def boom(*a, **k):
        raise ValueError("forced")

    monkeypatch.setattr(mg, "classify_archetype", boom)
    pm, broker = quiet_manager({"X": _holding(100.0, 100.0)})
    with caplog.at_level(logging.WARNING, logger=mg.logger.name):
        pm.sell_cycle()
    assert "Archetype classification failed for X: forced" in caplog.messages
    assert broker.sold == []
