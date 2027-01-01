"""D25: every buy pass draws on live's pool: `risk.max_sentiment_candidates` names, taken after
the cooldown, refilled on each pass. The accounts are put to the real `rebalance()` as in D24.
"""

import logging

import numpy as np
import pytest

import tuning.constants as tc
import util
from backtesting import simulator as sim
from tests.test_sim_live_buy_passes import (
    _first,
    _plain,
    live_run,
    make_case,
    replay,
    same,
    simulate,
)
from tests.test_sim_live_buy_passes import world as world
from tests.test_sim_live_parity_exits import LOOSE, _mk_precomp, _params
from tests.test_tuning_promotion import panel, target  # noqa: F401 - shared fixtures
from tuning.presets import _PRESETS
from util import CANDIDATE_SELECTION_PARAMS


def _wide(seed, **given):
    """20 to 60 names, more than the pool holds, and a cooldown that outlasts the window."""
    rng = np.random.default_rng([seed, 25])
    return make_case(
        rng, names=int(rng.integers(20, 61)), pool=int(rng.choice([2, 4, 8, 20])),
        cooldown=int(rng.choice([3, 20])), **given)


@pytest.mark.parametrize("seed", range(60))
def test_every_rebalance_buys_from_the_pool_of_the_real_live_run(world, monkeypatch, seed):
    for day, theirs, ours, their_etf, our_etf, passes in replay(_wide(seed), world, monkeypatch):
        assert same(theirs, ours), (day, theirs, ours, passes)
        if day:
            assert our_etf == pytest.approx(their_etf, abs=0.05), (day, passes)


def test_the_old_cut_buys_something_else(world, monkeypatch):
    """The comparison above can fail: with the 12-name cut it does, on every rebalance day."""
    monkeypatch.setitem(LOOSE, "max_candidates", 12)
    differs = {
        day
        for seed in range(40)
        for day, theirs, ours, *_ in replay(
            _wide(seed), world, monkeypatch, live_candidate_pool=False)
        if not same(theirs, ours)
    }
    assert differs == {0, 5, 10, 15}


def _bought(result, day="0"):
    return {t.symbol for t in result.trade_log if t.side == "buy" and t.date == day}


def test_the_pool_size_is_the_key_live_reads(world, monkeypatch):
    case = _plain([1.0 - 0.01 * i for i in range(30)], 5000.0, max_buys_per_rebalance=50,
                  max_iterations=1, max_order_pct_of_cash=0.02, pool=7)
    assert _first(replay(case, world, monkeypatch))[0] == {f"S{i}" for i in range(7)}
    monkeypatch.setitem(LOOSE, "max_candidates", 3)
    assert len(_bought(simulate(case)[1])) == 7
    assert len(_bought(simulate(case, live_candidate_pool=False)[1])) == 3


def test_the_pool_refills_on_every_pass(world, monkeypatch):
    case = _plain([1.0 - 0.01 * i for i in range(12)], 5000.0, max_buys_per_rebalance=50,
                  max_single_position_pct=0.05, max_iterations=3, pool=4)
    bought, passes = _first(replay(case, world, monkeypatch))
    assert [len(p) for p in passes] == [4, 4, 4] and len(bought) == 12


def test_a_name_its_type_keeps_out_uses_a_place_on_every_pass(world, monkeypatch):
    case = _plain([1.0 - 0.01 * i for i in range(8)], 5000.0, max_single_position_pct=0.05, pool=3)
    for i in (0, 1):
        case["labels"][i] = "speculative_momentum"
    case["policies"]["speculative_momentum"] = {
        **case["policies"]["core_default"], "enabled": False}
    bought, passes = _first(replay(case, world, monkeypatch))
    assert passes[0] == ["S2"] and passes[1] == ["S3"] and not bought & {"S0", "S1"}
    case["labels"][2] = "speculative_momentum"  # all three places
    assert _first(replay(case, world, monkeypatch)) == (set(), [[]])


@pytest.mark.parametrize("passes", [True, False])
def test_a_recently_sold_name_takes_no_place(world, monkeypatch, passes):
    """S0 halves and is sold on day 5; the two places go to the next names, not to one of them."""
    case = _plain([1.0, 0.9, 0.5, 0.4, 0.3], 200.0, contribution=200.0, pool=2, cooldown=20,
                  max_order_pct_of_cash=0.5, max_iterations=1, max_single_position_pct=0.5)
    case["prices"][5:, 0] = 40.0
    if passes:
        rows = replay(case, world, monkeypatch)
        assert all(same(theirs, ours) for _, theirs, ours, *_ in rows)
    else:
        world(case)
    _, result, _ = simulate(case, live_buy_passes=passes)
    assert "S0" in {t.symbol for t in result.trade_log if t.side == "sell" and t.date == "5"}
    assert _bought(result, "5") == {"S1", "S2"}
    monkeypatch.setitem(LOOSE, "max_candidates", 2)
    _, before, _ = simulate(case, live_buy_passes=passes, live_candidate_pool=False)
    assert _bought(before, "5") == {"S1"}


def test_slot_45_moves_nothing_in_the_simulator(world):
    """The vector slot is the before arm's pool size and dead in the live-faithful run."""
    case = _plain([1.0 - 0.01 * i for i in range(30)], 5000.0, max_buys_per_rebalance=50)
    world(case)

    def run(cap, **kw):
        vector = np.concatenate([_params(index_pct=0.0), np.zeros(30)])
        vector[40], vector[45] = 1.0, cap
        scores = np.linspace(1.0, 0.5, 30)
        return sim.select_candidates(
            0, scores, _mk_precomp(n_days=3, n_stocks=30), vector, LOOSE, **kw)

    wide, narrow = run(50), run(5)
    assert np.array_equal(wide[0], narrow[0]) and wide[0].sum() == 20 == narrow[1].n_candidates
    assert run(5, live_pool=False)[0].sum() == 5
    everyone, report = run(5, cut=False)
    assert everyone.sum() == 30 and report.n_candidates == 20


# ── max_candidates (45), top_percentile (40, D26) and the cadence (57, D27) are not searched ──

SIZING = ["active_position_sizing", "active_breadth_turnover"]
GATES = ["active_candidate_filters", "active_buy_gate", "active_breadth_turnover"]
# setting: (two moved values, presets that log the freeze, what the log names instead)
RETIRED = {
    "candidate_selection.max_candidates": ((30.0, 7.0), SIZING, "risk.max_sentiment_candidates"),
    "candidate_selection.top_percentile": ((0.33, 0.07), GATES, "entry_threshold_override"),
    "backtest.rebalance_frequency_days": (
        (10.0, 2.0), ["active_rebalance_cooldown", "active_breadth_turnover"], "same money"),
}
retired = pytest.mark.parametrize("key", RETIRED)
OPEN = [name for name, spec in _PRESETS.items() if "stopped" not in spec]


def _moved(key, which=0):
    vector, slot = tc._current_params(), tc._CONFIG_PATH_TO_PARAM_IDX[key]
    assert vector[slot] != RETIRED[key][0][which]
    vector[slot] = RETIRED[key][0][which]
    return vector


@retired
@pytest.mark.parametrize("scope", ["overall_strategy", "active_sleeve_compounding", "etf_allocation"])
def test_no_scope_or_preset_searches_it(monkeypatch, scope, key):
    monkeypatch.setitem(tc.TUNING_PARAMS, "frozen_parameters", [])
    slot = tc._CONFIG_PATH_TO_PARAM_IDX[key]
    for preset in (None, *OPEN):
        assert slot not in tc._get_active_indices(scope, preset=preset), preset
    assert not [n for n, spec in _PRESETS.items() if key in spec["unfreeze"] or
                key.split(".")[1] in spec["description"]]


@retired
@pytest.mark.parametrize("preset", sorted({*SIZING, *GATES, "active_rebalance_cooldown", "active_exits"}))
def test_a_sizing_search_says_so(caplog, preset, key):
    with caplog.at_level(logging.WARNING, logger=tc.logger.name):
        tc._get_active_indices(preset=preset)
    said = [m for m in caplog.messages if "FROZEN" in m and key in m]
    assert len(said) == (preset in RETIRED[key][1])
    assert all(RETIRED[key][2] in m for m in said)


@retired
def test_a_lead_that_moves_it_is_refused_before_the_searches(tmp_path, monkeypatch, key):
    from tuning import tuner

    path, incumbent = tmp_path / "lead.npy", tc._current_params()
    np.save(path, _moved(key))
    with pytest.raises(ValueError, match=f"lead.npy moves {key}"):
        tuner._load_lead_vectors([str(path)], incumbent)
    np.save(path, incumbent[:80])  # an older, shorter layout at today's value
    assert "lead:lead" in tuner._load_lead_vectors([str(path)], incumbent)
    np.save(path, _moved(key)[:80])
    with pytest.raises(ValueError, match=key):
        tuner._load_lead_vectors([str(path)], incumbent)

    monkeypatch.setattr(
        tuner, "load_and_precompute", lambda *a, **k: _mk_precomp(n_days=40, n_stocks=3))
    monkeypatch.setattr(tuner, "_run_single", lambda *a, **k: pytest.fail("a search started"))
    for given in ({"lead_vector_paths": [str(path)]}, {"extra_candidates": {"mine": _moved(key)}}):
        with pytest.raises(ValueError, match=key):
            tuner.run_auto_tune(n_days=40, **given)


@retired
def test_the_tournament_pins_it_and_refuses_supplied_vectors(key):
    from tuning.tuner import assemble_candidate_pool

    base, slot = tc._current_params(), tc._CONFIG_PATH_TO_PARAM_IDX[key]
    pool = assemble_candidate_pool(_moved(key), _moved(key, 1), base, random_topk_vectors={"r": _moved(key)})
    assert {entry["params"][slot] for entry in pool.values()} == {base[slot]}
    for group in ("lead_vectors", "manual_vectors"):
        with pytest.raises(ValueError, match=key):
            assemble_candidate_pool(base, base, base, **{group: {"x": _moved(key)}})


@retired
def test_promotion_refuses_it(target, panel, key):  # noqa: F811
    from tuning.promotion import prepare

    with pytest.raises(PermissionError, match=f"frozen or out-of-scope parameter: {key}"):
        prepare(_moved(key), panel)


@pytest.mark.parametrize("key", [k for k in RETIRED if k.startswith("candidate")])
def test_recorded_strategies_keep_it_only_at_today_s_value(tmp_path, key):
    from research.evolution import seeding

    now = CANDIDATE_SELECTION_PARAMS[key.split(".")[1]]
    floor = "candidate_selection.min_quality_score"
    assert key not in seeding.domain({}) and key not in {r["name"] for r in seeding.registry()}
    with pytest.raises(ValueError, match="frozen: no effect"):
        seeding.domain({"fields": {key: [10, 20]}})
    assert seeding.canonical({key: now, floor: 0.1}, {}) == seeding.canonical({floor: 0.1}, {})
    for bad in (now + 1, None, True, float("nan")):
        with pytest.raises(ValueError, match="frozen: no effect"):
            seeding.canonical({key: bad}, {})

    path = tmp_path / "mine.yaml"
    options = {"islands": 3, "capacity": 4, "files": [path]}
    for head in ("", "genes:\n  "):
        def founder(cap, project, head=head):
            path.write_text(f"{head}{key}: {cap}\n{'  ' if head else ''}{floor}: 0.1\n")
            rows = seeding.founders(options | {"project": project}, 1, [])
            return next(r for r in rows if r["source"] == "manual")

        assert founder(now, False)["diff"] == {floor: 0.1}
        with pytest.raises(ValueError, match="frozen: no effect"):
            founder(now + 1, False)
        assert founder(now + 1, True)["projected"] == [key]


WITHOUT_A_SLOT = {  # D27: entry rules of the simulator that live does not have; a moved value
    "candidate_selection.mode": "absolute",
    "candidate_selection.use_absolute_score_floor": True,
    "candidate_selection.absolute_score_floor": 0.5,
    "candidate_selection.allow_income_defensive_exception": True,
}


class _Watched(dict):
    """Settings that refuse to hand out the four, by name or as a whole."""

    def __getitem__(self, key):
        assert f"candidate_selection.{key}" not in WITHOUT_A_SLOT, f"live read {key}"
        return super().__getitem__(key)

    def get(self, key, default=None):
        return self[key] if key in self else default

    def _whole(self, *_):
        raise AssertionError("live passed the settings on as a whole")

    __iter__ = items = values = keys = copy = _whole


def test_live_does_not_read_the_settings_without_a_slot(world, monkeypatch):
    import portfolio.manager as live
    from data import news

    case = _plain([1.0 - 0.01 * i for i in range(8)], 5000.0, index_pct=0.5)
    world(case)
    pre, result, trace = simulate(case)
    watched = _Watched(CANDIDATE_SELECTION_PARAMS)
    assert {k.split(".")[1] for k in WITHOUT_A_SLOT} <= set(CANDIDATE_SELECTION_PARAMS)
    monkeypatch.setattr(live, "CANDIDATE_SELECTION_PARAMS", watched)
    monkeypatch.setattr(util, "CANDIDATE_SELECTION_PARAMS", watched)
    bought = [live_run(case, pre, result, trace, day, monkeypatch)[0].stock_buys
              for day in (0, 5, 10, 15)]
    assert len(bought[0]) > 1
    assert news._entry_floor() is not None
    with pytest.raises(AssertionError, match="live read mode"):
        watched.get("mode")


@pytest.mark.parametrize("key", [*WITHOUT_A_SLOT, "exit_decision.trim_requires_positive_momentum"])
def test_recorded_settings_without_a_slot_load_only_at_today_s_value(key):
    from research.evolution import seeding

    section, name = key.split(".")
    now = getattr(util, f"{section.upper()}_PARAMS")[name]
    floor = "candidate_selection.min_quality_score"
    assert key not in {row["name"] for row in seeding.registry()}
    assert seeding.canonical({key: now, floor: 0.1}, {}) == seeding.canonical({floor: 0.1}, {})
    for bad in (WITHOUT_A_SLOT.get(key, True), int(now) if isinstance(now, bool) else False):
        with pytest.raises(ValueError, match="frozen: no effect"):
            seeding.canonical({key: bad, floor: 0.1}, {})
    with pytest.raises(ValueError, match="frozen: no effect"):
        seeding.domain({"fields": {key: "evolve"}})


def test_a_setting_recorded_as_inactive_is_not_a_move():
    """Campaigns recorded None for the level of a floor that was off, and for the percentile of a
    strategy that selected on a fixed score. The second is refused for its mode."""
    from research.evolution.seed_domain import split_retired

    mode, switch = "candidate_selection.mode", "candidate_selection.use_absolute_score_floor"
    level, share = "candidate_selection.absolute_score_floor", "candidate_selection.top_percentile"
    assert split_retired({switch: False, level: None}, project=False) == ({}, [])
    assert split_retired({mode: "absolute", share: None}) == ({}, [mode])
    for genes, moved in (({share: None}, share), ({switch: True, level: None}, level)):
        assert moved in split_retired(genes)[1]
        with pytest.raises(ValueError, match="frozen: no effect"):
            split_retired(genes, project=False)


@pytest.mark.parametrize("scope", ["overall_strategy", "active_sleeve_compounding"])
def test_a_stock_search_moves_no_etf_weight(caplog, scope):
    """D27: a stock scope neither simulates nor promotes them."""
    weights = tc._etf_weight_slot_indices()
    for preset in OPEN:
        assert not weights & set(tc._get_active_indices(scope, preset=preset)), preset
    assert sum("ETF weights" in m for m in caplog.messages) == 2  # the two ETF presets
    assert weights == set(tc._get_active_indices("etf_allocation", preset="etf_allocation"))
