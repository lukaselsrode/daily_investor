"""Offline fixtures: neither historical data nor a simulation run is required."""

import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from backtesting.decision_overrides import decisions, overrides
from backtesting.simulator import _dae_soft_exit_full_exit, select_candidates
from core.paths import CONFIG_FILE
from portfolio.decision_adjustment_engine import DecisionAdjustmentEngine, DecisionInput
from research.evolution import seeding as seed
from research.v4_base import SCOPE, token
from tuning.constants import exit_floors_cfg_from_params
from tuning.genetic.domains import FLOOR, MODE, resolve
from tuning.genetic.ladder import FIELDS
from util import CANDIDATE_SELECTION_PARAMS, EXIT_DECISION_PARAMS

pytestmark = pytest.mark.usefixtures("recorded_domain")
CAP = "candidate_selection.max_candidates"
QUALITY = "candidate_selection.min_quality_score"
ABS = "candidate_selection.absolute_score_floor"
PCT = "candidate_selection.top_percentile"
SWITCH = "exit_decision.positive_momentum_exit_downgrade"
LEVEL = "exit_decision.positive_momentum_review_floor"


def options(**kwargs):
    return {"capacity": 4, "islands": 3, **kwargs}


def archived(i, **kwargs):
    return {"uid": f"old/F/42/A{i:02}", "genes": {CAP: 13 + i}, "bp": 800, **kwargs}


def test_registry_full_identity_and_conditional_mask():
    rows = {r["name"]: r for r in seed.registry()}
    assert set(seed.domain({})) == set(FIELDS) < rows.keys()
    assert rows[LEVEL]["when"] == [SWITCH, True]
    assert rows[LEVEL]["sim"] and rows[LEVEL]["live"] and not rows[CAP]["live"]
    assert json.loads(json.dumps(list(rows.values()))) == list(rows.values())
    full, sparse, cid = seed.canonical({}, {})
    assert full.keys() == rows.keys() and not sparse and cid == token(full)
    assert full[ABS] is None and seed.canonical({ABS: 1.1}, {})[2] == cid
    opts = options(fields={FLOOR: True, CAP: [18, 23], MODE: "absolute", QUALITY: "freeze"})
    g = seed.domain(opts)
    assert not {FLOOR, QUALITY, MODE} & g.keys() and g[ABS].when is None
    assert (g[CAP].default, g[CAP].low, g[CAP].high) == (18, 18, 23)
    full, sparse, cid = seed.canonical({}, opts)
    assert full[ABS] == rows[ABS]["default"] and full[PCT] is None
    assert sparse == {CAP: 18, FLOOR: True, MODE: "absolute"}
    assert seed.canonical(full, opts) == seed.canonical(sparse, opts) == (full, sparse, cid)
    assert seed.canonical({ABS: -0.0}, opts)[2] == seed.canonical({ABS: 0}, opts)[2]
    assert seed.canonical({SWITCH: False}, options(fields={SWITCH: "evolve"}))[0][LEVEL] is None


@pytest.mark.parametrize(
    "fields",
    [
        {CAP: True},
        {CAP: 12.0},
        {CAP: [5, 5]},
        {CAP: [12, 11]},
        {CAP: [0, 99]},
        {QUALITY: float("nan")},
        {FLOOR: 1},
        {FLOOR: "false"},
        {FLOOR: False, ABS: 0.3},
        {MODE: "bad"},
        {"scoring.quality_low_vol_blend": "evolve"},
        {"auto_approve": True},
        {"index_pct": 0.9},
    ],
)
def test_reject_bad_policy(fields):
    with pytest.raises(ValueError):
        seed.domain(options(fields=fields))


@pytest.mark.parametrize(
    "genes", [{CAP: None}, {CAP: False}, {QUALITY: "0.3"}, {ABS: float("inf")}, {"fee": 1}]
)
def test_strict_candidate(genes):
    with pytest.raises(ValueError):
        seed.canonical(genes, {})


@pytest.mark.parametrize(
    "field,value,mom,qual,tis",
    [
        (SWITCH, False, 0.2, 0, 0),
        (LEVEL, 0.25, 0.2, 0, 0),
        ("exit_decision.strong_quality_exit_downgrade", False, 0, 0.5, 0),
        ("exit_decision.strong_quality_review_floor", 0.7, 0, 0.5, 0),
        ("exit_decision.thesis_intact_review_floor", 0.75, 0, 0, 0.65),
    ],
)
def test_opt_in_exit_genes_reach_both_decision_trees(field, value, mom, qual, tis):
    # Same toy soft exit, without a panel or live inputs. Only the target signal is positive.
    for fields, expect_exit in (({}, False), ({field: value}, True)):
        _, sparse, _ = seed.canonical({}, options(fields=fields))
        vector, extra = resolve(sparse, SCOPE)
        with overrides(extra):
            floors = decisions("exit_decision", EXIT_DECISION_PARAMS) | exit_floors_cfg_from_params(
                vector
            )
        arrays = [np.array([v]) for v in (True, -1.0, -0.01, mom, qual, tis)]
        assert bool(_dae_soft_exit_full_exit(*arrays, floors)[0]) is expect_exit
        engine = DecisionAdjustmentEngine(calibration_overrides={})
        engine._ecfg = engine._ecfg | {k.split(".")[1]: v for k, v in sparse.items()}
        inp = DecisionInput(
            exit_type="thesis_exit",
            score_now=-1,
            pct_change=-0.01,
            momentum_score=mom,
            quality_score=qual,
        )
        assert (engine._evaluate_soft_exit(inp, 0, tis, None, None).action == "EXIT") is expect_exit


def test_opt_in_sim_only_choice_and_percentile_reach_candidate_gate():
    pool = SimpleNamespace(
        pe_comp_daily=None,
        pe_comp=None,
        pb_comp=None,
        quality_scores=np.ones(10),
        income_scores=np.zeros(10),
        income_scores_daily=None,
        yield_trap_mask_daily=None,
        yield_trap_mask=np.zeros(10, dtype=bool),
        regime_labels_daily=["neutral"],
        share_adv_mask_daily=None,
    )
    for fields, expected in (({PCT: 0.5}, 5), ({PCT: 0.1}, 1), ({MODE: "absolute"}, 2)):
        _, sparse, _ = seed.canonical({}, options(fields=fields))
        vector, extra = resolve(sparse, SCOPE)
        with overrides(extra):
            params = decisions("candidate_selection", CANDIDATE_SELECTION_PARAMS)
            mask, _ = select_candidates(
                0,
                np.arange(10) / 10,
                pool,
                vector,
                params,
                mom_scores=np.ones(10),
                include_diagnostics=False,
            )
        assert mask.sum() == expected


def test_mixed_named_strategies_and_historical_ancestry(tmp_path):
    (tmp_path / "b.yml").write_text(
        "name: second\ntags: [quality]\ncandidate_selection:\n  min_quality_score: 0.2\n"
    )
    (tmp_path / "a.yaml").write_text(f"genes:\n  {CAP}: 23\n")
    (tmp_path / "ignored.txt").write_text("not yaml")
    source = archived(1, sourceUid="older/D/21/C03", lineage=["oldest/D/7/A01"])
    opts = options(
        files=[tmp_path],
        allocation=dict(incumbent=1, manual=2, archive=1, variant=4, random="50%", broad="50%"),
    )
    rows = seed.founders(opts, -8, [source])
    assert rows == seed.founders(opts, -8, [source]) == json.loads(json.dumps(rows))
    assert seed.summary(rows)["counts"] == dict(
        incumbent=1, manual=2, archive=1, variant=4, random=2, broad=2
    )
    assert seed.summary(rows)["distinct"] == len(rows) == 12
    by_key = {r["key"]: r for r in rows}
    assert by_key["-8:01"]["name"] == "a" and by_key["-8:01"]["diff"] == {CAP: 23}
    assert by_key["-8:02"]["tags"] == ["quality"] and by_key["-8:02"]["diff"] == {QUALITY: 0.2}
    assert by_key["-8:03"]["sourceUid"] == source["uid"] and "bp" not in by_key["-8:03"]
    for i, r in enumerate(rows):
        assert (r["island"], r["slot"]) == divmod(i, 4)
        assert r["mask"] == {k: v is not None for k, v in r["genes"].items()}
        assert seed.canonical(r["genes"], opts)[2] == r["configId"] == token(r["genes"])
        if r["source"] == "variant":
            original = by_key[r["variantOf"]]
            assert original["source"] != "variant" and original["genes"] != r["genes"]
            assert r["sourceUid"] is None and r["lineage"] == original["lineage"]


def test_full_yaml_and_shared_explicit_duplicate(tmp_path):
    path = tmp_path / "shared.yml"
    path.write_text(f"{CAP}: 12\n")
    opts = options(
        files=[CONFIG_FILE, path],
        assignment="manual",
        placements={Path(CONFIG_FILE).stem: 1, "shared": 0},
    )
    rows = seed.founders(opts, 0, [])
    assert seed.summary(rows)["duplicates"] == 1
    assert {r["island"] for r in rows if r["source"] == "manual"} == {0, 1}
    assert not any(r["source"] == "incumbent" for r in rows)
    duplicate = next(r for r in rows if r["duplicate"])
    assert duplicate["duplicateOf"] == "0:01" and not duplicate["diff"]
    assert duplicate["baseline"] == str(CONFIG_FILE)


@pytest.mark.parametrize(
    "text",
    [
        "!!python/object:builtins.object {}",
        "[1,2]",
        "{}",
        "foo: 1",
        "name: alone",
        "x: &x [*x]",
        f"{CAP}: 9\n{CAP}: 12",
        f"{CAP}: 12\ncandidate_selection: {{max_candidates: 11}}",
        f"{CAP}: true",
        f"{CAP}: 999",
        f"{FLOOR}: 'false'",
        f"{ABS}: null",
        f"{QUALITY}: .nan",
    ],
)
def test_invalid_yaml_rejected_even_when_projecting(tmp_path, text):
    path = tmp_path / "bad.yaml"
    path.write_text(text)
    with pytest.raises(ValueError):
        seed.founders(options(files=[path], project=True), 1, [])


def test_research_export_permissions_are_not_strategy_edits(tmp_path):
    path = tmp_path / "research.yaml"
    path.write_text(
        "auto_approve: false\nui: {allow_config_writes: false}\ncandidate_selection: {max_candidates: 28}\n"
    )
    rows = seed.founders(options(files=[path]), 42, [])
    imported = next(r for r in rows if r["source"] == "manual")
    assert imported["disabledPermissions"] == ["auto_approve", "ui.allow_config_writes"]
    assert not imported["projected"] and imported["diff"] == {CAP: 28}
    assert seed.canonical(imported["genes"], {})[1] == {CAP: 28}


def test_projection_requires_consent_and_does_not_leak_settings(tmp_path):
    path = tmp_path / "strategy.yaml"
    path.write_text(f"{CAP}: 21\n{QUALITY}: 0.33\n{SWITCH}: false\nweekly_investment: 9876543\n")
    opts = options(files=[path], fields={CAP: [5, 14], QUALITY: 0.13})
    with pytest.raises(ValueError, match="weekly_investment"):
        seed.founders(opts, 1, [])
    row = next(
        r for r in seed.founders(opts | dict(project=True), 1, []) if r["source"] == "manual"
    )
    assert row["genes"][CAP] == 14 and row["genes"][QUALITY] == 0.13 and row["genes"][SWITCH]
    assert {CAP, QUALITY, SWITCH, "weekly_investment"} <= set(row["projected"])
    assert row["originalId"] != row["configId"] and "9876543" not in json.dumps(row)
    with pytest.raises(ValueError, match="pins"):
        seed.founders(options(fields={CAP: 10}), 1, [archived(2)])


@pytest.mark.parametrize("preset", ["survivor", "pareto"])
def test_warm_presets_check_membership(preset):
    opts = options(allocation=preset)
    rows = seed.founders(opts, 42, [archived(1, **{preset: True})])
    assert seed.summary(rows)["counts"] == {"archive": 1, "random": 11}
    with pytest.raises(ValueError, match="membership"):
        seed.founders(opts, 42, [archived(1, **{preset: False})])


def test_integer_only_manual_tournament_and_hybrid(tmp_path):
    path = tmp_path / "narrow.yaml"
    path.write_text(f"{CAP}: 15\n")
    fields = {k: "freeze" for k in FIELDS}
    fields[CAP] = [14, 18]
    opts = options(files=[path], fields=fields, allocation="manual", capacity=5, islands=1)
    rows = seed.founders(opts, 42, [])
    assert {r["genes"][CAP] for r in rows} == set(range(14, 19))
    assert seed.summary(rows)["counts"] == {"manual": 1, "variant": 4}
    hybrid = seed.founders(options(files=[path], allocation="hybrid"), 42, [archived(1)])
    assert set(seed.summary(hybrid)["counts"]) == {
        "incumbent",
        "archive",
        "manual",
        "variant",
        "broad",
        "random",
    }


def test_percentage_rounding_and_cold_strata():
    opts = options(capacity=3, allocation={"random": "50%", "broad": "50%"})
    rows = seed.founders(opts, 12, [])
    assert seed.summary(rows)["counts"] == {"random": 5, "broad": 4}
    assert rows == seed.founders(opts | dict(allocation={"broad": "50%", "random": "50%"}), 12, [])
    a = seed.founders(options(allocation="cold"), 42, [])
    b = seed.founders(options(allocation="cold"), 7, [])
    assert {r["configId"] for r in a} != {r["configId"] for r in b}
    assert sum(r["genes"][FLOOR] for r in a) == 6
    assert sorted(int(12 * r["genes"][QUALITY] / 0.7) for r in a) == list(range(12))


@pytest.mark.parametrize("mode", ["random", "balanced", "lineage", "source", "manual"])
def test_assignments(mode):
    sources = [archived(i, lineage=["root"]) for i in range(4)]
    opts = options(assignment=mode, allocation=dict(archive=4, random=4, broad=4))
    if mode == "manual":
        opts.update(placements={sources[0]["uid"]: 2, "random-01": 1})
    rows = seed.founders(opts, 11, sources)
    assert rows == seed.founders(opts, 11, sources)
    assert seed.summary(rows)["inherited"] == 1
    assert Counter(r["island"] for r in rows) == {0: 4, 1: 4, 2: 4}
    historical = [r for r in rows if r["sourceUid"]]
    if mode in ("lineage", "source"):
        assert len({r["island"] for r in historical}) == 1
    elif mode == "balanced":
        assert len({r["island"] for r in historical}) == 3
    elif mode == "manual":
        assert next(r for r in historical if r["sourceUid"] == sources[0]["uid"])["island"] == 2
        assert next(r for r in rows if r["name"] == "random-01")["island"] == 1


@pytest.mark.parametrize(
    "changes",
    [
        dict(assignment="manual", placements={"unknown": 1}),
        dict(assignment="manual", placements={"incumbent": 3}),
        dict(assignment="manual", placements={"incumbent": True}),
        dict(assignment="nonsense"),
        dict(allocation={"random": -1}),
        dict(allocation={"archive": 0}),
        dict(allocation={"broad": "101%"}),
        dict(allocation={"random": 12}),
        dict(allocation={"manual": True}),
        dict(allocation={"bogus": 0}),
        dict(allocation={"broad": 3}),
        dict(allocation={"incumbent": 2}),
        dict(allocation="cold"),
    ],
)
def test_invalid_allocation_and_placement(changes):
    with pytest.raises(ValueError):
        seed.founders(options(**changes), 42, [archived(1)])


def test_explicit_capacity_and_exhaustion():
    with pytest.raises(ValueError, match="capacity"):
        seed.founders(options(capacity=1), 7, [archived(i) for i in range(4)])
    with pytest.raises(ValueError, match="original"):
        seed.founders(options(allocation={"variant": 4}), 7, [])
    with pytest.raises(ValueError, match="exhausted"):
        seed.founders(
            options(fields={k: "freeze" for k in FIELDS if k != FLOOR}, allocation="cold"), 7, []
        )
