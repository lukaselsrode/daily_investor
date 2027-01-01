"""Analytic landscapes and sealed fixture journals only. No market data or simulations."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict

import pytest
from scripts import v5_subsets

from research.evolution.interactions import analyze
from research.v3_records import SCOPE, digest, locked
from research.v4_base import effective, policy, token
from research.v4_store import Journal
from research.v4_worker import fixture
from tuning.genetic.run import key

pytestmark = pytest.mark.usefixtures("recorded_domain")
CAP = "candidate_selection.max_candidates"
MOM = "candidate_selection.min_momentum_score"
VALUE = 0.1349831834102038
GATE = "candidate_selection.use_absolute_score_floor"
FLOOR = "candidate_selection.absolute_score_floor"
QUALITY = "candidate_selection.min_quality_score"
EXIT = "exit_decision.positive_pnl_exit_downgrade"


def _landscape(g):
    # Published approximate E/7/C25 figures are test inputs, not evidence.
    a, b = int(g.get(CAP) == 11), int(g.get(MOM) == VALUE)
    bp = 93.33 * a + 3.84 * b + 17.16 * a * b
    return dict(
        portfolio=0.3 + bp / 10000,
        raw=[a, b],
        fitness=[-a + 3 * a * b, -b + 5 * a * b],
        turnover=5 - a - b,
        trades=20 + a,
        feasible=True,
        heldRuns=[["A", 0, 2], ["B", 0, 2]] if a else [["A", 0, 2]],
        tradePattern=token([a, b]),
        concentration=0.6,
        issuerShare={"A": 0.6, "B": 0.4},
    )


def test_control_contrasts_use_exact_genes_and_penalized_objectives():
    ref = {CAP: 12, MOM: 0.1}
    target = {CAP: 11, MOM: VALUE}
    seen = []

    def measure(g):
        seen.append(g)
        return _landscape(g)

    plan = analyze(target, ref, measure, 0)
    assert plan["calls"] == 0 and plan["total"] == 4 and not seen
    result = analyze(target, ref, measure, 50)
    assert seen[:2] == [ref, target]
    assert len({token(g) for g in seen}) == result["calls"] == 4
    assert [r["configId"] for r in result["rows"]] == [token(g) for g in seen]
    assert result["complete"] and result["bothImproved"]
    assert result["combined"]["bp"] == pytest.approx(114.33)
    assert result["bestIndividual"]["bp"] == pytest.approx(93.33)
    assert result["incremental"]["bp"] == pytest.approx(21.0)
    assert result["interaction"]["bp"] == pytest.approx(17.16)
    assert result["interaction"]["penalizedSharpe"] == 3
    assert result["interaction"]["penalizedCalmar"] == 5
    assert result["interaction"]["calmar"] == result["interaction"]["sharpe"] == 0
    assert result["bestIndividual"]["turnover"] == -1
    assert result["leaveOneOut"][MOM]["bp"] == pytest.approx(21)
    behavior = result["behavior"]
    assert behavior["tradeChanged"] and behavior["overlap"] == 0.5
    assert behavior["singleIssuerChange"] and behavior["topChangedIssuer"] == "B"
    assert behavior["topBuyIssuer"] == "A"
    assert behavior["issuerAttribution"] is None
    assert json.loads(key(result)) == result


def test_paired_books_issuer_links_are_distinct_from_holdings():
    def score(g):
        gain = g["gain"]
        book = [
            dict(nav=100 + x, deposit=0, etf=0, etf_inflow=0, stocks={"A": 50 + x}, flows={})
            for x in (0, gain)
        ]
        return dict(portfolio=gain / 100, book=book, heldRuns=[["A", 0, 2]])

    report = analyze({"gain": 1}, {"gain": 0}, score, 2)
    behavior = report["behavior"]
    assert not behavior["holdingsChanged"]
    attribution = behavior["issuerAttribution"]
    assert attribution["oneIssuerCoversDelta"]
    assert attribution["topIssuers"]["top1"]["keys"] == ["A"]
    with pytest.raises(ValueError, match="reconcile"):
        analyze({"gain": 1}, {"gain": 0}, lambda g: score(g) | {"portfolio": 0}, 2)


def test_pure_three_way_effect_is_not_residual_above_singles():
    def score(g):
        a, b, c = g.values()
        return dict(
            portfolio=a + b + c + 4 * a * b + 5 * b * c + 6 * a * b * c,
            raw=[a, b],
            fitness=[a, -b],
            drawdown=-0.5 + 0.1 * a * b * c,
        )

    ref, target = dict.fromkeys("abc", 0), dict.fromkeys("abc", 1)
    result = analyze(target, ref, score, 8)
    assert not result["bothImproved"]
    assert result["interaction"]["portfolio"] == 6
    assert result["interaction"]["drawdown"] == pytest.approx(0.1)
    assert result["nonAdditive"]["portfolio"] == 15
    assert result["leaveOneOut"]["c"]["portfolio"] == 12
    pairs = {
        tuple(r["subset"]): r["interaction"]["portfolio"]
        for r in result["rows"]
        if len(r["subset"]) == 2
    }
    assert pairs == {("a", "b"): 4, ("a", "c"): 0, ("b", "c"): 5}
    partial = analyze(target, ref, score, 7)
    assert partial["interaction"] is None and not partial["complete"]
    assert partial["nonAdditive"]["portfolio"] == 15
    assert partial["leaveOneOut"]["a"] is None


@pytest.mark.parametrize("reverse", [True, False])
def test_switch_moves_with_threshold_in_both_directions(reverse):
    ref = {GATE: False, FLOOR: None, MOM: 0.1}
    target = {GATE: True, FLOOR: 0.42, MOM: VALUE}
    if reverse:
        ref, target = target, ref
    seen = []

    def score(g):
        assert g[GATE] == (g[FLOOR] is not None)
        seen.append(g)
        return _landscape(g)

    report = analyze(target, ref, score, 16)
    assert len(seen) == 4
    assert set(report["interventions"][GATE]) == {GATE, FLOOR}
    assert analyze({GATE: True, FLOOR: 0.8}, {GATE: True, FLOOR: 0.5}, None, 0)["total"] == 2
    with pytest.raises(ValueError, match="mask"):
        analyze({GATE: False, FLOOR: 0.3}, {GATE: True, FLOOR: 0.5}, None, 0)


def test_bounded_design_is_lazy_and_never_estimates_unmeasured_effects():
    ref = {f"f{k}": 0 for k in range(80)}
    target = dict.fromkeys(reversed(ref), 1)
    seen = []

    def score(g):
        seen.append(token(g))
        return dict(portfolio=0)

    partial = analyze(target, ref, score, 4)
    assert partial["total"] == 2**80 and partial["calls"] == len(set(seen)) == 4
    assert partial["bestIndividual"] is partial["interaction"] is partial["bothImproved"] is None
    assert partial["behavior"]["tradeChanged"] is None
    assert analyze(ref, ref, score, 5)["calls"] == 1
    assert analyze(target, ref, score, 1)["combined"] is None
    for budget in (-1, True, 1.2):
        with pytest.raises(ValueError):
            analyze(target, ref, score, budget)
    with pytest.raises(ValueError):
        analyze(target, ref, lambda _: dict(portfolio=float("nan")), 2)
    with pytest.raises(ValueError):
        analyze(target, {}, None, 0)


@pytest.fixture
def campaign(tmp_path):
    path = tmp_path / "v4-fixture"
    path.mkdir()
    p = policy()
    domain = {k: asdict(g) for k, g in p.genes.items()}
    lock = locked()
    m = dict(
        id=path.name,
        kind="training",
        limit=20,
        scope=SCOPE,
        files={},
        training=lock["train"],
        trainDigest=lock["train_digest"],
        seeds=[42, 7, 21, 99],
    )
    for seed in m["seeds"]:
        file = path / f"founders-{seed}.json"
        file.write_text(
            key(dict(seed=seed, domain=domain, domainId=token(domain), pins={}, founders=[]))
        )
        m["files"][file.name] = digest(file)
    (path / "manifest.json").write_text(key(m))
    cases = [
        ("F", 42, {"A01": {}, "A02": {CAP: 11}, "B27": {CAP: 11, QUALITY: 0.25, EXIT: False}}),
        ("F", 7, {"B23": {QUALITY: 0.25, EXIT: False}}),
        ("F", 21, {"C39": {GATE: True, FLOOR: 0.5, QUALITY: 0.25}}),
        ("F", 99, {"B39": {CAP: 11, GATE: True, FLOOR: 0.5}}),
        ("E", 7, {"A03": {MOM: VALUE}, "C25": {CAP: 11, MOM: VALUE}}),
    ]
    ref = _landscape({})["portfolio"]
    with closing(Journal(path, m)) as j:
        for arm, seed, group in cases:
            run = dict(
                runId=f"{arm}-{seed}", arm=arm, seed=seed, candidates={}, founders=[], frames=[{}]
            )
            for name, g in group.items():
                full, sparse, cid = effective(p, g)
                result = fixture(dict(candidate=sparse)) | _landscape(g)
                result["pattern"] = token(result["heldRuns"])
                num = j.reserve(cid, run["runId"], name)
                j.done(num, cid, result)
                if not sparse:
                    probe_id = "book:incumbent"
                    probe = j.reserve(probe_id, "audit", "incumbent")
                    j.done(probe, probe_id, result | {"book": _book(result["portfolio"])})
                j.finished += 1
                run["candidates"][name] = dict(
                    id=name,
                    genes=full,
                    configId=cid,
                    status="complete",
                    attemptId=num,
                    bp=10000 * (result["portfolio"] - ref),
                    **result,
                )
            j.emit("run", run, payload=run)
        j.emit("status", status="completed")
    return path


def _book(portfolio):
    return [
        dict(nav=100 + x, deposit=0, etf=0, etf_inflow=0, stocks={"A": 50 + x}, flows={})
        for x in (0, 100 * portfolio)
    ]


def test_ledger_plan_independent_counts_control_and_integrity(campaign, capsys, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("plan started a worker")

    monkeypatch.setattr(v5_subsets, "ProcessPoolExecutor", forbidden)
    before = {f.name: digest(f) for f in campaign.iterdir()}
    ledger = campaign / "ledger.sqlite"
    v5_subsets.main([str(ledger), "--plan"])
    plan = json.loads(capsys.readouterr().out)
    # 8 cap/quality/exit corners plus gate alone, gate+quality and gate+cap.
    assert plan["counts"] == dict(distinct=11, measured=6, missing=5)
    assert plan["includingRegression"] == dict(distinct=13, measured=8, missing=5)
    assert not plan["matchesPrevious"] and plan["calls"] == 0
    assert plan["regression"]["within002Bp"]
    assert plan["regression"]["observedBp"]["interaction"] == pytest.approx(17.16)
    assert len(set(plan["missing"])) == 5
    assert before == {f.name: digest(f) for f in campaign.iterdir()}
    with closing(sqlite3.connect(ledger)) as db, db:
        db.execute("update results set checksum = 'broken'")
    with pytest.raises(ValueError, match="checksum"):
        v5_subsets.diagnose(campaign)


def test_bounded_execution_separate_charges_and_fail_closed(campaign, monkeypatch, tmp_path):
    from research import v4_worker

    seen = []
    output = tmp_path / "diagnostics"

    def measure(task):
        cid = token(task["candidate"])
        assert (output / f"{cid}.task.json").is_file()
        assert task["anchor"] == 5 and task["details"]
        seen.append(cid)
        result = fixture(task)
        return result | {"book": _book(result["portfolio"])}

    monkeypatch.setattr(v5_subsets, "ProcessPoolExecutor", lambda *a, **kw: ThreadPoolExecutor(1))
    monkeypatch.setattr(v4_worker, "evaluate", measure, raising=False)
    for options in (dict(budget=1), dict(output=output), dict(output=campaign / "new", budget=1)):
        with pytest.raises(ValueError):
            v5_subsets.diagnose(campaign, execute=True, **options)
    assert not seen
    before = {f.name: digest(f) for f in campaign.iterdir()}
    report = v5_subsets.diagnose(campaign, execute=True, budget=2, output=output)
    assert seen == report["scheduled"] == report["missing"][:2]
    assert len(set(seen)) == report["calls"] == 2 and report["remaining"] == 3
    assert json.loads((output / "analysis.json").read_text()) == report
    assert all(
        row["behavior"]["issuerAttribution"]["oneIssuerCoversDelta"]
        for r in report["reports"].values()
        for row in r["rows"]
        if row["source"] == "diagnostic"
    )
    assert before == {f.name: digest(f) for f in campaign.iterdir()}
    with pytest.raises(ValueError):
        v5_subsets.diagnose(campaign, execute=True, budget=2, output=output)
    with pytest.raises(ValueError, match="drift"):
        v5_subsets._worker(dict(sources={}))


def test_attempt_failure_remains_charged_and_is_not_retried(campaign, monkeypatch, tmp_path):
    from research import v4_worker

    output = tmp_path / "failed"

    def fail(task):
        raise RuntimeError("fixture failure")

    monkeypatch.setattr(v5_subsets, "ProcessPoolExecutor", lambda *a, **kw: ThreadPoolExecutor(1))
    monkeypatch.setattr(v4_worker, "evaluate", fail, raising=False)
    with pytest.raises(ValueError, match="fixture failure"):
        v5_subsets.diagnose(campaign, execute=True, budget=5, output=output)
    assert len(list(output.glob("*.task.json"))) == 1
    assert not (output / "analysis.json").exists()
