"""All production writes here target an isolated copy, never the checkout's config."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import yaml

import core.paths as paths
import util
from tuning import constants, reports, tuner


@pytest.fixture
def target(tmp_path, monkeypatch):
    path = tmp_path / "config.yaml"
    path.write_bytes(Path(paths.CFG_DIRECTORY, "config.yaml").read_bytes())
    monkeypatch.setattr(paths, "CFG_DIRECTORY", str(tmp_path))
    for module in (paths, reports, util):
        monkeypatch.setattr(module, "CONFIG_FILE", str(path))
    monkeypatch.delenv("DAILY_INVESTOR_CONFIG", raising=False)
    return path


@pytest.mark.parametrize("writer", [reports.apply_config_params, reports.apply_etf_allocation_params,
                                    tuner.ParameterTuner().apply_params])
def test_legacy_writer_cannot_promote(target, writer):
    original = target.read_bytes()
    with pytest.raises(PermissionError, match="evidence"):
        writer(constants._current_params())
    assert target.read_bytes() == original


def test_llm_review_cannot_write_even_with_apply_enabled(target, monkeypatch, capsys):
    original = target.read_bytes()
    response = dict(recommended_candidate_id="sharpe_opt", confidence=1.0,
                    apply_candidate_as_is=True, proposed_adjustments={"metric_threshold": 0.33})
    monkeypatch.setattr(tuner, "request_llm_tune_review", lambda payload: response)
    monkeypatch.setattr(tuner, "validate_llm_review_response", lambda *a: (True, []))
    monkeypatch.setattr(tuner, "build_llm_review_payload", lambda *a, **kw: {})
    p = constants._current_params()
    tuner._llm_review_step({"llm_review_apply": True}, {"candidate_id": "test"}, p, p,
                           MagicMock(), p, MagicMock(), MagicMock(), MagicMock())
    assert "Recommended: sharpe_opt" in capsys.readouterr().out
    assert target.read_bytes() == original


@pytest.mark.parametrize("cmd", ["auto-tune", "tune-etf-allocation", "tune", "auto-tune-all"])
@pytest.mark.parametrize("flag", ["--force-apply", "--apply"])
def test_cli_refuses_before_search(cmd, flag, monkeypatch):
    import cli.commands
    import tuning.etf_tune
    from cli.main import _COMMANDS

    search = MagicMock()
    monkeypatch.setattr(cli.commands, "cmd_tune", search)
    monkeypatch.setattr(cli.commands, "cmd_auto_tune_all", search)
    monkeypatch.setattr(cli.commands, "cmd_auto_tune", search)
    monkeypatch.setattr(tuning.etf_tune, "run_etf_allocation_tune", search)
    with pytest.raises(SystemExit, match="promotion evidence"):
        _COMMANDS[cmd]([flag])
    search.assert_not_called()


@pytest.fixture
def panel():
    from tests.test_active_sleeve_accounting import _make_precomp

    return _make_precomp(n_days=1600)


def test_passing_etf_tournament_is_not_a_promotion(target, panel, monkeypatch):
    import backtesting.data_loader
    from tuning import etf_tune as etf

    before = target.read_bytes()
    monkeypatch.setattr(backtesting.data_loader, "load_and_precompute", lambda *a, **kw: panel)
    monkeypatch.setattr(etf, "_baseline_specs", lambda: [("winner", {})])
    monkeypatch.setattr(etf, "_random_specs", lambda *a: [])
    monkeypatch.setattr(etf, "run_backtest_report", MagicMock())
    monkeypatch.setattr(etf, "etf_robust_score", lambda *a, **kw: 1.0)
    monkeypatch.setattr(etf, "_print_candidate_table", MagicMock())
    monkeypatch.setattr(etf, "format_etf_sleeve_diagnostics", MagicMock())
    monkeypatch.setattr(etf, "validate_tuned_params", lambda *a, **kw: (True, []))
    for name in ("paired_random_window_gate", "multi_horizon_confirm", "stress_gauntlet"):
        monkeypatch.setattr(etf, name, lambda *a, **kw: (True, [], {}))
    monkeypatch.setitem(etf.BACKTEST_PARAMS, "auto_apply_if_valid", True)
    result = etf.run_etf_allocation_tune(apply=True, force_apply=True)
    assert result["selected"]["candidate_id"] == "baseline:winner"
    assert result["config_written"] is False
    assert target.read_bytes() == before


def ladder(proposal):
    """Measured-pair fixtures, not optimizer runs. Window starts are panel-relative."""
    from tuning import promotion as p
    from tuning.profiles import expand_run_matrix

    noise_id = "1" * 64
    manifest = (proposal.candidate_hash, noise_id)
    binding = proposal.scan_binding(manifest, 900)

    def scan(stage, start, offset, reference):
        first = start + 200 + offset // 1000
        cells = tuple(
            p.Cell(c["horizon_days"], c["seed"] + offset,
                   tuple(range(first, first + c["n_windows"])), 0.4, 0.2, c["n_windows"])
            for c in expand_run_matrix("standard" if start else "quick", "mixed")
        )
        return p.PairedScan(stage, binding, proposal.candidate_hash, reference, cells)

    base = proposal.training_hash
    train = scan("marginal", 0, 0, base)
    replica = scan("replication", 0, 10000, base)
    noise = p.Trial(replace(train, candidate=noise_id, cells=tuple(
        replace(c, challenger=0.3) for c in train.cells)),
        replace(replica, candidate=noise_id, cells=tuple(
            replace(c, challenger=0.1) for c in replica.cells)))
    return p.PromotionEvidence(
        train_stop=900,
        manifest=manifest, trials=(p.Trial(train, replica), noise),
        holdout=scan("holdout", 900, 20000, proposal.incumbent_hash),
        final=scan("final", 0, 0, base),
        control=scan("control", 900, 20000, proposal.control_hash) if proposal.control_hash else None,
    )


@pytest.fixture
def candidate(target, panel):
    from tuning.promotion import prepare

    vector = constants._current_params()
    vector[5] = 0.72345
    proposal = prepare(vector, panel)
    return vector, proposal, ladder(proposal)


def test_exact_candidate_commits_once(target, panel, candidate):
    vector, proposal, evidence = candidate
    reports.apply_config_params(vector, precomp=panel, evidence=evidence)
    assert target.read_bytes() == proposal.yaml.encode()
    assert yaml.safe_load(proposal.yaml)["metric_threshold"] == round(float(vector[5]), 4)
    with pytest.raises(PermissionError):
        reports.apply_config_params(vector, precomp=panel, evidence=evidence)


def test_no_unmeasured_noise_band(target, panel, candidate):
    vector, _, evidence = candidate
    winner, noise = evidence.trials
    replicated = replace(noise, replica=replace(noise.replica, cells=winner.replica.cells))
    with pytest.raises(PermissionError, match="noise"):
        reports.apply_config_params(vector, precomp=panel,
                                    evidence=replace(evidence, trials=(winner, replicated)))


def test_commit_rechecks_incumbent_and_cleans_temp(target, panel, candidate, monkeypatch):
    from tuning import promotion

    vector, _, evidence = candidate
    other = target.read_bytes() + b"# external edit\n"
    previous = set(target.parent.iterdir())
    monkeypatch.setattr(promotion.os, "fsync", lambda fd: target.write_bytes(other))
    with pytest.raises(PermissionError, match="incumbent changed"):
        promotion.promote(vector, panel, evidence)
    assert target.read_bytes() == other
    assert set(target.parent.iterdir()) == previous


def test_scope_is_part_of_confirmation(target, panel, candidate):
    vector, _, evidence = candidate
    with pytest.raises(PermissionError):
        tuner.ParameterTuner().apply_params(vector, scope="active_sleeve_compounding",
                                            precomp=panel, evidence=evidence)


def _promote_active(vector, panel, **options):
    from tuning.promotion import prepare

    scope = "active_sleeve_compounding"
    proposal = prepare(vector, panel, scope=scope, **options)
    reports.apply_config_params(vector, precomp=panel, evidence=ladder(proposal), scope=scope, **options)
    return proposal


def test_active_scope_allows_metric_threshold_change(target, panel):
    vector = constants._current_params()
    vector[5] = 0.7234
    proposal = _promote_active(vector, panel)
    assert target.read_text() == proposal.yaml
    assert yaml.safe_load(proposal.yaml)["metric_threshold"] == vector[5]


@pytest.mark.parametrize("delta", [0.01, 1e-9])  # including a change hidden by YAML rounding
def test_active_scope_rejects_in_bounds_index_change(target, panel, delta):
    before = target.read_bytes()
    vector = constants._current_params()
    vector[5] = 0.7234
    idx = constants._CONFIG_PATH_TO_PARAM_IDX["index_pct"]
    vector[idx] -= delta
    lo, hi = constants._effective_bounds("active_sleeve_compounding")[idx]
    assert lo <= vector[idx] <= hi
    with pytest.raises(PermissionError, match="frozen or out-of-scope parameter: index_pct"):
        _promote_active(vector, panel)
    assert target.read_bytes() == before


@pytest.mark.parametrize("path,remove", [
    *((path, False) for path in sorted(constants.ACTIVE_SLEEVE_FROZEN)),
    ("risk.min_index_pct", True),
])
def test_active_scope_rechecks_serialized_paths(target, panel, monkeypatch, path, remove):
    from tuning import promotion as p

    before = target.read_bytes()
    vector = constants._current_params()
    vector[5] = 0.7234
    render = reports.render_config_params

    def drift(params, source):
        cfg = yaml.safe_load(render(params, source))
        if remove:
            del cfg["risk"]["min_index_pct"]
        else:
            reports._set_config_path(cfg, path, p._get(cfg, path) - 0.01)
        return yaml.safe_dump(cfg)

    monkeypatch.setattr(reports, "render_config_params", drift)
    # Regime overrides trigger the scale gate; supply complete, unchanged distributions.
    sample = (0.0, 1.0)
    calibration = tuple(p.Distribution(pop, metric, sample, sample) for pop, metric in p.SCALE_GATES)
    with pytest.raises(PermissionError, match=f"serialized {path} frozen"):
        _promote_active(vector, panel, calibration=calibration)
    assert target.read_bytes() == before


def test_overall_scope_allows_index_change(target, panel):
    from tuning.promotion import prepare

    vector = constants._current_params()
    vector[constants._CONFIG_PATH_TO_PARAM_IDX["index_pct"]] = 0.89
    proposal = prepare(vector, panel)
    reports.apply_config_params(vector, precomp=panel, evidence=ladder(proposal))
    assert yaml.safe_load(target.read_text())["index_pct"] == 0.89


@pytest.mark.parametrize("change", ["payload", "vector", "data", "config", "incumbent", "override",
                                    "evidence", "legacy", "nonfinite", "bounds", "frozen", "exit_config"])
def test_stale_or_unbound_inputs_refused(target, panel, candidate, change, monkeypatch):
    vector, proposal, evidence = candidate
    if change == "payload":
        render = reports.render_config_params
        monkeypatch.setattr(reports, "render_config_params", lambda *a, **kw: render(*a, **kw) + "# edit\n")
    elif change == "vector":
        vector[5] += 1e-9  # even when it rounds to the same YAML
    elif change == "data":
        panel.quality_scores[1] += 0.001
    elif change == "config":
        monkeypatch.setitem(util.BACKTEST_PARAMS, "slippage_bps", 1234)
    elif change == "exit_config":
        monkeypatch.setitem(util.EXIT_DECISION_PARAMS, "enabled", False)
    elif change == "incumbent":
        target.write_bytes(target.read_bytes() + b"# edit\n")
    elif change == "override":
        monkeypatch.setenv("DAILY_INVESTOR_CONFIG", str(target.with_name("alternate.yaml")))
    elif change == "evidence":
        evidence = {"confirmed": True, "passed": True, "binding": proposal.binding}
    elif change == "legacy":
        vector = vector[:16]
    elif change == "nonfinite":
        vector[5] = np.nan
    elif change == "bounds":
        vector[5] = 2.0
    elif change == "frozen":
        vector[constants._VALUE_BENCH_SLOT] += 0.01
    before = target.read_bytes()
    with pytest.raises(PermissionError):
        reports.apply_config_params(vector, precomp=panel, evidence=evidence)
    assert target.read_bytes() == before


@pytest.mark.parametrize("failure", ["marginal", "replication", "noise", "missing_trial", "ratchet",
                                     "seeds", "tie", "overlap", "matrix", "window", "nan", "boolean",
                                     "rebased", "unbound", "missing_final", "reuse", "drop_noise",
                                     "duplicate", "changed_split", "same_draw", "sentinel"])
def test_ladder_refusals(target, panel, candidate, failure):
    vector, _, e = candidate
    winner, noise = e.trials
    h = e.holdout

    def tie(scan):
        return replace(scan, cells=tuple(replace(c, challenger=c.reference) for c in scan.cells))

    if failure == "marginal":
        winner = replace(winner, train=tie(winner.train))
    elif failure == "replication":
        winner = replace(winner, replica=tie(winner.replica))
    elif failure == "noise":
        noise = replace(noise, train=replace(noise.train, cells=winner.train.cells))
    elif failure == "seeds":
        winner = replace(winner, replica=replace(winner.replica, cells=winner.train.cells))
    elif failure == "ratchet":
        e = replace(e, final=tie(e.final))
    elif failure == "tie":
        h = tie(h)
    elif failure == "sentinel":
        h = replace(h, cells=(replace(h.cells[0], reference=-1e6), *h.cells[1:]))
    elif failure == "overlap":
        h = replace(h, cells=tuple(replace(c, starts=tuple(range(10))) for c in h.cells))
    elif failure == "matrix":
        h = replace(h, cells=h.cells[1:])
    elif failure == "window":
        h = replace(h, cells=(replace(h.cells[0], starts=(900,)), *h.cells[1:]))
    elif failure in ("nan", "boolean"):
        h = replace(h, cells=(replace(h.cells[0], challenger=True if failure == "boolean" else np.nan), *h.cells[1:]))
    elif failure == "rebased":
        e = replace(e, final=replace(e.final, reference="0" * 64))
    elif failure == "unbound":
        h = replace(h, binding="0" * 64)
    elif failure == "missing_final":
        e = replace(e, final=None)
    elif failure == "reuse":
        e = replace(e, final=winner.train)
    elif failure == "duplicate":
        h = replace(h, cells=(replace(h.cells[0], starts=(1200,) * 10), *h.cells[1:]))
    elif failure == "changed_split":
        e = replace(e, train_stop=850)
    elif failure == "same_draw":
        for_replica = tuple(replace(c, starts=t.starts) for c, t in zip(winner.replica.cells, winner.train.cells))
        winner = replace(winner, replica=replace(winner.replica, cells=for_replica))
        noise = replace(noise, replica=replace(noise.replica, cells=tuple(
            replace(c, challenger=0.1) for c in for_replica)))
    e = replace(e, trials=(winner,) if failure == "missing_trial" else (winner, noise), holdout=h)
    if failure == "drop_noise":
        e = replace(e, manifest=e.manifest[:1], trials=e.trials[:1])
    before = target.read_bytes()
    with pytest.raises(PermissionError):
        reports.apply_config_params(vector, precomp=panel, evidence=e)
    assert target.read_bytes() == before


def test_etf_exact_payload_and_control(target, panel):
    from tuning import promotion as p

    v = constants._current_params()
    v[constants._ETF_ENABLED_SLOT] = 1.0
    proposal = p.prepare(v, panel, etf=True, provenance={"id": "one"})
    evidence = ladder(proposal)
    before = target.read_bytes()
    for name, e in [("two", evidence), ("one", replace(evidence, control=None))]:
        with pytest.raises(PermissionError):
            reports.apply_etf_allocation_params(v, {"id": name}, precomp=panel, evidence=e)
        assert target.read_bytes() == before
    reports.apply_etf_allocation_params(v, {"id": "one"}, precomp=panel, evidence=evidence)
    assert target.read_text() == proposal.yaml


def test_etf_rechecks_serialized_allocation_constraints(target, panel):
    from tuning.promotion import prepare

    v = constants._current_params()
    v[constants._ETF_ENABLED_SLOT] = 1
    v[constants._ETF_WEIGHT_SLOT_OFFSET] = 0.01
    with pytest.raises(PermissionError, match="ETF"):
        prepare(v, panel, etf=True)


def test_etf_explicit_zero_survives_default_fallback(target):
    v = constants._current_params()
    v[constants._ETF_WEIGHT_SLOT_OFFSET + 1] = 0
    rendered = reports.render_etf_allocation_params(v, target.read_text())
    bucket = yaml.safe_load(rendered)["etf_allocation"]["regime_weights"]["bullish"]
    assert bucket.get("growth", constants._ETF_BUCKET_DEFAULT["growth"]) == 0


def test_oc_requires_enabled_bundle_and_real_incumbent_comparison(target, panel):
    from tuning import promotion as p

    v = constants._current_params()
    v[constants._OC_SLOT_OFFSET] += 1
    with pytest.raises(PermissionError, match="opportunity"):
        p.prepare(v, panel)
    proposal = p.prepare(v, panel, enable_oc=True)
    evidence = ladder(proposal)
    assert proposal.training_hash != proposal.incumbent_hash
    forced = replace(evidence.holdout, reference=proposal.training_hash)
    with pytest.raises(PermissionError):
        reports.apply_config_params(v, precomp=panel, enable_oc=True,
                                    evidence=replace(evidence, holdout=forced))
    reports.apply_config_params(v, precomp=panel, enable_oc=True, evidence=evidence)
    assert yaml.safe_load(target.read_text())["exit_decision"]["opportunity_cost"]["enabled"] is True


def test_scale_requires_complete_population_remap_bounds_and_equal_weights(target, panel):
    from tuning import promotion as p

    v = constants._current_params()
    v[:4] = (0.3, 0.35, 0.25, 0.1)
    old = tuple(np.linspace(-1, 1, 2001).tolist())
    new = tuple(x + 0.01 for x in old)
    # Composite weights move the composite only, not the underlying factor scales.
    calibration = tuple(p.Distribution(pop, metric, old, new if metric == "value_metric" else old)
                        for pop, metric in p.SCALE_GATES)
    for invalid in [(), calibration[1:], (replace(calibration[0], population="all"), *calibration[1:])]:
        with pytest.raises(PermissionError, match="remap"):
            p.prepare(v, panel, calibration=invalid)
    with pytest.raises(PermissionError, match="bounds"):
        p.prepare(v, panel, calibration=tuple(replace(c, new=tuple(x + 2 for x in old))
                                             if c.metric == "value_metric" else c for c in calibration))
    proposal = p.prepare(v, panel, calibration=calibration)
    e = ladder(proposal)
    assert e.control is not None
    for bad in [None, replace(e.control, reference=proposal.incumbent_hash),
                replace(e.control, cells=tuple(replace(c, reference=0.4) for c in e.control.cells))]:
        with pytest.raises(PermissionError):
            reports.apply_config_params(v, precomp=panel, calibration=calibration, evidence=replace(e, control=bad))
    reports.apply_config_params(v, precomp=panel, calibration=calibration, evidence=e)
    cfg = yaml.safe_load(target.read_text())
    assert cfg["candidate_selection"]["fallback_thresholds"] != util._app["candidate_selection"]["fallback_thresholds"]
    assert cfg["exit_decision"]["review_score_below"] != util._app["exit_decision"]["review_score_below"]


def test_research_export_is_fixed_and_rejects_aliases(target):
    from tuning.promotion import export_research_weights

    before = target.read_bytes()
    safe = target.with_name("config_research_safe.yaml")
    weights = dict(zip(constants.PARAM_NAMES[:4], (0.2, 0.3, 0.4, 0.1)))
    safe.symlink_to(target)
    with pytest.raises(PermissionError):
        export_research_weights(weights)
    safe.unlink()
    safe.hardlink_to(target)
    with pytest.raises(PermissionError):
        export_research_weights(weights)
    safe.unlink()
    safe.write_text("other: keep\n")
    export_research_weights(weights)
    assert yaml.safe_load(safe.read_text()) == {"other": "keep", "score_weights": {
        "value": 0.2, "quality": 0.3, "income": 0.4, "momentum": 0.1}}
    assert target.read_bytes() == before
