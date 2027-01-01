"""V5 shipping probes. No journal, archive, simulator, network or campaign writes."""

import shlex
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from backtesting.regime_scope import check_vix, regime_labels
from backtesting.simulator import real_print_panel
from backtesting.types import PrecomputedData
from cli import evolution
from research.evolution import archive, planning, runner, seeding, service, worker


@pytest.fixture
def panel(monkeypatch):
    n = 401
    dates = tuple((date(2021, 1, 1) + timedelta(days=i)).isoformat() for i in range(n))
    values = np.ones((n, 1))
    prices = np.arange(1, n + 1, dtype=float)[:, None]
    prices[200] = prices[199]  # vendor repeat precisely at the selected left edge
    p = PrecomputedData(
        **dict.fromkeys(
            set(PrecomputedData._fields) - PrecomputedData._field_defaults.keys(), values
        )
    )._replace(
        dates=dates,
        symbols=["SYN"],
        prices=prices,
        benchmark_prices=values[:, 0],
        benchmark_symbol="SPY",
        universe_selection="liquid_all",
        mode="liquid_universe_full",
        vix_prices=np.full(n, 90.0),
        dollar_volume_daily=values * 1e8,
        tradeable_mask_daily=values.astype(bool),
        pe_comp_daily=values,
        pb_comp_daily=values,
        income_scores_daily=values,
        quality_scores_daily=values,
        level_multiplier_daily=values,
    )
    meta = dict(path=".", dataset="synthetic", start=dates[200], end=dates[-1], sessions=201)
    monkeypatch.setattr(worker.snapshot, "load", lambda *_: p)
    monkeypatch.setattr(worker, "describe", lambda *_: meta)
    return p, meta


def test_offset_keeps_full_panel_regime_history(panel):
    p, meta = panel
    expected = regime_labels(p)[200:]
    assert set(expected) == {"defensive"}
    np.testing.assert_array_equal(worker.load(meta).regime_labels_daily, expected)


def test_worker_rejects_missing_vix(panel):
    p, meta = panel
    p.vix_prices[-1] = np.nan
    with pytest.raises(RuntimeError, match="VIX"):
        check_vix(p, required=True)
    with pytest.raises((ValueError, RuntimeError), match="VIX"):
        worker.load(meta)


def test_worker_refuses_a_dataset_without_price_levels(panel, monkeypatch):
    p, meta = panel
    monkeypatch.setattr(worker.snapshot, "load", lambda *_: p._replace(level_multiplier_daily=None))
    with pytest.raises(ValueError, match="no price levels"):
        worker.load(meta)


def test_offset_keeps_previous_print_for_v4_snapshot(panel):
    def prints(p):
        if p.real_print_mask_daily is not None:
            return p.real_print_mask_daily
        return real_print_panel(p.prices, p.dollar_volume_daily, p.tradeable_mask_daily)

    p, meta = panel
    assert not prints(p)[200, 0]
    assert not prints(worker.load(meta))[0, 0]


def test_disabled_gate_cannot_fill_an_entire_unique_population():
    options = planning.defaults()
    fields = dict.fromkeys(seeding.domain(options), "freeze")
    gate = "candidate_selection.min_momentum_score"
    assert len({seeding.canonical({gate: v}, {})[2] for v in (-0.30, -0.10, 0.0)}) == 1
    fields[gate] = [-0.30, 0.0]
    with pytest.raises(ValueError, match=r"range|exhausted"):
        seeding.founders(options | {"fields": fields}, 42, [])


def test_headless_reproduction_pins_original_preview(panel, monkeypatch, tmp_path):
    monkeypatch.setattr(worker, "environment", lambda: {"fixture": True})
    m = planning.plan(tmp_path, {"id": "review"})
    arg = next(a for a in shlex.split(m["command"]) if a.startswith("ARGS="))
    parsed = evolution._parser().parse_args(shlex.split(arg.removeprefix("ARGS=")))
    assert getattr(parsed, "expected", None) == m["signature"]


def test_dirty_selector_invalidates_plan(panel, monkeypatch, tmp_path):
    before = planning.plan(tmp_path, {"id": "review"})
    original_text, original_bytes = Path.read_text, Path.read_bytes

    def changed_text(path, *args, **kwargs):
        text = original_text(path, *args, **kwargs)
        return text + "\n# synthetic revision\n" if path.name == "v4_engine.py" else text

    def changed_bytes(path, *args, **kwargs):
        data = original_bytes(path, *args, **kwargs)
        return data + b"\n# synthetic revision\n" if path.name == "v4_engine.py" else data

    monkeypatch.setattr(Path, "read_text", changed_text)
    monkeypatch.setattr(Path, "read_bytes", changed_bytes)
    after = planning.plan(tmp_path, before["options"])
    assert before["signature"] != after["signature"]


def test_incomplete_knowledge_visible_in_next_plan(panel, monkeypatch, tmp_path):
    source = dict(uid="old/F/42/A01", genes={}, knownThrough="2021-08-01", knowledgeIncomplete=True)
    monkeypatch.setattr(archive, "inspect", lambda *_: source)
    monkeypatch.setattr(worker, "environment", lambda: {"fixture": True})
    plan = planning.plan(tmp_path, {"archive": [source["uid"]]})
    assert plan["context"]["kind"] == "retrospective"
    assert plan["provenance"][0].get("knowledgeIncomplete") is True


def test_summary_agrees_with_shared_historical_roots():
    options = planning.defaults() | dict(islands=1, capacity=2, finalists=1)
    sources = [
        dict(uid=f"old/F/42/{name}", genes={}, lineage=["old/F/42/A01"]) for name in ("A12", "A15")
    ]
    founders = seeding.founders(options, 42, sources)
    assert seeding.summary(founders)["inherited"] == 1
    manifest = dict(id="review", options=options, founders={"42": founders})
    run = runner._initial(manifest, "F", 42)
    for row in run["candidates"].values():
        row.update(feasible=False, pattern="same")
    run["frames"] = [dict(members=[["A01", "A02"]], generation=0, hv=0, distance=0, frontier=[])]
    summary = service._summary({"runs": [run]})[0]
    assert summary["survivors"] == 2
    assert summary["lineages"] == 1


def test_active_path_excludes_etf_flows_without_erasing_stock_gain():
    trace = [
        dict(active_equity=100),
        dict(active_equity=90, contribution=10, etf_bought=25),
        dict(active_equity=72, contribution=0, etf_bought=18),
    ]
    np.testing.assert_allclose(worker.active_path(trace), [100, 105, 105])
