"""Full service integration; the synthetic worker has no connection to the training dataset."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from core.paths import CONFIG_FILE
from research.evolution import runner, service, worker
from research.v4_worker import fixture
from util import CANDIDATE_SELECTION_PARAMS


def test_stock_return_handles_sweep_once():
    trace = [
        {"active_equity": 100},
        {"active_equity": 110, "contribution": 50, "etf_bought": 40},
        {"active_equity": 101, "contribution": 0, "etf_bought": 20},
    ]
    assert np.allclose(worker.active_path(trace), [100, 100, 110])


def test_excluded_panel(tmp_path):
    for d in ["2025-06-05", "2026-12-23", "2027-01-01", "2025-02-32"]:
        (tmp_path / "panel.json").write_text(json.dumps({"fields": {"dates": {"data": [d]}}}))
        with pytest.raises(ValueError):
            worker.describe(tmp_path)


def test_continuity(tmp_path, monkeypatch):
    api = service.api
    orig = Path(CONFIG_FILE).read_bytes()
    monkeypatch.setenv("DI_EVOLUTION_HOME", str(tmp_path))
    monkeypatch.setattr(worker, "environment", lambda: {"fixture": True})
    monkeypatch.setattr(
        worker,
        "describe",
        lambda d, a="", b="": dict(start="2021-10-20", end=b or "2025-06-04", dataset="fixture"),
    )
    monkeypatch.setattr(worker, "load", lambda _: None)
    monkeypatch.setattr(runner, "_backend", lambda: (dict, fixture))
    inputs = []
    for name, floor in [("one", 0.07), ("two", 0.1)]:
        f = tmp_path / f"{name}.yaml"
        f.write_text(f"candidate_selection:\n  min_quality_score: {floor}\n")
        inputs.append(str(f))
    opts = dict(
        id="first",
        files=inputs,
        seeds=[314],
        arms=["D", "F"],
        fields={"exit_decision.positive_pnl_exit_downgrade": True},
        capacity=4,
        rounds=3,
        batch=6,
        limit=55,
    )
    preview = api("plan", options=opts)
    assert not (tmp_path / "archive.sqlite").exists()
    assert not (tmp_path / "campaigns").exists()
    assert len(preview["founders"]["314"]) == 12
    with pytest.raises(ValueError, match="changed"):
        api("run", options=opts | dict(seeds=[315]), expected=preview["signature"])
    api("save", name="pair", options=opts)
    test = api("run", options=api("load", name="pair")["options"], expected=preview["signature"])
    assert test["status"] == "completed"
    stats = test["stats"]
    assert stats["reserved"] == stats["submitted"] == stats["completedCalls"] > 0
    with pytest.raises(ValueError, match="already archived"):
        api("plan", options=opts)
    automatic = api(
        "plan", options=dict(id="bulk", from_campaign="first", source="survivors", capacity=12)
    )
    assert set(automatic["options"]["criteria"].values()) == {"survivors"}
    bundle = api("attach", id="first")
    d, f = bundle["runs"]
    assert d["founders"] == f["founders"]
    assert len(f["frames"]) == 5 and len(d["frames"]) == 4
    assert all(
        c["genes"]["exit_decision.positive_pnl_exit_downgrade"] is True
        for c in f["candidates"].values()
    )
    assert api("resume", id="first")["stats"] == test["stats"]
    survivors = api("archive", filters={"campaign": "first", "survivor": True})["items"]
    now = CANDIDATE_SELECTION_PARAMS["min_quality_score"]
    parent = next(
        r for r in survivors if r["genes"]["candidate_selection.min_quality_score"] != now
    )
    warm = opts | dict(id="second", files=[], arms=["F"], seeds=[315], archive=[parent["uid"]])
    api("run", options=warm)
    child = next(
        x for x in api("archive", filters={"campaign": "second"})["items"] if x["sourceUid"]
    )
    assert child["genome"] == parent["genome"] and child["uid"] != parent["uid"]
    assert any(
        e["kind"] == "import" and e["source"] == parent["uid"]
        for e in api("lineage", uid=child["uid"])["edges"]
    )
    assert api("compare", ids=[child["uid"], parent["uid"]])["comparable"]
    new = api("plan", options=warm | dict(id="third", end="2024-06-04"))
    assert new["context"]["digest"] != preview["context"]["digest"] and any(
        "Future" in w for w in new["warnings"]
    )
    saved = api("export", uid=child["uid"])
    cfg = yaml.safe_load(Path(saved["path"]).read_bytes())
    assert cfg["auto_approve"] is False and cfg["ui"]["allow_config_writes"] is False
    assert Path(CONFIG_FILE).read_bytes() == orig

    def stop(_):
        raise ValueError("missing VIX")

    monkeypatch.setattr(worker, "load", stop)
    with pytest.raises(ValueError, match="VIX"):
        api("run", options=opts | dict(id="preflight"))
    assert api("attach", id="preflight")["status"] == "failed"
    assert api("history")["items"][0]["problem"] == "missing VIX"
    assert not (tmp_path / "campaigns/preflight/ledger.sqlite").exists()
