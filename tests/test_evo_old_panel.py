"""D33: a panel an older version saved is refused before any work, and can be rebuilt."""

import json

import numpy as np
import pandas as pd
import pytest
from scripts import evolution_dataset

from backtesting import data_loader, survivorship
from backtesting.types import PrecomputedData
from research.evolution import worker, workspace
from research.evolution.service import api
from tuning.genetic import snapshot

OLD = ("level_multiplier_daily",)
V4 = ("level_multiplier_daily", "real_print_mask_daily")
REFUSED = r"corrected .*cannot be converted.*--rebuild corrected --name rebuilt"


def panel(n=260, first="2023-01-02"):
    values = np.ones((n, 1))
    dates = tuple(pd.bdate_range(first, periods=n).strftime("%Y-%m-%d"))
    return PrecomputedData(
        **dict.fromkeys(
            set(PrecomputedData._fields) - PrecomputedData._field_defaults.keys(), values)
    )._replace(
        dates=dates, symbols=["SYN"], prices=100 * values, benchmark_prices=values[:, 0],
        benchmark_symbol="SPY", universe_selection="liquid_all", mode="liquid_universe_full",
        vix_prices=np.full(n, 20.0), dollar_volume_daily=values * 1e8,
        tradeable_mask_daily=values.astype(bool), real_print_mask_daily=values.astype(bool),
        pe_comp_daily=values, pb_comp_daily=values, income_scores_daily=values,
        quality_scores_daily=values, level_multiplier_daily=values.astype(np.float32),
    )


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("DI_EVOLUTION_HOME", str(tmp_path / "store"))
    return tmp_path / "store"


def add(store, name, without=(), **kw):
    folder = store / "datasets" / name
    snapshot.save(panel(**kw), folder)
    manifest = json.loads((folder / "panel.json").read_text())
    for field in without:
        del manifest["fields"][field]
        (folder / f"{field}.npy").unlink()
    (folder / "panel.json").write_text(json.dumps(manifest))
    return folder


def files(folder):
    return {p.name: p.read_bytes() for p in folder.iterdir()}


@pytest.mark.parametrize("without", [OLD, V4])
def test_every_way_in_refuses_an_old_panel_with_the_command_that_rebuilds_it(store, without):
    folder = add(store, "corrected", without)
    for name in ("corrected", "max"):
        for action, kw in (("plan", {"options": {"id": "x", "dataset": name}}),
                           ("run", {"options": {"id": "x", "dataset": name}}),
                           ("standard", {"dataset": name})):
            with pytest.raises(ValueError, match=REFUSED):
                api(action, **kw)
    with pytest.raises(ValueError, match=REFUSED):
        worker.load(dict(path=str(folder), dataset="any", start="", end=""))
    with pytest.raises(ValueError, match=REFUSED):
        evolution_dataset.register(folder, "again")
    listed = api("datasets")
    assert listed["items"] == [] and "--rebuild corrected" in listed["excluded"][0]
    assert sorted(p.name for p in store.iterdir()) == ["datasets"]  # nothing was started or saved


def test_a_panel_saved_without_levels_by_this_version_is_refused_too(store):
    snapshot.save(panel()._replace(level_multiplier_daily=None), store / "datasets/corrected")
    with pytest.raises(ValueError, match=REFUSED):
        api("plan", options={"id": "x"})


def test_max_passes_over_a_longer_old_panel(store):
    add(store, "corrected", OLD, n=400)
    add(store, "rebuilt", n=300)
    assert workspace.resolve(store, "max") == "rebuilt"
    plan = api("plan", options={"id": "x", "dataset": "max"})
    assert plan["context"]["panel"]["path"].endswith("rebuilt")
    assert api("standard", dataset="max")["options"]["dataset"] == "rebuilt"


def test_an_unfinished_search_on_an_old_panel(store):
    """Its settings move to the new panel; itself it can be read, not validated."""
    from cli import evolution

    add(store, "corrected")
    plan = api("plan", options={"id": "old", "dataset": "corrected"})
    campaign = store / "campaigns/old"
    campaign.mkdir(parents=True)
    (campaign / "manifest.json").write_text(json.dumps(plan))
    manifest = store / "datasets/corrected/panel.json"
    record = json.loads(manifest.read_text())
    del record["fields"]["level_multiplier_daily"]
    manifest.write_text(json.dumps(record))
    add(store, "rebuilt")

    assert api("attach", id="old")["status"] == "prepared"
    with pytest.raises(ValueError, match=REFUSED):
        api("validation", id="old")
    options = api("clone", id="old")["options"]
    with pytest.raises(ValueError, match=REFUSED):
        api("plan", options=options | {"id": "new"})
    evolution.main(["plan", "--clone", "old", "--id", "new", "--dataset", "rebuilt"])


def test_rebuild_keeps_the_dates_and_leaves_the_old_panel_alone(store, monkeypatch):
    folder = add(store, "corrected", V4)
    before, asked = files(folder), []
    full = panel(n=330)  # the cache goes on after the old panel's last session
    cached = pd.bdate_range("2022-06-01", full.dates[-1]).strftime("%Y-%m-%d")
    monkeypatch.setattr(survivorship, "_load_series", lambda s: pd.DataFrame({"close": 1.0}, cached))

    def load(n_days, **kw):
        asked.append((n_days, kw))
        return full

    monkeypatch.setattr(data_loader, "load_and_precompute", load)
    made = evolution_dataset.rebuild("corrected", "rebuilt")
    assert asked == [(330, {"strict_tuning": True})]
    assert (made["start"], made["end"], made["sessions"]) == (full.dates[0], full.dates[259], 260)
    assert files(folder) == before
    assert snapshot.load(store / "datasets/rebuilt").prices.shape == (260, 1)
    assert workspace.resolve(store, "max") == "rebuilt"
    for taken in ("rebuilt", "corrected", "max"):
        with pytest.raises(ValueError, match="new name"):
            evolution_dataset.rebuild("corrected", taken)
    monkeypatch.setattr(survivorship, "_load_series", lambda s: None)
    with pytest.raises(ValueError, match="no SPY session"):
        evolution_dataset.rebuild(str(folder), "other")
    assert len(asked) == 1  # refused before the long load
