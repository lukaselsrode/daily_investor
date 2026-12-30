"""CSV readers must see one history across old and new project layouts."""

from datetime import datetime

import pandas as pd
import pytest

from core import paths
from data import cache, news
from portfolio.visualization import news_graph
from ui import utils


@pytest.mark.parametrize(
    "dataset,folder",
    [
        ("agg_data", "scores"),
        ("holdings", "holdings"),
        ("news", "news"),
        ("stock_tickers", "universe"),
        ("robinhood_data", "fundamentals"),
    ],
)
def test_new_exports_land_by_purpose_and_remain_readable(tmp_path, monkeypatch, dataset, folder):
    monkeypatch.setattr(utils, "DATA_DIR", tmp_path)
    cache.store_data_as_csv(dataset, ["symbol"], [["NA"]])
    path = utils.latest_csv_path(dataset)
    assert path.parent == tmp_path / "history" / folder
    assert not list(tmp_path.glob("*.csv"))
    assert cache.read_data_as_pd(dataset).symbol.tolist() == ["NA"]
    assert cache.read_recent_data_as_pd(dataset, 1).symbol.tolist() == ["NA"]
    assert utils.list_csv_files() == {path.name: path}


def test_mixed_history_uses_filename_order_not_parent_or_mtime(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, "DATA_DIR", tmp_path)
    monkeypatch.setattr(news_graph, "_data_dir", lambda: tmp_path)
    grouped = tmp_path / "history/news"
    grouped.mkdir(parents=True)
    old = tmp_path / "news_2025_03_03.csv"
    middle = grouped / "news_2025_03_04_08_12.csv"
    newest = tmp_path / "news_2025_03_04_10_59.csv"
    for path in (newest, middle, old):
        path.write_text("symbol\nAAA\n")
    ignored = tmp_path / "backups/news_2099_01_01.csv"
    ignored.parent.mkdir()
    ignored.write_text("symbol\nBAD\n")
    (tmp_path / "other_news_2099.csv").write_text("symbol\nBAD\n")
    assert paths.csv_files(tmp_path, "news") == [old, middle, newest]
    assert utils.latest_csv_path("news") == newest
    assert cache.read_data_as_pd("news").symbol.tolist() == ["AAA"]
    assert news_graph.list_news_dates() == ["2025_03_03", "2025_03_04"]
    assert news._latest_scrape_time() == datetime(2025, 3, 4, 10, 59).timestamp()
    assert cache.read_recent_data_as_pd("news", 0) is None
    newest.rename(grouped / newest.name)
    assert news_graph._news_file_for_date("2025_03_04") == str(grouped / newest.name)
    assert news._latest_scrape_time() == datetime(2025, 3, 4, 10, 59).timestamp()
    newest.write_text("symbol\nOLD\n")
    assert len(paths.csv_files(tmp_path, "news")) == 3
    assert utils.list_csv_files()[newest.name] == grouped / newest.name
    assert cache.read_data_as_pd("news").symbol.tolist() == ["AAA"]
    assert ignored.name not in utils.list_csv_files()


def test_allocation_uses_the_latest_holdings_per_day(tmp_path, monkeypatch):
    from ui.components import allocation_diagnostics as allocation

    monkeypatch.setattr(allocation, "DATA_DIR", tmp_path)
    folder = tmp_path / "history/holdings"
    folder.mkdir(parents=True)
    for parent, stamp, equity in [
        (tmp_path, "2025_10_01", 10),
        (tmp_path, "2025_10_02_09_30", 20),
        (folder, "2025_10_02_14_30", 30),
    ]:
        (parent / f"holdings_{stamp}.csv").write_text(f"symbol,quantity,equity\nABC,1,{equity}\n")
    history = allocation._load_allocation_history.__wrapped__(())
    assert [row["total"] for row in history] == [10, 30]


def test_grouped_inputs_reach_snapshot_backfill_and_broker_fallback(tmp_path, monkeypatch):
    import util
    from data.market import _cached_held_symbols
    from strategy import snapshots

    monkeypatch.setattr(paths, "DATA_DIR", tmp_path)
    monkeypatch.setattr(util, "DATA_DIRECTORY", str(tmp_path))
    monkeypatch.setattr(util, "SNAPSHOT_PARAMS", {"enabled": True})
    held = pd.DataFrame({"symbol": ["ABC", "XYZ", "ETF"], "average_buy_price": [1, 2, 3]})
    cache.store_data_as_csv("holdings", [], held)
    assert _cached_held_symbols() == set(held.symbol)
    cache.store_data_as_csv("agg_data", [], held)
    saved = []
    monkeypatch.setattr(snapshots, "_snapshot_path", lambda dt: tmp_path / "missing.parquet")
    monkeypatch.setattr(snapshots, "save_snapshot", lambda df, **kw: saved.append(df))
    assert snapshots.backfill_from_csvs() == 1
    pd.testing.assert_frame_equal(saved[0], held)
