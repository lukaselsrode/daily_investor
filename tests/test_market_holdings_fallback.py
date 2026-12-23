"""get_data: a failed broker login must not drop held ETFs from the universe.

Held non-stock names (SPY, ...) are in the universe only because they are held.
When build_holdings raises, the held set is seeded from the newest plausible
data/holdings_*.csv instead of being left empty.
"""

from __future__ import annotations

import pandas as pd
import pytest

import data.market as dm

_COLS = ["symbol", "name", "quantity", "average_buy_price", "equity"]


def _write(dirpath, stem: str, rows: list[list]) -> None:
    pd.DataFrame(rows, columns=_COLS).to_csv(dirpath / f"{stem}.csv", index=False)


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    import core.paths
    monkeypatch.setattr(core.paths, "DATA_DIR", tmp_path)
    return tmp_path


def test_newest_real_file_wins_over_test_artefacts(data_dir):
    _write(data_dir, "holdings_2026_12_01_17_30", [
        ["SPY", "SPDR", 21.1, 624.66, 15395.0], ["OLDCO", "Old", 1.0, 10.0, 10.0],
        ["PYPL", "PayPal", 1.9, 53.03, 105.0],
    ])
    _write(data_dir, "holdings_2026_12_20_17_30", [
        ["SPY", "SPDR", 21.1, 624.66, 15395.0], ["BABU", "Babu", 3.0, 20.5, 61.5],
        ["NA", "Nano Labs", 2.0, 4.0, 8.0],
    ])
    # Newer, but obviously not the real account: all cost bases exactly 100 …
    _write(data_dir, "holdings_2026_12_21_10_00",
           [[s, "", 0.4, 100.0, 40.0] for s in ("VOO", "VTI", "QQQ", "IWM")])
    # … and a two-row stub.
    _write(data_dir, "holdings_2026_12_22_10_00",
           [["ZZZ", "", 1.0, 5.0, 5.0], ["YYY", "", 1.0, 6.0, 6.0]])

    assert dm._cached_held_symbols() == {"SPY", "BABU", "NA"}


def test_no_usable_file_gives_empty_set(data_dir):
    assert dm._cached_held_symbols() == set()
    _write(data_dir, "holdings_2026_12_22_10_00", [["ZZZ", "", 1.0, 5.0, 5.0]])
    assert dm._cached_held_symbols() == set()


def _patch_pipeline(monkeypatch, seen: dict):
    frame = pd.DataFrame({"symbol": ["AAPL", "SPY"], "value_metric": [0.1, 0.2]})

    def _universe(refresh, extra_symbols=None):
        seen["universe_extra"] = extra_symbols
        return ["AAPL"]

    def _fundamentals(tickers, refresh, portfolio_symbols=None):
        seen["portfolio_symbols"] = portfolio_symbols
        return frame.copy()

    monkeypatch.setattr(dm, "gen_symbols_list", _universe)
    monkeypatch.setattr(dm, "get_fundamentals_df", _fundamentals)
    monkeypatch.setattr(dm, "get_news_df", lambda *a, **k: None)
    monkeypatch.setattr(dm, "store_data_as_csv", lambda *a, **k: None)
    monkeypatch.setattr(dm.time, "sleep", lambda *_: None)
    import data.market_structure as ms
    import strategy.snapshots as snap
    monkeypatch.setattr(ms, "load_market_structure_df",
                        lambda *a, **k: pd.DataFrame(columns=["symbol"]))
    monkeypatch.setattr(snap, "save_snapshot", lambda *a, **k: None)


def test_failed_login_seeds_held_from_cache_and_warns(data_dir, monkeypatch, caplog):
    _write(data_dir, "holdings_2026_12_20_17_30", [
        ["SPY", "SPDR", 21.1, 624.66, 15395.0], ["BABU", "Babu", 3.0, 20.5, 61.5],
        ["PYPL", "PayPal", 1.9, 53.03, 105.0],
    ])
    seen: dict = {}
    _patch_pipeline(monkeypatch, seen)

    def _logged_out(*a, **k):
        raise Exception("build_holdings can only be called when logged in")

    monkeypatch.setattr(dm.rb, "build_holdings", _logged_out)
    with caplog.at_level("WARNING", logger=dm.logger.name):
        dm.get_data(refresh=True)

    assert seen["universe_extra"] == {"SPY", "BABU", "PYPL"}
    assert seen["portfolio_symbols"] == {"SPY", "BABU", "PYPL"}
    assert any("cached holdings CSV" in r.getMessage() for r in caplog.records)


def test_successful_login_ignores_cache(data_dir, monkeypatch):
    _write(data_dir, "holdings_2026_12_20_17_30", [
        ["SPY", "SPDR", 21.1, 624.66, 15395.0], ["BABU", "Babu", 3.0, 20.5, 61.5],
        ["PYPL", "PayPal", 1.9, 53.03, 105.0],
    ])
    seen: dict = {}
    _patch_pipeline(monkeypatch, seen)
    monkeypatch.setattr(dm.rb, "build_holdings", lambda *a, **k: {"MSFT": {}})
    dm.get_data(refresh=True)
    assert seen["universe_extra"] == {"MSFT"}
