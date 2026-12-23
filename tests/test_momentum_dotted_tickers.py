"""Share-class tickers (BRK.B) must get price-history features.

Robinhood spells the class with a dot, Yahoo with a dash; passing the dotted
symbol straight to yfinance returned nothing, so every such name scored with
no returns / volatility / moving averages.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from data import fundamentals as fnd


class _FakeYF:
    """Stands in for yfinance: only knows Yahoo's spelling."""

    def __init__(self, known: set[str]):
        self.known = known
        self.requests: list[list[str]] = []

    def download(self, tickers, period=None, **_):
        if isinstance(tickers, str):
            tickers = [tickers]
        self.requests.append(list(tickers))
        idx = pd.bdate_range("2026-01-01", periods=220)
        have = [t for t in tickers if t in self.known]
        if not have:
            return pd.DataFrame()
        closes = {t: np.linspace(100.0, 150.0 + 10 * i, len(idx)) for i, t in enumerate(have)}
        frame = pd.DataFrame(closes, index=idx)
        frame.columns = pd.MultiIndex.from_product([["Close"], frame.columns])
        return frame


def test_dotted_symbol_requested_with_dash_and_keyed_back(monkeypatch):
    fake = _FakeYF({"SPY", "BRK-B", "AAPL", "BF-B"})
    monkeypatch.setattr(fnd, "yf", fake)
    symbols = ["AAPL", "BRK.B", "BF.B"]
    data: dict[str, dict] = {s: {} for s in symbols}

    fnd._enrich_with_momentum(symbols, data)

    batch = fake.requests[-1]
    assert batch == ["AAPL", "BRK-B", "BF-B"]
    # Results land under the ORIGINAL Robinhood spelling, nothing under the dash.
    assert set(data) == set(symbols)
    for sym in symbols:
        for col in ("return_5d", "return_1m", "return_3m", "return_6m",
                    "realized_vol_3m", "above_50dma", "above_200dma"):
            assert col in data[sym], (sym, col)
    assert data["BRK.B"]["return_3m"] > 0


def test_plain_symbols_unchanged(monkeypatch):
    fake = _FakeYF({"SPY", "AAPL", "MSFT"})
    monkeypatch.setattr(fnd, "yf", fake)
    data: dict[str, dict] = {"AAPL": {}, "MSFT": {}}
    fnd._enrich_with_momentum(["AAPL", "MSFT"], data)
    assert fake.requests[-1] == ["AAPL", "MSFT"]
    assert "return_3m" in data["AAPL"] and "return_3m" in data["MSFT"]


def test_yf_symbol_mapping():
    assert fnd._yf_symbol("BRK.B") == "BRK-B"
    assert fnd._yf_symbol("AAPL") == "AAPL"
