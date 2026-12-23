"""Industry → benchmark fuzzy match must share at least one word with the key.

The match scored only the industry words MISSING from a key and accepted fewer
than three, so every one- or two-word industry "matched" the first sub-industry
of its sector with nothing in common ("Industrial Machinery" → "Aerospace
Defense"). Keys are read from the live cfg/ratios.yaml, never hard-coded values.
"""

from __future__ import annotations

import pytest

from data import valuation
from data.valuation import _ratios, get_investment_ratios


def _first_sub_industry(sector_key: str) -> str:
    return next(k for k in _ratios[sector_key] if k != "default")


@pytest.mark.parametrize(
    ("sector", "sector_key", "industry"),
    [
        ("Producer Manufacturing", "Industrials", "Industrial Machinery"),
        ("Finance", "Financial", "Financial Conglomerates"),
        ("Finance", "Financial", "Zzz"),
    ],
)
def test_no_shared_word_falls_back_to_sector_default(sector, sector_key, industry):
    cfg = _ratios[sector_key]
    first = _first_sub_industry(sector_key)
    # Precondition: the old bug would have returned the first sub-industry.
    assert not (valuation._split_to_set(industry) & valuation._split_to_set(first))
    assert cfg[first] != cfg["default"]
    assert get_investment_ratios(sector, industry) == cfg["default"]


def test_legitimate_fuzzy_hit_still_resolves():
    cfg = _ratios["Health Technology"]
    assert "Pharmaceuticals" in cfg
    for industry in ("Pharmaceuticals: Major", "Pharmaceuticals: Other"):
        assert get_investment_ratios("Health Technology", industry) == cfg["Pharmaceuticals"]
    fin = _ratios["Financial"]
    assert get_investment_ratios("Finance", "Regional Banks") == fin["Banks"]
    assert get_investment_ratios("Finance", "Major Banks") == fin["Banks"]


def test_exact_key_and_missing_industry_unchanged():
    fin = _ratios["Financial"]
    assert get_investment_ratios("Finance", "Banks") == fin["Banks"]
    assert get_investment_ratios("Finance", None) == fin["default"]


def test_tie_prefers_the_tighter_key(monkeypatch):
    # Both keys share exactly one word with the query; the one with fewer
    # unrelated words wins regardless of file order.
    monkeypatch.setitem(valuation._ratios, "TieSector", {
        "default": [10.0, 1.0],
        "Alpha Beta Gamma Delta": [20.0, 2.0],
        "Alpha": [30.0, 3.0],
    })
    assert get_investment_ratios("TieSector", "Alpha Omega") == [30.0, 3.0]
