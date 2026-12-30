"""
tests/test_slice_precomp_complete.py — slice_precomp must slice EVERY per-day field.

Bug history: slice_precomp omitted the point-in-time factor panels (pe/pb/quality/
income/value-penalty/rel-volume). `_pit_or_static(precomp, day)` indexes them by the
WINDOW-relative day, so every window at offset > 0 — validation splits, random windows,
gauntlet episodes — scored on the fundamentals of the full load's first days.

The check is generic over the NamedTuple fields so a per-day field added later and
forgotten in slice_precomp fails here rather than silently corrupting windows.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

from backtesting.regime_scope import slice_precomp
from backtesting.simulator import _pit_or_static
from backtesting.types import PrecomputedData

# Three distinct sizes so shape[0] == N_DAYS identifies a per-day array unambiguously.
N_DAYS, N_STOCKS, N_ETFS = 40, 7, 3

_PER_DAY_1D = {"benchmark_prices", "spy_prices", "vix_prices"}
# Fields that are LEGITIMATELY static (one value per stock, no day axis). A per-day
# field must never be added here — it would escape the slicing assertions.
_STATIC_PER_STOCK = {
    "pe_comp",
    "pb_comp",
    "quality_scores",
    "income_scores",
    "yield_trap_mask",
    "bin_indices",
    "has_position_52w",
    "position_52w_arr",
    "return_1m_arr",
    "baseline_scores",
    "volume_arr",
    "market_caps",
    "momentum_scores",
    "excluded_mask",
}
_STATIC = {
    "symbols": [f"S{i}" for i in range(N_STOCKS)],
    "etf_symbols": [f"E{j}" for j in range(N_ETFS)],
    "sector_labels": ["Tech"] * N_STOCKS,
    "industry_labels": tuple(["Software"] * N_STOCKS),
    "mode": "test",
    "universe_selection": "test",
    "lookahead_bias_level": "LOW",
    "benchmark_symbol": "SPY",
}


def _day_stamped(shape: tuple[int, ...]) -> np.ndarray:
    """Array whose every element in row d equals d + 1 — the row IS its calendar day."""
    days = np.arange(1, N_DAYS + 1, dtype=np.float64)
    return np.broadcast_to(days.reshape((-1,) + (1,) * (len(shape) - 1)), shape).copy()


def _full_precomp() -> PrecomputedData:
    """Every field populated; per-day fields carry their calendar day as the value."""
    kw: dict = {}
    for name in PrecomputedData._fields:
        if name in _STATIC:
            kw[name] = _STATIC[name]
        elif name == "dates":
            kw[name] = tuple(f"day{d + 1}" for d in range(N_DAYS))
        elif name == "etf_prices":
            kw[name] = _day_stamped((N_DAYS, N_ETFS))
        elif name == "regime_labels_daily":
            kw[name] = np.array([f"r{d + 1}" for d in range(N_DAYS)], dtype=object)
        elif name in _PER_DAY_1D:
            kw[name] = _day_stamped((N_DAYS,))
        elif name == "prices" or name.endswith("_daily"):
            kw[name] = _day_stamped((N_DAYS, N_STOCKS))
        elif name in _STATIC_PER_STOCK:
            kw[name] = np.full(N_STOCKS, 0.5)   # static per-stock array
        else:
            # A NEW field landed in the else-branch: if it is per-day but not named
            # *_daily it would be built static here and silently ESCAPE the slicing
            # assertions — the exact rot this test exists to prevent. Classify it:
            # add it to _STATIC_PER_STOCK / _PER_DAY_1D, or name it *_daily.
            raise AssertionError(
                f"Unclassified PrecomputedData field {name!r}: add it to "
                "_STATIC_PER_STOCK (if truly static) or _PER_DAY_1D, or follow the "
                "*_daily naming convention so the slicing check covers it."
            )
    return PrecomputedData(**kw)


def test_fixture_populates_every_field():
    """A new PrecomputedData field must be given a value here — a None field would
    skip the slicing assertions below without anyone noticing."""
    pc = _full_precomp()
    missing = [f for f in pc._fields if getattr(pc, f) is None]
    assert not missing, f"populate these fields in _full_precomp(): {missing}"


def test_every_per_day_array_is_sliced():
    pc = _full_precomp()
    start, end = 13, 29
    win = slice_precomp(pc, slice(start, end))

    checked = []
    for name in pc._fields:
        full = getattr(pc, name)
        if not (isinstance(full, np.ndarray) and full.shape[0] == N_DAYS):
            continue
        got = getattr(win, name)
        assert got.shape[0] == end - start, (
            f"{name}: per-day array left unsliced by slice_precomp "
            f"(shape {got.shape}, expected {end - start} rows) — it stays in full-load "
            "coordinates while the simulator indexes it by window-relative day"
        )
        np.testing.assert_array_equal(got, full[start:end], err_msg=name)
        checked.append(name)

    # The fields the original bug dropped must be among those actually exercised.
    for name in ("pe_comp_daily", "pb_comp_daily", "value_penalty_daily",
                 "quality_scores_daily", "income_scores_daily", "rel_volume_daily"):
        assert name in checked
    assert win.dates == pc.dates[start:end]


def test_static_fields_are_untouched():
    pc = _full_precomp()
    win = slice_precomp(pc, slice(13, 29))
    for name in pc._fields:
        full = getattr(pc, name)
        if isinstance(full, np.ndarray) and full.shape[0] != N_DAYS:
            assert getattr(win, name) is full, name


def test_pit_or_static_reads_the_windows_first_calendar_day():
    pc = _full_precomp()
    start = 13
    win = slice_precomp(pc, slice(start, 29))
    pe, pb, pen, qual, inc = _pit_or_static(win, 0)
    for label, row in (("pe", pe), ("pb", pb), ("penalty", pen), ("quality", qual), ("income", inc)):
        assert np.all(row == start + 1), (
            f"{label}: window day 0 read calendar day {row[0]:.0f}, expected {start + 1}"
        )
    # ...and the last window day is the last calendar day of the slice, not day 16.
    assert np.all(_pit_or_static(win, 15)[3] == 29)
