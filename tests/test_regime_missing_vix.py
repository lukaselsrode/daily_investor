"""D14 — a session without VIX must never get a regime label live cannot produce.

The simulator fell back to an old SPY-only rule whose "defensive" (SPY 5% under its 200-day
mean) is not a live state. Since D08 that label withholds a week of stock buys. Live without
VIX says bullish or neutral, and it trusts an old complete label for a week at most.

Real functions throughout: the labeller, the window eligibility, the loader (offline cache),
the simulator's buy step.
"""

import logging

import numpy as np
import pandas as pd
import pytest

from backtesting import data_loader
from backtesting.regime_scope import _frozen_regime_labels, regime_labels
from backtesting.simulator import _detect_regime, run_simulation
from data import fmp_client
from strategy.regimes.classifier import classify_regime
from tests import test_strict_tuning_survivorship as strict
from tests.regime_fixtures import vix_for_falling_spy
from tests.test_active_sleeve_accounting import _OPEN_CS, _no_exit_params
from tests.test_regime_derisk_overlay import _bench_path_with_crash, _make_precomp

cache = strict.cache  # shared fixture: an offline survivorship-free cache
N = 300
FALL = slice(225, 240)  # SPY drops through its 200-day mean
UNDER = range(235, 271, 5)  # the rebalance days it spends 5% below the mean


def _market(vix):
    return _make_precomp(N, _bench_path_with_crash(N))._replace(vix_prices=vix)


def _live_without_vix(pc, day):
    bench = pc.benchmark_prices
    return classify_regime(float(bench[day]), float(bench[day - 199 : day + 1].mean()), None)


# ── labels ──────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("vix", [None, np.full(N, np.nan)], ids=["no array", "all NaN"])
@pytest.mark.parametrize("label", [regime_labels, _frozen_regime_labels])
def test_labels_without_vix_are_the_live_rule_and_never_defensive(label, vix):
    pc = _market(vix)
    got = label(pc)
    assert list(got[200:]) == [_live_without_vix(pc, d) for d in range(200, N)]
    assert "defensive" not in set(got) and "neutral" in set(got[FALL])


def test_one_missing_day_does_not_change_its_neighbours():
    vix = vix_for_falling_spy(_bench_path_with_crash(N))
    full = regime_labels(_market(vix))
    day = int(np.flatnonzero(full == "defensive")[3])
    holed = vix.copy()
    holed[day] = np.nan
    got = regime_labels(_market(holed))
    assert got[day] == "neutral"
    assert list(np.delete(got, day)) == list(np.delete(full, day))


def test_labels_with_vix_are_untouched():
    vix = np.random.default_rng(3).uniform(10.0, 40.0, N)
    pc = _market(vix)
    bench = pc.benchmark_prices
    want = [classify_regime(float(bench[d]), float(bench[d - 199 : d + 1].mean()), float(vix[d]))
            for d in range(200, N)]
    assert list(regime_labels(pc)[200:]) == want


def test_before_arm_reproduces_the_old_label():
    pc = _market(None)
    old = regime_labels(pc, legacy_missing_vix=True)
    assert "defensive" in set(old[FALL])
    assert _detect_regime(pc, 239, legacy_missing_vix=True) == "defensive"


# ── the consequence: buys withheld that live would have made ────────────────────────────


def _buy_days_under(pc):
    result = run_simulation(
        pc, _no_exit_params(index_pct=0.9), starting_capital=5000.0, slippage_bps=0.0,
        commission_per_trade=0.0, weekly_contribution=400.0, rebalance_frequency_days=5,
        exit_check_frequency_days=5, cs_params=_OPEN_CS, scope="overall_strategy",
        archetype_aware=False)
    return sorted({int(t.date) for t in result.trade_log if t.side == "buy"} & set(UNDER))


def test_missing_vix_does_not_withhold_stock_buys(monkeypatch):
    import util

    monkeypatch.setattr(
        util, "CONCENTRATION_LIMIT_PARAMS", {**util.CONCENTRATION_LIMIT_PARAMS, "enabled": False})
    assert _buy_days_under(_market(None)) == list(UNDER)
    spike = vix_for_falling_spy(_bench_path_with_crash(N))
    assert _buy_days_under(_market(spike)) == []  # a real spike still closes the gate


# ── load paths ──────────────────────────────────────────────────────────────────────────


def _vix_frame(dates, value=15.0):
    return pd.DataFrame({"close": value}, index=dates)


def _serve(monkeypatch, outcome):
    def eod(*a, **kw):
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(fmp_client, "eod_prices", eod)


def _with_delisting(cache):
    roster, prices, frame = cache
    last = strict._DATES[strict.FEATURE_WARMUP_DAYS]
    pd.DataFrame({"symbol": ["DEAD"], "delist_date": [last]}).to_parquet(roster)
    frame.loc[:last].to_parquet(prices / "DEAD.parquet")


_OUTCOMES = {
    "fetch fails": fmp_client.FMPNetworkError("down"),
    "nothing cached": None,
    "empty frame": _vix_frame([]),
    "feed stopped long ago": _vix_frame(strict._DATES[:-20]),
}


@pytest.mark.parametrize("name", _OUTCOMES)
def test_strict_load_refuses_missing_vix(cache, monkeypatch, name):
    _with_delisting(cache)
    _serve(monkeypatch, _OUTCOMES[name])
    with pytest.raises(RuntimeError, match="no finite VIX"):
        strict._load()


@pytest.mark.parametrize("name", _OUTCOMES)
def test_other_loads_warn_with_a_count(cache, monkeypatch, caplog, name):
    _serve(monkeypatch, _OUTCOMES[name])
    with caplog.at_level(logging.WARNING):
        panel = strict._load(strict=False)
    text = next(m for m in caplog.messages if "no finite VIX" in m)
    assert text.startswith("5 of 5 ") and "gate is OFF" in text
    assert "defensive" not in set(panel.regime_labels_daily)


def test_a_late_print_is_filled_for_a_week_only(cache, monkeypatch, caplog):
    _with_delisting(cache)
    _serve(monkeypatch, _vix_frame(strict._DATES[:-2], 35.0))
    with caplog.at_level(logging.WARNING):
        panel = strict._load()
    assert np.isfinite(panel.vix_prices).all()
    assert not any("no finite VIX" in m for m in caplog.messages)


def test_warm_up_sessions_do_not_need_vix(cache, monkeypatch):
    _with_delisting(cache)
    _serve(monkeypatch, _vix_frame(strict._DATES[strict.FEATURE_WARMUP_DAYS :]))
    assert np.isnan(strict._load().vix_prices[0])


def test_tuning_and_confirmation_loads_can_require_vix_without_strict_mode(cache, monkeypatch):
    _serve(monkeypatch, None)
    with pytest.raises(RuntimeError, match="no finite VIX"):
        data_loader.load_and_precompute(
            strict._DAYS, survivorship_free=True, min_volume=500_000, require_vix=True)


def _calls(name, roots, accepted):
    """(file, function) of every call to `name` that sets none of the `accepted` keywords to True."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    loose = set()
    for path in [p for r in roots for p in (root / r).rglob("*.py")]:
        for fn in ast.walk(ast.parse(path.read_text())):
            if not isinstance(fn, ast.FunctionDef):
                continue
            for call in ast.walk(fn):
                if not isinstance(call, ast.Call):
                    continue
                if name != getattr(call.func, "id", getattr(call.func, "attr", "")):
                    continue
                strict_by = {
                    k.arg for k in call.keywords if getattr(k.value, "value", "variable")
                }
                if not strict_by & accepted:
                    loose.add((path.name, fn.name))
    return loose


def test_every_tuning_and_confirmation_caller_requires_vix():
    """Static sweep: a loader call is strict, asks for VIX, or is a listed plain backtest."""
    loose = _calls("load_and_precompute", ["src", "scripts"], {"strict_tuning", "require_vix"})
    assert loose == {("engine.py", "run"), ("commands.py", "cmd_backtest")}


def test_every_dashboard_page_that_tunes_requires_vix():
    """Same for the pages: what is left loads for a displayed backtest, never for a tune."""
    assert _calls("load_precomp", ["src/ui"], {"require_vix"}) == {
        ("backtest_service.py", "run_random_windows"),
        ("backtest_service.py", "run_robust_scan"),
        ("config_variants.py", "_run_variant"),
        ("candidate_diagnostics.py", "render"),
    }


# ── the dashboard loader and its cache ──────────────────────────────────────────────────


@pytest.fixture
def page(cache, monkeypatch):
    """ui.services.load_precomp on the offline cache, inside a (fake) Streamlit session."""
    import streamlit as st

    from ui.services import backtest_service

    _with_delisting(cache)
    session: dict = {}
    monkeypatch.setattr(st, "session_state", session)
    monkeypatch.setitem(data_loader.BACKTEST_PARAMS, "survivorship_free", True)
    monkeypatch.setitem(data_loader.BACKTEST_PARAMS, "min_volume", 500_000)
    return backtest_service.load_precomp, session


def test_a_page_that_tunes_refuses_missing_vix_even_after_a_plain_backtest(page, monkeypatch):
    load, session = page
    _serve(monkeypatch, None)
    assert load(strict._DAYS).symbols  # a plain backtest may show it, with the warning
    for _ in range(2):  # and the failure is not cached
        with pytest.raises(RuntimeError, match="no finite VIX"):
            load(strict._DAYS, require_vix=True)
    assert len(session["_precomp_cache"]) == 1


def test_a_checked_panel_also_serves_plain_backtests(page, monkeypatch):
    load, session = page
    _serve(monkeypatch, _vix_frame(strict._DATES))
    checked = load(strict._DAYS, require_vix=True)
    assert load(strict._DAYS) is checked and load(strict._DAYS, require_vix=True) is checked
    assert len(session["_precomp_cache"]) == 1


def test_a_failed_load_is_not_tried_twice(page, monkeypatch):
    load, _ = page
    calls = []

    def fail(*a, **kw):
        calls.append(kw)
        raise RuntimeError("no finite VIX")

    monkeypatch.setattr(data_loader, "load_and_precompute", fail)
    with pytest.raises(RuntimeError):
        load(strict._DAYS, require_vix=True)
    assert len(calls) == 1
