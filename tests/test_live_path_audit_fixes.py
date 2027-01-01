"""Regression tests for the 2026-12-23 live-path audit fixes.

Each test pins one defect that was observed in the live log or the ledger:
  * thesis-exit confirmation completing inside a single run,
  * trailing-stop peaks surviving an exit / being wiped by an unfilled sell,
  * hold-days read from the broker's first-ever-held date after a re-entry,
  * a cautious regime enlarging the active sleeve,
  * the regime label changing between calls within one run,
  * a frozen FMP cache read as dividend cuts / used for the liquidity gate.
"""
from __future__ import annotations

import datetime as dt
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import portfolio.manager as mgr
from portfolio.manager import PortfolioManager


class _Broker:
    is_live = False
    buy_cash_buffer_pct = 0.0

    def __init__(self, holdings: dict) -> None:
        self.holdings = holdings
        self.sold: list[str] = []

    def get_holdings(self) -> dict:
        return {s: dict(d) for s, d in self.holdings.items()}

    def enrich_holdings_created_at(self, holdings: dict) -> None:
        return None

    def get_open_orders(self) -> list:
        return []

    def sell(self, symbol: str, quantity: float):
        self.sold.append(symbol)
        return SimpleNamespace(success=True)


def _holding(price: float, avg: float, qty: float = 1.0) -> dict:
    return {
        "quantity": qty, "price": price, "average_buy_price": avg,
        "equity": price * qty, "created_at": "2020-01-01T00:00:00+00:00",
    }


@pytest.fixture
def quiet_manager(monkeypatch):
    """A PortfolioManager whose sell_cycle touches no network and no ledger."""
    monkeypatch.setattr(mgr, "get_current_regime", lambda: "bullish")
    monkeypatch.setattr(mgr, "read_data_as_pd", lambda *_a, **_k: (_ for _ in ()).throw(OSError()))
    monkeypatch.setattr(PortfolioManager, "_log_all_holding_decisions", lambda self, **_k: None)
    monkeypatch.setattr(PortfolioManager, "_etf_ma_sell_check", lambda self, *_a: None)
    monkeypatch.setattr(mgr, "log_exit_proceeds", lambda *_a, **_k: None)

    def _make(holdings: dict) -> tuple[PortfolioManager, _Broker]:
        broker = _Broker(holdings)
        pm = PortfolioManager(broker, risk=None, harvest=None, auto_approve=True, use_sentiment=False)
        return pm, broker

    return _make


def _no_sell(weak_next: int | None = None):
    def _eval(symbol, data, metrics_row, **kw):
        return {
            "symbol": symbol, "should_sell": False, "severity": None, "reason": "",
            "percent_change": 0.0,
            "weak_streak_next": (kw.get("weak_streak", 0) + 1) if weak_next is None else weak_next,
        }
    return _eval


class TestThesisConfirmationAdvancesOncePerRun:
    def test_second_iteration_of_same_run_sees_the_same_prior_streak(self, quiet_manager, monkeypatch):
        from portfolio.thesis_confirm_tracker import load_weak_streak

        monkeypatch.setitem(mgr.ARCHETYPE_PARAMS, "enabled", True)
        seen: list[int] = []

        def _eval(symbol, data, metrics_row, **kw):
            seen.append(kw.get("weak_streak", 0))
            return {
                "symbol": symbol, "should_sell": False, "severity": None, "reason": "",
                "percent_change": 0.0, "weak_streak_next": kw.get("weak_streak", 0) + 1,
            }

        monkeypatch.setattr(mgr, "evaluate_sell_candidate", _eval)
        pm, _ = quiet_manager({"AAA": _holding(10.0, 10.0)})

        pm.sell_cycle()
        pm.sell_cycle()  # iteration 2 of the same run
        assert seen == [0, 0]
        assert load_weak_streak() == {"AAA": 1}

        pm._weak_prev_run = None  # what rebalance() does at the start of the next run
        pm.sell_cycle()
        assert seen == [0, 0, 1]
        assert load_weak_streak() == {"AAA": 2}


def _write_peaks(peaks: dict[str, float]) -> None:
    """A file from before D28: symbol and peak only."""
    pd.DataFrame(peaks.items(), columns=["symbol", "peak_price"]).to_csv(
        PortfolioManager._PEAK_PRICES_CSV, index=False)


def _stored_peaks() -> dict[str, float]:
    stored = pd.read_csv(PortfolioManager._PEAK_PRICES_CSV)
    return dict(zip(stored["symbol"], stored["peak_price"], strict=True))


class TestPeakStore:
    def test_peaks_of_names_no_longer_held_are_purged(self, quiet_manager, monkeypatch):
        monkeypatch.setattr(mgr, "evaluate_sell_candidate", _no_sell(0))
        pm, _ = quiet_manager({"HELD": _holding(40.0, 30.0)})
        _write_peaks({"HELD": 50.0, "GONE": 386.71})

        pm.sell_cycle()

        assert _stored_peaks() == {"HELD": 50.0}

    def test_empty_holdings_fetch_does_not_wipe_the_store(self, quiet_manager, monkeypatch):
        monkeypatch.setattr(mgr, "evaluate_sell_candidate", _no_sell(0))
        pm, _ = quiet_manager({})
        _write_peaks({"HELD": 50.0})

        pm.sell_cycle()

        assert _stored_peaks() == {"HELD": 50.0}

    def test_accepted_but_unfilled_sell_keeps_its_peak(self, quiet_manager, monkeypatch):
        def _hard(symbol, data, metrics_row, **kw):
            return {
                "symbol": symbol, "should_sell": True, "severity": "hard",
                "reason": "trailing stop", "percent_change": -0.1, "weak_streak_next": 0,
            }

        monkeypatch.setattr(mgr, "evaluate_sell_candidate", _hard)
        pm, broker = quiet_manager({"IONQ": _holding(31.5, 34.5)})
        _write_peaks({"IONQ": 44.84})

        sold, _ = pm.sell_cycle()

        assert sold == ["IONQ"] and broker.sold == ["IONQ"]
        # The order never filled: IONQ is still held on the next scan, peak intact.
        assert _stored_peaks() == {"IONQ": 44.84}


class TestLocalOpenDate:
    def _write(self, pm, buys, sells):
        pd.DataFrame(buys, columns=["symbol", "bought_date"]).to_csv(pm._BUY_HISTORY_CSV, index=False)
        pd.DataFrame(sells, columns=["symbol", "sell_date", "was_loss"]).to_csv(
            pm._SELL_HISTORY_CSV, index=False
        )

    def test_reentry_resets_the_open_date(self, quiet_manager):
        pm, _ = quiet_manager({})
        self._write(
            pm,
            [("AMH", "2026-05-02"), ("AMH", "2026-05-29")],
            [("AMH", "2026-05-27", True)],
        )
        holdings = {"AMH": {"created_at": "2026-05-02T14:00:00Z"}}

        pm._apply_local_open_dates(holdings)

        assert holdings["AMH"]["created_at"].startswith("2026-05-29")

    def test_never_sold_name_keeps_the_broker_date(self, quiet_manager):
        pm, _ = quiet_manager({})
        self._write(pm, [("KO", "2026-05-02")], [("AMH", "2026-05-27", True)])
        holdings = {"KO": {"created_at": "2024-01-05T14:00:00Z"}}

        pm._apply_local_open_dates(holdings)

        assert holdings["KO"]["created_at"] == "2024-01-05T14:00:00Z"

    def test_sell_with_no_later_buy_keeps_the_broker_date(self, quiet_manager):
        # An accepted-but-unfilled sell must not make the position look new.
        pm, _ = quiet_manager({})
        self._write(pm, [("IONQ", "2026-07-01")], [("IONQ", "2026-10-14", True)])
        holdings = {"IONQ": {"created_at": "2026-07-01T14:00:00Z"}}

        pm._apply_local_open_dates(holdings)

        assert holdings["IONQ"]["created_at"] == "2026-07-01T14:00:00Z"


class TestRegimeNeverEnlargesTheActiveSleeve:
    @pytest.mark.parametrize("regime", ["neutral", "defensive"])
    def test_override_below_base_is_ignored(self, monkeypatch, regime):
        monkeypatch.setattr(mgr, "INDEX_PCT", 0.90)
        monkeypatch.setitem(mgr.REGIME_PARAMS, regime, {"index_pct_override": 0.77, "max_buys_override": 4})

        index_pct, max_buys = PortfolioManager._resolve_regime_params(regime)

        assert index_pct == pytest.approx(0.90)
        assert max_buys == 4

    def test_override_above_base_still_applies(self, monkeypatch):
        monkeypatch.setattr(mgr, "INDEX_PCT", 0.90)
        monkeypatch.setitem(mgr.REGIME_PARAMS, "defensive", {"index_pct_override": 0.95})

        index_pct, _ = PortfolioManager._resolve_regime_params("defensive")

        assert index_pct == pytest.approx(0.95)


class TestRegimeResolvedOncePerRun:
    def _state(self, regime, vix):
        return SimpleNamespace(regime=regime, vix=vix)

    def test_label_is_cached_for_the_run(self, monkeypatch):
        import strategy.regimes.detector as det

        states = iter([self._state("bullish", 18.0), self._state("neutral", 21.0)])
        monkeypatch.setattr(det.RegimeDetector, "detect", lambda self: next(states))

        assert det.get_current_regime() == "bullish"
        assert det.get_current_regime() == "bullish"  # no second fetch, no flip
        assert det.get_current_regime(refresh=True) == "neutral"

    def test_missing_vix_falls_back_to_last_complete_label(self, monkeypatch):
        import strategy.regimes.detector as det

        states = iter([self._state("neutral", 24.0), self._state("bullish", None)])
        monkeypatch.setattr(det.RegimeDetector, "detect", lambda self: next(states))

        assert det.get_current_regime() == "neutral"
        # VIX download fails: SPY-only can only say bullish/neutral — keep the last label.
        assert det.get_current_regime(refresh=True) == "neutral"

    def test_missing_vix_with_no_history_uses_spy_only_label(self, monkeypatch):
        import strategy.regimes.detector as det

        monkeypatch.setattr(det.RegimeDetector, "detect", lambda self: self_state)
        self_state = self._state("bullish", None)

        assert det.get_current_regime() == "bullish"


_DIV_SYMBOLS = [f"PAYER{i}" for i in range(30)]


class _DivCache:
    """Quarterly payers whose ex-dates are staggered 3 days apart, newest at `last_ex`."""

    def __init__(self, last_ex: str) -> None:
        self._last = np.datetime64(last_ex)

    def dividends(self, symbol: str):
        last = self._last - np.timedelta64(3 * _DIV_SYMBOLS.index(symbol), "D")
        ex = np.array([last - np.timedelta64(91 * k, "D") for k in range(12)][::-1])
        return ex, np.full(len(ex), 0.5)

    def timeline(self, symbol: str):
        return None


def _div_frame(growth: float, streak: float) -> pd.DataFrame:
    return pd.DataFrame(
        {"symbol": _DIV_SYMBOLS, "div_growth_1y": growth, "div_streak_quarters": streak}
    )


class TestStaleFmpCache:
    def test_stale_dividend_cache_blanks_history_features(self):
        from data.fundamental_features import _guard_stale_dividend_history

        df = _div_frame(-0.49, 0.0)

        stale = _guard_stale_dividend_history(
            df, _DIV_SYMBOLS, dt.date(2026, 12, 21), _DivCache("2026-06-10")
        )

        assert stale is True
        assert df["div_growth_1y"].isna().all() and df["div_streak_quarters"].isna().all()

    def test_fresh_or_historical_asof_is_untouched(self):
        from data.fundamental_features import _guard_stale_dividend_history

        df = _div_frame(0.04, 20.0)
        cache = _DivCache("2026-06-10")

        # Live, fresh cache.
        assert not _guard_stale_dividend_history(df, _DIV_SYMBOLS, dt.date(2026, 6, 20), cache)
        # Historical rescore: the cache extends past the date being scored.
        assert not _guard_stale_dividend_history(df, _DIV_SYMBOLS, dt.date(2025, 3, 1), cache)
        assert (df["div_streak_quarters"] == 20.0).all()

    def test_stale_price_cache_gates_on_live_adv_times_price(self):
        from data import volume_features as vf

        class _Cache:
            def series(self, symbol):
                dates = np.array([f"2026-06-{d:02d}" for d in range(1, 29)] + ["2026-07-01", "2026-07-02"])
                return dates, np.full(len(dates), 9_000_000.0)

        df = pd.DataFrame({"symbol": ["XYZ"], "volume": [10_000.0], "current_price": [5.0]})

        vf.add_dollar_volume_features(df, dt.date(2026, 12, 21), cache=_Cache())

        # July turnover said $9M/day; today's ADV x price is $50k — the gate must see that.
        assert df["dollar_vol_21d"].iloc[0] == pytest.approx(50_000.0)

    def test_fresh_price_cache_keeps_the_cached_value(self):
        from data import volume_features as vf

        class _Cache:
            def series(self, symbol):
                dates = np.array([f"2026-06-{d:02d}" for d in range(1, 29)] + ["2026-07-01", "2026-07-02"])
                return dates, np.full(len(dates), 9_000_000.0)

        df = pd.DataFrame({"symbol": ["XYZ"], "volume": [10_000.0], "current_price": [5.0]})

        vf.add_dollar_volume_features(df, dt.date(2026, 7, 6), cache=_Cache())

        assert df["dollar_vol_21d"].iloc[0] == pytest.approx(9_000_000.0)


class TestSoftExitGoesThroughDecisionAdjustment:
    """Live used to sell every weak-score exit; the simulator gated them on the DAE."""

    def _decision(self):
        return {
            "symbol": "GOOGL", "should_sell": True, "severity": "soft",
            "exit_type": "thesis_exit", "reason": "value_metric=-0.100 < -0.048 (held 90d)",
            "percent_change": 0.12, "weak_streak_next": 0,
        }

    def test_recognises_the_live_exit_type(self):
        from portfolio.decision_adjustment_engine import DecisionAdjustmentEngine, DecisionInput

        fields = dict(
            composite_score=-0.1, value_score=0.0, quality_score=0.9, momentum_score=0.3,
            income_score=0.0, percentile_rank=None, raw_action="EXIT",
            raw_reason="value_metric=-0.100 < -0.048", exit_severity="soft",
            exit_type="thesis_exit", pct_change=0.12, holding_days=90,
            thesis_intact_score=0.8, exit_confidence=None, is_premature=False,
            confidence_collapse_weight=None, score_at_buy=None, score_now=-0.1,
            rank_pct_at_buy=None, rank_pct_now=None,
        )
        out = DecisionAdjustmentEngine(calibration_overrides={}).adjust(DecisionInput(**fields))

        # Positive P/L, momentum, quality and an intact thesis: never a full exit.
        assert out.action != "EXIT"

    def test_downgraded_soft_exit_is_not_sold(self, quiet_manager, monkeypatch):
        monkeypatch.setattr(mgr, "evaluate_sell_candidate", lambda *a, **k: self._decision())
        monkeypatch.setattr(
            PortfolioManager, "_dae_soft_exit_verdict",
            staticmethod(lambda *a, **k: ("REVIEW", "positive signals")),
        )
        pm, broker = quiet_manager({"GOOGL": _holding(300.0, 268.0)})

        sold, _ = pm.sell_cycle()

        assert sold == [] and broker.sold == []

    def test_confirmed_soft_exit_is_sold(self, quiet_manager, monkeypatch):
        monkeypatch.setattr(mgr, "evaluate_sell_candidate", lambda *a, **k: self._decision())
        monkeypatch.setattr(
            PortfolioManager, "_dae_soft_exit_verdict", staticmethod(lambda *a, **k: ("EXIT", "")),
        )
        pm, broker = quiet_manager({"GOOGL": _holding(300.0, 268.0)})

        sold, _ = pm.sell_cycle()

        assert sold == ["GOOGL"] and broker.sold == ["GOOGL"]

    def test_engine_failure_sells_as_signalled(self):
        action, _ = PortfolioManager._dae_soft_exit_verdict(
            "X", {"price": 1.0}, object(), {"reason": "r"}, None, None, None,
        )
        assert action == "EXIT"
