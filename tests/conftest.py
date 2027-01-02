"""
tests/conftest.py — Shared pytest fixtures.

All tests use ConfigManager.from_dict() so they never touch the filesystem.
The singleton is reset between tests via the config_manager fixture.
"""

import atexit
import os
import shutil
import socket
import sys
import tempfile

# Ensure src/ is on path so both old and new modules are importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

# Tests must never append to the production log (2026-12-23: mock WARNING/ERROR
# lines from the suite were indistinguishable from real run failures).
os.environ.setdefault("DAILY_INVESTOR_LOG_FILE", os.devnull)

# The suite never reads or writes a real FMP cache (D16). A test run once used the owner's key
# for missing AAPL/ABC rows and rewrote the cache it was pointed at. Set before any src
# import: data.fmp_client binds its directories when it loads. An inherited FMP_CACHE_DIR is
# ignored on purpose. A test that needs a cache builds one and repoints the paths itself.
os.environ["FMP_CACHE_DIR"] = tempfile.mkdtemp(prefix="daily_investor_test_cache_")

import pytest

from config.manager import ConfigManager
from core.paths import DATA_DIRECTORY

atexit.register(shutil.rmtree, os.environ["FMP_CACHE_DIR"], ignore_errors=True)

# ── guard: no network, no write into data/ ──────────────────────────────────────

_LOCAL_HOSTS = {None, "", "localhost", "127.0.0.1", "::1", "0.0.0.0", "::"}
_DATA_ROOT = os.path.realpath(DATA_DIRECTORY) + os.sep
_network: list[str] = []  # attempts of the running test
_data_writes: list[str] = []


def _host(value):
    return value.decode(errors="replace") if isinstance(value, bytes) else value


def _refuse_remote(host) -> None:
    if _host(host) not in _LOCAL_HOSTS:
        _network.append(str(_host(host)))
        raise OSError(f"tests are offline: {_host(host)} blocked (marker `allow_network` opts out)")


def _watch_data_dir(event: str, args) -> None:
    """Audit hook: note what this process creates, changes or deletes under data/."""
    if event == "open":
        path, mode, flags = args
        write = flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT) if isinstance(flags, int) else 0
        paths = (path,) if write or (mode and set(mode) & set("wax+")) else ()
    elif event in ("os.remove", "os.rmdir", "os.mkdir"):
        paths = args[:1]
    elif event == "os.rename":
        paths = args[:2]
    else:
        return
    for path in paths:
        if isinstance(path, (str, bytes, os.PathLike)):
            full = os.path.realpath(os.fsdecode(path))
            if full.startswith(_DATA_ROOT) and not (event == "os.mkdir" and os.path.isdir(full)):
                _data_writes.append(f"{event} {full}")


sys.addaudithook(_watch_data_dir)


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "allow_network: this test may open non-local connections (off by default)"
    )


@pytest.fixture
def isolation():
    """(network attempts, data/ writes) the guard has noted for the running test."""
    return _network, _data_writes


@pytest.fixture(autouse=True)
def no_network_and_no_data_writes(request, monkeypatch):
    """Block non-local connections and fail the test that tried one or wrote into data/.

    Failing matters: callers such as the sentiment prompt swallow the error, so a blocked
    request alone would leave the test green. Child processes are not covered.
    """
    _network.clear()
    _data_writes.clear()
    if request.node.get_closest_marker("allow_network") is None:
        getaddrinfo, connect = socket.getaddrinfo, socket.socket.connect
        connect_ex = socket.socket.connect_ex

        def address(sock, target):
            if sock.family != getattr(socket, "AF_UNIX", None):
                _refuse_remote(target[0])

        def guarded_getaddrinfo(host, *args, **kwargs):
            _refuse_remote(host)
            return getaddrinfo(host, *args, **kwargs)

        def guarded_connect(self, target):
            address(self, target)
            return connect(self, target)

        def guarded_connect_ex(self, target):
            address(self, target)
            return connect_ex(self, target)

        monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)
        monkeypatch.setattr(socket.socket, "connect", guarded_connect)
        monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)
        try:  # yfinance: libcurl opens its own sockets, outside Python
            from curl_cffi import Curl
        except ImportError:
            pass
        else:
            monkeypatch.setattr(Curl, "perform", lambda *a, **k: _refuse_remote("libcurl request"))
    yield
    assert not _network, f"the test tried to reach {sorted(set(_network))}"
    assert not _data_writes, f"the test wrote into data/: {sorted(set(_data_writes))[:5]}"


@pytest.fixture(autouse=True)
def isolate_portfolio_state(tmp_path, monkeypatch):
    """Point every portfolio state file at a per-test tmp dir.

    PortfolioManager and its trackers persist peaks, buy/sell history, weak
    streaks, the position journal and the decision ledger under data/. A test
    driving sell_cycle()/buy_cycle() with fake holdings would otherwise rewrite
    the live stores — and the peak store is purged to the names currently held,
    so one fake-holdings test would erase every real trailing-stop peak.
    Tests that set their own paths still win: their monkeypatch runs later.
    """
    import importlib

    state = tmp_path / "_portfolio_state"
    state.mkdir()

    from portfolio.manager import PortfolioManager
    for attr, name in (
        ("_PEAK_PRICES_CSV", "peak_prices.csv"),
        ("_BUY_HISTORY_CSV", "buy_history.csv"),
        ("_SELL_HISTORY_CSV", "sell_history.csv"),
    ):
        monkeypatch.setattr(PortfolioManager, attr, str(state / name), raising=False)

    monkeypatch.setattr("core.run_lock._LOCK_FILE", str(state / "live_run.lock"))

    # Regime: no label cached from another test, no write to data/regime_last.json.
    try:
        _det = importlib.import_module("strategy.regimes.detector")
        _det.reset_regime_cache()
        monkeypatch.setattr(_det, "_regime_state_file", lambda: str(state / "regime_last.json"))
    except Exception:
        pass

    for mod_name, attr, value in (
        ("portfolio.progress_tracker", "_LAST_PROGRESS_CSV", str(state / "last_progress.csv")),
        ("portfolio.unpriced", "_STORE", str(state / "unpriced_positions.json")),
        ("portfolio.thesis_confirm_tracker", "_WEAK_STREAK_CSV", str(state / "weak_streak.csv")),
        # These modules resolve their files through a path FUNCTION (they import
        # DATA_DIR lazily, so there is no module attribute to repoint). The earlier
        # version of this fixture patched a `DATA_DIR` attribute none of them has,
        # which silently shielded nothing.
        ("portfolio.buy_context", "_context_path", lambda: state / "buy_context.csv"),
        ("portfolio.buy_context", "_buy_history_path", lambda: state / "buy_history.csv"),
        ("portfolio.sleeve_tracker", "_data_dir", lambda: state),
    ):
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        if hasattr(mod, attr):
            monkeypatch.setattr(mod, attr, value)
    yield


@pytest.fixture(autouse=True)
def reset_config_singleton():
    """Ensure ConfigManager singleton doesn't leak between tests."""
    ConfigManager._reset()
    yield
    ConfigManager._reset()


@pytest.fixture
def base_config() -> dict:
    """Minimal valid config dict matching current production defaults."""
    return {
        "ignore_negative_pe": True,
        "ignore_negative_pb": False,
        "dividend_threshold": 0.03,
        "metric_threshold": 0.75,
        "selloff_threshold": 30,
        "weekly_investment": 400,
        "index_pct": 0.70,
        "auto_approve": True,
        "use_sentiment_analysis": True,
        "confidence_threshold": 65,
        "sell_sentiment_override_confidence": 85,
        "max_iterations": 10,
        "etfs": ["SPY", "VOO", "VTI", "QQQ", "SCHD"],
        "score_weights": {"value": 0.25, "quality": 0.40, "income": 0.25, "momentum": 0.10},
        "valuation_guardrails": {"max_pe_component": 5.0, "max_pb_component": 5.0, "min_pe_ratio": 1.0, "min_pb_ratio": 0.1},
        "risk": {
            "max_single_position_pct": 0.05,
            "max_sector_pct": 0.25,
            "max_order_pct_of_cash": 0.10,
            "min_order_amount": 5.0,
            "min_liquidity_volume": 500000,
            "max_buys_per_rebalance": 7,
            "max_sentiment_candidates": 20,
            "minimum_hold_days": 5,
            "allow_whole_share_fallback": False,
            "max_whole_share_buys_per_run": 2,
            "max_whole_share_allocation_multiplier": 1.25,
            "min_index_pct": 0.60,
        },
        "sell_rules": {
            "stop_loss_pct": -0.20,
            "trailing_stop_pct": -0.08,
            "take_profit_pct": 0.60,
            "take_profit_value_floor_multiplier": 1.20,
            "sell_weak_value_below": 0.45,
            "sell_yield_trap": True,
            "sell_low_quality_below": -0.25,
            "min_days_held_before_value_exit": 21,
            "minimum_days_before_take_profit": 10,
        },
        "harvest": {
            "enabled": True,
            "profit_harvest_pct": 0.40,
            "harvest_to_etfs_pct": 0.80,
            "recycle_to_stocks_pct": 0.20,
            "harvest_only_if_value_metric_below_multiplier": 1.20,
            "min_harvest_amount": 25.0,
            "max_harvest_pct_of_portfolio": 0.02,
            "harvest_etfs": ["SPY", "VTI"],
        },
        "regime": {
            "spy_ma_period": 200,
            "vix_defensive_threshold": 30.0,
            "vix_neutral_threshold": 20.0,
            "defensive": {"index_pct_override": 0.85, "max_buys_override": 3, "stop_loss_tighten": 0.05},
            "neutral": {"index_pct_override": None, "max_buys_override": None},
        },
        "backtest": {
            "turnover_penalty_enabled": True,
            "turnover_penalty_trade_count": 50,
            "turnover_penalty_weight": 0.35,
            "starting_capital": 5000.0,
            "weekly_contribution": 400.0,
            "slippage_bps": 10.0,
            "train_pct": 0.70,
        },
        "tuning": {
            "frozen_parameters": [
                "score_weights.value",
                "score_weights.income",
                "metric_threshold",
            ],
            "parameter_bounds": {
                "score_weights.quality": {"min": 0.35, "max": 0.60},
                "score_weights.momentum": {"min": 0.20, "max": 0.40},
                "index_pct": {"min": 0.60, "max": 0.85},
            },
        },
        "reliability": {"enabled": False, "min_reliability_score": 0.70},
    }


@pytest.fixture
def cfg(base_config) -> ConfigManager:
    return ConfigManager.from_dict(base_config)


@pytest.fixture(autouse=True)
def isolate_data_writers(tmp_path, monkeypatch):
    """Redirect EVERY production data/ writer to a per-test temp dir.

    Regression guards (2026-06-11): tests exercising buy_cycle wrote fake
    tickers into the REAL outcome_journal.csv (priced via yfinance every live
    run), and every suite run dropped synthetic PaperBroker holdings_*.csv
    files into data/ — the Portfolio Intelligence UI reads the NEWEST holdings
    file and showed an $846 fixture portfolio. No test may ever write into
    the production data directory.
    """
    monkeypatch.setenv("DAILY_INVESTOR_REPORT_DIR", str(tmp_path / "run_reports"))

    import data.cache as dc
    import execution.order_registry as oreg
    import portfolio.manager as pmgr
    import portfolio.manual_actions as ma
    import portfolio.outcome_tracker as ot
    import portfolio.position_journal as pj
    import portfolio.thesis_confirm_tracker as tct

    # The canonical CSV cache (holdings, agg_data, news, …).
    monkeypatch.setattr(dc, "DATA_DIRECTORY", str(tmp_path))
    # Manager trade-history ledgers (class attributes bound at import).
    monkeypatch.setattr(pmgr.PortfolioManager, "_BUY_HISTORY_CSV", str(tmp_path / "buy_history.csv"))
    monkeypatch.setattr(pmgr.PortfolioManager, "_SELL_HISTORY_CSV", str(tmp_path / "sell_history.csv"))
    # Decision-outcome ledgers.
    monkeypatch.setattr(ot, "_journal_path", lambda: tmp_path / "outcome_journal.csv")
    monkeypatch.setattr(ot, "_outcomes_path", lambda: tmp_path / "decision_outcomes.parquet")
    # Position-event journal + thesis weak-streak store.
    monkeypatch.setattr(pj, "_journal_path", lambda: tmp_path / "position_journal.csv")
    monkeypatch.setattr(tct, "_WEAK_STREAK_CSV", str(tmp_path / "weak_streak.csv"))
    # Bot-order registry (written inline with every broker order placement) +
    # manual-action ledger + run-report bootstrap source.
    monkeypatch.setattr(oreg, "_data_dir", lambda: tmp_path)
    monkeypatch.setattr(ma, "_data_dir", lambda: tmp_path)
    monkeypatch.setattr(ma, "_run_reports_dir", lambda: tmp_path / "run_reports")


@pytest.fixture
def recorded_domain(monkeypatch):
    """The fields the recorded V4/V5 campaigns could search, before D25, D26 and D27 froze some.

    `max_candidates` was the only whole-number one: the tests of typed mutation and of ranges
    keep running on the recorded domain."""
    import tuning.constants as tc

    monkeypatch.setattr(
        tc, "_NON_PROMOTABLE_SLOTS",
        tc._NON_PROMOTABLE_SLOTS - {tc._MAX_CANDIDATES_SLOT, tc._TOP_PERCENTILE_SLOT})
    monkeypatch.setattr(tc, "_ONE_SIDED_SETTINGS", ())
