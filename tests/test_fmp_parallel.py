"""Offline checks of automatic FMP scheduling, dispatch and reporting."""

import datetime as dt
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from data import fmp_client as client
from data import fmp_refresh as auto


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    for attr, name in [
        ("_META_DIR", "meta"),
        ("_PRICE_DIR", "prices"),
        ("_STMT_DIR", "statements"),
        ("_QUOTA_PATH", "meta/_quota.json"),
    ]:
        monkeypatch.setattr(client, attr, str(tmp_path / name))
    monkeypatch.setattr(client, "_THROTTLE_S", 0)
    monkeypatch.setattr(client, "_DAILY_CAP", 0)
    monkeypatch.setattr(client.requests, "get", lambda *a, **kw: pytest.fail("unexpected network"))
    monkeypatch.setenv("FMP_KEY", "offline")
    monkeypatch.setenv("FMP_AUTO_REFRESH", "1")
    monkeypatch.setenv("FMP_AUTO_WORKERS", "3")
    monkeypatch.setenv("FMP_AUTO_MAX_CALLS", "8")
    monkeypatch.setenv("FMP_AUTO_MAX_SECONDS", "10")
    monkeypatch.delenv("DAILY_INVESTOR_SERIAL", raising=False)
    client._ensure_dirs()
    return tmp_path


def test_mix_prioritizes_held_and_existing_stale_data(store):
    today = dt.date.today()
    old = (today - dt.timedelta(days=200)).isoformat()
    for kind in auto.STATEMENT_KINDS:
        path = store / "statements" / kind / "Z.json"
        path.parent.mkdir(parents=True)
        path.write_text("[]")
        (store / "meta" / f"{kind}_Z.json").write_text(json.dumps({"status": "ok", "fetched": old}))
    symbols = ["A", "B", "C", "Z", "H"]
    due = auto.plan(symbols, today, set(symbols), {"H"})
    assert len(set(due)) == len(due) == 25
    assert {s for s, k in due[:5]} == {"H"}
    assert {k for s, k in due[5:10]} == set(auto.TTL)
    assert [s for s, k in due[5:10] if k in auto.STATEMENT_KINDS] == ["Z"] * 3


@pytest.mark.parametrize("serial", [False, True])
def test_workers_overlap_and_drain_before_return(monkeypatch, serial):
    if serial:
        monkeypatch.setenv("DAILY_INVESTOR_SERIAL", "1")
    calls = []
    active = peak = 0
    lock = threading.Lock()
    ready = threading.Event()

    def update(symbol, kind, today):
        nonlocal active, peak
        with lock:
            calls.append((symbol, kind))
            active += 1
            peak = max(peak, active)
            if active == 3:
                ready.set()
            wait = not serial and 1 < len(calls) <= 4
        if wait:
            ready.wait(0.3)
        with lock:
            active -= 1
        return True

    monkeypatch.setattr(auto, "update_one", update)
    result = auto.refresh(["A", "B", "C"], dt.date.today(), set(), set())
    assert "8 updated" in result and "4 deferred" in result
    assert len(set(calls)) == 8 and active == 0
    assert peak == (1 if serial else 3)


def test_client_reserves_before_http_and_spaces_starts(monkeypatch):
    monkeypatch.setattr(client, "_DAILY_CAP", 3)
    monkeypatch.setattr(client, "_THROTTLE_S", 0.025)
    starts = []

    def get(url, timeout):
        starts.append(time.monotonic())
        time.sleep(0.04)
        return SimpleNamespace(status_code=200, json=lambda: [])

    monkeypatch.setattr(client.requests, "get", get)

    def call(_):
        try:
            return client._get("offline")[0]
        except client.FMPQuotaExceeded:
            return None

    with ThreadPoolExecutor(6) as pool:
        assert list(pool.map(call, range(6))).count(200) == 3
    assert len(starts) == client._load_quota()["count"] == 3
    assert starts[-1] - starts[0] >= 0.04


def test_retries_cannot_bypass_batch_limit(monkeypatch):
    calls = []

    def get(url, timeout):
        calls.append(1)
        raise client.requests.Timeout("secret")

    monkeypatch.setenv("FMP_AUTO_MAX_CALLS", "1")
    monkeypatch.setattr(client.requests, "get", get)
    monkeypatch.setattr(client.time, "sleep", lambda n: None)
    result = auto.refresh(["A"], dt.date.today(), set(), set())
    assert len(calls) == client._load_quota()["count"] == 1
    assert "4 deferred" in result and "secret" not in result


def test_old_filing_is_visible_and_rechecked_early(monkeypatch):
    from cli.run_dashboard import RunState
    from reporting.run_review import health_lines

    today = dt.date.fromisoformat(client._today())
    item = ("A", "income-statement")
    state = RunState()
    row = {"date": "2020-03-31", "filingDate": "2020-05-01", "netIncome": 12}
    monkeypatch.setattr(client, "_get", lambda url: (200, [row]))
    with monkeypatch.context() as m, auto.progress.reporting_to(state):
        m.setattr(auto, "plan", lambda *a, **kw: [item])
        auto.maintain(["A"], today, set(), set(), threading.Event())
    lines = list(health_lines(state.snapshot()))
    assert any(
        "1 old filing" in line and "0 updated" in line and "DEGRADED" in line for line in lines
    )
    assert state.book.health["FMP income-statement"]["status"] == "degraded"
    assert item not in auto.plan(["A"], today + dt.timedelta(days=6), set(), set())
    assert item in auto.plan(["A"], today + dt.timedelta(days=7), set(), set())
    row["filingDate"] = (today - dt.timedelta(days=1)).isoformat()
    assert auto.update_one(*item, today) is True
    assert item not in auto.plan(["A"], today + dt.timedelta(days=7), set(), set())


@pytest.mark.parametrize("stop", ["cancel", "throttled", "deadline"])
def test_no_requests_queued_past_stop(monkeypatch, stop):
    cancel = threading.Event()
    calls = []
    monkeypatch.setattr(client, "_THROTTLE_S", 0.05 if stop != "deadline" else 15)

    def get(url, timeout):
        calls.append(1)
        code = 200
        if len(calls) == 2:
            if stop == "cancel":
                cancel.set()
            elif stop == "throttled":
                code = 429
        return SimpleNamespace(status_code=code, json=lambda: [])

    monkeypatch.setattr(client.requests, "get", get)
    result = auto.refresh(["A", "B", "C"], dt.date.today(), set(), set(), cancel)
    assert len(calls) == (1 if stop == "deadline" else 2)
    assert ("429" if stop == "throttled" else "time limit or cancellation") in result
    assert "deferred" in result


def test_incomplete_prior_period_does_not_block_current_or_erase_history(store, monkeypatch):
    path = store / "statements" / "cash-flow-statement" / "A.json"
    path.parent.mkdir(parents=True)
    old = {"date": "2025-12-31", "filingDate": "2026-02-01", "operatingCashFlow": 11}
    current = {"date": "2026-03-31", "filingDate": "2026-05-01", "operatingCashFlow": 22}
    path.write_text(json.dumps([old]))
    rows = [dict(old, filingDate=None), current]
    monkeypatch.setattr(client, "_get", lambda url: (200, rows))
    assert auto.update_one("A", "cash-flow-statement", dt.date(2026, 5, 2)) is True
    assert json.loads(path.read_text()) == [current, old]
    rows[:] = [old, dict(current, operatingCashFlow=None)]
    with pytest.raises(ValueError):
        auto.update_one("A", "cash-flow-statement", dt.date(2026, 5, 2))
    assert json.loads(path.read_text()) == [current, old]


def test_default_fetch_drains_more_than_one_old_batch(monkeypatch):
    monkeypatch.delenv("FMP_AUTO_MAX_CALLS")
    monkeypatch.delenv("FMP_AUTO_MAX_SECONDS")
    tasks = [(str(i), "prices") for i in range(2401)]
    monkeypatch.setattr(auto, "plan", lambda *a, **kw: tasks)
    seen = set()

    def update(symbol, kind, today):
        # No request budget, even after the previous 25-minute cutoff.
        window = client._window.get()
        window.check(delay=1600)
        seen.add((symbol, kind))
        return True

    monkeypatch.setattr(auto, "update_one", update)
    assert auto.refresh([], dt.date.today(), set(), set()) == "2,401 updated"
    assert seen == set(tasks)


def test_catch_up_dry_run_and_provider_stop(monkeypatch, capsys):
    import pandas as pd

    from cli.main import _cmd_fmp
    from data import cache, market

    frame = pd.DataFrame({"symbol": ["NA", "ABC", "ABC"], "dividend_yield": [1, 0, 0]})
    monkeypatch.setattr(cache, "read_data_as_pd", lambda name: frame)
    monkeypatch.setattr(market, "_cached_held_symbols", lambda: {"NA"})
    monkeypatch.setenv("DAILY_INVESTOR_TUI", "0")
    monkeypatch.delenv("FMP_AUTO_MAX_CALLS")
    monkeypatch.delenv("FMP_AUTO_MAX_SECONDS")
    _cmd_fmp(["catch-up", "--dry-run"])
    assert "9 due" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        _cmd_fmp(["catch-up", "--dryrun"])
    calls = []

    def throttled(url, timeout):
        calls.append(1)
        return SimpleNamespace(status_code=429, json=lambda: {})

    monkeypatch.setattr(client.requests, "get", throttled)
    with pytest.raises(SystemExit) as stopped:
        _cmd_fmp(["catch-up"])
    assert stopped.value.code == 1 and len(calls) == 1
    assert "HTTP 429" in capsys.readouterr().out
    assert client._read_meta("NA") is None


def test_provider_limit_in_success_body_does_not_poison_symbol(monkeypatch):
    monkeypatch.setattr(client, "_get", lambda url: (200, {"Error Message": "Limit Reach"}))
    summary = auto.refresh(["A", "B"], dt.date.today(), set(), set())
    assert "provider error" in summary and "8 deferred" in summary
    assert client._read_meta("A") is None
