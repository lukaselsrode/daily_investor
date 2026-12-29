"""Only synthetic, isolated run JSON and adjusted cache fixtures."""

import json
import sys
from datetime import datetime, timezone

import pandas as pd
import pytest

from cli.main import main
from reporting.sentiment_shadow import report

# Pass is Friday Jan 3 ET. Day 30 is Sunday Feb 2; use the Monday close.
DATES = ["2025-01-03", "2025-01-06", "2025-01-10", "2025-01-13", "2025-02-03", "2025-04-03"]
NOW = datetime(2025, 4, 4, tzinfo=timezone.utc)
ALT = dict(rank=1, symbol="ALT", gate="declined", stage="rejected", shadow_check="pass")
ALT.update(risk_check_passed=None, final_allocation=0, alternative_rank=None)
PICK = dict(rank=2, symbol="PICK", gate="passed", stage="selected", risk_check_passed=True)
PICK.update(final_allocation=20, alternative_rank=1)


def shadow(**updates):
    item = dict(pass_no=1, started="2025-01-04T01:00:00Z", model="m", prompt_version="v1")
    item.update(config_hash="abc", threshold=65, status="complete", rows=[ALT, PICK])
    return item | updates


def save(root, *passes, name="r", **updates):
    run = dict(id=name, command="run", mode="safe", started="2025-01-02T18:00:00Z")
    run.update(outcome="NO ELIGIBLE TRADES", sentiment={"shadow_passes": passes})
    (root / f"{name}.json").write_text(json.dumps(run | updates))


def prices(root, symbol, values):
    frame = pd.DataFrame({"close": values}, index=pd.Index(DATES, name="date"))
    frame.iloc[::-1].to_parquet(root / "prices" / f"{symbol}.parquet")


@pytest.fixture
def local(tmp_path, monkeypatch):
    monkeypatch.setenv("DAILY_INVESTOR_REPORT_DIR", str(tmp_path))
    monkeypatch.setenv("FMP_CACHE_DIR", str(tmp_path))
    (tmp_path / "prices").mkdir()
    prices(tmp_path, "SPY", 500)
    prices(tmp_path, "ALT", [10, 100, 120, 400, 90, 105])
    prices(tmp_path, "PICK", [90, 200, 210, 200, 210, 200])
    return tmp_path


def test_calendar_et_same_dates_sign_and_partial_session(local):
    save(local, shadow())
    before_close = report(datetime(2025, 1, 10, 20, 59, tzinfo=timezone.utc))
    assert "7d matched=0" in before_close and "immature=1" in before_close
    assert "No mature" in before_close
    out = report(NOW)
    assert "7d matched=1 dates=1" in out and "+15.00 pp" in out
    assert "30d matched=1" in out and "-15.00 pp" in out
    assert "90d matched=1" in out and "+5.00 pp" in out
    assert "alternative minus selected" in out and "not verified fills" in out


def test_no_price_rematch_or_tie(local):
    save(local, shadow())
    prices(local, "ALT", [10, 100, None, 400, 90, 0])
    out = report(NOW)
    assert out.count("missing_price=1") == 2 and "30d matched=1" in out
    assert "+0.00 pp" not in out
    (local / "prices" / "SPY.parquet").write_bytes(b"corrupt")
    out = report(NOW)
    assert "No mature" in out and "missing_spy=1" in out


@pytest.mark.parametrize(
    "change",
    [
        {"alternative_rank": None},
        {"alternative_rank": True},
        {"alternative_rank": 3},
        {"risk_check_passed": 1},
        {"stage": "candidate"},
        {"gate": "unavailable"},
        {"final_allocation": 0},
        {"final_allocation": float("inf")},
    ],
)
def test_only_frozen_slots(local, change):
    save(local, shadow(rows=[ALT, PICK | change, ALT | {"rank": 3}]))
    out = report(NOW)
    assert "pairs=0" in out and "No mature" in out


def test_coverage_not_reconstructed_across_passes(local):
    save(
        local,
        shadow(rows=[ALT]),
        shadow(pass_no=2, rows=[PICK]),
        shadow(pass_no=3, rows=[ALT | {"shadow_check": "fail"}, PICK]),
        shadow(pass_no=4, rows=[ALT | {"gate": "passed"}, PICK]),
        shadow(pass_no=5, rows=[PICK, ALT]),
        shadow(pass_no=6, status="partial"),
        shadow(pass_no=7, rows=[ALT | {"gate": "missing"}, PICK | {"gate": "not_requested"}]),
    )
    save(local, shadow(), name="other", command="fetch-data")
    out = report(NOW)
    for text in ("pairs=0", "incomplete=1", "missing=1", "not_requested=1", "unpaired=4"):
        assert text in out


def test_separate_versions_modes_and_same_day_repeats(local):
    save(
        local,
        shadow(),
        shadow(pass_no=2),
        shadow(pass_no=3, model="old"),
        shadow(pass_no=4, prompt_version="v0"),
        shadow(pass_no=5, config_hash="xyz"),
    )
    save(local, shadow(), name="auto", mode="automated")
    save(local, shadow(), name="copy", id="r")
    out = report(NOW)
    assert out.count("model=") == 5
    assert "passes=2 dates=1 repeats=1" in out
    assert "7d matched=2 dates=1" in out and out.count("7d matched=1") == 4
    assert "duplicate=1" in out


def test_repeat_passes_do_not_overweight_a_date(local):
    # Saturday's target rolls to Monday; reversed legs make the spread -300 pp.
    reverse = [ALT | {"symbol": "PICK"}, PICK | {"symbol": "ALT"}]
    second = shadow(pass_no=3, started="2025-01-04T18:00:00Z", rows=reverse)
    save(local, shadow(), shadow(pass_no=2), second)
    out = report(NOW)
    assert "7d matched=3 dates=2" in out and "-142.50 pp" in out


def test_bad_inputs_and_paths(local):
    (local / "bad.json").write_text("{")
    (local / "linked.json").symlink_to(local / "r.json")
    (local / "prices" / "LINK.parquet").symlink_to(local / "prices" / "ALT.parquet")
    (local / "ESCAPE.parquet").write_bytes((local / "prices" / "ALT.parquet").read_bytes())
    save(
        local,
        None,
        shadow(started="bad"),
        shadow(model=[]),
        shadow(rows=[None]),
        shadow(pass_no=2, rows=[ALT | {"symbol": "../ESCAPE"}, PICK]),
        shadow(pass_no=3, rows=[ALT | {"symbol": "LINK"}, PICK]),
        shadow(pass_no=4, started="9999-12-31T12:00:00Z"),
    )
    out = report(NOW)
    assert "No mature" in out and "missing_price=1" in out and "invalid" in out
    assert "duplicate=0" in out


def test_cli_empty_no_bootstrap_or_writes(tmp_path, monkeypatch, capsys):
    tmp_path = tmp_path / "offline"
    tmp_path.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DAILY_INVESTOR_REPORT_DIR", str(tmp_path / "absent"))
    monkeypatch.setenv("FMP_CACHE_DIR", str(tmp_path / "empty"))
    monkeypatch.setattr(sys.modules["cli.main"], "configure_logging", lambda: pytest.fail("log"))
    monkeypatch.setattr("dotenv.load_dotenv", lambda: pytest.fail("loaded credentials"))
    main(["sentiment-shadow"])
    assert "No mature" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())
