"""Earnings freshness semantics against the REAL broker payload shape.

robin_stocks nests the report date under "report" ({"report": {"date": ...}});
there is no top-level "date". Before the 2026-12-29 fix every stored quarter was
normalized to date=None, which silently disabled the event-window TTL, the
quarter merge, and recency sorting — and an empty broker response overwrote the
stored history outright.
"""

import pathlib

import pytest

import data.freshness as freshness


@pytest.fixture
def session(monkeypatch, tmp_path):
    monkeypatch.setattr(freshness, "ROOT", pathlib.Path(tmp_path))
    monkeypatch.delenv("FORCE_REFRESH", raising=False)
    return freshness.RefreshSession()


def _broker_row(date, estimate, actual):
    """Shape as rb.get_earnings returns it: date nested under 'report'."""
    return {
        "symbol": "XYZ",
        "year": 2026,
        "report": {"date": date, "timing": "am", "verified": True},
        "eps": {"estimate": estimate, "actual": actual},
    }


def test_normalization_extracts_nested_report_date(session):
    rows = [_broker_row("2026-10-30", "1.00", "1.10"), _broker_row("2026-07-30", "0.90", "0.95")]
    value = session.one("earnings", "XYZ", lambda: rows)
    assert [r["date"] for r in value] == ["2026-10-30", "2026-07-30"]
    assert value[0]["eps"] == {"estimate": "1.00", "actual": "1.10"}


def test_merge_keeps_published_eps_and_sorts_most_recent_first(session):
    session.records["earnings", "XYZ"] = (
        0.0,
        [{"date": "2026-07-30", "eps": {"estimate": "0.90", "actual": "0.95"}}],
    )
    # Later response: blank actual for the already-published quarter + a new one,
    # arriving in ascending order (as the broker sends it).
    rows = [_broker_row("2026-07-30", "0.90", None), _broker_row("2026-10-30", "1.00", "1.10")]
    value = session.one("earnings", "XYZ", lambda: rows)
    assert [r["date"] for r in value] == ["2026-10-30", "2026-07-30"]
    assert value[1]["eps"]["actual"] == "0.95"  # published EPS survives the blank


def test_empty_response_does_not_erase_stored_quarters(session):
    stored = [{"date": "2026-07-30", "eps": {"estimate": "0.90", "actual": "0.95"}}]
    session.records["earnings", "XYZ"] = (0.0, stored)
    value = session.one("earnings", "XYZ", lambda: [])
    assert value == stored
    # Not re-stamped: nothing queued for persistence, so the next run retries.
    assert ("earnings", "XYZ") not in session.pending
    # But served for the rest of this session without refetching.
    assert session.shared["earnings", "XYZ"] == stored


def test_empty_response_with_no_history_stores_empty(session):
    value = session.one("earnings", "NEWCO", lambda: [])
    assert value == []


def test_event_window_fires_on_normalized_dates(session):
    import datetime as dt

    today = dt.datetime.fromtimestamp(freshness.now(), freshness.ET).date().isoformat()
    rows = [_broker_row(today, "1.00", None)]
    value = session.one("earnings", "XYZ", lambda: rows)
    assert freshness.event_window(value)
    stamp = freshness.now()
    # TTL shortens to 1h around the report date (vs the 24h default).
    assert session.valid_until("earnings", "XYZ", stamp, value) - stamp == 3600
