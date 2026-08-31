"""E0-15MIN entry family — mechanism tests (2026-08-21 early-entry study).

Every test monkeypatches the family/window constants it exercises (test philosophy: mechanism
tests pin behavior, posture tests pin live YAML). The signal RULE itself (3-bar range,
bar-close confirmation, SPY ref, −0.60 raced stop) is frozen spec — these tests are the drift
alarm for it.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import data.odte_candidate_watch as cw
import data.odte_entry_gate as gate
from data.odte_journal import e0_stop_rule_status
from execution.odte_tape import e0_signals

UTC = timezone.utc
# Monday 2026-08-24: bars begin 13:30Z == 09:30 ET.
OPEN = datetime(2026, 8, 24, 13, 30, tzinfo=UTC)


def _bar(i: int, close: float, hi: float | None = None, lo: float | None = None,
         volume: float = 1000.0, interpolated: bool = False) -> dict:
    b = {"ts": OPEN + timedelta(minutes=5 * i), "open": close, "close": close,
         "high": hi if hi is not None else close + 0.05,
         "low": lo if lo is not None else close - 0.05,
         "volume": volume, "session": "reg"}
    if interpolated:
        b["interpolated"] = True
    return b


def _flat_bars(px: float, n: int) -> list[dict]:
    return [_bar(i, px) for i in range(n)]


class TestE0Signals:
    def test_first_break_fires_with_spy_ref(self):
        # QQQ breaks above its 3-bar range on bar 3; SPY/IWM stay inside their ranges.
        bars = {
            "SPY": _flat_bars(645.0, 4),
            "QQQ": [_bar(0, 570.0), _bar(1, 570.1), _bar(2, 569.9), _bar(3, 571.5)],
            "IWM": _flat_bars(230.0, 4),
        }
        now = OPEN + timedelta(minutes=21)          # bar 3 (13:45-13:50Z) completed at :50
        fires = e0_signals(bars, now)
        assert set(fires) == {"bullish"}
        fire = fires["bullish"]
        assert fire["symbol"] == "QQQ"
        assert fire["ref"] == 645.0                  # SPY's close of the signal bar, not QQQ's
        assert fire["fired_at"] == (OPEN + timedelta(minutes=20)).isoformat(timespec="seconds")

    def test_bar_close_discipline_excludes_in_progress_bar(self):
        # The breaking bar exists but its 5-minute window has NOT closed: no fire yet.
        bars = {
            "SPY": _flat_bars(645.0, 4),
            "QQQ": [_bar(0, 570.0), _bar(1, 570.1), _bar(2, 569.9), _bar(3, 571.5)],
            "IWM": _flat_bars(230.0, 4),
        }
        now = OPEN + timedelta(minutes=17)          # bar 3 began 13:45Z, closes 13:50Z
        assert e0_signals(bars, now) == {}

    def test_intrabar_poke_through_range_never_fires(self):
        # Bar 3's LOW pokes under the 3-bar range but the CLOSE is back inside: the study
        # confirmed on closes, so a wick through the level is not a signal.
        bars = {
            "SPY": _flat_bars(645.0, 4),
            "QQQ": [_bar(0, 570.0, hi=570.2, lo=570.0), _bar(1, 570.1), _bar(2, 570.1),
                    _bar(3, 570.1, hi=570.15, lo=569.4)],
            "IWM": _flat_bars(230.0, 4),
        }
        now = OPEN + timedelta(minutes=25)
        assert e0_signals(bars, now) == {}

    def test_one_fire_per_direction_keeps_first(self):
        bars = {
            "SPY": [_bar(0, 645.0), _bar(1, 645.0), _bar(2, 645.0), _bar(3, 646.0),
                    _bar(4, 647.0)],
            "QQQ": _flat_bars(570.0, 5),
            "IWM": _flat_bars(230.0, 5),
        }
        now = OPEN + timedelta(minutes=30)
        fires = e0_signals(bars, now)
        assert fires["bullish"]["bar_ts"] == (OPEN + timedelta(minutes=15)).isoformat(
            timespec="seconds")                     # bar 3, not the later bar 4

    def test_interpolated_bars_never_fire(self):
        bars = {
            "SPY": _flat_bars(645.0, 4),
            "QQQ": [_bar(0, 570.0), _bar(1, 570.0), _bar(2, 570.0),
                    _bar(3, 571.5, interpolated=True)],
            "IWM": _flat_bars(230.0, 4),
        }
        now = OPEN + timedelta(minutes=25)
        assert e0_signals(bars, now) == {}

    def test_short_tape_reads_neutral(self):
        bars = {"SPY": _flat_bars(645.0, 3), "QQQ": _flat_bars(570.0, 3),
                "IWM": _flat_bars(230.0, 3)}
        assert e0_signals(bars, OPEN + timedelta(minutes=20)) == {}


REFS = {"SPY": 645.30, "QQQ": 570.10, "IWM": 230.00}


def _e0_market(fired_minutes_ago: float, now: datetime, ref: float = 645.30,
               direction: str = "bullish") -> dict:
    fired = now - timedelta(minutes=fired_minutes_ago)
    return {
        "minutes_to_close": 300.0,
        "e0": {direction: {"symbol": "QQQ", "direction": direction,
                           "bar_ts": (fired - timedelta(minutes=5)).isoformat(timespec="seconds"),
                           "fired_at": fired.isoformat(timespec="seconds"),
                           "ref": ref, "refs": dict(REFS)}},
    }


class TestE0CandidateWatch:
    NOW = datetime(2026, 8, 24, 15, 0, tzinfo=UTC)       # 11:00 ET — clear of both day fences

    def _patch(self, monkeypatch, window: float = 10.0):
        monkeypatch.setattr(cw, "ENTRY_FAMILY", "e0_15min")
        monkeypatch.setattr(cw, "E0_CONFIRM_WINDOW_MINUTES", window)

    def test_fresh_fire_confirms_affordable_vehicle_with_translated_stop(self, monkeypatch):
        self._patch(monkeypatch)
        market = _e0_market(2.0, self.NOW)
        out = cw.evaluate_candidate_watch(None, market=market, now=self.NOW)
        assert out["decision"] == cw.CONFIRM_ENTRY
        cand = out["candidate"]
        # 2026-08-26 affordability autopsy: the vehicle is the first affordable index, not SPY —
        # three fresh SPY-pinned confirms in a row died in convert's budget_check.
        assert cand["ticker"] == "IWM"
        assert cand["tier"] == "b_plus"                   # narrow rail, never a_plus
        assert out["checks"]["entry_family"] == "e0_15min"
        assert out["checks"]["e0_symbol"] == "QQQ"
        inv = cand["invalidation"]
        # Raced SPY geometry, percentage-translated into IWM's frame.
        expected = round(230.00 * (1.0 - cw.E0_ADVERSE_PTS / 645.30), 4)
        assert inv["underlying_stop"] == expected
        assert inv["iwm_stop"] == expected

    def test_aged_fire_keeps_watching(self, monkeypatch):
        self._patch(monkeypatch)
        market = _e0_market(11.0, self.NOW)               # outside the 10-minute window
        out = cw.evaluate_candidate_watch(None, market=market, now=self.NOW)
        assert out["decision"] != cw.CONFIRM_ENTRY
        # An aged fire mints no candidate at all — it could never confirm.
        assert out["candidate"].get("ticker") is None

    def test_bearish_fire_confirms_with_stop_above_ref(self, monkeypatch):
        self._patch(monkeypatch)
        market = _e0_market(2.0, self.NOW, direction="bearish")
        out = cw.evaluate_candidate_watch(None, market=market, now=self.NOW)
        assert out["decision"] == cw.CONFIRM_ENTRY
        assert out["candidate"]["direction"] == "bearish"
        inv = out["candidate"]["invalidation"]
        assert inv["underlying_stop"] == round(230.00 * (1.0 + cw.E0_ADVERSE_PTS / 645.30), 4)

    def test_avoid_day_does_not_veto_e0(self, monkeypatch):
        # The study corpus had no day filter — its measured edge already includes AVOID days.
        self._patch(monkeypatch)
        market = _e0_market(2.0, self.NOW)
        out = cw.evaluate_candidate_watch(None, market=market,
                                          day_score={"verdict": "AVOID"}, now=self.NOW)
        assert out["decision"] == cw.CONFIRM_ENTRY
        assert out["checks"]["day_verdict"] == "AVOID"    # still journaled honestly

    def test_alignment_family_ignores_e0_fires(self, monkeypatch):
        monkeypatch.setattr(cw, "ENTRY_FAMILY", "alignment")
        market = _e0_market(2.0, self.NOW)
        out = cw.evaluate_candidate_watch(None, market=market, now=self.NOW)
        assert out["decision"] != cw.CONFIRM_ENTRY
        assert "entry_family" not in out["checks"]


class TestE0VehicleStop:
    def test_spy_vehicle_reduces_to_flat_points(self):
        from data.odte_e0 import E0_ADVERSE_PTS, e0_vehicle_stop
        fire = {"direction": "bullish", "ref": 645.30, "refs": dict(REFS)}
        assert e0_vehicle_stop(fire, "SPY") == round(645.30 - E0_ADVERSE_PTS, 4)

    def test_iwm_vehicle_preserves_percentage(self):
        from data.odte_e0 import E0_ADVERSE_PTS, e0_vehicle_stop
        fire = {"direction": "bearish", "ref": 645.30, "refs": dict(REFS)}
        stop = e0_vehicle_stop(fire, "IWM")
        assert stop == round(230.00 * (1.0 + E0_ADVERSE_PTS / 645.30), 4)
        # Same percentage adverse move in both frames (tolerance = the 4-dp rounding of stop).
        assert abs((stop / 230.00 - 1.0) - (E0_ADVERSE_PTS / 645.30)) < 1e-6

    def test_missing_vehicle_ref_returns_none(self):
        from data.odte_e0 import e0_vehicle_stop
        fire = {"direction": "bullish", "ref": 645.30, "refs": {"SPY": 645.30}}
        assert e0_vehicle_stop(fire, "IWM") is None
        # SPY itself still works off the flat ref when refs are absent entirely.
        assert e0_vehicle_stop({"direction": "bullish", "ref": 645.30}, "SPY") is not None


def _closed(ts: str, pnl: float, trade_id: str) -> dict:
    return {"event_type": "order_closed", "ts": ts, "trade_id": trade_id,
            "realized_pnl": pnl}


class TestE0StopRule:
    def test_exhausted_after_bullets_net_red(self):
        events = [_closed(f"2026-08-2{4 + i}T15:00:00+00:00", -10.0, f"t{i}") for i in range(4)]
        s = e0_stop_rule_status(events, "2026-08-24", 4)
        assert s["closed"] == 4 and s["net_pnl"] == -40.0 and s["exhausted"] is True

    def test_net_positive_record_keeps_trading(self):
        events = ([_closed(f"2026-08-2{4 + i}T15:00:00+00:00", -10.0, f"t{i}") for i in range(3)]
                  + [_closed("2026-08-27T15:00:00+00:00", 50.0, "t3")])
        s = e0_stop_rule_status(events, "2026-08-24", 4)
        assert s["closed"] == 4 and s["exhausted"] is False

    def test_trades_before_armed_date_never_count(self):
        events = [_closed("2026-08-21T15:00:00+00:00", -50.0, "old"),
                  _closed("2026-08-24T15:00:00+00:00", -10.0, "t0")]
        s = e0_stop_rule_status(events, "2026-08-24", 4)
        assert s["closed"] == 1 and s["net_pnl"] == -10.0

    def test_same_trade_completion_spellings_collapse(self):
        events = [_closed("2026-08-24T15:00:00+00:00", -10.0, "t0"),
                  {"event_type": "postmortem", "ts": "2026-08-24T15:05:00+00:00",
                   "trade_id": "t0", "realized_pnl": -12.0}]
        s = e0_stop_rule_status(events, "2026-08-24", 4)
        assert s["closed"] == 1 and s["net_pnl"] == -12.0  # latest record wins

    def test_unarmed_rule_is_inert(self):
        s = e0_stop_rule_status([_closed("2026-08-24T15:00:00+00:00", -10.0, "t0")], "", 4)
        assert s["active"] is False and s["exhausted"] is False


class TestE0RegimeStatus:
    NOW = datetime(2026, 8, 27, 15, 0, tzinfo=UTC)

    def _report(self, results, dates=None):
        entries = []
        for i, r in enumerate(results):
            entries.append({"date": (dates[i] if dates else "2026-08-26"), "scalp": r})
        return {"entries": entries}

    def test_armed_at_five_of_ten(self):
        from data.odte_e0 import e0_regime_status
        rep = self._report(["favorable"] * 5 + ["adverse"] * 5)
        s = e0_regime_status(rep, 10, 0.50, now=self.NOW)
        assert s["armed"] is True and s["win_rate"] == 0.5

    def test_parked_at_four_of_ten(self):
        from data.odte_e0 import e0_regime_status
        rep = self._report(["favorable"] * 4 + ["adverse"] * 6)
        s = e0_regime_status(rep, 10, 0.50, now=self.NOW)
        assert s["armed"] is False and s["reason"] == "e0_regime_cold"

    def test_short_history_is_armed(self):
        from data.odte_e0 import e0_regime_status
        rep = self._report(["adverse"] * 9)            # 9 decided < trailing 10
        s = e0_regime_status(rep, 10, 0.50, now=self.NOW)
        assert s["armed"] is True and "history_short" in s["reason"]

    def test_neither_rows_carry_no_information(self):
        from data.odte_e0 import e0_regime_status
        rep = self._report(["neither"] * 20 + ["favorable"] * 5 + ["adverse"] * 4)
        s = e0_regime_status(rep, 10, 0.50, now=self.NOW)
        assert s["armed"] is True and "history_short" in s["reason"]

    def test_stale_report_parks(self):
        from data.odte_e0 import e0_regime_status
        rep = self._report(["favorable"] * 10, dates=["2026-08-15"] * 10)  # 12 days old
        s = e0_regime_status(rep, 10, 0.50, now=self.NOW)
        assert s["armed"] is False and s["reason"] == "forward_walk_report_stale"

    def test_missing_report_parks(self):
        from data.odte_e0 import e0_regime_status
        assert e0_regime_status(None, 10, 0.50, now=self.NOW)["armed"] is False

    def test_gate_off_is_armed(self):
        from data.odte_e0 import e0_regime_status
        assert e0_regime_status(None, 0, 0.50, now=self.NOW)["armed"] is True

    def test_kill_outranks_hot_trailing_streak(self):
        # 15 losses then 5 straight wins: trailing-10 reads 5-of-10 (would re-arm), but the
        # overall record is 5/20 = 25% < the pre-registered 45% KILL bar — family retired.
        from data.odte_e0 import e0_regime_status
        rep = self._report(["adverse"] * 15 + ["favorable"] * 5)
        s = e0_regime_status(rep, 10, 0.50, now=self.NOW)
        assert s["armed"] is False and s["reason"] == "e0_family_killed"
        assert s["decided"] == 20 and s["win_rate"] == 0.25

    def test_kill_needs_full_sample(self):
        # Same shape at n=19: KILL cannot fire early; trailing rules (5-of-10 -> armed).
        from data.odte_e0 import e0_regime_status
        rep = self._report(["adverse"] * 14 + ["favorable"] * 5)
        s = e0_regime_status(rep, 10, 0.50, now=self.NOW)
        assert s["armed"] is True

    def test_healthy_record_at_n20_stays_armed(self):
        from data.odte_e0 import e0_regime_status
        rep = self._report((["favorable", "adverse"] * 10)[:20] + ["favorable"] * 2)
        s = e0_regime_status(rep, 10, 0.50, now=self.NOW)   # overall 12/22 = 55%
        assert s["armed"] is True and s["reason"] == "regime_alive"

    def test_loader_reads_file_and_fails_closed(self, tmp_path):
        from data.odte_e0 import load_e0_regime_status
        p = tmp_path / "walk.json"
        p.write_text(json.dumps(self._report(["favorable"] * 10,
                                             dates=["2026-08-27"] * 10)))
        s = load_e0_regime_status(10, 0.50, now=self.NOW, report_path=str(p))
        assert s["armed"] is True and s["win_rate"] == 1.0
        missing = load_e0_regime_status(10, 0.50, now=self.NOW,
                                        report_path=str(tmp_path / "nope.json"))
        assert missing["armed"] is False


class TestE0GateFences:
    NOW = datetime(2026, 8, 28, 15, 0, tzinfo=UTC)

    def _patch(self, monkeypatch):
        monkeypatch.setattr(gate, "ENTRY_FAMILY", "e0_15min")
        monkeypatch.setattr(gate, "E0_STOP_RULE_ARMED_AT", "2026-08-24")
        monkeypatch.setattr(gate, "E0_STOP_RULE_BULLETS", 4)

    def test_stop_rule_vetoes_after_four_net_red(self, monkeypatch):
        self._patch(monkeypatch)
        events = [_closed(f"2026-08-2{4 + i}T15:00:00+00:00", -10.0, f"t{i}") for i in range(4)]
        out = gate.build_entry_gate_decision(
            candidate={"ticker": "SPY", "direction": "bullish"},
            journal_events=events, now=self.NOW)
        assert gate.E0_STOP_RULE_VETO in out["veto_reasons"]
        assert out["e0_stop_rule"]["exhausted"] is True

    def test_stop_rule_open_while_net_positive(self, monkeypatch):
        self._patch(monkeypatch)
        events = ([_closed(f"2026-08-2{4 + i}T15:00:00+00:00", -10.0, f"t{i}") for i in range(3)]
                  + [_closed("2026-08-27T16:00:00+00:00", 50.0, "t3")])
        out = gate.build_entry_gate_decision(
            candidate={"ticker": "SPY", "direction": "bullish"},
            journal_events=events, now=self.NOW)
        assert gate.E0_STOP_RULE_VETO not in out["veto_reasons"]

    def test_regime_cold_vetoes(self, monkeypatch):
        self._patch(monkeypatch)
        monkeypatch.setattr(gate, "E0_REGIME_GATE_TRAILING", 10)
        out = gate.build_entry_gate_decision(
            candidate={"ticker": "IWM", "direction": "bullish"},
            e0_regime={"armed": False, "reason": "e0_regime_cold",
                       "decided": 10, "wins": 2, "win_rate": 0.2},
            journal_events=[], now=self.NOW)
        assert gate.E0_REGIME_COLD_VETO in out["veto_reasons"]
        assert out["e0_regime"]["win_rate"] == 0.2

    def test_regime_armed_passes_and_missing_status_fails_closed(self, monkeypatch):
        self._patch(monkeypatch)
        monkeypatch.setattr(gate, "E0_REGIME_GATE_TRAILING", 10)
        ok = gate.build_entry_gate_decision(
            candidate={"ticker": "IWM", "direction": "bullish"},
            e0_regime={"armed": True, "reason": "regime_alive", "win_rate": 0.6},
            journal_events=[], now=self.NOW)
        assert gate.E0_REGIME_COLD_VETO not in ok["veto_reasons"]
        # A configured-on gate with NO status supplied fails CLOSED, reason named.
        bad = gate.build_entry_gate_decision(
            candidate={"ticker": "IWM", "direction": "bullish"},
            journal_events=[], now=self.NOW)
        assert gate.E0_REGIME_COLD_VETO in bad["veto_reasons"]
        assert bad["e0_regime"]["reason"] == "regime_status_not_supplied"

    def test_freshness_uses_e0_fire_clock_not_journal_clock(self, monkeypatch):
        self._patch(monkeypatch)
        monkeypatch.setattr(gate, "MAX_SIGNAL_AGE_MINUTES", 20.0)
        # Journal shows a 40-minute-old same-direction evaluation (would read stale)…
        stale_eval = {"event_type": "candidate_evaluation", "symbol": "SPY",
                      "direction": "bullish",
                      "ts": (self.NOW - timedelta(minutes=40)).isoformat(),
                      "checks": {"underlying_orb_state": "above"}}
        # …but the e0 fire itself is 3 minutes old: the fire's own clock must win.
        decision = {"decision": "CONFIRM_ENTRY",
                    "checks": {"entry_family": "e0_15min",
                               "e0_fired_at": (self.NOW - timedelta(minutes=3)).isoformat()}}
        out = gate.build_entry_gate_decision(
            candidate={"ticker": "SPY", "direction": "bullish"},
            candidate_decision=decision, journal_events=[stale_eval], now=self.NOW)
        assert gate.STALE_SIGNAL_VETO not in out["veto_reasons"]
        assert out["signal_age_minutes"] == 3.0
