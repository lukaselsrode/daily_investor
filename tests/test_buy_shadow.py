"""Real buy ladder with paper execution, local-only data and an isolated report store."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from cli.run_dashboard import RunState
from core.progress import reporting_to
from data import sentiment
from execution.paper import PaperBroker
from portfolio import manager, outcome_tracker
from portfolio.harvest import HarvestManager
from portfolio.risk import BuyDecision, RiskManager
from reporting import run_review


@pytest.fixture
def bench(monkeypatch, tmp_path):
    names = ["ZZZQA", "ZZZQB", "ZZZQC", "ZZZQD"]
    frame = pd.DataFrame(
        dict(
            symbol=names,
            value_metric=[0.99, 0.95, 0.90, 0.86],
            volume=2e6,
            dollar_vol_21d=5e7,
            sector="Tech",
            current_price=50.0,
        )
    )
    monkeypatch.setattr(outcome_tracker, "_data_dir", lambda: tmp_path)
    monkeypatch.setenv("DAILY_INVESTOR_REPORT_DIR", str(tmp_path))
    monkeypatch.setattr(
        manager, "_read_data_or_none", lambda name: frame if name == "agg_data" else None
    )
    monkeypatch.setattr(manager.time, "sleep", lambda n: None)
    monkeypatch.setitem(manager.CANDIDATE_ROTATION_PARAMS, "score_jitter_pct", 0)
    monkeypatch.setitem(manager.ARCHETYPE_PARAMS, "enabled", False)
    monkeypatch.setitem(manager.RISK_LIMITS, "min_order_amount", 30.0)
    monkeypatch.setitem(manager.RISK_LIMITS, "allow_whole_share_fallback", False)
    broker = PaperBroker(starting_cash=40.0, price_lookup=lambda s: 50.0)
    pm = manager.PortfolioManager(
        broker=broker,
        risk=RiskManager(),
        harvest=HarvestManager(),
        auto_approve=True,
        use_sentiment=True,
    )
    pm._cluster_report = SimpleNamespace(universe_cluster_lookup=dict.fromkeys(names, "cluster_1"))
    monkeypatch.setattr(broker, "get_portfolio_value", lambda: 100_000.0)
    monkeypatch.setattr(pm, "_save_holdings_csv", lambda *_: None)
    monkeypatch.setattr(pm, "_resolve_regime_params", lambda *_: (0.9, 1))
    monkeypatch.setattr(
        pm, "_build_stocks_data", lambda df, action: [{"symbol": s} for s in df.symbol]
    )
    broker.buy_fractional = Mock(wraps=broker.buy_fractional)
    pm._risk.can_buy = Mock(wraps=pm._risk.can_buy)
    results = {
        name: dict(action="BUY" if i else "HOLD", confidence=94, reasoning="test")
        for i, name in enumerate(names)
    }
    batch = Mock(return_value=results)
    monkeypatch.setattr(sentiment, "get_batch_sentiment_recommendations", batch)
    state = RunState()
    state.book.command = "run"
    state.book.mode = "automated"

    def run():
        with reporting_to(state):
            return pm.buy_cycle(frame.copy(), is_first_iteration=False)

    return pm, state, run, batch


def test_rejections_are_not_risk_approvals(bench, tmp_path):
    pm, state, run, batch = bench
    assert run()[0] == ["ZZZQB"]
    ledger = outcome_tracker.load_outcomes().set_index("symbol")
    assert pd.isna(ledger.loc["ZZZQA", "risk_check_passed"])
    assert ledger.loc["ZZZQB", "risk_check_passed"]
    assert pd.isna(ledger.loc["ZZZQC", "risk_check_passed"])
    assert ledger.loc["ZZZQC", "sentiment_result"] == "BUY"
    data = state.snapshot()
    run_review.save(data)
    saved = json.loads((tmp_path / (data["id"] + ".json")).read_text())
    (p,) = saved["sentiment"]["shadow_passes"]
    assert p["pass_no"] == 1 and p["status"] == "complete" and p["model"] == sentiment._CLAUDE_MODEL
    assert p["config_hash"] and p["prompt_version"] and p["snapshot_hash"]
    a, b, c = p["rows"][:3]
    assert a["shadow_check"] == "pass" and a["risk_check_passed"] is None
    assert a["gate"] == "declined" and b["stage"] == "selected" and b["alternative_rank"] == 1
    assert (
        c["stage"] == "max_buys_limit" and c["gate"] == "passed" and c["risk_check_passed"] is None
    )
    assert b["final_allocation"] == b["cash_before"] == 40
    assert (
        batch.call_count == pm._broker.buy_fractional.call_count == pm._risk.can_buy.call_count == 1
    )
    assert "ZZZQA" in "\n".join(run_review.sentiment_lines(saved["sentiment"]))


def test_real_risk_denial_and_order_failure_distinct(bench):
    pm, state, run, batch = bench
    pm._risk.can_buy.side_effect = lambda s, *a, **kw: BuyDecision(s != "ZZZQB", "cap", 40.0)
    pm._broker.buy_fractional = Mock(
        return_value=SimpleNamespace(success=False, detail="order refused")
    )
    run()
    rows = outcome_tracker.load_outcomes().set_index("symbol")
    assert (
        not rows.loc["ZZZQB", "risk_check_passed"]
        and rows.loc["ZZZQB", "risk_check_fail_reason"] == "cap"
    )
    assert rows.loc["ZZZQC", "risk_check_passed"] and pd.isna(
        rows.loc["ZZZQC", "risk_check_fail_reason"]
    )
    assert "order refused" in rows.loc["ZZZQC", "skip_reason"]


def test_failure_is_not_a_decline_and_cache_is_pass_scoped(bench):
    pm, state, run, batch = bench
    for key in batch.return_value:
        batch.return_value[key] = dict(action="HOLD", confidence=5, reasoning="no")
    batch.return_value["ZZZQA"] = sentiment._api_error_sentinel()
    run()
    run()
    first, second = state.snapshot()["sentiment"]["shadow_passes"]
    assert (first["pass_no"], second["pass_no"]) == (1, 2)
    assert second["rows"][0]["gate"] == "unavailable"
    assert second["rows"][1]["origin"] == "cache" and first["rows"][1]["origin"] == "fresh"
    assert all(r["alternative_rank"] is None for r in second["rows"])
    assert len(batch.call_args.args[0]) == 1


def test_partial_or_missing_exposure_cannot_clear_shadow(bench):
    pm, state, run, batch = bench
    pm._cluster_report = None
    assert run()[0] == ["ZZZQB"]
    a, b = state.snapshot()["sentiment"]["shadow_passes"][0]["rows"][:2]
    assert a["shadow_check"] == "unknown" and b["alternative_rank"] is None


def test_failed_batch_freezes_no_choices(bench):
    pm, state, run, batch = bench
    batch.side_effect = RuntimeError("offline")
    assert not run()[0]
    (p,) = state.snapshot()["sentiment"]["shadow_passes"]
    assert p["status"] == "unavailable" and all(
        r["gate"] == "unavailable" and r["risk_check_passed"] is None for r in p["rows"]
    )
    assert not pm._broker.buy_fractional.called


@pytest.mark.parametrize("approved", [False, True])
def test_whole_recheck_not_a_fractional_pair(bench, monkeypatch, approved):
    pm, state, run, _ = bench
    monkeypatch.setitem(manager.RISK_LIMITS, "allow_whole_share_fallback", True)
    monkeypatch.setattr(manager, "_symbol_row", lambda df, s: {"current_price": 40.0})
    pm._broker.buy_fractional = Mock(
        return_value=SimpleNamespace(success=False, detail="fractional disabled")
    )
    pm._broker.buy_whole = Mock(return_value=SimpleNamespace(success=True))
    pm._risk.can_buy.side_effect = lambda *a, **kw: (
        BuyDecision(True, "", 40.0)
        if "n_remaining_candidates" in kw
        else BuyDecision(approved, "whole cap", 40.0)
    )
    run()
    row = state.snapshot()["sentiment"]["shadow_passes"][0]["rows"][1]
    assert row["route"] == "whole" and row["fractional_risk_passed"] is True
    assert row["risk_check_passed"] is approved and row["alternative_rank"] is None
    assert row["stage"] == ("selected" if approved else "risk_block")
    assert pm._broker.buy_whole.called is approved


def test_disabled_and_cash_stop(bench):
    pm, state, run, batch = bench
    pm._use_sentiment = False
    pm._resolve_regime_params = lambda *_: (0.9, 3)
    assert run()[0] == ["ZZZQA"]
    (p,) = state.snapshot()["sentiment"]["shadow_passes"]
    assert p["status"] == "disabled" and not batch.called
    assert all(r["gate"] == "not_requested" for r in p["rows"])
    assert p["rows"][1]["stage"] == "cash_limit" and p["rows"][1]["risk_check_passed"] is None
    assert p["rows"][2]["stage"] == "not_reached"


def test_shadow_error_does_not_change_buy(bench, monkeypatch):
    pm, state, run, batch = bench
    monkeypatch.setattr(RiskManager, "can_buy", Mock(side_effect=ValueError("missing local data")))
    assert run()[0] == ["ZZZQB"]
    a, b = state.snapshot()["sentiment"]["shadow_passes"][0]["rows"][:2]
    assert a["shadow_check"] == "unknown" and b["alternative_rank"] is None
    assert (
        batch.call_count == pm._broker.buy_fractional.call_count == pm._risk.can_buy.call_count == 1
    )


def test_no_key_fallback_is_not_a_model_decline(bench):
    _, state, run, batch = bench
    for item in batch.return_value.values():
        item.update(action="HOLD", confidence=0.0, reasoning=sentiment.NO_CLIENT_REASON)
    run()
    (p,) = state.snapshot()["sentiment"]["shadow_passes"]
    assert all(r["gate"] == "unavailable" and r["risk_check_passed"] is None for r in p["rows"])


def test_real_report_round_trip(bench, tmp_path, monkeypatch):
    from cli.run_views import table_rows
    from reporting.sentiment_shadow import report

    _, state, run, _ = bench
    run()
    data = state.snapshot()
    run_review.save(data)
    monkeypatch.setenv("FMP_CACHE_DIR", str(tmp_path))
    assert "pairs=1" in report()
    assert "No mature matched data" in report()
    assert "risk not run" in (tmp_path / (data["id"] + ".md")).read_text()
    assert list(table_rows(data, "b", "Rank"))[0][1][5] == "not run"
