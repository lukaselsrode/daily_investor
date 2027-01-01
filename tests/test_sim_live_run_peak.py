"""D26: the trailing stop's peak and the wait after a sale, as the live run keeps them.

The real `rebalance()` runs week after week on the simulator's account with its own peak store
on disk, so the stored peaks, their start, their reset and the recorded sales are live's own.
"""

import datetime
import json

import numpy as np
import pandas as pd
import pytest

import portfolio.manager as live
import portfolio.sell_engine as sell_engine
import tuning.constants as tc
import util
from backtesting import simulator as sim
from tests.test_sim_live_buy_passes import _plain, live_run, make_case, same, simulate
from tests.test_sim_live_buy_passes import world as world
from tests.test_sim_live_parity_exits import LOOSE

ARM = 0.10


@pytest.fixture
def armed(world, monkeypatch):
    """The harness of D24, with a trail that arms at +10% and a peak store that lives on."""
    monkeypatch.setattr(sim, "_TRAIL_ARM_GAIN", ARM)
    monkeypatch.setattr(sell_engine, "_TRAIL_ARM_GAIN", ARM)
    monkeypatch.setitem(util.DIVIDEND_PARAMS, "wash_sale_warning", False)

    def set_case(case):
        world(case)
        for key, days in zip(
            ("cooldown_days_after_sell", "cooldown_days_after_stopout"), case["waits"], strict=True
        ):
            monkeypatch.setitem(util.BACKTEST_PARAMS, key, days)
        open(live.PortfolioManager._PEAK_PRICES_CSV, "w").close()

    return set_case


def _trailing(seed, weeks=9):
    """Nine weekly runs on jumpy prices; each type with its own trail."""
    rng = np.random.default_rng([seed, 26])
    case = make_case(rng, weeks=weeks)
    days, n = case["prices"].shape
    drift = np.repeat(rng.normal(0.004, 0.02, (weeks, n)), 5, axis=0)[:days]
    case["prices"] = 100 * np.exp(np.cumsum(drift + rng.normal(0, 0.03, (days, n)), axis=0))
    for policy in case["policies"].values():
        policy["trailing_stop_pct"] = float(rng.choice([-0.04, -0.08, -0.15]))
    case["waits"] = (int(rng.choice([1, 3, 8, 10])), int(rng.choice([3, 7, 8, 15, 22])))
    return case


def _weeks(case, armed, monkeypatch, **kw):
    """[(day, live sales, simulator sales, live buys, simulator buys)] for every weekly run."""
    armed(case)
    pre, result, trace = simulate(case, **kw)
    rows = []
    for day in range(0, len(case["prices"]), 5):
        broker, _ = live_run(case, pre, result, trace, day, monkeypatch, keep_peaks=True)
        today = [t for t in result.trade_log if int(t.date) == day]
        rows.append((day, set(broker.stock_sales), {t.symbol for t in today if t.side == "sell"},
                     broker.stock_buys,
                     {t.symbol: float(t.amount) for t in today if t.side == "buy"}))
    return rows, result


@pytest.mark.parametrize("seed", range(50))
def test_weekly_runs_sell_and_rebuy_what_the_real_live_runs_do(armed, monkeypatch, seed):
    """Not mirrored: an add can lower the cost so far that the old peak arms the trail, and
    live's next pass then sells what it has just bought. The simulator does so a week later."""
    rows, _ = _weeks(_trailing(seed), armed, monkeypatch)
    compared = 0
    for day, sold_live, sold, theirs, ours in rows:
        just_bought = (sold_live - sold) & theirs.keys()
        assert sold_live - just_bought == sold, day
        if not just_bought:  # such a sale frees cash for more buys
            assert same(theirs, ours), (day, theirs, ours)
            compared += 1
    assert compared >= len(rows) - 2


@pytest.mark.parametrize("switch", ["live_run_peak", "live_sale_cooldown"])
def test_each_old_rule_differs_from_live(armed, monkeypatch, switch):
    differs = 0
    for seed in range(25):
        rows, _ = _weeks(_trailing(seed), armed, monkeypatch, **{switch: False})
        differs += any(a != b or not same(c, d) for _, a, b, c, d in rows)
    assert differs >= 3


def _one(path, **given):
    """One holding on the given closes, in an account that buys it on day 0."""
    case = _plain([1.0, 0.9], 1000.0, weeks=5, waits=(3, 7), max_single_position_pct=0.5)
    case["prices"][: len(path), 0] = path
    case["prices"][len(path):, 0] = path[-1]
    for policy in case["policies"].values():
        policy["trailing_stop_pct"] = -0.20
    return {**case, **given}


def _sales(result, name="S0"):
    return [(int(t.date), t.exit_type) for t in result.trade_log
            if t.side == "sell" and t.symbol == name]


def _both(case, armed, monkeypatch):
    rows, result = _weeks(case, armed, monkeypatch)
    assert all(a == b and same(c, d) for _, a, b, c, d in rows)
    return _sales(result), _sales(simulate(case, live_run_peak=False)[1])


def test_a_spike_between_two_runs_is_not_seen(armed, monkeypatch):
    spike = [100, 100, 130, 140, 110, 105]
    new, old = _both(_one(spike), armed, monkeypatch)
    assert new == [] and old == [(5, "trailing_stop")]


def test_a_price_seen_by_a_run_counts(armed, monkeypatch):
    new, old = _both(_one([100] * 5 + [140] + [120] * 4 + [110]), armed, monkeypatch)
    assert new == old == [(10, "trailing_stop")]


def test_a_rebought_name_starts_from_its_new_cost(armed, monkeypatch):
    """Sold on day 10 at 110 after a peak of 140, bought back a week later, then flat."""
    case = _one([100] * 5 + [140] * 5 + [110] * 5 + [90], contribution=300.0)
    new, _ = _both(case, armed, monkeypatch)
    assert new == [(10, "trailing_stop")]
    result = simulate(case)[1]
    assert [int(t.date) for t in result.trade_log
            if t.side == "buy" and t.symbol == "S0" and int(t.date) > 10]


def test_a_partial_sale_leaves_the_peak(armed, monkeypatch):
    """Live keys the peak by name and only drops it once the name has left the account."""
    case = _one([100] * 5 + [140] * 5 + [130] * 5 + [111])
    monkeypatch.setitem(sim.EXIT_DECISION_PARAMS, "trim_enabled", True)
    monkeypatch.setitem(sim.EXIT_DECISION_PARAMS, "trim_score_below", 9.0)
    monkeypatch.setitem(sim.EXIT_DECISION_PARAMS, "trim_requires_positive_momentum", False)
    for policy in case["policies"].values():
        policy["trim_profit_threshold"] = 0.35
    rows, result = _weeks(case, armed, monkeypatch)
    assert all(a == b for _, a, b, *_ in rows)
    assert _sales(result) == [(5, "trim_exit"), (15, "trailing_stop")]


@pytest.mark.parametrize("waits,day", [((3, 7), 10), ((3, 8), 15), ((8, 3), 10)])
def test_the_wait_counts_calendar_days_by_loss(armed, monkeypatch, waits, day):
    """S0 is stopped out at a loss on day 5, a Monday; the next runs are 7 and 14 days later."""
    case = _one([100] * 5 + [50], contribution=300.0, waits=waits)
    for policy in case["policies"].values():
        policy["trailing_stop_pct"] = -0.99
    rows, result = _weeks(case, armed, monkeypatch)
    assert all(same(c, d) for *_, c, d in rows)
    assert _sales(result) == [(5, "stop_loss")]
    again = [int(t.date) for t in result.trade_log if t.side == "buy" and t.symbol == "S0"]
    assert again[1] == day


def test_a_trailing_sale_at_a_gain_waits_the_short_time(armed, monkeypatch):
    case = _one([100] * 5 + [140] * 5 + [110], contribution=300.0, waits=(3, 22))
    rows, result = _weeks(case, armed, monkeypatch)
    assert all(same(c, d) for *_, c, d in rows)
    buys = [int(t.date) for t in result.trade_log if t.side == "buy" and t.symbol == "S0"]
    assert _sales(result) == [(10, "trailing_stop")] and 15 in buys
    before = simulate(case, live_sale_cooldown=False)[1]  # every stop waited the long time
    assert _sales(before) == [(10, "trailing_stop")]
    assert not [t for t in before.trade_log if t.symbol == "S0" and int(t.date) > 10]


def test_progress_is_seen_on_run_days_only(armed, monkeypatch):
    """The stall clock: a high between two runs is no progress live could have noticed."""
    seen = {}
    for name, on in (("live", True), ("daily", False)):
        case = _one([100] + [90] * 5 + [120] + [90])
        armed(case)
        monkeypatch.setitem(
            sim.EXIT_DECISION_PARAMS, "opportunity_cost",
            {"enabled": True, "stall_max_days": 9, "reclaim_band": 0.02,
             "progress_momentum_floor": 9.0})
        for policy in case["policies"].values():
            policy["trailing_stop_pct"] = -0.99
        seen[name] = _sales(simulate(case, oc=True, live_run_peak=on)[1])
    assert seen["live"][0] == (10, "opportunity_cost") and seen["daily"][0][0] == 15


# ── stored vectors, slot 40, dashboard ────────────────────────────────────────────────────

PCT = "candidate_selection.top_percentile"


def test_a_stored_vector_that_moves_a_cooldown_needs_the_unit(tmp_path):
    from tuning import tuner

    incumbent, path = tc._current_params(), tmp_path / "lead.npy"
    for key in ("cooldown_days_after_sell", "cooldown_days_after_stopout"):
        lead = incumbent.copy()
        lead[tc._CONFIG_PATH_TO_PARAM_IDX[f"backtest.{key}"]] += 2
        np.save(path, lead)
        for sidecar in ("{}", "[]", json.dumps({"hold_unit": "calendar_days"})):
            path.with_suffix(".json").write_text(sidecar)
            with pytest.raises(ValueError, match=f"{key}.*Before D26"):
                tuner._load_lead_vectors([str(path)], incumbent)
        path.with_suffix(".json").write_text(json.dumps({"cooldown_unit": "calendar_days"}))
        assert tuner._load_lead_vectors([str(path)], incumbent)
    lead = incumbent.copy()
    lead[tc._CONFIG_PATH_TO_PARAM_IDX["backtest.rebalance_frequency_days"]] += 1  # still sessions
    np.save(path, lead)
    path.with_suffix(".json").unlink()
    assert tuner._load_lead_vectors([str(path)], incumbent)
    assert tuner._lead_metadata(b"", datetime.date(2024, 1, 1)).items() >= {
        "hold_unit": "calendar_days", "cooldown_unit": "calendar_days"}.items()


def test_the_dashboard_pool_is_cut_at_the_size_live_uses(monkeypatch):
    from ui.components.candidate_diagnostics import _compute_pool

    monkeypatch.setitem(util.RISK_LIMITS, "max_sentiment_candidates", 7)
    frame = pd.DataFrame({
        f"{name}_score": np.linspace(0.5, 1.0, 40) for name in ("value", "quality", "income", "momentum")})
    cs = dict(LOOSE, min_conditional_momentum_score=-9.0, max_candidates=3)
    chosen = _compute_pool(frame, dict(value=1, quality=1, income=1, momentum=1), cs)
    assert np.flatnonzero(chosen["_selected"]).tolist() == list(range(33, 40))
