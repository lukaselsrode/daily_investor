"""fill_future_returns must measure each horizon at its date, not at backfill time.

Bug fixed 2026-12: a late backfill wrote the return-to-TODAY into every overdue
horizon column (a 30d column holding a 90d return). With per-ticker history the
horizon return is entry -> (decision_date + N days); today's price is only a
fallback within _HORIZON_SLOP_DAYS of the horizon.
"""

import datetime

import pandas as pd

import portfolio.outcome_tracker as ot


def _seed_outcome(decision_date: datetime.date, symbol: str = "TEST", price: float = 100.0):
    row = {col: None for col in ot._SCHEMA}
    row.update(
        {
            "record_type": "holding",
            "timestamp": f"{decision_date.isoformat()}T12:00:00",
            "decision_date": decision_date.isoformat(),
            "symbol": symbol,
            "decision_state": "HOLD",
            "price": price,
        }
    )
    ot._save_outcomes(pd.DataFrame([row]))


def test_late_backfill_uses_horizon_date_price():
    """Decision 60 days ago: the 30d column must hold the 30d return, not today's."""
    today = datetime.date.today()
    decision = today - datetime.timedelta(days=60)
    _seed_outcome(decision, price=100.0)

    # 30d horizon lands on a weekend-safe ladder: provide the target date itself.
    target = decision + datetime.timedelta(days=30)
    history = {"TEST": {target.isoformat(): 110.0, today.isoformat(): 150.0}}
    spy_hist = {
        decision.isoformat(): 100.0,
        target.isoformat(): 105.0,
        today.isoformat(): 120.0,
    }

    n = ot.fill_future_returns(
        current_prices={"TEST": 150.0},
        spy_current_price=120.0,
        spy_price_history=spy_hist,
        price_history=history,
    )
    assert n >= 1
    df = ot.load_outcomes()
    # 30d return = 110/100 - 1, NOT 150/100 - 1
    assert df.at[0, "future_30d_return"] == 0.1
    # vs-SPY over the SAME 30d window: 10% - 5% = 5%
    assert df.at[0, "future_30d_vs_spy"] == 0.05
    # 7d horizon has no history price and is way past slop -> stays NaN
    assert pd.isna(df.at[0, "future_7d_return"])


def test_fallback_to_today_only_near_horizon():
    """Within the slop window, today's price still fills the horizon (legacy path)."""
    today = datetime.date.today()
    decision = today - datetime.timedelta(days=31)
    _seed_outcome(decision, price=100.0)

    n = ot.fill_future_returns(
        current_prices={"TEST": 108.0},
        spy_current_price=None,
        spy_price_history=None,
        price_history=None,
    )
    assert n >= 1
    df = ot.load_outcomes()
    assert df.at[0, "future_30d_return"] == 0.08
    # 7d horizon is 24 days past due (> slop) with no history -> NaN, not poisoned
    assert pd.isna(df.at[0, "future_7d_return"])


def test_price_at_slips_to_next_trading_day():
    target = datetime.date(2026, 12, 19)  # a Saturday
    history = {"2026-12-21": 55.0}  # following Monday
    assert ot._price_at(history, target) == 55.0
    assert ot._price_at(history, target - datetime.timedelta(days=30)) is None
