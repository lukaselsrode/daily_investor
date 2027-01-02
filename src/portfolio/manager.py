"""
portfolio/manager.py — PortfolioManager: orchestrates the full rebalance cycle.

Coordinates:
  - SellDecisionEngine  (which positions to exit)
  - RiskManager         (which buys are safe)
  - HarvestManager      (where to route take-profit proceeds)
  - BrokerAdapter       (how to place orders)
"""

from __future__ import annotations

import datetime
import json
import logging
import math
import os
import time
from typing import TYPE_CHECKING

import pandas as pd

from core.instruments import is_fund_instrument_type
from core.progress import bump as _progress_bump
from core.progress import metric as _progress_metric
from core.progress import observe
from core.progress import read_input as _progress_read_input
from core.progress import stage as _progress_stage
from portfolio import buy_shadow, peak_store
from portfolio.position_archetypes import classify_archetype
from portfolio.sell_engine import evaluate_sell_candidate
from portfolio.sleeve_tracker import (
    log_cash_sweep,
    log_exit_proceeds,
    log_harvest_proceeds,
    log_trim_proceeds,
)
from strategy.regimes.detector import get_current_regime
from util import (
    ARCHETYPE_PARAMS,
    AUTO_APPROVE,
    CANDIDATE_ROTATION_PARAMS,
    CANDIDATE_SELECTION_PARAMS,
    CONFIDENCE_THRESHOLD,
    CONTRARIAN_PENALTY_PARAMS,
    DATA_DIRECTORY,
    DIVIDEND_PARAMS,
    ETF_RISK_PARAMS,
    ETFS,
    EXIT_DECISION_PARAMS,
    HARVEST_PARAMS,
    INDEX_PCT,
    MAX_ITERATIONS,
    METRIC_KEYS,
    METRIC_THRESHOLD,
    REBALANCE_PARAMS,
    REGIME_PARAMS,
    RELIABILITY_PARAMS,
    RISK_LIMITS,
    SELL_SENTIMENT_OVERRIDE_CONFIDENCE,
    USE_SENTIMENT_ANALYSIS,
    read_data_as_pd,
    safe_float,
    store_data_as_csv,
)

if TYPE_CHECKING:
    from execution.base import BrokerAdapter
    from portfolio.harvest import HarvestManager
    from portfolio.risk import RiskManager

logger = logging.getLogger(__name__)

# Small-budget concentration (buy phase): when the sleeve budget can clear at
# least one order but spreading it across every candidate drops all per-name
# allocations below min_order, fund the top-ranked candidates at >= min_order
# each, down the ranks as a LADDER, until the budget is exhausted — instead of
# skipping the buy or spreading below min_order. The fallback bench scales with
# how many such orders the budget supports (budget // min_order), with headroom
# for sentiment rejections; this floor keeps a couple of backups even for a
# single-order budget.
_CONCENTRATE_MIN_BENCH = 3


def _exclude_pooled_vehicles_from_active_candidates(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    """Remove pooled vehicles from active-sleeve candidate DataFrames.

    Active buys are intended to be single-company alpha bets. ETF/CEF/MLP/ETN
    wrappers are handled by ETF/index/harvest sleeves, not the stock picker.
    ADR and REIT remain eligible by design.
    """
    if df.empty or "instrument_type" not in df.columns:
        return df.copy(), []
    fund_mask = df["instrument_type"].map(is_fund_instrument_type).fillna(False)
    excluded = df.loc[fund_mask, "symbol"].astype(str).tolist()
    if not excluded:
        return df.copy(), []
    return df.loc[~fund_mask].copy(), excluded


def _apply_factor_floors(
    df: pd.DataFrame,
    cs_params: dict | None = None,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Gate candidates on candidate_selection factor floors, mirroring the sim.

    The simulator gates with `score >= floor` and NaN fails closed
    (backtesting/simulator.py candidate gates). Until 2026-12 these config keys
    gated only the sim, so validated entry floors never reached live buying.
    A floor <= 0 or a missing column skips that gate (same convention as the
    dollar-volume pre-filter). Returns the filtered frame and, per config key,
    the excluded symbols.
    """
    if cs_params is None:
        cs_params = CANDIDATE_SELECTION_PARAMS
    excluded: dict[str, list[str]] = {}
    for col, key in (
        ("quality_score", "min_quality_score"),
        ("momentum_score", "min_momentum_score"),
    ):
        floor = safe_float(cs_params.get(key, 0.0), 0.0)
        if floor <= 0.0 or col not in df.columns or df.empty:
            continue
        vals = pd.to_numeric(df[col], errors="coerce").fillna(float("-inf"))
        gated = df.loc[vals < floor, "symbol"].astype(str).tolist()
        if gated:
            excluded[key] = gated
            df = df[vals >= floor].copy()
    return df, excluded


def _symbol_row(df: pd.DataFrame | None, symbol: str) -> pd.Series | None:
    """First row of `df` for `symbol`; None when the frame is unusable or has no match."""
    if df is None or df.empty or "symbol" not in df.columns:
        return None
    match = df[df["symbol"] == symbol]
    return None if match.empty else match.iloc[0]


def _read_data_or_none(name: str) -> pd.DataFrame | None:
    try:
        return read_data_as_pd(name)
    except Exception:
        return None


_ARCHETYPE_SIGNAL_KEYS = (
    "quality_score",
    "momentum_score",
    "value_score",
    "income_score",
    "value_metric",
    "yield_trap_flag",
    "sector",
    "industry",
    "buy_to_sell_ratio",
)


def _archetype_signals(symbol: str, row, extra_cols) -> dict:
    """Classifier inputs for `symbol`: the non-null score/structure fields of `row`."""
    signals: dict = {"symbol": symbol}
    if row is not None:
        for k in (*_ARCHETYPE_SIGNAL_KEYS, *extra_cols):
            v = row.get(k)
            if v is not None and not (isinstance(v, float) and pd.isna(v)):
                signals[k] = v
    return signals


def _etf_equity(holdings: dict) -> float:
    return sum(safe_float(holdings.get(etf, {}).get("equity")) or 0.0 for etf in ETFS)


_HOLDINGS_SCHEMA = [
    "symbol",
    "name",
    "quantity",
    "average_buy_price",
    "equity",
    "percent_change",
    "equity_change",
    "percentage",
    "current_price",
    "type",
    "pe_ratio",
    "id",
]


def _read_holdings(manager) -> dict:
    """The broker's holdings; the manager remembers whether the list is known to be whole."""
    from execution.base import ShortHoldings

    holdings = manager._broker.get_holdings()
    manager._holdings_short = isinstance(holdings, ShortHoldings)
    unpriced = getattr(manager, "_unpriced", {})
    if manager._holdings_short and holdings.missing and holdings.missing.keys() <= unpriced.keys():
        manager._holdings_short = False
        return {**holdings, **{s: dict(unpriced[s]) for s in holdings.missing}}
    return holdings


def _last_prices() -> dict[str, float]:
    """{symbol: price} of the holdings file as last saved."""
    table = _read_data_or_none("holdings")
    if table is None or not {"symbol", "equity", "quantity"} <= set(table.columns):
        return {}
    numbers = table[["equity", "quantity"]].apply(pd.to_numeric, errors="coerce")
    return dict(zip(table["symbol"], numbers["equity"] / numbers["quantity"]))


def _sector_room(portfolio_value: float, active_sleeve_value: float) -> float:
    """Dollars that fit into one sector when it is empty."""
    from util import CONCENTRATION_LIMIT_PARAMS as limits

    room = RISK_LIMITS["max_sector_pct"] * portfolio_value
    if limits["enabled"] and not limits["warn_only"] and limits["apply_to"]["active_sleeve"]:
        room = min(room, float(limits["max_sector_weight"]) * active_sleeve_value)
    return room


def _unplaced_value(holdings: dict, agg_df: pd.DataFrame | None) -> float:
    """Dollars in unpriced positions whose sector and cluster the table does not know. They count
    towards every one of them: too little room under a cap, never too much."""
    known = set() if agg_df is None or "symbol" not in agg_df.columns else set(agg_df["symbol"])
    return sum(
        safe_float(d.get("equity")) or 0.0
        for s, d in holdings.items()
        if d.get("unpriced") and s not in known
    )


class PortfolioManager:
    """
    Orchestrates the sell → buy → sweep rebalance cycle.

    Constructor accepts broker, risk, and harvest as explicit dependencies
    so they can be swapped (e.g. PaperBroker in tests).
    """

    _PEAK_PRICES_CSV = os.path.join(DATA_DIRECTORY, "peak_prices.csv")
    _BUY_HISTORY_CSV = os.path.join(DATA_DIRECTORY, "buy_history.csv")
    _SELL_HISTORY_CSV = os.path.join(DATA_DIRECTORY, "sell_history.csv")

    def __init__(
        self,
        broker: BrokerAdapter,
        risk: RiskManager,
        harvest: HarvestManager,
        auto_approve: bool | None = None,
        use_sentiment: bool | None = None,
    ) -> None:
        self._broker = broker
        # The last holdings list lacked a position, or could not be checked for that.
        self._holdings_short = False

        # Holdings rows of positions without a price for weeks; they stop no purchases.
        self._unpriced: dict[str, dict] = {}
        # The first purchase phase (ETF/stock split) fell on such a list and is still to come.
        self._split_put_off = False
        self._put_off_proceeds = 0.0
        self._risk = risk
        self._harvest = harvest
        # Cash a buy must leave free for the broker to accept it (see
        # BrokerAdapter.buy_cash_buffer_pct). Paper/sim brokers declare 0.
        self._cash_buffer = max(0.0, float(getattr(broker, "buy_cash_buffer_pct", 0.0) or 0.0))
        self._auto_approve = AUTO_APPROVE if auto_approve is None else auto_approve
        self._use_sentiment = USE_SENTIMENT_ANALYSIS if use_sentiment is None else use_sentiment
        # Set per-run by rebalance(); guards the end-of-run ETF sweep so a Claude
        # API outage never routes the undeployed active sleeve into ETFs.
        self._sentiment_failed = False
        # Per-run sentiment verdict cache keyed by (action, symbol). Iterations
        # within one run previously re-queried Claude for the same candidates a
        # minute apart — duplicate spend AND nondeterministic flips (a BUY 80%
        # became HOLD 65% between iterations on identical data).
        # This run has no data table: the sell phase applies the price rules only, and no buys.
        self._price_rules_only = False
        self._sentiment_run_cache: dict[tuple[str, str], dict] = {}
        # Thesis-weak streaks as they stood BEFORE this run. Loaded once per run so
        # the streak advances once per run, not once per sell_cycle() iteration.
        self._weak_prev_run: dict[str, int] | None = None
        # Sales the operator declined this run: ("Sell" or "Trim", symbol).
        self._sales_declined: set[tuple[str, str]] = set()
        # Dollars of iteration-1 ETF orders that did not go through this run. They
        # are still sitting in cash and must not be re-budgeted to stocks.
        self._etf_unfilled_this_run = 0.0
        # Manual modes: a "no" to an ETF purchase holds for the run. The dollars stay
        # cash (neither stocks nor the end-of-run sweep get them), the funds are not
        # bought later in the run.
        self._etf_declined_this_run = 0.0
        self._etfs_declined: set[str] = set()

    # ------------------------------------------------------------------
    # Confirmation gate
    # ------------------------------------------------------------------

    def _confirm_sale(self, symbol: str, prompt: str) -> bool:
        """A "no" holds for the rest of the run. A declined trim does not silence a full sale."""
        question = (prompt.split()[0], symbol)
        if question in self._sales_declined:
            logger.info(f"{symbol}: sale declined earlier in this run — not asked again")
            return False
        if self._confirm(prompt):
            return True
        self._sales_declined.add(question)
        return False

    def _confirm(self, prompt: str) -> bool:
        if self._auto_approve:
            logger.info(f"AUTO-APPROVED: {prompt}")
            return True
        return _progress_read_input(f"{prompt} [y/n] ").strip().lower() in ("y", "yes")

    def _route_harvest(self, amount: float) -> None:
        """Buy harvest ETFs with sale proceeds; in the manual modes only after a question."""
        if self._auto_approve:
            self._harvest.route_proceeds(amount, self._broker)
        else:
            declined = self._harvest.route_proceeds(amount, self._broker, confirm=self._confirm)
            self._etf_declined_this_run += declined or 0.0

    # ------------------------------------------------------------------
    # Holdings persistence
    # ------------------------------------------------------------------

    def _save_holdings_csv(self, holdings: dict) -> None:
        if not holdings:
            return
        rows = [
            [symbol] + [d.get(k, "") for k in _HOLDINGS_SCHEMA[1:]]
            for symbol, d in holdings.items()
        ]
        try:
            store_data_as_csv("holdings", _HOLDINGS_SCHEMA, rows)
            logger.info(f"Saved holdings CSV: {len(rows)} positions")
        except Exception as e:
            logger.warning(f"Could not save holdings CSV: {e}")

    # ------------------------------------------------------------------
    # History tracking
    # ------------------------------------------------------------------

    def _load_peak_rows(self) -> dict[str, peak_store.PeakRow]:
        try:
            return peak_store.load(self._PEAK_PRICES_CSV)
        except FileNotFoundError:
            pass
        except Exception as e:
            logger.warning(f"Could not load peak prices: {e}")
        return {}

    def _save_peak_rows(self, rows: dict[str, peak_store.PeakRow]) -> None:
        try:
            peak_store.save(self._PEAK_PRICES_CSV, rows)
        except Exception as e:
            logger.warning(f"Could not save peak prices: {e}")

    def _load_buy_history(self) -> dict[str, datetime.date]:
        try:
            df = pd.read_csv(self._BUY_HISTORY_CSV, parse_dates=["bought_date"])
            if "symbol" in df.columns and "bought_date" in df.columns:
                latest = df.sort_values("bought_date").groupby("symbol").last().reset_index()
                return {row["symbol"]: row["bought_date"].date() for _, row in latest.iterrows()}
        except FileNotFoundError:
            pass
        except Exception as e:
            logger.warning(f"Could not load buy history: {e}")
        return {}

    def _record_buy(self, symbol: str) -> None:
        today = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
        row = pd.DataFrame([{"symbol": symbol, "bought_date": today}])
        try:
            _new = not os.path.exists(self._BUY_HISTORY_CSV)
            row.to_csv(self._BUY_HISTORY_CSV, mode="a", header=_new, index=False)
        except Exception as e:
            logger.warning(f"Could not record buy history for {symbol}: {e}")

    def _apply_local_open_dates(self, holdings: dict) -> None:
        """Reset `created_at` to the re-entry date for names sold and bought back.

        The broker's position `created_at` is the FIRST time the instrument was
        ever held, so a name exited and re-bought reads as held for years and
        skips every minimum-hold gate (AMH 2026-06-01: sold "held 29d", true hold
        3 days). When local history shows a buy after the last recorded sell, the
        position's age is counted from the first such buy. Names with no local
        sell keep the broker date.
        """
        try:
            buys = pd.read_csv(self._BUY_HISTORY_CSV, parse_dates=["bought_date"])
            sells = pd.read_csv(self._SELL_HISTORY_CSV, parse_dates=["sell_date"])
        except FileNotFoundError:
            return
        except Exception as e:
            logger.warning(f"Could not load buy/sell history for open dates: {e}")
            return
        if "symbol" not in buys.columns or "symbol" not in sells.columns:
            return
        last_sell = sells.dropna(subset=["sell_date"]).groupby("symbol")["sell_date"].max()
        buys = buys.dropna(subset=["bought_date"])
        for symbol, data in holdings.items():
            if symbol not in last_sell.index:
                continue
            after = buys[(buys["symbol"] == symbol) & (buys["bought_date"] >= last_sell[symbol])]
            if after.empty:
                continue
            reopened = (
                after["bought_date"].min().to_pydatetime().replace(tzinfo=datetime.timezone.utc)
            )
            try:
                existing = data.get("created_at")
                existing_dt = (
                    datetime.datetime.fromisoformat(str(existing).replace("Z", "+00:00"))
                    if existing
                    else None
                )
                if existing_dt is not None and existing_dt.tzinfo is None:
                    existing_dt = existing_dt.replace(tzinfo=datetime.timezone.utc)
            except Exception:
                existing_dt = None
            if existing_dt is None or reopened > existing_dt:
                data["created_at"] = reopened.isoformat()

    def _load_sell_history(self) -> dict[str, tuple[datetime.date, bool]]:
        """Latest sell per symbol → (sell_date, was_loss). Mirrors _load_buy_history;
        feeds the live sell/stopout buy-cooldown (backtest parity — the simulator
        enforces cooldown_days_after_sell/stopout, live previously did not, so a
        stop-loss exit could be rebought minutes later in the same run)."""
        try:
            df = pd.read_csv(self._SELL_HISTORY_CSV, parse_dates=["sell_date"])
            if "symbol" in df.columns and "sell_date" in df.columns:
                latest = df.sort_values("sell_date").groupby("symbol").last().reset_index()
                return {
                    row["symbol"]: (row["sell_date"].date(), bool(row.get("was_loss", False)))
                    for _, row in latest.iterrows()
                }
        except FileNotFoundError:
            pass
        except Exception as e:
            logger.warning(f"Could not load sell history: {e}")
        return {}

    def _record_sell_event(self, symbol: str, was_loss: bool) -> None:
        today = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
        row = pd.DataFrame([{"symbol": symbol, "sell_date": today, "was_loss": was_loss}])
        try:
            _new = not os.path.exists(self._SELL_HISTORY_CSV)
            row.to_csv(self._SELL_HISTORY_CSV, mode="a", header=_new, index=False)
        except Exception as e:
            logger.warning(f"Could not record sell history for {symbol}: {e}")

    def _check_wash_sale_risk(self, symbol: str) -> str | None:
        if not DIVIDEND_PARAMS.get("wash_sale_warning"):
            return None
        try:
            df = pd.read_csv(self._SELL_HISTORY_CSV, parse_dates=["sell_date"])
            recent_loss = df[
                (df["symbol"] == symbol)
                & (df["was_loss"].astype(bool))
                & ((datetime.date.today() - df["sell_date"].dt.date).apply(lambda d: d.days) <= 30)
            ]
            if not recent_loss.empty:
                sell_date = recent_loss["sell_date"].max().strftime("%Y-%m-%d")
                return f"wash-sale risk: {symbol} sold at a loss on {sell_date} (<30d ago)"
        except FileNotFoundError:
            pass
        except Exception as e:
            logger.debug(f"Wash-sale check failed for {symbol}: {e}")
        return None

    # ------------------------------------------------------------------
    # Data helpers
    # ------------------------------------------------------------------

    def _load_news_for_symbol(self, symbol: str, news_df: pd.DataFrame | None) -> dict:
        try:
            if news_df is not None and not news_df.empty:
                rows = news_df[news_df["symbol"] == symbol]["news"]
                if not rows.empty:
                    raw = rows.iloc[0] if len(rows) == 1 else rows.tolist()
                    if isinstance(raw, str):
                        raw = json.loads(raw)
                    return {symbol: raw}
        except Exception as e:
            logger.debug(f"News load failed for {symbol}: {e}")
        return {}

    def _build_stocks_data(self, candidates: pd.DataFrame, action: str) -> list[dict]:
        agg_df = _read_data_or_none("agg_data")
        news_df = _read_data_or_none("news")

        agg_index = (
            agg_df.set_index("symbol")
            if agg_df is not None and not agg_df.empty and "symbol" in agg_df.columns
            else None
        )

        stocks_data = []
        for _, row in candidates.iterrows():
            symbol = row["symbol"]
            if agg_index is not None and symbol in agg_index.index:
                agg_row = agg_index.loc[symbol]
                if isinstance(agg_row, pd.DataFrame):
                    agg_row = agg_row.iloc[0]
                fundamentals = {k: agg_row.get(k) for k in METRIC_KEYS}
            else:
                fundamentals = {k: row.get(k) for k in METRIC_KEYS}

            stocks_data.append(
                {
                    "symbol": symbol,
                    "action": action,
                    "fundamental_metrics": fundamentals,
                    "news_sentiment": self._load_news_for_symbol(symbol, news_df),
                }
            )
        return stocks_data

    # ------------------------------------------------------------------
    # Order helpers
    # ------------------------------------------------------------------

    def _update_local_exposures_after_buy(
        self,
        symbol: str,
        allocation: float,
        agg_df: pd.DataFrame | None,
        sector_exposure: dict[str, float],
    ) -> None:
        row = _symbol_row(agg_df, symbol)
        if row is None:
            return
        sector = str(row.get("sector") or "Unknown")
        sector_exposure[sector] = sector_exposure.get(sector, 0.0) + allocation

    @staticmethod
    def _candidate_sector(
        symbol: str,
        row: pd.Series,
        agg_df: pd.DataFrame | None,
    ) -> str:
        """Resolve a candidate's sector the SAME way the running sector_exposure dict
        is keyed (agg_df lookup, 'Unknown' fallback) so the buy-time sector cap reads
        the same bucket the dict accumulates into. Prefers the candidate row when it
        already carries a sector, else falls back to an agg_df lookup."""
        _s = row.get("sector") if hasattr(row, "get") else None
        if _s is not None and str(_s).strip():
            return str(_s)
        _r = _symbol_row(agg_df, symbol)
        return "Unknown" if _r is None else str(_r.get("sector") or "Unknown")

    def _process_whole_share_queue(
        self,
        queue: list[tuple[str, float]],
        agg_df: pd.DataFrame | None,
        sector_exposure: dict[str, float],
        purchased: list[str],
        failed: list[str],
        skipped: list[str],
        holdings: dict | None = None,
        portfolio_value: float = 0.0,
        log_ctx: dict[str, tuple] | None = None,
    ) -> None:
        max_ws = RISK_LIMITS["max_whole_share_buys_per_run"]
        max_ws_mult = RISK_LIMITS["max_whole_share_allocation_multiplier"]
        min_order = RISK_LIMITS["min_order_amount"]
        ws_count = 0

        def record(sym, reason, risk_ok=None, amount=0.0):
            # Risk in the final decision row describes the whole-share proposal.
            # The earlier fractional approval stays separate on the shadow row.
            ctx = (log_ctx or {}).get(sym)
            if ctx is None:
                return
            row, sent, proposed, regime, rank = ctx
            self._log_candidate(
                sym,
                row,
                "BUY" if amount else "SKIP",
                amount > 0,
                reason,
                sent,
                risk_ok,
                reason if risk_ok is False else "",
                proposed,
                amount,
                regime,
                rank,
                agg_df,
            )

        for idx, (symbol, alloc) in enumerate(queue):
            if ws_count >= max_ws:
                logger.info(f"Whole-share limit ({max_ws}) reached — remaining queue skipped")
                for sym, _ in queue[idx:]:
                    record(sym, "whole_limit")
                skipped.extend(sym for sym, _ in queue[idx:])
                break

            _prow = _symbol_row(agg_df, symbol)
            current_price = safe_float(_prow.get("current_price")) if _prow is not None else None

            if not current_price or current_price <= 0:
                logger.warning(f"{symbol}: no price available for whole-share fallback — failing")
                record(symbol, "whole_no_price")
                failed.append(symbol)
                continue

            # Size to the ORIGINAL allocation, not to one share. The fallback used
            # to hard-code quantity 1, so a $40 ladder budget into a $19.41 name was
            # re-checked as a $19.41 order and lost to the $30 min_order — while
            # 2 shares ($38.82) fit (2026-09-16 HMY). One share may still overshoot
            # the allocation by up to max_ws_mult (the historical tolerance); more
            # than one share never exceeds it. The broker cash buffer applies to the
            # per-share cost so the order clears the collar hold.
            available_cash = self._broker.get_cash() - self._etf_declined_this_run
            unit_cost = current_price * (1.0 + self._cash_buffer)
            budget = min(alloc, available_cash)
            quantity = int(budget // unit_cost)
            if quantity < 1:
                max_alloc = alloc * max_ws_mult
                if unit_cost <= max_alloc and unit_cost <= available_cash:
                    quantity = 1
                else:
                    logger.warning(
                        f"{symbol}: one share ${current_price:.2f} exceeds "
                        f"{max_ws_mult}× original alloc ${max_alloc:.2f} or cash "
                        f"${available_cash:.2f} — skipping whole-share fallback"
                    )
                    record(symbol, "whole_cash_limit")
                    skipped.append(symbol)
                    continue
            order_amount = quantity * current_price
            if order_amount < min_order:
                logger.info(
                    f"Whole-share {symbol}: {quantity} share(s) = ${order_amount:.2f} "
                    f"below min_order_amount ${min_order:.2f} — skipping"
                )
                record(symbol, "whole_below_minimum")
                skipped.append(symbol)
                continue

            if holdings is not None:
                _d = self._risk.can_buy(
                    symbol,
                    order_amount,
                    holdings,
                    agg_df,
                    portfolio_value,
                    available_cash,
                    sector_exposure,
                    cash_buffer_pct=self._cash_buffer,
                )
                if not _d.approved:
                    logger.info(f"Whole-share {symbol} blocked by risk re-check: {_d.reason}")
                    record(symbol, _d.reason, False)
                    skipped.append(symbol)
                    continue
                # Position/sector caps may have trimmed the allocation: honour them
                # by dropping shares, never by exceeding the approved amount.
                if _d.adjusted_allocation < order_amount - 1e-9:
                    quantity = int(_d.adjusted_allocation // current_price)
                    order_amount = quantity * current_price
                    if quantity < 1 or order_amount < min_order:
                        logger.info(
                            f"Whole-share {symbol}: risk-trimmed to ${_d.adjusted_allocation:.2f} "
                            f"= {quantity} share(s) — below min_order, skipping"
                        )
                        record(symbol, "whole_trim_below_minimum", True)
                        skipped.append(symbol)
                        continue

            logger.info(
                f"Whole-share {symbol}: {quantity} × ${current_price:.2f} = ${order_amount:.2f} "
                f"(alloc ${alloc:.2f}, cash ${available_cash:.2f})"
            )
            if self._broker.buy_whole(symbol, quantity).success:
                purchased.append(symbol)
                ws_count += 1
                self._record_buy(symbol)
                self._update_local_exposures_after_buy(
                    symbol, order_amount, agg_df, sector_exposure
                )
                record(symbol, "", True if holdings is not None else None, order_amount)
            else:
                record(symbol, "whole_failed", True if holdings is not None else None)
                failed.append(symbol)

    # ------------------------------------------------------------------
    # Decision logging
    # ------------------------------------------------------------------

    def _log_candidate(
        self,
        symbol: str,
        row: pd.Series,
        state: str,
        selected: bool,
        skip_reason: str,
        sentiment: dict | None,
        risk_ok: bool | None,
        risk_reason: str,
        proposed_alloc: float,
        final_alloc: float,
        regime: str,
        rank: int,
        agg_df,
    ) -> None:
        try:
            observe(
                "shadow_step",
                rank=rank,
                symbol=symbol,
                stage="selected"
                if selected
                else "risk_block"
                if risk_ok is False
                else skip_reason.partition(":")[0],
                risk_check_passed=risk_ok,
                proposed_allocation=proposed_alloc,
                final_allocation=final_alloc,
            )
            from portfolio.decision_logger import log_candidate_decision

            log_candidate_decision(
                symbol=symbol,
                row=row,
                decision_state=state,
                selected_bool=selected,
                skipped_bool=not selected,
                skip_reason=skip_reason,
                sentiment_result_dict=sentiment,
                risk_check_passed=risk_ok,
                risk_check_fail_reason=risk_reason,
                proposed_allocation=proposed_alloc,
                final_allocation=final_alloc,
                regime=regime,
                candidate_rank=rank,
                agg_df=agg_df,
            )
        except Exception as exc:
            logger.debug("Candidate log failed for %s: %s", symbol, exc)

    def _log_all_holding_decisions(
        self,
        all_evaluated: dict,
        sold: set,
        held_on_sentiment: set,
        regime: str,
        bc_df,
        agg_df,
    ) -> None:
        try:
            from portfolio.decision_logger import log_holding_decision
        except Exception as exc:
            logger.debug("decision_logger not available: %s", exc)
            return

        for symbol, info in all_evaluated.items():
            try:
                _bc = _symbol_row(bc_df, symbol)
                bc_row = None if _bc is None else _bc.to_dict()

                log_holding_decision(
                    symbol=symbol,
                    holding=info["data"],
                    metrics_row=info["metrics_row"],
                    raw_decision=info["decision"],
                    executed=(symbol in sold),
                    order_id=None,
                    regime=regime,
                    buy_context_row=bc_row,
                    agg_df=agg_df,
                    soft_sell_held=(symbol in held_on_sentiment),
                    archetype_result=info.get("archetype_result"),
                )
            except Exception as exc:
                logger.debug("Outcome log failed for %s: %s", symbol, exc)

    # ------------------------------------------------------------------
    # Sell helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _dae_soft_exit_verdict(
        symbol: str,
        holding: dict,
        metrics_row,
        decision: dict,
        peak_price: float | None,
        bc_df,
        agg_df,
    ) -> tuple[str, str]:
        """(action, reason) from the Decision Adjustment Engine for a soft thesis exit.

        "EXIT" means sell in full; REVIEW / WATCH / HARVEST / TRIM mean the position
        is not force-sold here (profit-taking stays with the harvest/trim rules, as
        in the simulator). Any failure returns EXIT — the engine can only veto a
        sell, never block one by crashing.
        """
        try:
            from portfolio.decision_adjustment_engine import (
                DecisionAdjustmentEngine,
                build_decision_input,
            )
            from portfolio.decision_logger import _universe_rank_pct
            from portfolio.exit_analysis import compute_exit_analysis

            # Exit analysis reads `current_price`; broker holdings carry `price`.
            _h = dict(holding)
            _h.setdefault("current_price", _h.get("price"))
            bc_row = None
            if bc_df is not None and not bc_df.empty and "symbol" in bc_df.columns:
                _m = bc_df[bc_df["symbol"] == symbol]
                if not _m.empty:
                    bc_row = _m.iloc[-1].to_dict()
            rank_now = _universe_rank_pct(symbol, agg_df)
            exit_analysis = compute_exit_analysis(
                symbol=symbol,
                holding=_h,
                metrics=metrics_row,
                buy_context=bc_row,
                peak_price=peak_price,
                universe_rank_pct=rank_now,
            )
            inp = build_decision_input(
                raw_action="EXIT",
                raw_reason=str(decision.get("reason", "")),
                holding=_h,
                metrics=metrics_row,
                buy_context=bc_row,
                exit_analysis=exit_analysis,
                exit_severity="soft",
                exit_type="thesis_exit",
            )
            inp.rank_pct_now = rank_now
            out = DecisionAdjustmentEngine().adjust(inp)
            return str(out.action), str(out.adjustment_reason or out.diagnostic_summary or "")
        except Exception as exc:
            logger.warning(f"Decision adjustment failed for {symbol} — selling as signalled: {exc}")
            return "EXIT", ""

    def _get_pending_sell_symbols(self) -> set[str]:
        try:
            pending: set[str] = set()
            for order in self._broker.get_open_orders():
                if order.get("side") != "sell":
                    continue
                # partially_filled still has the remaining shares committed.
                if order.get("state") not in (
                    "confirmed",
                    "queued",
                    "unconfirmed",
                    "partially_filled",
                ):
                    continue
                # Raw order payloads carry an instrument URL, NOT a symbol key —
                # order.get("symbol") is always None, which silently emptied this
                # guard and let later iterations re-attempt every queued sell
                # ("Not enough shares to sell"). Resolve the URL when needed.
                sym = order.get("symbol")
                if not sym and order.get("instrument"):
                    resolver = getattr(self._broker, "resolve_instrument_symbol", None)
                    if resolver is not None:
                        sym = resolver(order["instrument"])
                if sym:
                    pending.add(sym)
            return pending
        except Exception as exc:
            logger.warning(f"Could not fetch open sell orders: {exc}")
            return set()

    def _purchases_off(self) -> str | None:
        """Why nothing may be bought right now, or None. The one place that knows the reasons."""
        if self._holdings_short:
            return "Holdings list incomplete"
        if getattr(self._broker, "cash_unknown", False) is True:
            return "Cash unknown"
        return None

    def _purchases_blocked(self) -> bool:
        """The same as a yes or no, and loud."""
        if not (why := self._purchases_off()):
            return False
        logger.error(f"{why}; no purchases made on it. Sell checks still run.")
        observe("outcome", status="BLOCKED", reason=f"{why}; no purchases made on it")
        return True

    def _keep_fund_money(self, harvest_proceeds: float, trim_proceeds: float) -> None:
        """Sale money meant for funds while purchases are off: nothing is bought with it now, and
        stocks do not get it either. The sweep may use it if purchases are possible by then."""
        least = HARVEST_PARAMS["min_harvest_amount"]
        to_funds = float(HARVEST_PARAMS.get("harvest_to_etfs_pct", 1.0))
        trim_part = trim_proceeds * EXIT_DECISION_PARAMS["trim_to_etfs_pct"]
        kept = sum(p for p in (harvest_proceeds, trim_part) if p >= least) * to_funds
        if kept > 0:
            self._etf_unfilled_this_run += kept
            logger.error(
                f"{self._purchases_off()}: ${kept:,.2f} of sale money meant for ETFs stay in cash. "
                "If they are not used by the end of this run, the next run treats them as ordinary "
                "cash: the deposit is smaller by that amount, and the usual ETF/stock split applies."
            )

    def _first_look_at_holdings(self) -> dict:
        """The list at the start of a run. Counts the run for positions without a price."""
        from execution.base import ShortHoldings
        from portfolio import unpriced

        self._unpriced = {}
        holdings = _read_holdings(self)
        short = isinstance(holdings, ShortHoldings)
        if short and not holdings.missing:  # the check failed: nothing was learned
            return holdings
        try:
            self._unpriced = unpriced.note(
                holdings.missing if short else {}, _last_prices, ETFS, datetime.date.today()
            )
        except Exception as exc:
            logger.warning(f"Could not count positions without a price: {exc}")
        return holdings

    def _peak_file(self) -> pd.DataFrame | None:
        try:
            return pd.read_csv(self._PEAK_PRICES_CSV)
        except Exception:
            return None

    def _put_back_peaks(self, before: pd.DataFrame | None) -> None:
        """Undo the purge of peaks for names a short holdings list does not show.

        Works on whole rows of the file, so it does not depend on what else a row holds."""
        if before is None or "symbol" not in before.columns:
            return
        after = self._peak_file()
        if after is None or "symbol" not in after.columns:  # no held name was shown
            after = before.iloc[:0]
        gone = before[~before["symbol"].isin(after["symbol"])]
        if len(gone):
            pd.concat([after, gone]).to_csv(self._PEAK_PRICES_CSV, index=False)

    def _etf_ma_sell_check(self, holdings: dict, sold: list[str]) -> None:
        etf_risk = ETF_RISK_PARAMS
        if not etf_risk.get("enabled") or not etf_risk.get("use_ma_filter"):
            return
        if get_current_regime() != "defensive":
            return

        ma_period = etf_risk.get("ma_period", 200)
        try:
            import yfinance as _yf

            for symbol, data in holdings.items():
                if symbol not in ETFS:
                    continue
                qty = float(data.get("quantity", 0))
                if qty <= 0:
                    continue
                hist = _yf.Ticker(symbol).history(period="1y")["Close"]
                if len(hist) < ma_period:
                    continue
                price = float(hist.iloc[-1])
                ma = float(hist.rolling(ma_period).mean().iloc[-1])
                if price < ma:
                    logger.info(
                        f"ETF MA filter: {symbol} ${price:.2f} < {ma_period}d MA ${ma:.2f} "
                        f"(defensive regime) — selling"
                    )
                    if (
                        self._confirm_sale(symbol, f"Sell {qty} shares of {symbol}?")
                        and self._broker.sell(symbol, qty).success
                    ):
                        sold.append(symbol)
        except Exception as e:
            logger.warning(f"ETF MA filter check failed: {e}")

    # ------------------------------------------------------------------
    # Sell cycle
    # ------------------------------------------------------------------

    def sell_cycle(self) -> tuple[list[str], list[str]]:
        """
        Evaluate all holdings for sell conditions.

        Hard sells (stop-loss, yield-trap, quality floor) execute immediately.
        Soft sells (take-profit, weak value) are optionally held by sentiment.
        Trim exits (trim_exit) execute a partial position reduction.
        Sentiment can only override soft sells — never hard sells.
        ETF positions are protected from stock stop-loss logic; they are only
        exited by the ETF MA filter (defensive regime only).

        Returns (sold_full, trimmed_partial) — symbols with full vs partial exits.
        """
        sold: list[str] = []
        trimmed: list[str] = []
        # Resolved once per cycle: defensive regime tightens the stop-loss floor
        # inside SellDecisionEngine.evaluate (regime.defensive.stop_loss_tighten).
        try:
            _sell_regime = get_current_regime()
        except Exception:
            _sell_regime = None

        try:
            holdings = _read_holdings(self)
            peaks_before = self._peak_file() if self._holdings_short else None
            self._broker.enrich_holdings_created_at(holdings)
            self._apply_local_open_dates(holdings)
            if getattr(self._broker, "is_live", True):
                self._save_holdings_csv(holdings)
        except Exception as e:
            logger.error(f"Could not fetch holdings: {e}")
            return sold, trimmed

        agg_df = _read_data_or_none("agg_data")

        peak_rows = self._load_peak_rows()
        # What the trailing stop is judged on; None where an unclear split pauses it.
        peaks: dict[str, float | None] = {s: row.peak for s, row in peak_rows.items()}
        for symbol, data in holdings.items():
            if symbol in ETFS or float(data.get("quantity", 0)) <= 0:
                continue
            current_p = safe_float(data.get("price"))
            if current_p and current_p > 0:
                peak_rows[symbol], peaks[symbol] = peak_store.settle(
                    symbol, peak_rows.get(symbol), data, current_p, datetime.date.today()
                )
        # Drop peaks for names no longer held. A stale peak survives the exit and,
        # on re-entry far below it, arms the trail and fires a hard sell at once.
        # Only purge on a non-empty fetch so a broker outage cannot wipe the store.
        if holdings:
            _held_now = {s for s, d in holdings.items() if float(d.get("quantity", 0) or 0) > 0}
            peak_rows = {s: row for s, row in peak_rows.items() if s in _held_now}
        self._save_peak_rows(peak_rows)

        # Opportunity-cost stall tracking: maintain the per-symbol "last progress"
        # store so SellDecisionEngine can cull dead money (max hold WITHOUT progress).
        # Only active when the feature is enabled — otherwise no store is touched
        # (behavior-preserving). First-seen symbols are seeded to today below, so the
        # feature never retroactively culls a long-standing holding on its first run.
        self._put_back_peaks(peaks_before)
        _oc_cfg = EXIT_DECISION_PARAMS.get("opportunity_cost", {}) or {}
        _oc_enabled = bool(_oc_cfg.get("enabled", False))
        _oc_today = datetime.date.today()
        _last_progress: dict[str, datetime.date] = {}
        if _oc_enabled:
            from portfolio.progress_tracker import load_last_progress

            _last_progress = load_last_progress()

        # Consecutive-weak-evaluation streaks for the archetype
        # `thesis_exit_requires_confirmation` switch. Rewritten each run (below) from the
        # symbols still signalling weak, so sold / recovered names drop out.
        _arch_on = ARCHETYPE_PARAMS.get("enabled", False)
        _weak_prev: dict[str, int] = {}
        _weak_next: dict[str, int] = {}
        if _arch_on:
            from portfolio.thesis_confirm_tracker import load_weak_streak

            # rebalance() calls sell_cycle() once per iteration, minutes apart. Read
            # the prior streak once per run: re-reading what the previous iteration
            # just saved let "2 consecutive weak evaluations" complete inside one run.
            if self._weak_prev_run is None:
                self._weak_prev_run = load_weak_streak()
            _weak_prev = self._weak_prev_run
            if self._price_rules_only:  # no score was checked: the counts stay as they are
                _weak_next = dict(_weak_prev)

        pending_sells = self._get_pending_sell_symbols()
        if pending_sells:
            logger.info(
                f"Skipping {len(pending_sells)} symbol(s) with existing open sell orders: "
                f"{sorted(pending_sells)}"
            )

        try:
            from portfolio.buy_context import load_buy_context

            _bc_df = load_buy_context()
        except Exception:
            _bc_df = None

        scanned = 0
        hard_sells: dict[str, dict] = {}
        soft_sells: dict[str, dict] = {}
        _all_evaluated: dict[str, dict] = {}

        # Market-structure enrichment (maintenance_ratio, analyst_buy_pct, etc.) is read
        # from the agg_data block as columns (ETL layer merges it). No live
        # load_market_structure() call at decision time — absent columns degrade
        # gracefully to fundamentals-only classification.
        from data.market_structure import MARKET_STRUCTURE_DF_COLS

        for symbol, data in holdings.items():
            if symbol in ETFS:
                continue
            if float(data.get("quantity", 0)) <= 0:
                continue
            if symbol in pending_sells:
                continue
            if data.get("unpriced"):  # nothing to judge, and no order would find a price
                if symbol in _weak_prev:
                    _weak_next[symbol] = _weak_prev[symbol]
                continue

            scanned += 1

            metrics_row = _symbol_row(agg_df, symbol)

            # Derive archetype policy for this position
            _arch_policy = None
            _arch_result = None
            if ARCHETYPE_PARAMS.get("enabled", False):
                try:
                    _signals = _archetype_signals(symbol, metrics_row, MARKET_STRUCTURE_DF_COLS)
                    _arch_result = classify_archetype(_signals, ARCHETYPE_PARAMS)
                    _arch_policy = _arch_result.policy
                    logger.debug(
                        "%s archetype=%s confidence=%.0f%% drivers=%s",
                        symbol,
                        _arch_result.archetype,
                        _arch_result.confidence * 100,
                        "; ".join(_arch_result.drivers[:2]),
                    )
                except Exception as _exc:
                    logger.warning("Archetype classification failed for %s: %s", symbol, _exc)

            # Update the stall clock: reset to today if the position made progress
            # (fresh high or strong momentum) or is first-seen; else it accrues.
            _stall_days: int | None = None
            if _oc_enabled:
                from portfolio.exit_analysis import is_progress

                _mom = (
                    safe_float(metrics_row.get("momentum_score"))
                    if metrics_row is not None
                    else None
                )
                _progressing = is_progress(
                    safe_float(data.get("price")),
                    peaks.get(symbol),
                    _mom,
                    float(_oc_cfg.get("reclaim_band", 0.03)),
                    float(_oc_cfg.get("progress_momentum_floor", 0.10)),
                )
                if _progressing or symbol not in _last_progress:
                    _last_progress[symbol] = _oc_today
                _stall_days = (_oc_today - _last_progress[symbol]).days

            if self._price_rules_only:
                # The last saved table gives the type and nothing else. Without a row there the
                # type is unknown, and a narrower stop than its own must not sell the name.
                if metrics_row is None or _arch_policy is None:
                    from portfolio.position_archetypes import most_patient_policy

                    _arch_policy = most_patient_policy(ARCHETYPE_PARAMS)
                    logger.warning(f"{symbol}: type unknown, checked against the widest stop")
                metrics_row = None

            decision = evaluate_sell_candidate(
                symbol,
                data,
                metrics_row,
                peak_price=peaks.get(symbol),
                archetype_policy=_arch_policy,
                stall_days=_stall_days,
                weak_streak=_weak_prev.get(symbol, 0),
                regime=_sell_regime,
            )

            # Carry forward the thesis-weak streak; symbols not in a weak streak (sold,
            # recovered, or never weak) simply don't get re-added and so drop from the store.
            _wk_next = decision.get("weak_streak_next")
            if _wk_next:
                _weak_next[symbol] = int(_wk_next)

            _all_evaluated[symbol] = {
                "data": data,
                "metrics_row": metrics_row,
                "decision": decision,
                "archetype_result": _arch_result,
            }

            if not decision["should_sell"]:
                continue

            if decision["severity"] == "hard":
                hard_sells[symbol] = decision
            elif not self._price_rules_only:
                soft_sells[symbol] = decision

        if _oc_enabled:
            from portfolio.progress_tracker import save_last_progress

            save_last_progress(_last_progress)

        if _arch_on:
            from portfolio.thesis_confirm_tracker import save_weak_streak

            if self._holdings_short:  # a name that could not be checked keeps its count
                _weak_next |= {s: n for s, n in _weak_prev.items() if s not in holdings}
            save_weak_streak(_weak_next)

        logger.info(
            f"Sell scan: {scanned} holdings scanned | "
            f"{len(hard_sells)} hard | {len(soft_sells)} soft | "
            f"{scanned - len(hard_sells) - len(soft_sells)} no-action"
        )

        if not self._price_rules_only:
            self._etf_ma_sell_check(holdings, sold)

        # Weak-score (thesis) exits go through the Decision Adjustment Engine before
        # anything is sold. The simulator has always gated them this way, so the exit
        # floors were tuned and validated against a hold rule live never executed:
        # the engine ran only in the ledger, after the order (2026-11: GOOGL and NFLX
        # sold with quality above strong_quality_review_floor).
        dae_held: set[str] = set()
        for symbol in list(soft_sells):
            if soft_sells[symbol].get("exit_type") != "thesis_exit":
                continue
            _ev = _all_evaluated[symbol]
            _action, _why = self._dae_soft_exit_verdict(
                symbol,
                _ev["data"],
                _ev["metrics_row"],
                soft_sells[symbol],
                peaks.get(symbol),
                _bc_df,
                agg_df,
            )
            if _action != "EXIT":
                logger.info(
                    f"HOLD {symbol} — soft exit downgraded to {_action} by decision "
                    f"adjustment: {_why} | raw: {soft_sells[symbol]['reason']}"
                )
                dae_held.add(symbol)
                del soft_sells[symbol]

        for symbol, decision in hard_sells.items():
            pct = decision.get("percent_change")
            pct_str = f" | P/L={pct:.1%}" if pct is not None else ""
            logger.info(f"HARD SELL {symbol} | {decision['reason']}{pct_str}")
            quantity = float(holdings[symbol].get("quantity", 0))
            if (
                self._confirm_sale(symbol, f"Sell {quantity} shares of {symbol}?")
                and self._broker.sell(symbol, quantity).success
            ):
                sold.append(symbol)
                self._record_sell_event(symbol, was_loss=(pct is not None and pct < 0))
                log_exit_proceeds(
                    symbol,
                    safe_float(holdings[symbol].get("equity"), 0.0) or 0.0,
                    etf_pct=0.0,
                    notes=decision.get("reason"),
                )

        held_on_sentiment: set[str] = set()
        sentiment_results: dict[str, dict] = {}

        if soft_sells:
            if self._use_sentiment:
                soft_df = pd.DataFrame(
                    [{"symbol": sym, **{k: None for k in METRIC_KEYS}} for sym in soft_sells]
                )
                stocks_data = self._build_stocks_data(soft_df, action="sell")
                # One verdict per symbol per run. rebalance() re-runs sell_cycle()
                # every iteration; re-asking let a HOLD become the minimum of several
                # noisy draws (2026-05-29: five names asked four times, 2 minutes apart).
                _scache = self._sentiment_run_cache
                sentiment_results = {
                    item["symbol"]: _scache[("sell", item["symbol"])]
                    for item in stocks_data
                    if ("sell", item["symbol"]) in _scache
                }
                _to_query = [
                    item for item in stocks_data if ("sell", item["symbol"]) not in _scache
                ]
                if sentiment_results:
                    observe("sentiment_cache", count=len(sentiment_results))
                    logger.info(
                        f"Sentiment cache: reusing {len(sentiment_results)} sell verdict(s) "
                        f"from earlier this run: {sorted(sentiment_results)[:10]}"
                    )
                if _to_query:
                    try:
                        from data.sentiment import (
                            get_batch_sentiment_recommendations,
                            is_api_error_sentinel,
                        )

                        _fresh = get_batch_sentiment_recommendations(
                            _to_query,
                            action="sell",
                            regime=_sell_regime or get_current_regime(),
                        )
                        for _s, _r in _fresh.items():
                            if not is_api_error_sentinel(_r):
                                _scache[("sell", _s)] = _r
                        sentiment_results.update(_fresh)
                    except Exception:
                        logger.error(
                            "Batch sentiment failed for soft sells — executing all", exc_info=True
                        )

                for sym, result in sentiment_results.items():
                    action = result.get("action")
                    sentiment = result.get("sentiment")
                    confidence = result["confidence"]

                    bullish_hold = (
                        action == "HOLD"
                        and sentiment == "bullish"
                        and confidence >= CONFIDENCE_THRESHOLD
                    )
                    high_conf_hold = (
                        action == "HOLD" and confidence >= SELL_SENTIMENT_OVERRIDE_CONFIDENCE
                    )

                    if bullish_hold or high_conf_hold:
                        logger.info(
                            f"HOLD {sym} — sentiment overrides soft sell "
                            f"({confidence}% {sentiment}): {result['reasoning']}"
                        )
                        held_on_sentiment.add(sym)
                    else:
                        reason = (
                            f"confidence {confidence}% below threshold"
                            if action == "HOLD"
                            else f"action={action}"
                        )
                        logger.info(
                            f"SOFT SELL proceeds {sym} — {reason} "
                            f"sentiment={sentiment} ({confidence}%): {result['reasoning']}"
                        )

            harvest_proceeds = 0.0
            trim_proceeds = 0.0

            for symbol, decision in soft_sells.items():
                if symbol in held_on_sentiment:
                    continue

                pct = decision.get("percent_change")
                pct_str = f" | P/L={pct:.1%}" if pct is not None else ""
                quantity = float(holdings[symbol].get("quantity", 0))
                exit_type = decision.get("exit_type")

                if exit_type == "trim_exit":
                    # --- Partial exit: sell trim_fraction of position ---
                    frac = decision.get("trim_fraction") or EXIT_DECISION_PARAMS["trim_fraction"]
                    sell_qty = round(quantity * frac, 6)
                    remain = quantity - sell_qty
                    equity = safe_float(holdings[symbol].get("equity"), 0.0) or 0.0
                    logger.info(
                        f"TRIM {symbol} | selling {sell_qty:.4f} / {quantity:.4f} shares "
                        f"({frac:.0%}) | {decision['reason']}{pct_str}"
                    )
                    if (
                        sell_qty > 0
                        and self._confirm_sale(
                            symbol,
                            f"Trim {sell_qty:.4f} shares of {symbol} "
                            f"({frac:.0%}, keeping {remain:.4f})?",
                        )
                        and self._broker.sell(symbol, sell_qty).success
                    ):
                        trimmed.append(symbol)
                        trim_proceeds += equity * frac
                        self._record_sell_event(symbol, was_loss=False)
                        log_trim_proceeds(
                            symbol,
                            equity * frac,
                            etf_pct=EXIT_DECISION_PARAMS["trim_to_etfs_pct"],
                            notes=decision.get("reason"),
                        )
                        logger.info(
                            f"TRIM executed {symbol}: sold {sell_qty:.4f} "
                            f"shares, {remain:.4f} remain | proceeds ${equity * frac:.2f}"
                        )
                else:
                    # --- Full exit ---
                    logger.info(f"SOFT SELL {symbol} | {decision['reason']}{pct_str}")
                    if (
                        self._confirm_sale(symbol, f"Sell {quantity} shares of {symbol}?")
                        and self._broker.sell(symbol, quantity).success
                    ):
                        sold.append(symbol)
                        self._record_sell_event(symbol, was_loss=(pct is not None and pct < 0))
                        _equity = safe_float(holdings[symbol].get("equity"), 0.0) or 0.0
                        if exit_type == "harvest_exit":
                            harvest_proceeds += _equity
                            log_harvest_proceeds(
                                symbol,
                                _equity,
                                etf_pct=HARVEST_PARAMS["harvest_to_etfs_pct"],
                                notes=decision.get("reason"),
                            )
                        else:
                            log_exit_proceeds(
                                symbol,
                                _equity,
                                etf_pct=0.0,
                                notes=decision.get("reason"),
                            )
            if self._purchases_off():
                self._keep_fund_money(harvest_proceeds, trim_proceeds)
                harvest_proceeds = trim_proceeds = 0.0

            # Route harvest proceeds (take-profit full exits)
            if harvest_proceeds >= HARVEST_PARAMS["min_harvest_amount"]:
                self._route_harvest(harvest_proceeds)

            # Route trim proceeds (partial exits)
            if trim_proceeds >= HARVEST_PARAMS["min_harvest_amount"]:
                trim_to_etfs = EXIT_DECISION_PARAMS["trim_to_etfs_pct"]
                etf_portion = trim_proceeds * trim_to_etfs
                logger.info(
                    f"TRIM proceeds routing: ${trim_proceeds:.2f} total | "
                    f"${etf_portion:.2f} ({trim_to_etfs:.0%}) → ETFs | "
                    f"${trim_proceeds - etf_portion:.2f} retained as active reserve"
                )
                if etf_portion >= HARVEST_PARAMS["min_harvest_amount"]:
                    self._route_harvest(etf_portion)

        # Peaks are NOT dropped here: `sold` means the order was accepted, not
        # filled. An unfilled sell used to lose its peak and come back with the
        # trailing stop disarmed (IONQ 2026-10-14). The purge at the top of the
        # next sell_cycle removes the name once it has actually left holdings.

        self._log_all_holding_decisions(
            all_evaluated=_all_evaluated,
            sold=set(sold) | set(trimmed),
            held_on_sentiment=held_on_sentiment | dae_held,
            regime=get_current_regime(),
            bc_df=_bc_df,
            agg_df=agg_df,
        )

        logger.info(
            f"Sell summary: {scanned} scanned | "
            f"{len(hard_sells)} hard | {len(soft_sells)} soft candidates | "
            f"{len(held_on_sentiment)} held on sentiment | "
            f"{len(sold)} full exits | {len(trimmed)} trims | "
            f"{len(hard_sells) + len(soft_sells) - len(sold) - len(trimmed)} skipped/no-action"
        )
        return sold, trimmed

    # ------------------------------------------------------------------
    # Buy cycle
    # ------------------------------------------------------------------

    def _compute_contribution_split(
        self,
        total_cash: float,
        effective_index_pct: float,
    ) -> tuple[float, float]:
        """
        Split `total_cash` between ETF and active sleeves.

        When `proportional_deficit_routing` is enabled:
          - If the ETF sleeve is within ±drift_tolerance_pct of target → normal proportional split.
          - If ETF is overweight beyond tolerance → route ALL cash to active.
          - If ETF is underweight beyond tolerance → route ALL cash to ETF.

        This allows a legacy ETF-heavy portfolio to converge toward target weight via
        contributions without force-selling ETF lots (no tax event, no turnover).
        Falls back to proportional split on any error.
        """
        rb = REBALANCE_PARAMS
        if not rb.get("proportional_deficit_routing"):
            etf_amt = total_cash * effective_index_pct
            return etf_amt, total_cash - etf_amt

        drift_tol = float(rb.get("drift_tolerance_pct", 0.03))
        try:
            holdings = _read_holdings(self)
            portfolio_equity = self._broker.get_portfolio_value()
            if portfolio_equity > 0:
                current_etf = _etf_equity(holdings)
                current_etf_pct = current_etf / portfolio_equity
                drift = current_etf_pct - effective_index_pct

                if drift > drift_tol:
                    # ETF overweight — all new cash goes to active sleeve.
                    logger.info(
                        f"Deficit routing: ETF {current_etf_pct:.1%} is +{drift:.1%} above "
                        f"target {effective_index_pct:.0%} (tolerance ±{drift_tol:.0%}) "
                        f"— routing all ${total_cash:.2f} to active sleeve"
                    )
                    return 0.0, total_cash

                if drift < -drift_tol:
                    # ETF underweight — fill only the deficit, remainder to active.
                    deficit = max(0.0, portfolio_equity * effective_index_pct - current_etf)
                    etf_amt = min(total_cash, deficit)
                    logger.info(
                        f"Deficit routing: ETF {current_etf_pct:.1%} is {drift:.1%} below "
                        f"target {effective_index_pct:.0%} (tolerance ±{drift_tol:.0%}) "
                        f"— filling deficit ${deficit:.2f} with ${etf_amt:.2f}, "
                        f"${total_cash - etf_amt:.2f} to active sleeve"
                    )
                    return etf_amt, total_cash - etf_amt

                logger.info(
                    f"Deficit routing: ETF {current_etf_pct:.1%} within ±{drift_tol:.0%} "
                    f"tolerance — normal {effective_index_pct:.0%}/{1 - effective_index_pct:.0%} split"
                )
        except Exception as exc:
            logger.warning(f"Deficit routing check failed ({exc}) — proportional fallback")

        etf_amt = total_cash * effective_index_pct
        return etf_amt, total_cash - etf_amt

    @staticmethod
    def _resolve_regime_params(regime: str) -> tuple[float, int]:
        """Return (effective_index_pct, effective_max_buys) for the given regime."""
        rp = REGIME_PARAMS
        index_pct = INDEX_PCT
        max_buys = RISK_LIMITS["max_buys_per_rebalance"]
        if regime in ("defensive", "neutral"):
            ovr = rp.get(regime, {})
            if ovr.get("index_pct_override") is not None:
                _ovr_idx = float(ovr["index_pct_override"])
                # A cautious regime may only RAISE the index share. The overrides
                # (0.85 / 0.77) predate index_pct moving to 0.90, so applying them
                # as written grew the stock sleeve to 15-23% exactly when the
                # regime said de-risk (2026-12-17: $2,299 of $9,995 into picks).
                if _ovr_idx >= index_pct:
                    index_pct = _ovr_idx
                else:
                    logger.warning(
                        f"regime.{regime}.index_pct_override={_ovr_idx:.2f} is below "
                        f"index_pct={index_pct:.2f} — ignored (a {regime} regime must not "
                        f"enlarge the active sleeve). Fix the override in config."
                    )
            if ovr.get("max_buys_override") is not None:
                max_buys = int(ovr["max_buys_override"])
        return index_pct, max_buys

    def buy_cycle(
        self,
        df: pd.DataFrame,
        is_first_iteration: bool = True,
        regime: str = "bullish",
        effective_index_pct: float | None = None,
        exit_proceeds: float = 0.0,
    ) -> tuple[list, list, list]:
        """
        Execute buy orders. Returns (purchased, skipped, failed).

        `exit_proceeds` is cash raised by active-sleeve sells earlier in this
        iteration. It stays in the active sleeve (the sleeve ledger records it
        with etf_pct=0, and the simulator recycles proceeds into stocks); only
        the remaining cash is split index/active.

        ETF buys only happen on the first iteration.  On subsequent iterations
        `stock_amount` is the full available cash because the ETF sleeve was
        already funded in iteration 1.
        """
        _eff_idx, effective_max_buys = self._resolve_regime_params(regime)
        if effective_index_pct is None:
            effective_index_pct = _eff_idx
        # Kept fund money is no stock money. Before the split nothing else is unfilled.
        exit_proceeds = max(0.0, float(exit_proceeds or 0.0) - self._etf_unfilled_this_run)
        if self._split_put_off:
            exit_proceeds = self._put_off_proceeds

        if regime == "defensive":
            logger.info(
                f"DEFENSIVE regime: index_pct={effective_index_pct:.0%}  max_buys={effective_max_buys}"
            )
        elif regime == "neutral":
            logger.info(f"NEUTRAL regime: index_pct={effective_index_pct:.0%}")

        total_cash = self._broker.get_cash()
        if self._etf_declined_this_run > 0:
            total_cash = max(0.0, total_cash - self._etf_declined_this_run)
            logger.info(f"${self._etf_declined_this_run:.2f} stay in cash (declined ETF purchase)")

        if is_first_iteration:
            # First pass: split cash between ETF sleeve and active sleeve.
            # Uses deficit-aware routing when proportional_deficit_routing is enabled.
            _recycled = min(max(0.0, float(exit_proceeds or 0.0)), total_cash)
            _kept = min(total_cash - _recycled, self._etf_unfilled_this_run)  # for the sweep
            etf_amount, stock_amount = self._compute_contribution_split(
                total_cash - _recycled - _kept, effective_index_pct
            )
            if self._purchases_blocked():  # read for the split
                self._split_put_off, self._put_off_proceeds = True, exit_proceeds
                return [], [], []
            self._split_put_off = False
            stock_amount += _recycled
            if _recycled > 0:
                logger.info(
                    f"Exit proceeds ${_recycled:.2f} stay in the active sleeve "
                    f"(not re-split {effective_index_pct:.0%} to ETFs)"
                )
            logger.info(
                f"Iter-1 allocation — ETFs ${etf_amount:.2f} ({etf_amount / max(total_cash, 1e-9):.0%}), "
                f"stocks ${stock_amount:.2f} ({stock_amount / max(total_cash, 1e-9):.0%}) "
                f"| cash=${total_cash:.2f}"
            )
            observe(
                "allocation",
                phase="update",
                etf_budget=etf_amount,
                stock_budget=stock_amount,
                remaining_budget=stock_amount,
            )
            if etf_amount > 0 and not (
                self._auto_approve or self._confirm(f"Buy ETFs (${etf_amount:,.2f})?")
            ):
                self._etf_declined_this_run += etf_amount
                self._etfs_declined.update(ETFS)
            elif etf_amount > 0:
                etf_alloc = self._etf_weighted_split(etf_amount, regime)
                if not etf_alloc:
                    logger.info(
                        f"ETF allocations all below min_order "
                        f"${RISK_LIMITS['min_order_amount']:.2f} — skipping ETF buys"
                    )
                else:
                    for etf, amt in etf_alloc.items():
                        try:
                            if self._auto_approve or self._confirm(f"Buy ${amt:,.2f} of {etf}?"):
                                result = self._broker.buy_fractional(etf, amt)
                                if result.success:
                                    logger.info(f"ETF {etf}: {result.state}")
                                else:
                                    self._etf_unfilled_this_run += amt
                                    logger.warning(
                                        f"ETF {etf}: ${amt:.2f} order failed — {result.detail}"
                                    )
                            else:
                                self._etf_declined_this_run += amt
                                self._etfs_declined.add(etf)
                        except Exception as e:
                            self._etf_unfilled_this_run += amt
                            logger.error(f"ETF buy failed for {etf}: {e}")
                    # The open-orders cache was filled before these orders existed;
                    # refresh it so the stock phase's get_cash() subtracts them
                    # (2026-09-16: $360 of unconfirmed ETF orders were invisible and
                    # the stock loop sized against $119.99 of phantom cash).
                    self._broker.clear_orders_cache()
        else:
            # Subsequent iterations: ETF sleeve already funded; all cash is for stocks.
            # Cash left by an ETF order that failed in iteration 1 belongs to the
            # ETF sleeve (the end-of-run sweep retries it), not to stocks
            # (2026-10-21: a rejected $86 SPY buy doubled the stock budget).
            _etf_owed = min(total_cash, max(0.0, self._etf_unfilled_this_run))
            stock_amount = total_cash - _etf_owed
            logger.info(
                f"Iter-N allocation — ${stock_amount:.2f} available for stocks"
                + (
                    f" (${_etf_owed:.2f} held back for unfilled ETF orders)"
                    if _etf_owed
                    else " (ETFs already funded this run)"
                )
            )

        if regime == "defensive":
            logger.info(
                "Defensive regime — skipping individual stock buys "
                "(remaining cash swept to ETFs at end)"
            )
            return [], [], []

        observe(
            "allocation", phase="update", stock_budget=stock_amount, remaining_budget=stock_amount
        )
        if df.empty or stock_amount <= 0:
            logger.warning("No stock picks or no funds for stocks")
            return [], [], []

        df["value_metric"] = pd.to_numeric(df["value_metric"], errors="coerce").fillna(0.0)
        logger.debug("value_metric dtype: %s", df["value_metric"].dtype)
        logger.debug("value_metric max: %s", df["value_metric"].max())
        logger.debug(
            "Top value_metric rows:\n%s",
            df[["symbol", "value_metric"]]
            .sort_values("value_metric", ascending=False)
            .head(10)
            .to_string(index=False),
        )
        # --- Constant gates (not threshold-dependent) ---
        df_eligible = df.copy()

        def funnel(label, count, total=None):
            observe(
                "funnel",
                label=label,
                count=count,
                total=total,
                pass_no=getattr(self, "_report_pass", None),
            )

        funnel("Buy universe", len(df))

        # Active sleeve is for single-company alpha bets. Pooled vehicles (ETF/CEF/MLP/ETN)
        # belong in the ETF/index/harvest sleeves; letting them through here spends
        # alpha budget on wrappers/bonds/index products and breaks live-vs-backtest fidelity.
        if "instrument_type" in df_eligible.columns:
            df_eligible, _fund_syms = _exclude_pooled_vehicles_from_active_candidates(df_eligible)
            funnel("Non-funds", len(df_eligible), len(df))
            if _fund_syms:
                logger.info(
                    "Active-sleeve fund filter: excluded %d pooled vehicles: %s",
                    len(_fund_syms),
                    _fund_syms[:15],
                )
                if df_eligible.empty:
                    logger.warning("No candidates remain after active-sleeve fund filter")
                    return [], df["symbol"].tolist(), []
        # Liquidity pre-filter: the min_liquidity_volume gate is deterministic, so
        # apply it BEFORE candidates consume sentiment-batch slots (RiskManager.can_buy
        # still re-checks per-order as defense-in-depth). Previously illiquid names
        # earned BUY verdicts from Claude and were then skipped every time.
        if "volume" in df_eligible.columns:
            _min_vol = RISK_LIMITS["min_liquidity_volume"]
            _vols = pd.to_numeric(df_eligible["volume"], errors="coerce").fillna(0.0)
            _illiquid = df_eligible.loc[_vols < _min_vol, "symbol"].tolist()
            funnel("Share volume", len(df_eligible) - len(_illiquid), len(df_eligible))
            if _illiquid:
                df_eligible = df_eligible[_vols >= _min_vol].copy()
                logger.info(
                    "Liquidity pre-filter: excluded %d symbols below %s ADV (e.g. %s)",
                    len(_illiquid),
                    f"{_min_vol:,.0f}",
                    _illiquid[:8],
                )
                if df_eligible.empty:
                    logger.warning("No candidates remain after liquidity pre-filter")
                    return [], df["symbol"].tolist(), []
        # Dollar-volume floor (2026-08-06), ANDed with the share gate: share counts
        # are price-skewed — sub-$1 names can pass 500k shares on ~$1.6k/day of real
        # turnover. Names missing dollar_vol_21d fail closed (the ETL's ADV×price
        # fallback fills it for any name with volume + price, so absence means the
        # liquidity picture is genuinely unknown).
        _min_dv = RISK_LIMITS.get("min_dollar_volume", 0.0)
        if _min_dv > 0 and "dollar_vol_21d" in df_eligible.columns:
            _dvs = pd.to_numeric(df_eligible["dollar_vol_21d"], errors="coerce").fillna(0.0)
            _thin = df_eligible.loc[_dvs < _min_dv, "symbol"].tolist()
            funnel("Dollar volume", len(df_eligible) - len(_thin), len(df_eligible))
            if _thin:
                df_eligible = df_eligible[_dvs >= _min_dv].copy()
                logger.info(
                    "Dollar-volume pre-filter: excluded %d symbols below $%s/day (e.g. %s)",
                    len(_thin),
                    f"{_min_dv:,.0f}",
                    _thin[:8],
                )
                if df_eligible.empty:
                    logger.warning("No candidates remain after dollar-volume pre-filter")
                    return [], df["symbol"].tolist(), []
        # Factor floors (candidate_selection.min_quality_score / min_momentum_score)
        # mirror the simulator's candidate gates — see _apply_factor_floors.
        _pre_floor_count = len(df_eligible)
        df_eligible, _floor_excluded = _apply_factor_floors(df_eligible)
        for _key, _gated in _floor_excluded.items():
            funnel(_key, _pre_floor_count - len(_gated), _pre_floor_count)
            logger.info(
                "Factor floor %s: excluded %d symbols (e.g. %s)",
                _key,
                len(_gated),
                _gated[:8],
            )
        if _floor_excluded and df_eligible.empty:
            logger.warning("No candidates remain after factor floors")
            return [], df["symbol"].tolist(), []
        if "strategy_bucket" in df_eligible.columns and CONTRARIAN_PENALTY_PARAMS["enabled"]:
            contrarian_mask = df_eligible["strategy_bucket"] == "contrarian_watchlist"
            contrarian_syms = df_eligible.loc[contrarian_mask, "symbol"].tolist()
            if contrarian_syms:
                _sm = CONTRARIAN_PENALTY_PARAMS["score_multiplier"]
                df_eligible.loc[contrarian_mask, "value_metric"] = (
                    df_eligible.loc[contrarian_mask, "value_metric"] * _sm
                )
                logger.info(
                    f"Contrarian soft penalty ({_sm}×, pos cap "
                    f"{CONTRARIAN_PENALTY_PARAMS['max_position_multiplier']}×): "
                    f"{len(contrarian_syms)} symbols (e.g. {contrarian_syms[:8]})"
                )

        if RELIABILITY_PARAMS["enabled"] and "reliability_score" in df_eligible.columns:
            min_rel = RELIABILITY_PARAMS["min_reliability_score"]
            rel_scores = pd.to_numeric(df_eligible["reliability_score"], errors="coerce").fillna(
                0.0
            )
            low_rel = df_eligible[rel_scores < min_rel]["symbol"].tolist()
            df_eligible = df_eligible[rel_scores >= min_rel].copy()
            funnel("Reliability", len(df_eligible), len(rel_scores))
            if low_rel:
                logger.info(
                    f"Reliability gate ({min_rel:.2f}): excluded {len(low_rel)} "
                    f"low-quality candidates: {low_rel[:10]}"
                )

        if df_eligible.empty:
            logger.warning("No candidates remain after reliability gate")
            return [], df["symbol"].tolist(), []

        # --- Cooldown setup + exemption state ---
        cooldown_days = CANDIDATE_ROTATION_PARAMS["buy_cooldown_days"]
        add_above = CANDIDATE_ROTATION_PARAMS.get("allow_add_to_existing_if_score_above")
        exempt_underweight = CANDIDATE_ROTATION_PARAMS.get(
            "cooldown_exempt_if_active_underweight", False
        )

        # Fetch holdings early for cooldown exemptions (reused below to avoid double API call)
        _early_holdings: dict = {}
        held_symbols: set = set()
        if cooldown_days > 0 and (add_above is not None or exempt_underweight):
            try:
                _early_holdings = _read_holdings(self)
                held_symbols = set(_early_holdings.keys())
            except Exception:
                pass

        if self._purchases_blocked():
            return [], [], []
        active_is_underweight = False
        if exempt_underweight and held_symbols:
            try:
                _pv = self._broker.get_portfolio_value()
                _cash = self._broker.get_cash()
                _etf_val = _etf_equity(_early_holdings)
                _active_pct = (_pv - _cash - _etf_val) / max(_pv, 1.0)
                observe(
                    "allocation",
                    phase="update",
                    equity=_pv,
                    cash=_cash,
                    etf=_etf_val,
                    active=_pv - _cash - _etf_val,
                )
                active_is_underweight = _active_pct < (1.0 - effective_index_pct)
                if active_is_underweight:
                    logger.info(
                        f"Active sleeve underweight ({_active_pct:.1%} vs "
                        f"{1.0 - effective_index_pct:.0%} target) — cooldown exemptions active"
                    )
            except Exception:
                pass

        buy_history = self._load_buy_history() if cooldown_days > 0 else {}
        _today = datetime.date.today()

        # Sell-side cooldowns mirror the backtest (cooldown_days_after_sell /
        # _stopout) so live and sim share exit-then-rebuy discipline. Loss exits
        # (stop-loss / trailing-stop territory) get the longer stopout window.
        # These are UNCONDITIONAL — no underweight/high-conviction exemptions: a
        # name we just stopped out of must not be rebought the same run because
        # the sleeve happens to be underweight.
        from util import BACKTEST_PARAMS as _bp

        _sell_cd = int(_bp.get("cooldown_days_after_sell", 0))
        _stopout_cd = int(_bp.get("cooldown_days_after_stopout", 0))
        sell_history = self._load_sell_history() if (_sell_cd > 0 or _stopout_cd > 0) else {}

        def _apply_cooldown(frame: pd.DataFrame) -> tuple[pd.DataFrame, list]:
            if "symbol" not in frame.columns:
                return frame, []
            cooled_out = []
            sell_blocked = []
            for sym in frame["symbol"].tolist():
                sold = sell_history.get(sym)
                if sold is not None:
                    _cd = _stopout_cd if sold[1] else _sell_cd
                    if _cd > 0 and (_today - sold[0]).days < _cd:
                        sell_blocked.append(sym)
                        continue
                if cooldown_days <= 0 or sym not in buy_history:
                    continue
                if (_today - buy_history[sym]).days >= cooldown_days:
                    continue
                score = float(frame.loc[frame["symbol"] == sym, "value_metric"].iloc[0])
                if add_above is not None and score >= add_above and sym in held_symbols:
                    continue  # high-conviction add-to-existing
                if active_is_underweight and sym in held_symbols:
                    continue  # sleeve underweight — allow topping up held names
                cooled_out.append(sym)
            if sell_blocked:
                logger.info(
                    f"Sell cooldown ({_sell_cd}d sell / {_stopout_cd}d stopout): "
                    f"excluded {len(sell_blocked)} recently-sold symbols: {sell_blocked[:10]}"
                )
            blocked = sell_blocked + cooled_out
            if blocked:
                frame = frame[~frame["symbol"].isin(blocked)].copy()
            return frame, cooled_out

        # --- Fallback threshold ladder ---
        _cs = CANDIDATE_SELECTION_PARAMS
        # Entry gate decoupled from METRIC_THRESHOLD: metric_threshold anchors the
        # EXIT ladder (trim / take-profit floor scaling) and is unreachable as an
        # entry gate under peer-percentile scoring. entry_threshold_override is the
        # explicit live entry rung; null falls back to METRIC_THRESHOLD (legacy).
        _entry_override = _cs.get("entry_threshold_override")
        _primary_thr = float(_entry_override) if _entry_override is not None else METRIC_THRESHOLD
        _raw_fallbacks = _cs.get("fallback_thresholds", [])
        _thresholds = [float(t) for t in _raw_fallbacks] if _raw_fallbacks else [_primary_thr]
        if not _thresholds or _thresholds[0] != _primary_thr:
            _thresholds = [_primary_thr] + _thresholds
        _min_post_cd = int(_cs.get("min_post_cooldown_candidates", 1))

        candidates = pd.DataFrame()
        for _fi, _thr in enumerate(_thresholds):
            _tier = df_eligible[df_eligible["value_metric"] >= _thr].copy()
            funnel(f"Score ≥ {_thr:g}", len(_tier), len(df_eligible))
            if _fi == 0:
                logger.info(f"Pre-filter: {len(df)} → {len(_tier)} stocks (value_metric ≥ {_thr})")
            else:
                logger.info(
                    f"Fallback threshold {_thr}: {len(_tier)} candidates "
                    f"(was starved at {_thresholds[_fi - 1]})"
                )

            if _tier.empty:
                if _fi < len(_thresholds) - 1:
                    continue
                logger.warning(f"No stocks pass value_metric ≥ {_thr} (fallbacks exhausted)")
                return [], df["symbol"].tolist(), []

            before_cooldown = len(_tier)
            _tier, _cooled = _apply_cooldown(_tier)
            funnel("After cooldown", len(_tier), before_cooldown)
            if _cooled:
                logger.info(
                    f"Buy cooldown ({cooldown_days}d): excluded {len(_cooled)} "
                    f"recently-purchased symbols: {_cooled[:10]}"
                )

            if _tier.empty:
                if _fi < len(_thresholds) - 1:
                    logger.info(
                        f"All candidates cooled out at threshold {_thr} — "
                        f"stepping down to {_thresholds[_fi + 1]}"
                    )
                    continue
                logger.warning(
                    "No candidates remain after buy cooldown filter (fallbacks exhausted)"
                )
                return [], df["symbol"].tolist(), []

            if len(_tier) >= _min_post_cd or _fi == len(_thresholds) - 1:
                candidates = _tier
                break

            logger.info(
                f"Only {len(_tier)} candidate(s) post-cooldown at threshold {_thr} "
                f"(min={_min_post_cd}) — stepping down to {_thresholds[_fi + 1]}"
            )

        if candidates.empty:
            logger.warning("No candidates remain after all filters")
            return [], df["symbol"].tolist(), []

        jitter_pct = CANDIDATE_ROTATION_PARAMS["score_jitter_pct"]
        if jitter_pct > 0 and "value_metric" in candidates.columns:
            import numpy as _np

            score_range = candidates["value_metric"].max() - candidates["value_metric"].min()
            if score_range > 0:
                noise = _np.random.uniform(
                    -jitter_pct * score_range, jitter_pct * score_range, len(candidates)
                )
                candidates = candidates.copy()
                candidates["_jittered"] = candidates["value_metric"] + noise
            else:
                candidates["_jittered"] = candidates["value_metric"]
        else:
            candidates["_jittered"] = candidates["value_metric"]

        max_sc = RISK_LIMITS["max_sentiment_candidates"]
        # Always rank: the frame arrives in agg_data (alphabetical) order, and the
        # buy loop, the ladder bench and max_buys all take candidates from the top.
        sort_cols = ["_jittered"] + (
            ["buy_to_sell_ratio"] if "buy_to_sell_ratio" in candidates.columns else []
        )
        _capped = len(candidates) > max_sc
        before_cap = len(candidates)
        candidates = (
            candidates.sort_values(
                sort_cols, ascending=[False] * len(sort_cols), na_position="last"
            )
            .head(max_sc)
            .drop(columns=["_jittered"])
            .copy()
        )
        funnel("Ranked shortlist", len(candidates), before_cap)
        if _capped:
            logger.info(
                f"Candidates capped to {max_sc} (jitter={jitter_pct:.0%}, "
                f"cooldown={cooldown_days}d)"
            )

        holdings = _early_holdings if _early_holdings else _read_holdings(self)
        if self._purchases_blocked():
            return [], [], []
        self._save_holdings_csv(holdings)
        portfolio_value = self._broker.get_portfolio_value()
        agg_df = _read_data_or_none("agg_data")

        # Per-candidate archetype policy (used for enabled/min_score gate + sizing caps).
        # Built once and reused below. Empty dict when archetype management disabled.
        _buy_arch_policies: dict = {}
        if ARCHETYPE_PARAMS.get("enabled", False):
            # Market-structure enrichment is read from the agg_data block (ETL layer
            # merges it as columns). No live load_market_structure() call here — if the
            # columns are absent (stale block), classification degrades gracefully to
            # fundamentals-only, same as before enrichment existed.
            from data.market_structure import MARKET_STRUCTURE_DF_COLS

            _to_drop: list[str] = []
            for _i_idx, _crow in candidates.iterrows():
                _sym_c = _crow["symbol"]
                _signals_c = _archetype_signals(_sym_c, _crow, MARKET_STRUCTURE_DF_COLS)
                try:
                    _ar = classify_archetype(_signals_c, ARCHETYPE_PARAMS)
                    _policy_c = _ar.policy
                except Exception:
                    _policy_c = None
                if _policy_c is None:
                    continue
                _buy_arch_policies[_sym_c] = _policy_c
                # Skip new buys when archetype is disabled (existing holdings still managed by sell side)
                if not _policy_c.enabled:
                    _to_drop.append(_sym_c)
                    continue
                # Hard score gate
                _vm = float(_crow.get("value_metric") or 0.0)
                if _policy_c.min_score_to_buy is not None and _vm < float(
                    _policy_c.min_score_to_buy
                ):
                    _to_drop.append(_sym_c)
                    continue
                # Score multiplier — applied in-place to value_metric so the existing
                # ranking + budget-share logic naturally accounts for it.
                if _policy_c.score_multiplier != 1.0:
                    candidates.loc[candidates["symbol"] == _sym_c, "value_metric"] = _vm * float(
                        _policy_c.score_multiplier
                    )
            if _to_drop:
                logger.info(
                    f"Archetype buy-filter dropped {len(_to_drop)} candidates "
                    f"(disabled/below-min-score): {_to_drop[:10]}"
                )
                candidates = candidates[~candidates["symbol"].isin(_to_drop)].copy()
                funnel("Archetype filter", len(candidates), len(candidates) + len(_to_drop))
                if candidates.empty:
                    logger.warning("No candidates remain after archetype buy-filter")
                    return [], df["symbol"].tolist(), []

        # Allocation pre-check: if even the BEST-scored candidate cannot clear
        # min_order at this budget, no buy can execute — skip the entire sentiment
        # batch (a full Claude batch was previously spent on iterations that were
        # guaranteed to buy nothing, e.g. $162 budget x 12% floor = $19 allocs).
        #
        # Exception — small-budget concentration: when spreading the budget across
        # all candidates drops every per-name allocation below min_order BUT the
        # budget itself can clear at least one order, fund the top-ranked candidates
        # at >= min_order each as a rank-ordered ladder (see _concentrate handling
        # in the buy loop) instead of skipping. (Otherwise small weekly contributions
        # never reach the active sleeve and it drifts below target.) The fallback
        # bench scales with how many min_order buys the budget supports, plus
        # headroom for sentiment rejections.
        cached_results: dict[str, dict] = {}
        to_query = []

        def _capture(status, results):
            return buy_shadow.start(
                candidates,
                results=results,
                cached=cached_results,
                requested=to_query,
                threshold=CONFIDENCE_THRESHOLD,
                status=status,
                regime=str(regime),
                before_cap=before_cap,
                shortlist=min(max_sc, before_cap),
                budget=stock_amount,
                min_order=RISK_LIMITS["min_order_amount"],
                cash_buffer_pct=self._cash_buffer,
                max_buys=effective_max_buys,
                iteration=getattr(self, "_report_pass", None),
            )

        _concentrate = False
        if not candidates.empty:
            _min_order = RISK_LIMITS["min_order_amount"]
            _tv_pre = float(candidates["value_metric"].sum())
            _floor_pre = stock_amount * RISK_LIMITS["min_candidate_allocation_pct"]
            _best_alloc = max(
                max((float(v) / _tv_pre) * stock_amount if _tv_pre > 0 else 0.0, _floor_pre)
                for v in candidates["value_metric"]
            )
            _best_alloc = min(_best_alloc, stock_amount)
            if _best_alloc < _min_order:
                if stock_amount >= _min_order:
                    _concentrate = True
                    # Ladder: how many min_order buys the budget supports, with ~2×
                    # headroom for sentiment rejections (floored so a single-order
                    # budget still keeps a couple of backups).
                    _affordable = max(1, int(stock_amount // _min_order))
                    _bench = min(len(candidates), max(_CONCENTRATE_MIN_BENCH, 2 * _affordable))
                    candidates = candidates.head(_bench).copy()
                    logger.info(
                        f"Per-name allocation ${_best_alloc:.2f} < min order ${_min_order:.2f}, "
                        f"but budget ${stock_amount:.2f} clears ~{_affordable} order(s) — "
                        f"concentrating into a top-ranked ladder "
                        f"(bench {_bench}: {candidates['symbol'].tolist()})."
                    )
                else:
                    logger.info(
                        f"Best possible allocation ${_best_alloc:.2f} < min order "
                        f"${_min_order:.2f} at budget ${stock_amount:.2f} "
                        f"— skipping buy phase (and its sentiment batch)"
                    )
                    _capture("below_minimum", {})
                    return [], candidates["symbol"].tolist(), []

        sentiment_results: dict[str, dict] = {}
        if self._use_sentiment:
            stocks_data = self._build_stocks_data(candidates, action="buy")
            # Per-run cache: a symbol already judged this run keeps its verdict —
            # iterations re-querying identical data wasted tokens and produced
            # nondeterministic flips (BUY 80% -> HOLD 65% a minute apart).
            _cache = getattr(self, "_sentiment_run_cache", None)
            if _cache is None:
                _cache = self._sentiment_run_cache = {}
            cached_results = {
                item["symbol"]: _cache[("buy", item["symbol"])]
                for item in stocks_data
                if ("buy", item["symbol"]) in _cache
            }
            to_query = [item for item in stocks_data if ("buy", item["symbol"]) not in _cache]
            if cached_results:
                observe("sentiment_cache", count=len(cached_results))
                logger.info(
                    f"Sentiment cache: reusing {len(cached_results)} verdict(s) from "
                    f"earlier this run: {sorted(cached_results)[:10]}"
                )
            fresh_results: dict[str, dict] = {}
            if to_query:
                logger.info(f"Running batch sentiment on {len(to_query)} candidates...")
                try:
                    from data.sentiment import (
                        get_batch_sentiment_recommendations,
                        is_api_error_sentinel,
                    )

                    fresh_results = get_batch_sentiment_recommendations(
                        to_query,
                        action="buy",
                        regime=regime,
                    )
                except Exception:
                    logger.error(
                        "Batch sentiment failed — active sleeve undeployed this run; "
                        "leftover cash will be HELD (not swept to ETFs)",
                        exc_info=True,
                    )
                    self._sentiment_failed = True
                    _capture("unavailable", {**cached_results, **fresh_results})
                    return [], candidates["symbol"].tolist(), []
                # The sentiment layer swallows API outages and returns HOLD sentinels
                # instead of raising. If EVERY freshly-queried symbol came back as an
                # API-error sentinel, treat it exactly like the exception path above
                # (partial failures keep normal per-symbol gating).
                if all(
                    is_api_error_sentinel(fresh_results.get(item["symbol"])) for item in to_query
                ):
                    logger.error(
                        "Batch sentiment returned API-error sentinels for all candidates — "
                        "active sleeve undeployed this run; leftover cash will be HELD "
                        "(not swept to ETFs)"
                    )
                    self._sentiment_failed = True
                    _capture("unavailable", {**cached_results, **fresh_results})
                    return [], candidates["symbol"].tolist(), []
                # Cache real verdicts only — sentinels must be retried next iteration.
                for _sym_f, _res_f in fresh_results.items():
                    if not is_api_error_sentinel(_res_f):
                        _cache[("buy", _sym_f)] = _res_f
            sentiment_results = {**cached_results, **fresh_results}

        shadow_declines = _capture(
            "in_progress" if self._use_sentiment else "disabled", sentiment_results
        )
        sector_exposure = (
            self._risk.get_sector_exposure(holdings, agg_df) if portfolio_value > 0 else {}
        )
        _unplaced = _unplaced_value(holdings, agg_df)
        if _unplaced and portfolio_value > 0 and agg_df is not None and "sector" in agg_df.columns:
            for _s in {str(s) for s in agg_df["sector"].dropna()}:
                sector_exposure[_s] = sector_exposure.get(_s, 0.0) + _unplaced
        # Active-sleeve target value. Concentration caps must bind the ACTIVE SLEEVE,
        # not total PV: a 60%/40% cluster/sector cap measured against total PV is
        # ~12×/8× too loose on a ~5%-of-PV sleeve and never binds (and is inert at
        # cold start). Denominating against (1-index_pct)*PV makes them constrain the
        # stock book itself. Mirrored in backtesting/simulator._do_buy.
        active_sleeve_value = max((1.0 - effective_index_pct) * portfolio_value, 0.0)
        if _unplaced and _unplaced >= _sector_room(portfolio_value, active_sleeve_value):
            logger.error(
                f"NO STOCK PURCHASES: positions without a price count as ${_unplaced:,.2f} in every "
                "sector and leave no room. By hand: sell them in the app, or ask Robinhood support "
                "to remove them. Purchases start again once they are gone."
            )

        purchased: list[str] = []
        skipped: list[str] = []
        failed: list[str] = []
        whole_share_queue: list[tuple[str, float]] = []
        _ws_log_ctx: dict[str, tuple] = {}
        allow_ws_fallback = RISK_LIMITS["allow_whole_share_fallback"]
        total_value = candidates["value_metric"].sum()
        buys_made = 0
        _cand_rank = 0
        stock_deployed = 0.0
        sentiment_checked = sentiment_passed = risk_checked = risk_passed = 0
        # Running deployed-to-archetype tally (for max_active_weight sleeve caps)
        _arch_deployed_this_pass: dict[str, float] = {}

        def _size_candidate(symbol, row, cash, *, preview=False):
            # Same ladder and concentration limits in both paths. Only actual
            # proposals may update the live exposure display or order log.
            def emit(*args, **kwargs):
                if not preview:
                    observe(*args, **kwargs)

            info = logger.debug if preview else logger.info
            alloc = (row["value_metric"] / total_value) * cash if total_value else 0
            min_alloc_floor = stock_amount * RISK_LIMITS["min_candidate_allocation_pct"]
            alloc = min(max(alloc, min_alloc_floor), cash)

            # Small-budget concentration ladder: fund this (top-ranked, sentiment-
            # approved) name at >= min_order rather than the below-min_order
            # proportional share. As cash is consumed down the ranks, later names
            # drop below min_order and the loop exits at the cash check above — so
            # the budget concentrates into the top few names. When the remainder
            # after this order could not fund another one, fold it in: stranded
            # stock cash is re-split 90/10 next run and leaks to ETFs. Position /
            # sector caps below still apply; the cash cap in RiskManager.can_buy
            # never pushes an order below min_order when cash covers one.
            if _concentrate:
                alloc = min(max(alloc, RISK_LIMITS["min_order_amount"]), cash)
                if cash - alloc < RISK_LIMITS["min_order_amount"]:
                    alloc = cash

            if (
                row.get("strategy_bucket") == "contrarian_watchlist"
                and CONTRARIAN_PENALTY_PARAMS["enabled"]
            ):
                _ctr_cap = (stock_amount / max(len(candidates), 1)) * CONTRARIAN_PENALTY_PARAMS[
                    "max_position_multiplier"
                ]
                alloc = min(alloc, _ctr_cap)

            # Per-archetype position cap (max_position_multiplier × max_single_position_pct)
            # and sleeve cap (max_active_weight × portfolio_value). Defaults are no-ops.
            _arch_pol = _buy_arch_policies.get(symbol) if _buy_arch_policies else None
            if _arch_pol is not None and portfolio_value > 0:
                if _arch_pol.max_position_multiplier != 1.0:
                    _max_pos_dollars = (
                        RISK_LIMITS["max_single_position_pct"]
                        * portfolio_value
                        * float(_arch_pol.max_position_multiplier)
                    )
                    _cur_pos_val = safe_float(holdings.get(symbol, {}).get("equity")) or 0.0
                    _room_pos = max(0.0, _max_pos_dollars - _cur_pos_val)
                    if alloc > _room_pos:
                        alloc = _room_pos
                if _arch_pol.max_active_weight is not None:
                    _label = _arch_pol.archetype
                    # Current sleeve exposure for this archetype (sum of held-position equity)
                    _sleeve_val = 0.0
                    if held_symbols:
                        for _sym2 in held_symbols:
                            _pol2 = _buy_arch_policies.get(_sym2)
                            if _pol2 is not None and _pol2.archetype == _label:
                                _sleeve_val += (
                                    safe_float(holdings.get(_sym2, {}).get("equity")) or 0.0
                                )
                    _sleeve_cap_dollars = portfolio_value * float(_arch_pol.max_active_weight)
                    _running = _arch_deployed_this_pass.get(_label, 0.0)
                    _room_sleeve = max(0.0, _sleeve_cap_dollars - _sleeve_val - _running)
                    if alloc > _room_sleeve:
                        alloc = _room_sleeve

            if alloc < RISK_LIMITS["min_order_amount"]:
                info(f"Skipping {symbol}: archetype cap reduced alloc below min_order")
                return alloc, "archetype_cap"

            # ── Cluster concentration enforcement (config-gated) ──────────────
            from util import CONCENTRATION_LIMIT_PARAMS as _CLP

            if (
                _CLP["enabled"]
                and not _CLP["warn_only"]
                and _CLP["apply_to"]["active_sleeve"]
                and getattr(self, "_cluster_report", None) is not None
            ):
                from portfolio.exposure.cluster_enforcement import (
                    cluster_buy_decision,
                    current_cluster_weight,
                )

                _cluster_lookup = self._cluster_report.universe_cluster_lookup
                _cluster_id_for_log = _cluster_lookup.get(symbol)
                if _cluster_id_for_log is not None and active_sleeve_value > 0:
                    # Weight is measured against the active-sleeve target, not total PV.
                    _cluster_cw = current_cluster_weight(
                        holdings,
                        _cluster_lookup,
                        active_sleeve_value,
                        _cluster_id_for_log,
                    )
                    _cluster_cw += _unplaced / active_sleeve_value
                    _cluster_limit = float(_CLP["max_cluster_weight"])
                    _cluster_decision, _new_alloc, _cluster_block_reason = cluster_buy_decision(
                        symbol=symbol,
                        cluster_id=_cluster_id_for_log,
                        current_weight=_cluster_cw,
                        alloc=alloc,
                        portfolio_value=active_sleeve_value,
                        cluster_limit=_cluster_limit,
                        enforcement_cfg=_CLP["enforcement"],
                        min_order_amount=RISK_LIMITS["min_order_amount"],
                        # The underweight exemption is NOT applied to the per-cluster cap:
                        # building the sleeve toward target is fine, but it must not be
                        # built up concentrated in one cluster (the cold-start gap).
                        is_underweight=False,
                    )
                    emit(
                        "allocation",
                        phase="update",
                        last_cluster_check=f"{symbol} · {_cluster_id_for_log} · {_cluster_cw:.1%} / {_cluster_limit:.1%} · {_cluster_decision}",
                    )
                    if _cluster_decision == "blocked":
                        info(
                            "Skipping %s: %s",
                            symbol,
                            _cluster_block_reason,
                        )
                        return alloc, f"cluster_cap: {_cluster_block_reason}"
                    if _cluster_decision == "downsized":
                        info(
                            "%s: cluster_cap downsized $%.2f → $%.2f",
                            symbol,
                            alloc,
                            _new_alloc,
                        )
                        alloc = _new_alloc

            # ── GICS sector concentration cap (active-sleeve relative) ────────
            # max_sector_weight (concentration_limits) was previously enforced only
            # in warning logs. Enforce it here against the active-sleeve target so a
            # single sector (shipping/banks/REITs) can't dominate the stock book.
            # "Unknown"/blank sectors are skipped: the running sector_exposure dict
            # buckets the ETF sleeve under "Unknown", so capping it is meaningless
            # (the cluster cap + can_buy's max_sector_pct still apply to those names).
            if (
                _CLP["enabled"]
                and not _CLP["warn_only"]
                and _CLP["apply_to"]["active_sleeve"]
                and active_sleeve_value > 0
                and alloc > 0
            ):
                _sec = self._candidate_sector(symbol, row, agg_df)
                _max_sec_w = float(_CLP["max_sector_weight"])
                if _sec and _sec != "Unknown" and _max_sec_w > 0:
                    # Same cap math as the cluster cap — reuse the tested pure function
                    # with the sector label as the "cluster" and the sector weight cap.
                    from portfolio.exposure.cluster_enforcement import cluster_buy_decision

                    _cur_sec_w = sector_exposure.get(_sec, 0.0) / active_sleeve_value
                    _sec_decision, _sec_alloc, _sec_reason = cluster_buy_decision(
                        symbol=symbol,
                        cluster_id=_sec,
                        current_weight=_cur_sec_w,
                        alloc=alloc,
                        portfolio_value=active_sleeve_value,
                        cluster_limit=_max_sec_w,
                        enforcement_cfg=_CLP["enforcement"],
                        min_order_amount=RISK_LIMITS["min_order_amount"],
                        is_underweight=False,
                    )
                    emit(
                        "allocation",
                        phase="update",
                        last_sector_check=f"{symbol} · {_sec} · {_cur_sec_w:.1%} / {_max_sec_w:.1%} · {_sec_decision}",
                    )
                    if _sec_decision == "blocked":
                        info(
                            "Skipping %s: sector_cap %r would exceed %.0f%% of active sleeve (%s)",
                            symbol,
                            _sec,
                            _max_sec_w * 100,
                            _sec_reason,
                        )
                        return alloc, f"sector_cap: {_sec}"
                    if _sec_decision == "downsized":
                        info(
                            "%s: sector_cap %r downsized $%.2f → $%.2f (≤ %.0f%% of active sleeve)",
                            symbol,
                            _sec,
                            alloc,
                            _sec_alloc,
                            _max_sec_w * 100,
                        )
                        alloc = _sec_alloc
            return alloc, ""

        def _log_skip(skip_reason: str, risk_ok: bool | None = None, risk_reason: str = "") -> None:
            """Ledger a SKIP for the candidate the buy loop is currently on."""
            self._log_candidate(
                symbol,
                row,
                "SKIP",
                False,
                skip_reason,
                _sent_result,
                risk_ok,
                risk_reason,
                alloc,
                0.0,
                regime,
                _cand_rank,
                agg_df,
            )

        for _, row in candidates.iterrows():
            _cand_rank += 1

            if buys_made >= effective_max_buys:
                logger.info(
                    f"Reached max_buys limit ({effective_max_buys}) for regime={regime} — stopping"
                )
                _done = set(purchased) | set(skipped) | set(failed)
                _queued = {s for s, _ in whole_share_queue}
                remaining_syms = []
                for _rk, (_, _r) in enumerate(candidates.iterrows(), start=1):
                    _sym = _r["symbol"]
                    if _sym in _done or _sym in _queued:
                        continue
                    remaining_syms.append(_sym)
                    if _rk < _cand_rank:  # already evaluated (e.g. manual decline)
                        continue
                    # Each skipped name is logged with its OWN row and rank.
                    self._log_candidate(
                        _sym,
                        _r,
                        "SKIP",
                        False,
                        "max_buys_limit",
                        sentiment_results.get(_sym),
                        None,
                        "",
                        0.0,
                        0.0,
                        regime,
                        _rk,
                        agg_df,
                    )
                skipped.extend(remaining_syms)
                break

            symbol = row["symbol"]
            _sent_result = sentiment_results.get(symbol) if sentiment_results else None
            remaining_stock = max(0.0, stock_amount - stock_deployed)
            observe("shadow_step", symbol=symbol, rank=_cand_rank, cash_before=remaining_stock)
            _raw_alloc = (row["value_metric"] / total_value) * remaining_stock if total_value else 0
            _min_floor = stock_amount * RISK_LIMITS["min_candidate_allocation_pct"]
            alloc = min(max(_raw_alloc, _min_floor), remaining_stock)

            if sentiment_results:
                sentiment_checked += 1
                _sent: dict = sentiment_results.get(
                    symbol,
                    {
                        "action": "HOLD",
                        "sentiment": "neutral",
                        "confidence": 0.0,
                        "reasoning": "No result",
                    },
                )
                logger.info(
                    f"{'=' * 60}\nBUY {symbol} | action={_sent.get('action')} "
                    f"sentiment={_sent.get('sentiment')} {_sent['confidence']:.1f}% | "
                    f"{_sent['reasoning']}\n{'=' * 60}"
                )
                if _sent.get("action") != "BUY" or _sent["confidence"] < CONFIDENCE_THRESHOLD:
                    logger.info(f"Skipping {symbol}")
                    if _cand_rank in shadow_declines:
                        buy_shadow.preview(
                            rank=_cand_rank,
                            symbol=symbol,
                            row=row,
                            size=_size_candidate,
                            cash=remaining_stock,
                            holdings=holdings,
                            agg_df=agg_df,
                            portfolio_value=portfolio_value,
                            sector_exposure=sector_exposure,
                            remaining=len(candidates) - _cand_rank + 1,
                            buffer=self._cash_buffer,
                            cluster_report=getattr(self, "_cluster_report", None),
                            check_wash=self._check_wash_sale_risk
                            if DIVIDEND_PARAMS.get("block_rebuy_on_wash_sale_risk")
                            else None,
                        )
                    _log_skip("sentiment_gate")
                    skipped.append(symbol)
                    continue
                sentiment_passed += 1

            cash = max(0.0, stock_amount - stock_deployed)
            if cash < RISK_LIMITS["min_order_amount"]:
                logger.info(
                    f"Stock budget ${cash:.2f} below min order "
                    f"${RISK_LIMITS['min_order_amount']:.2f} — exiting buy loop"
                )
                _log_skip("cash_limit")
                break

            alloc, blocked = _size_candidate(symbol, row, cash)
            if blocked:
                _log_skip(blocked)
                skipped.append(symbol)
                continue
            _arch_pol = _buy_arch_policies.get(symbol) if _buy_arch_policies else None

            n_remaining = len(candidates) - (_cand_rank - 1)
            risk_checked += 1
            _buy_dec = self._risk.can_buy(
                symbol,
                alloc,
                holdings,
                agg_df,
                portfolio_value,
                cash,
                sector_exposure,
                n_remaining_candidates=n_remaining,
                cash_buffer_pct=self._cash_buffer,
            )
            ok, reason, adj_alloc = (
                _buy_dec.approved,
                _buy_dec.reason,
                _buy_dec.adjusted_allocation,
            )
            if not ok:
                logger.info(f"Skipping {symbol}: {reason}")
                _log_skip(reason, risk_ok=False, risk_reason=reason)
                skipped.append(symbol)
                continue
            risk_passed += 1

            wash_warning = self._check_wash_sale_risk(symbol)
            if wash_warning:
                if DIVIDEND_PARAMS.get("block_rebuy_on_wash_sale_risk"):
                    logger.warning(f"Blocking buy {symbol} — {wash_warning}")
                    _log_skip(f"wash_sale: {wash_warning}", risk_ok=True)
                    skipped.append(symbol)
                    continue
                logger.warning(f"TAX WARNING — {wash_warning}")

            try:
                if self._auto_approve or self._confirm(
                    f"Buy ${adj_alloc:,.2f} of {symbol}? "
                    f"({row['value_metric'] / total_value:.1%} of stock budget)"
                ):
                    _frac_result = self._broker.buy_fractional(symbol, adj_alloc)
                    ok_frac, detail = _frac_result.success, _frac_result.detail
                    if ok_frac:
                        purchased.append(symbol)
                        buys_made += 1
                        stock_deployed += adj_alloc
                        observe(
                            "allocation",
                            phase="update",
                            remaining_budget=max(0, stock_amount - stock_deployed),
                        )
                        if _arch_pol is not None:
                            _arch_deployed_this_pass[_arch_pol.archetype] = (
                                _arch_deployed_this_pass.get(_arch_pol.archetype, 0.0) + adj_alloc
                            )
                        self._record_buy(symbol)
                        self._update_local_exposures_after_buy(
                            symbol, adj_alloc, agg_df, sector_exposure
                        )
                        self._log_candidate(
                            symbol,
                            row,
                            "BUY",
                            True,
                            "",
                            _sent_result,
                            True,
                            "",
                            alloc,
                            adj_alloc,
                            regime,
                            _cand_rank,
                            agg_df,
                        )
                        time.sleep(0.5)
                    elif allow_ws_fallback:
                        logger.warning(
                            f"{symbol}: fractional failed ({detail}) — queued for whole-share fallback"
                        )
                        observe(
                            "shadow_step",
                            rank=_cand_rank,
                            symbol=symbol,
                            route="whole",
                            fractional_risk_passed=True,
                            stage="queued",
                        )
                        whole_share_queue.append((symbol, adj_alloc))
                        _ws_log_ctx[symbol] = (row, _sent_result, alloc, regime, _cand_rank)
                    else:
                        logger.warning(f"{symbol}: fractional failed ({detail}) — skipping")
                        _log_skip(f"fractional_failed: {detail}", risk_ok=True)
                        failed.append(symbol)
                else:
                    _log_skip("confirmation_declined", risk_ok=True)
                    skipped.append(symbol)  # no later pass asks again
            except Exception as e:
                logger.error(f"Order failed for {symbol}: {e}")
                _log_skip(f"order_exception: {e}", risk_ok=True)
                failed.append(symbol)

        if whole_share_queue:
            ws_purchased_before = len(purchased)
            self._process_whole_share_queue(
                whole_share_queue,
                agg_df,
                sector_exposure,
                purchased,
                failed,
                skipped,
                holdings,
                portfolio_value,
                log_ctx=_ws_log_ctx,
            )
            for sym in purchased[ws_purchased_before:]:
                ws_alloc = next((a for s, a in whole_share_queue if s == sym), 0.0)
                stock_deployed += ws_alloc

        observe(
            "allocation", phase="update", remaining_budget=max(0, stock_amount - stock_deployed)
        )
        observe("shadow_end")
        if sentiment_checked:
            funnel("Sentiment gate", sentiment_passed, sentiment_checked)
        funnel("Risk approved", risk_passed, risk_checked)
        funnel("Accepted stock buys (not fills)", len(purchased))

        logger.info(
            f"Buy summary: {len(purchased)} bought, {len(skipped)} skipped, {len(failed)} failed"
        )
        logger.info(f"Cash remaining: ${self._broker.get_cash():,.2f}")
        return purchased, skipped, failed

    # ------------------------------------------------------------------
    # Rebalance loop
    # ------------------------------------------------------------------

    def _etf_weighted_split(
        self,
        budget: float,
        regime: str,
        universe: list[str] | None = None,
    ) -> dict[str, float]:
        """Split a positive dollar `budget` across the ETF sleeve by target weights.

        With etf_allocation disabled (or mode:equal_weight) this returns the historical
        equal-weight split. ETFs whose dollar allocation falls below min_order are
        dropped (mirrors the old all-or-nothing skip when every equal slice was sub-min).
        """
        from portfolio.etf_allocation import etf_target_weights, split_budget

        universe = list(universe) if universe is not None else list(ETFS)
        weights = etf_target_weights(regime, universe)
        raw = split_budget(weights, budget)
        min_order = RISK_LIMITS["min_order_amount"]
        return {e: d for e, d in raw.items() if d >= min_order}

    def _compute_etf_sweep_amount(self, remaining_cash: float, effective_index_pct: float) -> float:
        """
        Compute how much of `remaining_cash` should be swept to ETFs.

        Uses target-allocation accounting: only fills the gap between the current
        ETF sleeve value and the target (portfolio_equity * effective_index_pct).
        This prevents double-buying ETFs when the sleeve is already at or above target.
        """
        if not ETFS or remaining_cash <= 0:
            return 0.0
        try:
            holdings = _read_holdings(self)
            if self._holdings_short:
                self._purchases_blocked()
                return 0.0
            portfolio_equity = self._broker.get_portfolio_value()
            if portfolio_equity <= 0:
                return remaining_cash * effective_index_pct

            current_etf_equity = _etf_equity(holdings)
            target_etf = portfolio_equity * effective_index_pct
            deficit = max(0.0, target_etf - current_etf_equity)
            sweep = min(remaining_cash, deficit)
            logger.info(
                f"ETF allocation check — portfolio ${portfolio_equity:.2f} | "
                f"target ETF {effective_index_pct:.0%} = ${target_etf:.2f} | "
                f"current ETF ${current_etf_equity:.2f} | "
                f"deficit ${deficit:.2f} | sweep ${sweep:.2f}"
            )
            return sweep
        except Exception as exc:
            logger.warning(f"ETF sweep computation failed ({exc}) — using proportional fallback")
            return remaining_cash * effective_index_pct

    def rebalance(self, df: pd.DataFrame | None, regime: str = "bullish") -> None:
        """
        Run the full iteration loop: sell → buy → repeat until cash exhausted,
        then sweep any ETF-sleeve deficit into ETFs.

        ETF buys happen exactly once (iteration 1).  Sell proceeds in later
        iterations are fully available for stock buys.  The end-of-run sweep
        only fills the gap between current ETF value and the target weight —
        it never over-allocates to ETFs.
        """
        effective_index_pct, _ = self._resolve_regime_params(regime)
        self._split_put_off = False
        observe("instruments", etfs=tuple(ETFS))

        # Reset per-run sentiment-failure flag. When sentiment is enabled but the
        # Claude API fails, the active sleeve is left undeployed; we must NOT sweep
        # that active-sleeve cash into ETFs (it would silently violate index_pct).
        self._sentiment_failed = False
        self._sentiment_run_cache = {}
        self._weak_prev_run = None
        self._etf_unfilled_this_run = 0.0
        self._etf_declined_this_run = 0.0
        self._etfs_declined = set()

        # Snapshot portfolio state at run start for diagnostics.
        try:
            _start_pv = self._broker.get_portfolio_value()
            _start_cash = self._broker.get_cash()
            _start_etf = _etf_equity(self._first_look_at_holdings())
            _start_active = _start_pv - _start_cash - _start_etf
            observe(
                "allocation",
                phase="start",
                equity=_start_pv,
                cash=_start_cash,
                etf=_start_etf,
                active=_start_active,
                target_index_pct=effective_index_pct,
                regime=str(regime),
                cash_buffer_pct=self._cash_buffer,
            )
            logger.info(
                f"\n{'=' * 60}\n"
                f"PORTFOLIO SNAPSHOT (run start)\n"
                f"  Portfolio equity : ${_start_pv:,.2f}\n"
                f"  Cash             : ${_start_cash:,.2f}\n"
                f"  ETF sleeve       : ${_start_etf:,.2f}  "
                f"({_start_etf / max(_start_pv, 1):.1%} actual vs "
                f"{effective_index_pct:.0%} target)\n"
                f"  Active sleeve    : ${_start_active:,.2f}  "
                f"({_start_active / max(_start_pv, 1):.1%} actual vs "
                f"{1 - effective_index_pct:.0%} target)\n"
                f"  Regime           : {regime}\n"
                f"{'=' * 60}"
            )
        except Exception:
            _start_pv = 0.0

        from execution.base import UnknownCash

        # df empty: price-based sells and the sweep. df None, the setup failed: no purchase at all.
        _no_data = df is None
        self._price_rules_only = _no_data or df.empty or "symbol" not in df.columns
        if self._price_rules_only:
            df = pd.DataFrame(columns=["symbol"])
            logger.error(
                "NO DATA TABLE: stop-loss and trailing stop only. No score-based sales, no "
                "take-profit, no stock purchases."
            )
            observe("outcome", status="BLOCKED", reason="No data table; price-based sells only")

        # ── Concentration diagnostic (logs warnings; enforcement happens in buy_cycle) ──
        self._cluster_report = None  # populated below; consumed by buy_cycle
        try:
            from util import CONCENTRATION_LIMIT_PARAMS as _clp

            if _clp["enabled"]:
                from portfolio.exposure.cluster_concentration import run_concentration_check

                _agg_for_conc = read_data_as_pd("agg_data")
                _hold_for_conc = read_data_as_pd("holdings")
                _conc = run_concentration_check(
                    holdings_df=_hold_for_conc,
                    agg_df=_agg_for_conc,
                    etfs=ETFS,
                )
                if _conc is not None:
                    self._cluster_report = _conc
                    observe(
                        "allocation",
                        phase="update",
                        opening_sector_weight=max(_conc.sector_weights.values(), default=None),
                        opening_cluster_weight=max(_conc.cluster_weights.values(), default=None),
                        sector_limit=_clp.get("max_sector_weight"),
                        cluster_limit=_clp.get("max_cluster_weight"),
                    )
                    if _conc.has_violations:
                        logger.warning(
                            "=== CONCENTRATION WARNINGS ===\n%s",
                            "\n".join(_conc.summary_lines()),
                        )
                        _conc.log_warnings()
                    else:
                        logger.info("Concentration check: no violations")
        except Exception as _ce:
            logger.debug("Concentration check skipped: %s", _ce)

        permanently_skipped: set[str] = set(self._unpriced)

        for iteration in range(1, MAX_ITERATIONS + 1):
            self._report_pass = iteration
            logger.info(
                f"\n{'=' * 60}\n"
                f"ITERATION {iteration}/{MAX_ITERATIONS} | "
                f"skipped so far: {len(permanently_skipped)}\n"
                f"{'=' * 60}"
            )

            if permanently_skipped:
                df = df[~df["symbol"].isin(permanently_skipped)].copy()

            if df.empty and iteration > 1:
                logger.info("No remaining candidates — exiting")
                break

            made_buys = made_sells = False

            self._broker.clear_orders_cache()

            _cash_before_sells = 0.0
            if iteration == 1:
                try:
                    _cash_before_sells = self._broker.get_cash()
                    if isinstance(_cash_before_sells, UnknownCash):
                        _cash_before_sells = math.inf  # what a sale added cannot be told
                except Exception:
                    _cash_before_sells = 0.0

            try:
                logger.info("=== SELL PHASE ===")
                _progress_stage(f"Sell phase · pass {iteration}", "stops, trails, thesis exits")
                sold, trimmed = self.sell_cycle()
                if sold or trimmed:
                    made_sells = True
                    _progress_bump("Sells", len(sold) + len(trimmed))
            except Exception as e:
                logger.error(f"Sell phase error (iter {iteration}): {e}")
                observe("outcome", status="FAILED", reason=f"Sell phase failed on pass {iteration}")
                sold, trimmed = [], []

            if self._price_rules_only:
                break

            cash = self._broker.get_cash()
            if isinstance(cash, UnknownCash):
                logger.error("Cash unknown — no purchases in this run")
                observe("outcome", status="BLOCKED", reason="Cash unknown; no purchases")
                break
            _unread_before = getattr(self._broker, "cash_read_failures", 0)
            _progress_metric("Cash", f"${float(cash):,.2f}")
            # Cash the first sell phase added, net of anything harvest routing
            # already sent to ETFs. Later iterations treat all cash as stock budget.
            _exit_proceeds = (
                max(0.0, float(cash) - _cash_before_sells - self._etf_declined_this_run)
                if (iteration == 1 and sold)
                else 0.0
            )
            if cash < RISK_LIMITS["min_order_amount"]:
                logger.info(
                    f"Cash ${cash:.2f} below min order "
                    f"${RISK_LIMITS['min_order_amount']:.2f} — skipping buy phase"
                )
                if not made_sells:
                    logger.info("No sells either — exiting loop")
                    break
                continue

            try:
                logger.info("=== BUY PHASE ===")
                _progress_stage(f"Buy phase · pass {iteration}", f"${float(cash):,.2f} cash")
                purchased, skipped, failed = self.buy_cycle(
                    df,
                    is_first_iteration=(iteration == 1 or self._split_put_off),
                    regime=regime,
                    effective_index_pct=effective_index_pct,
                    exit_proceeds=_exit_proceeds,
                )
                if purchased:
                    made_buys = True
                    _progress_bump("Buys", len(purchased))
                    # One buy per name per run. The underweight cooldown exemption
                    # otherwise lets the next iteration re-buy a name bought minutes
                    # ago (BTG x3 on 2026-12-17).
                    permanently_skipped.update(purchased)
                permanently_skipped.update(skipped)
                permanently_skipped.update(failed)
            except Exception as e:
                logger.error(f"Buy phase error (iter {iteration}): {e}")
                observe("outcome", status="FAILED", reason=f"Buy phase failed on pass {iteration}")

            if getattr(self._broker, "cash_read_failures", 0) != _unread_before:
                # Money that could not be seen now would all go to stocks in the next pass.
                logger.error("Cash became unreadable during the buy phase — no further pass")
                break

            if not made_buys and not made_sells:
                logger.info("No activity this iteration — exiting loop")
                break

        # End-of-run ETF sweep: only fill the ETF-sleeve deficit.
        # Refresh the open-orders cache first so get_cash() subtracts buys placed
        # in the final iteration (the cache is otherwise only cleared at the start
        # of each iteration, so the sweep would double-count committed cash).
        self._broker.clear_orders_cache()
        remaining = 0.0 if _no_data else self._broker.get_cash()
        if self._sentiment_failed:
            observe("outcome", status="BLOCKED", reason="Sentiment unavailable; ETF sweep skipped")
            observe(
                "allocation", phase="update", retained=remaining, retained_reason="Sentiment outage"
            )
            # Sentiment was enabled but the Claude API failed, so the active sleeve
            # was never deployed. Hold the leftover cash for the next run instead of
            # sweeping it into ETFs — otherwise an API outage silently routes the
            # active allocation to the index sleeve, violating index_pct.
            logger.warning(
                f"Sentiment failed this run — retaining ${remaining:,.2f} as cash "
                f"(ETF sweep skipped; active sleeve will be retried next run)"
            )
        elif remaining > 0 and ETFS:
            sweep_amount = self._compute_etf_sweep_amount(
                max(0.0, remaining - self._etf_declined_this_run), effective_index_pct
            )
            _sweep_etfs = [e for e in ETFS if e not in self._etfs_declined]
            if self._cash_buffer > 0:
                _spendable = math.floor(remaining / (1.0 + self._cash_buffer) * 100.0) / 100.0
                if sweep_amount > _spendable:
                    logger.info(
                        f"ETF sweep ${sweep_amount:.2f} trimmed to ${_spendable:.2f} "
                        f"(broker cash buffer {self._cash_buffer:.0%})"
                    )
                    sweep_amount = _spendable
            if self._etfs_declined and not _sweep_etfs:
                observe(
                    "allocation",
                    phase="update",
                    retained=remaining,
                    retained_reason="ETF purchase declined",
                )
                logger.info(f"ETF sweep skipped — declined; ${remaining:,.2f} stay in cash")
            elif sweep_amount < RISK_LIMITS["min_order_amount"]:
                observe(
                    "allocation",
                    phase="update",
                    retained=remaining,
                    retained_reason="ETF deficit below minimum order",
                )
                logger.info(
                    f"ETF sweep skipped — deficit ${sweep_amount:.2f} < "
                    f"min_order ${RISK_LIMITS['min_order_amount']:.2f} "
                    f"(ETFs at or near target)"
                )
            elif not (
                self._auto_approve
                or self._confirm(f"Buy ETFs with the cash left over (${sweep_amount:,.2f})?")
            ):
                observe(
                    "allocation",
                    phase="update",
                    retained=remaining,
                    retained_reason="ETF sweep declined",
                )
                logger.info(f"ETF sweep declined — ${remaining:,.2f} stay in cash")
            else:
                etf_alloc = self._etf_weighted_split(sweep_amount, regime, _sweep_etfs)
                observe("allocation", phase="update", sweep_budget=sweep_amount)
                logger.info(
                    f"=== CASH SWEEP: ${sweep_amount:,.2f} → ETFs "
                    f"({len(etf_alloc)} ETFs, ${remaining - sweep_amount:.2f} retained) ==="
                )
                _swept = 0.0
                for etf, amt in etf_alloc.items():
                    try:
                        if not (self._auto_approve or self._confirm(f"Buy ${amt:,.2f} of {etf}?")):
                            continue
                        result = self._broker.buy_fractional(etf, amt)
                        if result.success:
                            _swept += amt
                            logger.info(f"Sweep {etf}: {result.state}")
                        else:
                            logger.warning(f"Sweep {etf}: order failed — {result.detail}")
                    except Exception as e:
                        logger.error(f"Sweep {etf} failed: {e}")
                if _swept > 0:
                    log_cash_sweep(_swept, notes="end-of-run ETF deficit sweep")

        # Run-end summary.
        try:
            _end_pv = self._broker.get_portfolio_value()
            _end_cash = self._broker.get_cash()
            _end_etf = _etf_equity(_read_holdings(self))
            _end_active = _end_pv - _end_cash - _end_etf
            observe(
                "allocation",
                phase="end",
                equity=_end_pv,
                cash=_end_cash,
                etf=_end_etf,
                active=_end_active,
                target_index_pct=effective_index_pct,
            )
            logger.info(
                f"\n{'=' * 60}\n"
                f"STRATEGY COMPLETE\n"
                f"  Portfolio equity : ${_end_pv:,.2f}\n"
                f"  Cash remaining   : ${_end_cash:,.2f}\n"
                f"  ETF sleeve       : ${_end_etf:,.2f}  ({_end_etf / max(_end_pv, 1):.1%})\n"
                f"  Active sleeve    : ${_end_active:,.2f}  ({_end_active / max(_end_pv, 1):.1%})\n"
                f"  Total skipped    : {len(permanently_skipped)}\n"
                f"{'=' * 60}"
            )
        except Exception:
            logger.info(
                f"\n{'=' * 60}\n"
                f"STRATEGY COMPLETE\n"
                f"  Final cash: ${self._broker.get_cash():,.2f}\n"
                f"  Total skipped: {len(permanently_skipped)}\n"
                f"{'=' * 60}"
            )
