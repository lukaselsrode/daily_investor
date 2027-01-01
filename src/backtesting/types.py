"""
backtesting/types.py — Shared data types for the backtesting package.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, NamedTuple

import numpy as np

from core.types import TradeRecord

BacktestScope = Literal["overall_strategy", "active_sleeve_compounding", "etf_allocation"]


class PrecomputedData(NamedTuple):
    symbols: list[str]
    prices: np.ndarray  # (n_days, n_stocks) float64
    pe_comp: np.ndarray  # (n_stocks,)
    pb_comp: np.ndarray  # (n_stocks,)
    quality_scores: np.ndarray  # (n_stocks,)
    income_scores: np.ndarray  # (n_stocks,)
    yield_trap_mask: np.ndarray  # (n_stocks,) bool
    bin_indices: np.ndarray  # (n_stocks,) int 0-4
    has_position_52w: np.ndarray  # (n_stocks,) bool
    position_52w_arr: np.ndarray  # (n_stocks,) float, NaN where missing
    return_1m_arr: np.ndarray  # (n_stocks,) float, NaN where missing
    etf_symbols: list[str]
    etf_prices: np.ndarray  # (n_days, n_etfs) float64
    baseline_scores: np.ndarray  # (n_stocks,) scored with current config
    sector_labels: list[str]  # (n_stocks,) sector per stock
    volume_arr: np.ndarray  # (n_stocks,) daily avg volume
    mode: str  # lookahead bias mode
    universe_selection: str  # selection method used
    lookahead_bias_level: str  # HIGH / MEDIUM / LOW
    benchmark_prices: np.ndarray  # (n_days,) benchmark close prices
    benchmark_symbol: str
    # Daily rolling price-derived features for dynamic re-scoring
    position_52w_daily: np.ndarray  # (n_days, n_stocks) float, NaN until window fills
    return_1m_daily: np.ndarray  # (n_days, n_stocks) float, NaN until 21d available
    bin_indices_daily: np.ndarray  # (n_days, n_stocks) int
    has_position_52w_daily: np.ndarray  # (n_days, n_stocks) bool
    # Daily rolling momentum-input features — None when not computed (warm-up bin scorer activates)
    ret_5d_daily: np.ndarray | None = None  # (n_days, n_stocks) 5-day return
    ret_3m_daily: np.ndarray | None = None  # (n_days, n_stocks) 63-day return
    ret_6m_daily: np.ndarray | None = None  # (n_days, n_stocks) 126-day return
    rs_3m_daily: np.ndarray | None = None  # (n_days, n_stocks) relative strength vs SPY
    rs_6m_daily: np.ndarray | None = None  # (n_days, n_stocks) relative strength vs SPY
    vol_3m_daily: np.ndarray | None = None  # (n_days, n_stocks) annualized realized vol
    above_50dma_daily: np.ndarray | None = None  # (n_days, n_stocks) bool
    above_200dma_daily: np.ndarray | None = None  # (n_days, n_stocks) bool
    spy_prices: np.ndarray | None = None  # (n_days,) SPY closes for RS computation
    # Per-stock classification signals (used by archetype classifier in backtest).
    # Defaults are empty/None for backward compat with existing PrecomputedData callers.
    industry_labels: tuple[str, ...] = ()  # (n_stocks,) industry per stock
    market_caps: np.ndarray | None = None  # (n_stocks,) market cap; NaN where unknown
    # Static per-stock momentum score (warmup-bin scoring at day 0). The archetype classifier
    # reads it only on static loads with types frozen on day 0 (type_every_rebalance=False).
    momentum_scores: np.ndarray | None = None  # (n_stocks,) momentum proxy at sim start
    # (n_days, n_stocks) CAUSAL daily dollar-volume (close × volume) for cap-proxy position
    # sizing without the static-market_caps look-ahead. Populated by the survivorship-free loader.
    dollar_volume_daily: np.ndarray | None = None
    # (n_stocks,) bool — discretionary NEVER-BUY mask (industry/sector exclusions), mirroring
    # the live gate in data/fundamentals.py. True → never enters candidate selection. None →
    # no exclusions applied (full-universe research). Built by load_and_precompute.
    excluded_mask: np.ndarray | None = None
    # Optional point-in-time market regime labels aligned to rows. Used when an
    # experiment slices a regime-specific block and the simulator must not reset
    # the 200DMA warm-up context at day 0.
    regime_labels_daily: np.ndarray | None = None
    # (n_days,) ^VIX close aligned to the benchmark calendar. Lets the backtest use the
    # SAME VIX-primary regime classifier as live (strategy/regimes/classifier.py). None →
    # or NaN: live's missing-VIX rule (SPY vs its 200-day mean, never "defensive").
    vix_prices: np.ndarray | None = None
    # (n_days, n_stocks) bool — a NATIVE positive print, independent of liquidity.
    # Built by the survivorship-free loader: dead names' prices are forward-filled past their
    # delist date so held positions can mark, but they must never be BOUGHT there. None →
    # all finite-priced symbols are tradeable (default yfinance path).
    tradeable_mask_daily: np.ndarray | None = None
    # (n_days,) ISO date strings aligned to rows — the benchmark trading calendar.
    # Enables date-anchored slicing (stress-gauntlet episodes). None only in
    # synthetic test fixtures that construct PrecomputedData directly.
    dates: tuple[str, ...] | None = None
    # Point-in-time DAILY factor arrays (n_days, n_stocks). Populated by the survivorship-free
    # loader when backtest.point_in_time_fundamentals is on — value PE/PB sub-scores, quality
    # and income scored causally per rebalance date (no static current-snapshot look-ahead).
    # None → the simulator falls back to the static 1D pe_comp/pb_comp/quality_scores/income_scores
    # (byte-identical to the pre-PIT path).
    pe_comp_daily: np.ndarray | None = None
    pb_comp_daily: np.ndarray | None = None
    quality_scores_daily: np.ndarray | None = None
    income_scores_daily: np.ndarray | None = None
    # (n_days, n_stocks) additive value penalties (distress / negative-EPS /
    # neither-ratio), emitted by pit_precompute so the simulator's value factor
    # reproduces live apply_value for any tuned pe_weight. None → no penalties
    # (static path folds them into value_score directly).
    value_penalty_daily: np.ndarray | None = None
    # (n_days, n_stocks) causal relative volume — trailing-5d mean dollar volume /
    # trailing-63d mean (peer-2 momentum confirmation input). Built from
    # dollar_volume_daily by the survivorship-free loader; None → the rel_volume
    # momentum input scores neutral (matching live when the columns are absent).
    rel_volume_daily: np.ndarray | None = None
    # (n_days, n_stocks) trailing-21-row mean of dollar_volume_daily through day d-1
    # (strictly causal — row d never sees day d). The simulator's mirror of the live
    # `risk.min_dollar_volume` buy gate (dollar_vol_21d). Built on the FULL load so a
    # window sliced at offset k keeps its pre-window history; NaN until 12 prior rows
    # exist (only non-PIT loads can fall back to static ADV x price). None → run_simulation
    # derives it from dollar_volume_daily, or skips the gate when that is None too.
    dollar_vol_21d_daily: np.ndarray | None = None
    # Aligned with the PIT scoring cadence; never substitute the latest ETL snapshot.
    yield_trap_mask_daily: np.ndarray | None = None
    market_caps_daily: np.ndarray | None = None
    # (n_days, n_stocks) bool — PIT buy eligibility on trailing share ADV through d-1.
    # None when the floor is disabled or applied at universe load. Never masks held scores.
    share_adv_mask_daily: np.ndarray | None = None
    # (n_days, n_stocks) bool — a REAL trade: native print, positive volume, not an exact
    # repeat of the row before (simulator.real_print_panel). Narrower than
    # tradeable_mask_daily, which also accepts vendor-padded rows and stays the peer pool for
    # scoring. Gates buys and dates the terminal liquidation. None → run_simulation derives it.
    real_print_mask_daily: np.ndarray | None = None
    # (n_days, n_stocks) as-traded / cached close (data.price_levels), NaN where not grounded.
    # The simulator's exit rules read price x this, as live reads the quoted price (D31); fills,
    # marks and returns never do. None → no holding has a grounded price level.
    level_multiplier_daily: np.ndarray | None = None


@dataclass(kw_only=True)
class StockBuyRecord(TradeRecord):
    """One simulated stock fill. Amount and per-share basis include slippage, not commission."""

    buy_type: Literal["open", "add"]
    commission: float
    shares_before: float
    shares_after: float
    avg_cost_before: float  # zero when opening from flat
    avg_cost_after: float


@dataclass
class SimResult:
    final_value: float
    total_return: float  # time-weighted return (excludes contributions)
    sharpe: float  # computed from TWR daily series
    calmar: float
    max_drawdown: float
    trades_made: int  # stock position opens only; used by the tuner, not a fill count
    # extended fields — default to 0 for backward compat with existing tuner calls
    sells_made: int = 0
    skipped_buys: int = 0
    cap_reductions: int = 0
    average_positions: float = 0.0
    max_positions: int = 0
    average_cash_pct: float = 0.0
    turnover_estimate: float = 0.0
    # Active-sleeve turnover: stock-book trade notional over average ACTIVE sleeve
    # value (cash + stock + overlay; excludes the ETF sleeve). None on old results.
    active_turnover_estimate: float | None = None
    friction_cost: float = 0.0
    net_contributions: float = 0.0  # starting_capital + all weekly contributions
    profit: float = 0.0  # final_value - net_contributions
    # attribution & regime diagnostics
    stopout_count: int = 0  # hard stop-loss triggered
    trim_count: int = 0  # partial exits (trim_exit)
    harvest_count: int = 0  # partial profit-harvest exits
    cooldown_skips: int = 0  # buys skipped due to post-sell cooldown
    regime_days: dict | None = None  # {"bullish": N, "neutral": N, "defensive": N}
    # Regime de-risk overlay telemetry (None when overlay disabled, frac=0.0).
    # {"enabled": bool, "frac": float, "lag": int, "days_active": N,
    #  "rotations": N, "switch_cost": $, "max_overlay_value": $}
    overlay_telemetry: dict | None = None
    benchmark_twr: float = 0.0  # contribution-adjusted benchmark TWR for comparison
    # Contribution-timing overlay diagnostics (None when overlay disabled):
    # summarize_decisions() stats + per-week "schedule" rows
    # (day, dip_score, multiplier, contribution, carry_forward, reason_codes).
    contribution_timing: dict | None = None
    pool_diagnostics: CandidatePoolDiagnostics | None = None  # day-0 candidate pool
    trade_log: list = field(default_factory=list)  # list[TradeRecord] for attribution
    # Daily equity curves for charting (empty when not requested)
    equity_curve: np.ndarray = field(default_factory=lambda: np.array([]))
    benchmark_equity: np.ndarray = field(default_factory=lambda: np.array([]))
    benchmark_ca_equity: np.ndarray = field(default_factory=lambda: np.array([]))
    # Archetype breakdown (populated when archetype_aware=True)
    archetype_pnl: dict[str, float] = field(default_factory=dict)
    archetype_trade_counts: dict[str, int] = field(default_factory=dict)
    archetype_exit_breakdown: dict[str, dict] = field(default_factory=dict)
    # Extended archetype rollups — empty when no trades in the archetype.
    archetype_active_excess: dict[str, float] = field(default_factory=dict)
    archetype_win_rate: dict[str, float] = field(default_factory=dict)
    archetype_avg_hold_days: dict[str, float] = field(default_factory=dict)
    archetype_max_drawdown: dict[str, float] = field(default_factory=dict)
    archetype_sleeve_weight: dict[str, float] = field(default_factory=dict)
    archetype_realized_pnl: dict[str, float] = field(default_factory=dict)
    archetype_unrealized_pnl: dict[str, float] = field(default_factory=dict)
    archetype_decision_source_counts: dict[str, dict] = field(default_factory=dict)
    # Walk-forward cluster concentration result (None when cluster_tracking=False)
    cluster_result: object | None = None
    # Per-cluster rollups (populated when cluster_tracking=True). Empty otherwise.
    cluster_pnl: dict[str, float] = field(default_factory=dict)
    cluster_trade_counts: dict[str, int] = field(default_factory=dict)
    cluster_win_rate: dict[str, float] = field(default_factory=dict)
    cluster_avg_hold_days: dict[str, float] = field(default_factory=dict)
    cluster_sleeve_weight: dict[str, float] = field(default_factory=dict)  # end-of-sim
    cluster_active_excess: dict[str, float] = field(default_factory=dict)
    cluster_dominant_sectors: dict[str, str] = field(default_factory=dict)
    cluster_dominant_archetypes: dict[str, str] = field(default_factory=dict)
    cluster_violations_count: int = 0
    cluster_decision_counts: dict[str, int] = field(
        default_factory=dict
    )  # {"allowed", "downsized", "blocked"}
    # Per-archetype attribution split by confidence bucket (high/medium/low).
    # Keys are "{archetype}|{bucket}" strings.
    archetype_pnl_by_confidence: dict[str, float] = field(default_factory=dict)
    archetype_trade_counts_by_confidence: dict[str, int] = field(default_factory=dict)
    # Backtest scope and active sleeve metrics (None when scope == "overall_strategy")
    scope: BacktestScope = "overall_strategy"
    active_equity_curve: np.ndarray | None = None
    active_total_return: float | None = None
    active_sharpe: float | None = None
    active_calmar: float | None = None
    active_max_drawdown: float | None = None
    active_excess_return: float | None = None
    active_information_ratio: float | None = None
    # ETF/core sleeve diagnostics (None when no ETF sleeve). Contribution-adjusted
    # ETF sleeve TWR, its excess vs SPY, one-way ETF turnover (fraction of sleeve),
    # average ETF allocation fraction of the portfolio, and final per-ETF weights.
    etf_sleeve_return: float | None = None
    etf_excess_return: float | None = None
    etf_turnover: float | None = None
    etf_allocation_avg: float | None = None
    etf_final_weights: dict[str, float] | None = None
    # Stock purchase telemetry only. Notionals exclude separately debited commissions.
    repeat_buy_count: int = 0
    buy_amount: float = 0.0
    repeat_buy_amount: float = 0.0
    # Exact time-weighted path used for performance metrics, not the cash balance.
    ca_equity_curve: np.ndarray = field(default_factory=lambda: np.array([]))
    # Ended price series (D11): forced liquidations, frozen position-value-days, padded rows.
    # Keys documented where run_simulation builds the dict.
    terminal_liquidation: dict | None = None
    # Names whose archetype classification raised: they traded on the general exit levels
    # instead of their type's (D18). Anything but 0 is a broken input, not a result.
    archetype_classification_failures: int = 0
    # Holdings whose exits were judged on the dividend-adjusted close, for want of a grounded
    # price level on some run day (D31). A property of the input, not an effect on sales.
    cached_basis_holdings: int = 0

    @property
    def buy_count(self) -> int:
        """All stock buy fills, including additions to existing positions."""
        return self.trades_made + self.repeat_buy_count


@dataclass
class BacktestReport:
    mode: str
    universe_selection: str
    lookahead_bias_level: str
    n_symbols: int
    n_days: int
    train_result: SimResult
    validation_result: SimResult | None
    benchmark_return: float  # train-window benchmark (simple price return)
    benchmark_sharpe: float
    benchmark_max_drawdown: float
    excess_return: float  # train excess return vs benchmark
    validation_benchmark_return: float  # validation-window benchmark (0.0 if no val window)
    notes: list[str]
    # extended reporting
    train_benchmark_twr: float = 0.0  # contribution-adjusted benchmark TWR
    val_benchmark_twr: float = 0.0
    trade_log: list = field(default_factory=list)  # list[TradeRecord] from train window
    config_hash: str = ""  # SHA-256[:12] of config at run time
    run_timestamp: str = ""  # ISO datetime string
    # scoring engine metadata (populated whenever a backtest runs)
    scoring_engine_version: str = "peer-1"  # scoring model identity; see SCORING_MODEL_VERSION
    peer_config: dict = field(default_factory=dict)  # SCORING_PARAMS["peer_standardization"]
    oc_enabled_override: bool | None = None  # Run-local policy for paired incumbent replays


@dataclass
class CandidatePoolDiagnostics:
    n_candidates: int
    score_cutoff: float
    avg_quality: float
    avg_momentum: float
    avg_income: float
    avg_value: float
    sector_counts: dict
    n_income_trap_excluded: int
    n_quality_gate_excluded: int
    n_momentum_gate_excluded: int
    n_floor_excluded: int
    excluded_high_income_low_momentum: list  # up to 10 symbol names
