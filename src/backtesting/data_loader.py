"""
backtesting/data_loader.py — Data loading and universe selection for backtesting.
"""

from __future__ import annotations

import datetime
import logging
import os
import warnings

import numpy as np
import pandas as pd
import yfinance as yf

from core import progress
from core.instruments import is_fund_instrument_type
from util import (
    BACKTEST_PARAMS,
    ETFS,
    SCORE_WEIGHTS,
    SCORING_PARAMS,
    read_data_as_pd,
)

from .simulator import _col_arr, _momentum_score_warmup_vec, real_print_panel
from .types import PrecomputedData

# Convenience aliases for backward-compat with old code that read flat dict keys
_MOMENTUM_WARMUP = SCORING_PARAMS["momentum_warmup"]

logger = logging.getLogger(__name__)


def _pit_enabled_for(mode: str, survivorship_free: bool) -> bool:
    """Whether to build point-in-time fundamental panels for this load.

    PIT is on by default for the honest survivorship-free path, BUT never for
    walk_forward_price_only_test — that mode deliberately zeroes fundamentals to stay
    price-only / LOW look-ahead, and PIT must not reintroduce them.
    """
    return (
        bool(BACKTEST_PARAMS.get("point_in_time_fundamentals", True))
        and bool(survivorship_free)
        and mode != "walk_forward_price_only_test"
    )


def _yf_ticker(sym: str) -> str:
    """
    Normalize a ticker symbol for yfinance.
    yfinance uses hyphens where US exchanges use dots: BRK.B → BRK-B.
    Also strips a leading $ that occasionally slips through scrapers.
    """
    return sym.lstrip("$").replace(".", "-")


def _extract_closes(raw: pd.DataFrame, all_tickers: list[str]) -> pd.DataFrame:
    """Extract Close prices from a yfinance download result (handles MultiIndex).

    Forward-fill only — backfilling would fabricate pre-IPO prices (look-ahead).
    Leading NaNs are handled downstream: the simulator gates buys on finite prices
    and ETFs are required to have a valid day-0 print (see load_and_precompute).
    """
    if isinstance(raw.columns, pd.MultiIndex):
        closes = raw["Close"] if "Close" in raw.columns.get_level_values(0) else raw["close"]
    else:
        closes = raw[["Close"]].rename(columns={"Close": all_tickers[0]})
    return closes.ffill()


def select_backtest_universe(
    agg_df: pd.DataFrame,
    mode: str,
    universe_selection: str,
    max_symbols: int,
    min_volume: float,
    random_seed: int,
) -> tuple[pd.DataFrame, str]:
    """
    Select the universe of symbols for backtesting.

    Spans the FULL liquid universe by default (max_symbols=0 => all liquid, non-fund
    symbols passing min_volume). Breadth of selection is the strategy's edge, so a
    positive max_symbols cap is for quick smoke-tests only, never accept/reject calls.

    Modes and their lookahead bias levels:
      current_universe_stress_test  → HIGH   (full universe, value_metric ranking)
      liquid_universe_full   → MEDIUM (full liquid universe; liquid_all = deterministic)
      walk_forward_price_only_test  → LOW    (full universe, volume filter only, no scores)
    """
    liquid = agg_df[agg_df["volume"] >= min_volume].copy()
    if liquid.empty:
        logger.warning("No symbols pass min_volume filter — using all available")
        liquid = agg_df.copy()

    # Active-sleeve backtests must mirror live candidate selection: pooled vehicles
    # (ETF/CEF/MLP/ETN) are not single-company alpha bets. Keep configured ETFS in
    # the separate ETF sleeve below; exclude fund-like rows from the stock universe.
    if "instrument_type" in liquid.columns:
        fund_mask = liquid["instrument_type"].map(is_fund_instrument_type).fillna(False)
        if bool(fund_mask.any()):
            excluded = liquid.loc[fund_mask, "symbol"].astype(str).tolist()
            liquid = liquid.loc[~fund_mask].copy()
            logger.info(
                "Backtest active universe fund filter: excluded %d pooled vehicles: %s",
                len(excluded),
                excluded[:15],
            )
            if liquid.empty:
                raise RuntimeError("No symbols remain after active-universe fund filter")

    # Sort by a stable key before any sampling so results are reproducible
    # across agg_data refreshes (row order changes each run otherwise).
    _sym_col = "symbol" if "symbol" in liquid.columns else str(liquid.columns[0])
    liquid = liquid.sort_values(by=_sym_col).reset_index(drop=True)

    # max_symbols <= 0 (or None) => FULL universe. The algo's edge is breadth of
    # selection across the whole liquid universe, so this is the intended default;
    # a positive cap is for quick smoke-tests only, never accept/reject validation.
    if not max_symbols or max_symbols <= 0:
        max_symbols = len(liquid)

    # When the cap covers the whole universe, return ALL liquid symbols regardless of
    # selection method — every method (incl. sector_balanced_sample's per-sector cap)
    # must yield the full universe, never a subset. Selection method only matters when
    # a positive cap is set for a deliberate smoke-test.
    if max_symbols >= len(liquid):
        selected = liquid
        bias = "MEDIUM"
    elif universe_selection == "top_current_scores":
        selected = liquid.sort_values("value_metric", ascending=False).head(max_symbols)
        bias = "HIGH"
        logger.warning(
            "Universe selection=top_current_scores uses current value_metric. "
            "LOOK-AHEAD BIAS: HIGH. Results are not predictive."
        )
    elif universe_selection == "liquid_all":
        selected = liquid.head(max_symbols)
        bias = "MEDIUM"
    elif universe_selection == "sector_balanced_sample":
        sectors = liquid["sector"].dropna().unique().tolist() if "sector" in liquid.columns else []
        if not sectors:
            selected = liquid.sample(n=min(max_symbols, len(liquid)), random_state=random_seed)
        else:
            per_sector = max(1, max_symbols // len(sectors))
            parts = []
            for s in sectors:
                pool = liquid[liquid["sector"] == s]
                n = min(per_sector, len(pool))
                parts.append(pool.sample(n=n, random_state=random_seed))
            selected = pd.concat(parts).head(max_symbols)
        bias = "MEDIUM"
    else:
        n = min(max_symbols, len(liquid))
        selected = liquid.sample(n=n, random_state=random_seed)
        bias = "MEDIUM"

    if mode == "current_universe_stress_test":
        bias = "HIGH"
    elif mode == "walk_forward_price_only_test":
        bias = "LOW"

    sectors = selected["sector"].value_counts().to_dict() if "sector" in selected.columns else {}
    logger.info(
        f"Universe: mode={mode} sel={universe_selection} n={len(selected)} bias={bias} "
        f"sectors={len(sectors)}"
    )
    return selected.reset_index(drop=True), bias


# A VIX close stands in for at most this many later sessions without one (a holiday
# mismatch or a late print). Live trusts its last complete label for a week, no longer.
_VIX_MAX_FILL_SESSIONS = 5


def _align_vix(closes: pd.Series, calendar: list[str]) -> np.ndarray:
    """^VIX closes on the benchmark calendar; NaN once the last print is too old."""
    closes = closes.astype(float)
    closes.index = [str(d)[:10] for d in closes.index]
    return closes.reindex(calendar).ffill(limit=_VIX_MAX_FILL_SESSIONS).to_numpy(dtype=np.float64)


def _window_stat(reducer, values):
    # Sparse panels include days before listing and after delisting. Preserve
    # NaN for an empty column; don't hide unrelated numerical warnings.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"^(All-NaN slice encountered|Mean of empty slice|Degrees of freedom <= 0 for slice\.?)$",
            category=RuntimeWarning,
        )
        with np.errstate(invalid="ignore"):
            return reducer(values, axis=0)


def _level_panel(symbols: list[str], dates) -> np.ndarray:
    """(n_days, n_stocks) as-traded / cached close on each date, NaN where not grounded."""
    from data.pit_fundamentals import price_level
    from data.price_levels import level_asof

    days = pd.DatetimeIndex(pd.to_datetime(list(dates))).to_numpy()
    out = np.empty((len(days), len(symbols)))
    for j, symbol in enumerate(symbols):
        out[:, j] = level_asof(price_level(symbol), days)[0]
    return out


def _exit_level(level: np.ndarray, native: np.ndarray) -> np.ndarray:
    """`level` for the exit rules (D31). A carried-forward price keeps the factor of its own
    session: a dividend paid since is no part of it. Single precision: ratios to 1e-7."""
    out = level.astype(np.float32)
    rows = np.arange(len(level))
    for j in np.flatnonzero(~native.all(axis=0)):
        last = np.maximum.accumulate(np.where(native[:, j], rows, -1))
        out[:, j] = np.where(last >= 0, level[last, j], level[:, j])
    unknown = np.isnan(out)
    logger.info(
        "Exit price level: %d cells of %d names without a dividend basis; holdings there are "
        "judged on the dividend-adjusted close",
        int(unknown.sum()),
        int(unknown.any(axis=0).sum()),
    )
    return out


def _window_level(level: np.ndarray) -> np.ndarray:
    """(n_days, n_stocks) factor that undoes the dividends paid after each trailing window (D19).

    Row d gates on sessions [d-21, d-1]. The cached close of those sessions is lowered by
    every dividend paid since, so a payer's old turnover reads too small. Live reads the
    cache on the day and cannot see later dividends: as-traded / cached close at session d-1
    (data.price_levels) puts the whole window on that basis. Without a grounded level the
    factor is 1.0: the cached close, a lower bound, so the gate can only be too strict.
    """
    out = np.ones_like(level)
    out[1:] = level[:-1]
    unknown = np.isnan(out)
    out[unknown] = 1.0
    logger.info(
        "Dollar-volume gate: %d cells lifted to the level close, %d without a dividend basis "
        "(%d names) left on the cached close",
        int((out > 1.0).sum()),
        int(unknown.sum()),
        int(unknown.any(axis=0).sum()),
    )
    return out


def load_and_precompute(
    n_days: int,
    max_symbols: int | None = None,
    mode: str | None = None,
    universe_selection: str | None = None,
    min_volume: float | None = None,
    random_seed: int | None = None,
    benchmark_symbol: str | None = None,
    survivorship_free: bool | None = None,
    *,
    strict_tuning: bool = False,
    require_vix: bool = False,
    level_dollar_volume: bool = True,
) -> PrecomputedData:
    """
    Load fundamentals and download price history.

    Defaults for max_symbols/mode/universe_selection/min_volume/random_seed/
    benchmark_symbol come from BACKTEST_PARAMS so every caller (CLI, UI, tuner,
    stability) honors config. max_symbols defaults to config `backtest.max_symbols`,
    which is 0 = FULL universe — the algo's edge is breadth of selection, so backtests
    must never silently run on a subset (see select_backtest_universe).

    require_vix (implied by strict_tuning; every tuning and validation caller sets it)
    raises when any session past the 200-day warm-up has no finite VIX. Other callers get
    a counted warning and live's missing-VIX labels.

    level_dollar_volume=False is the "before" arm of D19: the dollar-volume gate on the
    dividend-adjusted close.
    """
    progress.stage("Load data", "Universe and price history")
    if strict_tuning:
        if mode not in (None, "liquid_universe_full"):
            raise ValueError("Confirmation requires liquid_universe_full")
        mode, universe_selection, max_symbols = "liquid_universe_full", "liquid_all", 0
        benchmark_symbol, survivorship_free = "SPY", True
        cache = os.environ.get("FMP_CACHE_DIR", "data/fmp_cache_adj")
        if not os.path.isdir(os.path.join(cache, "prices")) or not _pit_enabled_for(mode, True):
            raise ValueError("Confirmation requires cached survivorship-free prices and PIT fundamentals")
        if not os.path.isfile(os.path.join(cache, "dead_universe.parquet")):
            raise ValueError("Confirmation requires the delisted universe cache dead_universe.parquet")
    max_symbols = max_symbols if max_symbols is not None else BACKTEST_PARAMS["max_symbols"]
    mode = mode or BACKTEST_PARAMS["default_mode"]
    # Back-compat: the MEDIUM-bias mode was renamed liquid_universe_sanity_test ->
    # liquid_universe_full (it now spans the full universe, not a "sanity" subset).
    # Silently upgrade any lingering old name from a stale config or saved run.
    if mode == "liquid_universe_sanity_test":
        mode = "liquid_universe_full"
    universe_selection = universe_selection or BACKTEST_PARAMS["universe_selection"]
    min_volume = min_volume if min_volume is not None else BACKTEST_PARAMS["min_volume"]
    random_seed = random_seed if random_seed is not None else BACKTEST_PARAMS["random_seed"]
    benchmark_symbol = benchmark_symbol or BACKTEST_PARAMS["benchmark_symbol"]
    # Survivorship-free flag: explicit arg wins, else the config default (so UI/CLI/tuner/engine all
    # honour `backtest.survivorship_free` without each call site needing to pass it). Degrade to the
    # yfinance path with a warning if the FMP cache is absent, so a missing cache never hard-fails.
    if survivorship_free is None:
        survivorship_free = bool(BACKTEST_PARAMS.get("survivorship_free", False))
    if survivorship_free and not strict_tuning:
        _sf_dir = os.environ.get("FMP_CACHE_DIR", "data/fmp_cache_adj")
        if not os.path.isdir(os.path.join(_sf_dir, "prices")):
            logger.warning(
                "survivorship_free requested but FMP cache %s missing — falling back to yfinance. "
                "Populate the cache (data.fmp_client backfill) to enable survivorship-free backtests.",
                _sf_dir,
            )
            survivorship_free = False

    agg_df = read_data_as_pd("agg_data")
    if agg_df is None or agg_df.empty:
        raise RuntimeError(
            "No scored CSV found in data/history/scores/ or data/. "
            "Run the strategy without --tune first to generate data."
        )

    pit = _pit_enabled_for(mode, survivorship_free)
    need_snapshot = not pit or (
        not strict_tuning and bool(BACKTEST_PARAMS.get("allow_static_fundamentals_fallback", False))
    )
    if pit and universe_selection == "top_current_scores" and max_symbols > 0:
        raise ValueError("PIT cannot select a capped universe by today's scores; use liquid_all")
    if not need_snapshot:
        # The current roster and classification labels still lack historical vintages.
        # Keep the static slots inert; no live scoring, latest ADV, or ratio backfill.
        agg_df = agg_df.filter(items=["symbol", "sector", "industry", "instrument_type"]).copy()
        agg_df["volume"] = 0.0
        agg_df["value_metric"] = 0.0

    for col in [
        "value_metric",
        "volume",
        "pe_comp",
        "pb_comp",
        "quality_score",
        "income_score",
        "position_52w",
        "return_1m",
        "dollar_vol_5d",
        "dollar_vol_21d",
        "dollar_vol_63d",
        "dollar_vol_cv_63d",
    ]:
        if col in agg_df.columns:
            agg_df[col] = pd.to_numeric(agg_df[col], errors="coerce")

    # Transition guard (peer-2): an agg_data CSV written before the dollar-volume
    # ETL carries no liquidity features — backfill once from the FMP cache so the
    # static scoring path uses the same quality inputs as live. Cache-only, seconds.
    if need_snapshot and "dollar_vol_63d" not in agg_df.columns:
        try:
            import datetime as _dt

            from data.volume_features import add_dollar_volume_features

            add_dollar_volume_features(agg_df, asof=_dt.date.today(), fallback_from_adv=True)
        except Exception as _dv_exc:
            logger.warning(
                "dollar-volume backfill of agg_data failed (%s) — "
                "quality scores fall back to coverage-dropped components.",
                _dv_exc,
            )

    agg_df = agg_df.dropna(subset=["symbol"]).copy()
    agg_df["volume"] = agg_df["volume"].fillna(0)
    agg_df["value_metric"] = agg_df["value_metric"].fillna(0)

    agg_df, lookahead_bias = select_backtest_universe(
        agg_df, mode, universe_selection, max_symbols, 0 if pit else min_volume, random_seed
    )

    symbols = agg_df["symbol"].tolist()
    etf_list = [e for e in ETFS if e not in set(symbols)]
    benchmark_tickers = (
        [benchmark_symbol] if benchmark_symbol not in set(symbols + etf_list) else []
    )

    delisted_symbols: set[str] = set()
    _sf_dollar_vol = None  # survivorship-free causal dollar-volume (symbol-keyed DataFrame)
    _sf_tradeable = None  # survivorship-free per-day tradeability (symbol-keyed DataFrame)
    if survivorship_free:
        # Survivorship-free path: split-adjusted prices from the FMP cache for the current
        # universe PLUS the liquid delisted names (prices to delisting). Replaces the yfinance
        # download; downstream array machinery is unchanged. See backtesting/survivorship.py.
        from .survivorship import assemble

        closes, agg_df, _sf_dollar_vol, _sf_tradeable = assemble(
            agg_df, symbols, etf_list, benchmark_symbol, n_days, strict_tuning=strict_tuning
        )
        if strict_tuning:
            delisted_symbols = set(agg_df["symbol"]).difference(symbols, etf_list, [benchmark_symbol])
        symbols = agg_df["symbol"].tolist()
        # Keep the universe-selection caveat even if PIT panels subsequently succeed.
        source = (
            "price only"
            if mode == "walk_forward_price_only_test"
            else "static current-snapshot fundamentals"
        )
        lookahead_bias = f"SURVIVORSHIP_FREE ({lookahead_bias}: {source})"
        # The FMP cache spans ~2021-2026; if the caller asked for more days than exist, cap to what
        # we have (with a warning) instead of hard-failing the downstream `len(closes) < n_days` check.
        if len(closes) < n_days:
            logger.warning(
                "survivorship_free: requested %d days but FMP cache has %d — capping to %d.",
                n_days,
                len(closes),
                len(closes),
            )
            n_days = len(closes)
        print(f"Survivorship-free load: {closes.shape[1]} symbols × {len(closes)} days (FMP cache)")
    else:
        n_cal_days = int(n_days * 1.6) + 30
        end_date = datetime.date.today()
        start_date = end_date - datetime.timedelta(days=n_cal_days)

        all_tickers = symbols + etf_list + benchmark_tickers
        yf_map = {_yf_ticker(t): t for t in all_tickers}
        yf_tickers = list(yf_map.keys())

        print(
            f"Downloading price history for {len(yf_tickers)} tickers "
            f"({n_days} trading days, mode={mode}, bias={lookahead_bias}) …"
        )

        raw = yf.download(
            yf_tickers,
            start=start_date.isoformat(),
            end=end_date.isoformat(),
            progress=False,
            auto_adjust=True,
            threads=False,
        )
        if raw.empty:
            raise RuntimeError("yfinance returned no data.")

        closes = _extract_closes(raw, yf_tickers)

        rename_back = {yf_t: orig for yf_t, orig in yf_map.items() if yf_t != orig}
        if rename_back:
            closes.rename(columns=rename_back, inplace=True)

    if len(closes) < n_days:
        raise RuntimeError(
            f"Only {len(closes)} trading days available; requested {n_days}. Reduce --tune window."
        )
    closes = closes.iloc[-n_days:]

    stock_cols = [s for s in symbols if s in closes.columns and closes[s].notna().any()]
    # ETF allocation starts on day 0. Require a valid first print, but do not use
    # future quote coverage to decide PIT membership. Later gaps are ffilled below.
    etf_cols = [
        e
        for e in etf_list
        if e in closes.columns
        and np.isfinite(closes[e].iloc[0])
        and closes[e].iloc[0] > 0
        and (pit or closes[e].notna().mean() > 0.8)
    ]

    if not stock_cols:
        raise RuntimeError("No usable stock price data after download.")

    bench_prices = np.full(n_days, np.nan)
    if benchmark_symbol in closes.columns and closes[benchmark_symbol].notna().any():
        bench_prices = closes[benchmark_symbol].values.astype(np.float64)
    else:
        logger.warning(f"Benchmark {benchmark_symbol} not available in price data")

    # ^VIX aligned to the benchmark calendar — lets the backtest use the SAME VIX-primary
    # regime classifier as live (strategy/regimes/classifier.py) instead of a SPY-only proxy.
    # None or NaN → live's missing-VIX rule (never defensive), counted by check_vix below.
    # Source matches the price path.
    vix_prices = None
    try:
        _cal = [str(d)[:10] for d in closes.index]
        if survivorship_free:
            from data.fmp_client import eod_prices as _eod

            _vdf = _eod("^VIX", _cal[0], _cal[-1], allow_fetch=True, adjusted=False)
            if _vdf is not None and len(_vdf):
                vix_prices = _align_vix(_vdf["close"], _cal)
        else:
            _vraw = yf.download(
                "^VIX", start=_cal[0], end=_cal[-1], progress=False, auto_adjust=False
            )
            if not _vraw.empty:
                _vc = _vraw["Close"]
                if hasattr(_vc, "columns"):
                    _vc = _vc.iloc[:, 0]
                vix_prices = _align_vix(_vc, _cal)
    except Exception as _vexc:
        logger.warning("VIX load failed (%s)", _vexc)
        vix_prices = None

    agg_df = agg_df[agg_df["symbol"].isin(set(stock_cols))].copy()
    sym_order = [s for s in stock_cols if s in agg_df["symbol"].values]
    agg_df = agg_df.set_index("symbol").loc[sym_order].reset_index()
    stock_cols = agg_df["symbol"].tolist()

    stock_prices = closes[stock_cols].values.astype(np.float64)
    # Causal daily dollar-volume aligned to the final stock order (survivorship-free path only).
    dollar_volume_daily = None
    rel_volume_daily = None
    dollar_vol_21d_daily = None
    _level = None
    if _sf_dollar_vol is not None:
        dollar_volume_daily = _sf_dollar_vol.reindex(
            index=closes.index, columns=stock_cols
        ).values.astype(np.float64)
        # peer-2 momentum confirmation input: trailing-5d / trailing-63d mean dollar
        # volume, causal (rolling windows end at each row). min_periods mirror the
        # live feature module so backtest and ETL agree on when the signal exists.
        from data.volume_features import _MIN_ROWS as _DV_MIN_ROWS

        _dv_frame = pd.DataFrame(dollar_volume_daily)
        _dv5 = _dv_frame.rolling(5, min_periods=_DV_MIN_ROWS["dollar_vol_5d"]).mean()
        _dv63 = _dv_frame.rolling(63, min_periods=_DV_MIN_ROWS["dollar_vol_63d"]).mean()
        rel_volume_daily = (_dv5 / _dv63.where(_dv63 > 0)).to_numpy(dtype=np.float64)
        # Sim mirror of the live risk.min_dollar_volume gate: trailing 21d mean through
        # d-1, built here on the FULL load so sliced windows keep their pre-window history.
        from .simulator import trailing_dollar_volume_panel

        dollar_vol_21d_daily = trailing_dollar_volume_panel(dollar_volume_daily)
        _level = _level_panel(stock_cols, closes.index)
        if level_dollar_volume:
            dollar_vol_21d_daily = dollar_vol_21d_daily * _window_level(_level)
    # Per-day tradeability aligned to the final stock order (survivorship-free path only):
    # Native prints alone define the peer universe for PIT and momentum scoring.
    tradeable_mask_daily = None
    share_adv_mask_daily = None
    if _sf_tradeable is not None:
        tradeable_mask_daily = (
            _sf_tradeable.reindex(index=closes.index, columns=stock_cols)
            .fillna(False)
            .values.astype(bool)
        )
        if pit and min_volume > 0:
            # Buy-only: use the dollar gate's d-1 window, including its minimum history.
            # A held name below the floor still needs its real scores for exits.
            with np.errstate(divide="ignore", invalid="ignore"):
                shares = np.where(tradeable_mask_daily, dollar_volume_daily / stock_prices, np.nan)
            share_adv_mask_daily = trailing_dollar_volume_panel(shares) >= min_volume
            del shares
    level_multiplier_daily = None
    if _level is not None and tradeable_mask_daily is not None:
        level_multiplier_daily = _exit_level(_level, tradeable_mask_daily)
        del _level
    else:
        logger.warning(
            "No dividend records in this load: every exit is judged on the dividend-adjusted "
            "close, while live reads quoted prices."
        )
    if strict_tuning:
        from .regime_scope import FEATURE_WARMUP_DAYS

        # Check the final PIT universe, not the roster or forward-filled marks.
        # Warm-up history alone never participates in a scored tuning window.
        if tradeable_mask_daily is None or not any(
            np.any(
                tradeable_mask_daily[FEATURE_WARMUP_DAYS:, j]
                & (share_adv_mask_daily[FEATURE_WARMUP_DAYS:, j] if share_adv_mask_daily is not None else True)
            )
            for j, sym in enumerate(stock_cols)
            if sym in delisted_symbols
        ):
            raise ValueError(
                "Confirmation requires a delisted stock from dead_universe.parquet with a "
                "tradeable positive native print in the scored span after feature warm-up"
            )
    # ffill ETF columns: the SF loader only ffills dead STOCKS, and the simulator's
    # ETF valuation line (sum of shares x price) has no per-day valid-mask — a single
    # missing ETF print would NaN the portfolio value and poison every chained metric
    # for the rest of the run. Index funds trade continuously; trailing ffill is the
    # same semantics already used for dead names.
    etf_prices_arr = (
        closes[etf_cols].ffill().values.astype(np.float64)
        if etf_cols
        else np.zeros((n_days, 0), dtype=np.float64)
    )

    # Rescore the loaded universe under the unified peer-relative engine so the
    # downstream array extraction reflects current scores.
    from strategy.scoring.composite import compute_metric

    if need_snapshot:
        compute_metric(agg_df, SCORE_WEIGHTS, SCORING_PARAMS)

    # Static value = the LIVE value_score (peer ranks + anchor blend + distress
    # penalties, on the same [-1, 1.5] scale as quality/income). The raw 0-5-scale
    # pe_comp/pb_comp ratios.yaml columns previously used here silently dominated
    # the composite by ~3x and skipped every penalty/blend. Both static components
    # carry the same array, so param slot 9 (value_pe_weight) is INERT on this
    # path — tuning must use the survivorship-free PIT path, where it stays live.
    value_scores = _col_arr(agg_df, "value_score")
    pe_comp = value_scores
    pb_comp = value_scores
    quality_scores = _col_arr(agg_df, "quality_score")
    income_scores = _col_arr(agg_df, "income_score")
    # Dead names also have a static (whole-window) ADV in the legacy assembly.
    volume_arr = _col_arr(agg_df, "volume") if need_snapshot else np.zeros(len(agg_df))

    sector_labels = (
        agg_df["sector"].fillna("Unknown").tolist()
        if "sector" in agg_df.columns
        else ["Unknown"] * len(agg_df)
    )
    industry_labels = tuple(
        agg_df["industry"].fillna("Unknown").tolist()
        if "industry" in agg_df.columns
        else ("Unknown",) * len(agg_df)
    )
    # Discretionary NEVER-BUY mask (industry/sector), mirroring the live gate in
    # data/fundamentals.py so the backtest evaluates the same investable universe. Gated by
    # backtest.apply_discretionary_exclusions (default on for live/backtest parity); set
    # False for full-universe research. None when off → select_candidates skips the gate.
    excluded_mask_arr = None
    if bool(BACKTEST_PARAMS.get("apply_discretionary_exclusions", True)):
        from util import EXCLUDED_STOCK_INDUSTRIES, EXCLUDED_STOCK_SECTORS

        excluded_mask_arr = np.array(
            [
                (industry_labels[i] in EXCLUDED_STOCK_INDUSTRIES)
                or (sector_labels[i] in EXCLUDED_STOCK_SECTORS)
                for i in range(len(industry_labels))
            ],
            dtype=bool,
        )
    market_caps_arr = (
        pd.to_numeric(agg_df.get("market_cap"), errors="coerce").values.astype(np.float64)
        if "market_cap" in agg_df.columns
        else np.full(len(agg_df), np.nan, dtype=np.float64)
    )

    yield_trap_mask = (
        agg_df["yield_trap_flag"].fillna(False).astype(bool).values
        if "yield_trap_flag" in agg_df.columns
        else np.zeros(len(agg_df), dtype=bool)
    )

    pos_arr = _col_arr(agg_df, "position_52w", default=np.nan)
    pos_arr = np.where(np.isfinite(pos_arr), pos_arr, np.nan)
    ret_arr = _col_arr(agg_df, "return_1m", default=np.nan)
    ret_arr = np.where(np.isfinite(ret_arr), ret_arr, np.nan)
    has_pos = np.isfinite(pos_arr)

    boundaries = np.array(_MOMENTUM_WARMUP["position_bin_boundaries"])
    bin_indices = np.searchsorted(boundaries, np.where(has_pos, pos_arr, 0.5), side="right").astype(
        np.int32
    )

    if mode == "walk_forward_price_only_test":
        pe_comp = np.zeros(len(agg_df), dtype=np.float64)
        pb_comp = np.zeros(len(agg_df), dtype=np.float64)
        quality_scores = np.zeros(len(agg_df), dtype=np.float64)
        income_scores = np.zeros(len(agg_df), dtype=np.float64)
        logger.info("walk_forward_price_only_test: fundamental arrays zeroed — momentum only")

    # Precompute rolling daily price features for dynamic re-scoring in simulation
    n_stocks = len(stock_cols)
    pos_52w_daily = np.full((n_days, n_stocks), np.nan)
    ret_1m_daily = np.full((n_days, n_stocks), np.nan)
    bin_indices_daily = np.zeros((n_days, n_stocks), dtype=np.int32)

    ret_5d_daily = np.full((n_days, n_stocks), np.nan)
    ret_3m_daily = np.full((n_days, n_stocks), np.nan)
    ret_6m_daily = np.full((n_days, n_stocks), np.nan)
    rs_3m_daily = np.full((n_days, n_stocks), np.nan)
    rs_6m_daily = np.full((n_days, n_stocks), np.nan)
    vol_3m_daily = np.full((n_days, n_stocks), np.nan)
    above_50dma_daily = np.zeros((n_days, n_stocks), dtype=bool)
    above_200dma_daily = np.zeros((n_days, n_stocks), dtype=bool)

    progress.metric("Stocks", f"{n_stocks:,}")
    progress.metric("Loaded", f"{n_days}d")
    progress.stage("Price features", f"{n_stocks:,} stocks")
    days = range(n_days)
    if progress.observation_scope() is not None:
        days = progress.tracked(days, "Rolling indicators", unit="days")
    for d in days:
        curr = stock_prices[d]
        win_start = max(0, d - 251)
        window = stock_prices[win_start : d + 1]
        lo = _window_stat(np.nanmin, window)
        hi = _window_stat(np.nanmax, window)
        rng = hi - lo
        valid52 = np.isfinite(rng) & (rng > 0) & np.isfinite(curr)
        safe_rng = np.where(valid52, rng, 1.0)
        raw_pos = np.where(valid52, (curr - lo) / safe_rng, np.nan)
        pos_52w_daily[d] = np.clip(raw_pos, 0.0, 1.0)

        if d >= 21:
            prev = stock_prices[d - 21]
            valid1m = (prev > 0) & np.isfinite(prev) & np.isfinite(curr)
            ret_1m_daily[d] = np.where(valid1m, curr / prev - 1.0, np.nan)

        valid_pos_d = np.where(np.isfinite(pos_52w_daily[d]), pos_52w_daily[d], 0.5)
        bin_indices_daily[d] = np.searchsorted(boundaries, valid_pos_d, side="right").astype(
            np.int32
        )

        if d >= 5:
            p5 = stock_prices[d - 5]
            valid5 = (p5 > 0) & np.isfinite(p5) & np.isfinite(curr)
            ret_5d_daily[d] = np.where(valid5, curr / p5 - 1.0, np.nan)

        if d >= 63:
            p63 = stock_prices[d - 63]
            valid63 = (p63 > 0) & np.isfinite(p63) & np.isfinite(curr)
            ret_3m_daily[d] = np.where(valid63, curr / p63 - 1.0, np.nan)

            w63 = stock_prices[d - 63 : d + 1]
            p_prev, p_next = w63[:-1], w63[1:]
            ok63 = (p_prev > 0) & np.isfinite(p_prev) & np.isfinite(p_next)
            dr63 = np.where(ok63, p_next / p_prev - 1.0, np.nan)
            vol_3m_daily[d] = _window_stat(np.nanstd, dr63) * np.sqrt(252)

            sp63 = bench_prices[d - 63]
            sp_d = bench_prices[d]
            if np.isfinite(sp63) and sp63 > 0 and np.isfinite(sp_d):
                spy_r3m = sp_d / sp63 - 1.0
                rs_3m_daily[d] = np.where(
                    np.isfinite(ret_3m_daily[d]), ret_3m_daily[d] - spy_r3m, np.nan
                )

        if d >= 126:
            p126 = stock_prices[d - 126]
            valid126 = (p126 > 0) & np.isfinite(p126) & np.isfinite(curr)
            ret_6m_daily[d] = np.where(valid126, curr / p126 - 1.0, np.nan)

            sp126 = bench_prices[d - 126]
            if np.isfinite(sp126) and sp126 > 0 and np.isfinite(bench_prices[d]):
                spy_r6m = bench_prices[d] / sp126 - 1.0
                rs_6m_daily[d] = np.where(
                    np.isfinite(ret_6m_daily[d]), ret_6m_daily[d] - spy_r6m, np.nan
                )

        if d >= 50:
            w50 = stock_prices[d - 49 : d + 1]
            ma50 = _window_stat(np.nanmean, w50)
            above_50dma_daily[d] = np.isfinite(curr) & (curr > 0) & (curr > ma50)

        if d >= 200:
            w200 = stock_prices[d - 199 : d + 1]
            ma200 = _window_stat(np.nanmean, w200)
            above_200dma_daily[d] = np.isfinite(curr) & (curr > 0) & (curr > ma200)

    has_pos_daily = np.isfinite(pos_52w_daily)

    cur_mbin = np.array(_MOMENTUM_WARMUP["position_bin_scores"])
    _vf = SCORING_PARAMS["factors"]["value"]
    cur_value = float(_vf["pe_weight"]) * pe_comp + float(_vf["pb_weight"]) * pb_comp
    cur_mom = _momentum_score_warmup_vec(bin_indices, has_pos, pos_arr, ret_arr, cur_mbin)
    sw = np.array(
        [
            SCORE_WEIGHTS["value"],
            SCORE_WEIGHTS["quality"],
            SCORE_WEIGHTS["income"],
            SCORE_WEIGHTS["momentum"],
        ]
    )
    sw = sw / sw.sum()
    baseline_scores = (
        sw[0] * cur_value + sw[1] * quality_scores + sw[2] * income_scores + sw[3] * cur_mom
    )
    # The unified peer engine already wrote `value_metric` in compute_metric above;
    # use that as the day-0 score so the sim's initial ranking matches.
    if "value_metric" in agg_df.columns:
        baseline_scores = (
            pd.to_numeric(agg_df["value_metric"], errors="coerce")
            .fillna(0.0)
            .values.astype(np.float64)
        )

    precomp = PrecomputedData(
        symbols=stock_cols,
        prices=stock_prices,
        pe_comp=pe_comp,
        pb_comp=pb_comp,
        quality_scores=quality_scores,
        income_scores=income_scores,
        yield_trap_mask=yield_trap_mask,
        bin_indices=bin_indices,
        has_position_52w=has_pos,
        position_52w_arr=pos_arr,
        return_1m_arr=ret_arr,
        etf_symbols=etf_cols,
        etf_prices=etf_prices_arr,
        baseline_scores=baseline_scores,
        sector_labels=sector_labels,
        volume_arr=volume_arr,
        mode=mode,
        universe_selection=universe_selection,
        lookahead_bias_level=lookahead_bias,
        benchmark_prices=bench_prices,
        benchmark_symbol=benchmark_symbol,
        position_52w_daily=pos_52w_daily,
        return_1m_daily=ret_1m_daily,
        bin_indices_daily=bin_indices_daily,
        has_position_52w_daily=has_pos_daily,
        ret_5d_daily=ret_5d_daily,
        ret_3m_daily=ret_3m_daily,
        ret_6m_daily=ret_6m_daily,
        rs_3m_daily=rs_3m_daily,
        rs_6m_daily=rs_6m_daily,
        vol_3m_daily=vol_3m_daily,
        above_50dma_daily=above_50dma_daily,
        above_200dma_daily=above_200dma_daily,
        spy_prices=bench_prices,
        industry_labels=industry_labels,
        market_caps=market_caps_arr,
        momentum_scores=cur_mom,
        dollar_volume_daily=dollar_volume_daily,
        rel_volume_daily=rel_volume_daily,
        dollar_vol_21d_daily=dollar_vol_21d_daily,
        excluded_mask=excluded_mask_arr,
        vix_prices=vix_prices,
        tradeable_mask_daily=tradeable_mask_daily,
        share_adv_mask_daily=share_adv_mask_daily,
        real_print_mask_daily=real_print_panel(
            stock_prices, dollar_volume_daily, tradeable_mask_daily
        ),
        level_multiplier_daily=level_multiplier_daily,
        dates=tuple(str(pd.Timestamp(d).date()) for d in closes.index),
    )
    # Attach point-in-time regime labels computed on the FULL load, where the 200-day MA
    # context exists. Windows sliced at offset k >= 200 then carry correct labels instead
    # of resetting to the day<200 "bullish" fallback at their day 0 (regime_scope warns
    # once about the genuinely history-less first 200 days of the full load).
    from .regime_scope import check_vix, regime_labels

    check_vix(precomp, required=strict_tuning or require_vix)
    precomp = precomp._replace(regime_labels_daily=regime_labels(precomp))

    # Point-in-time fundamentals: replace the static current-snapshot value/quality/income
    # arrays with CAUSAL per-day panels (survivorship-free honest path only). Live/current-
    # snapshot scoring is unchanged. Default on; hard-raise on failure unless the config
    # explicitly allows the (look-ahead) static fallback.
    if pit:
        from backtesting.pit_precompute import build_pit_factor_panels

        try:
            _panels = build_pit_factor_panels(
                symbols=stock_cols,
                dates=closes.index,
                prices=stock_prices,
                sectors=sector_labels,
                industries=industry_labels,
                position_52w_daily=pos_52w_daily,
                volume=None,
                rebalance_freq=int(BACKTEST_PARAMS.get("rebalance_frequency_days", 5)),
                scoring_cfg=SCORING_PARAMS,
                dollar_volume_daily=dollar_volume_daily,
                tradeable_mask_daily=tradeable_mask_daily,
            )
            precomp = precomp._replace(
                lookahead_bias_level=lookahead_bias.replace(
                    "static current-snapshot fundamentals", "point-in-time fundamentals"
                ),
                **_panels,
            )
            print(
                "PIT fundamentals: per-day value/quality/income panels built (no static-snapshot look-ahead)."
            )
        except Exception as exc:
            if strict_tuning or not bool(BACKTEST_PARAMS.get("allow_static_fundamentals_fallback", False)):
                raise RuntimeError(
                    f"point_in_time_fundamentals is on but PIT panels could not be built: {exc}. "
                    "Set backtest.allow_static_fundamentals_fallback: true to permit the "
                    "(look-ahead) static path, or fix the statement cache."
                ) from exc
            logger.warning(
                "PIT panels failed (%s) — falling back to STATIC fundamentals (look-ahead).", exc
            )
    print(
        f"Precomputed: {n_stocks} stocks, {len(etf_cols)} ETFs, {n_days} trading days "
        f"(lookahead bias: {precomp.lookahead_bias_level}). Ready."
    )
    return precomp
