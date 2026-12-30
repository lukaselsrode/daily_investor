# Daily Investor

A systematic investment platform built on Robinhood. Combines multi-factor fundamental scoring, AI-powered sentiment, and a full quantitative research stack — backtesting, walk-forward validation, parameter stability, regime detection, factor IC analytics, distribution regime analysis, and exposure diagnostics.

---

## Quickstart

```bash
# 1. Clone and install
git clone https://github.com/lukaselsrode/daily_investor.git
cd daily_investor
make venv   # creates .venv (uv if installed, else python3 -m venv) + installs [ui,dev]
# ...or manually: python -m venv .venv && source .venv/bin/activate && pip install -e ".[ui,dev]"
# If a Homebrew Python upgrade ever breaks .venv, `make venv` rebuilds it.

# 2. Add credentials (.env at project root)
cat > .env <<EOF
RB_ACCT=your_robinhood_email
RB_CREDS=your_robinhood_password
RB_MFA_SECRET=your_totp_secret        # optional — skips interactive MFA prompt
RB_DEPOSIT_BANK=TOTAL CHECKING        # optional — linked-bank nickname for weekly deposits (default: first linked)
ANTHROPIC_API_KEY=your_anthropic_key  # required for sentiment + LLM tune review
FMP_KEY=your_fmp_key                  # optional — enables automatic FMP maintenance and manual backfills
# SENTIMENT_MODEL=claude-opus-5-6     # optional override of cfg/config.yaml
EOF

# 3. Verify setup — fetch data and save first snapshot (no trades placed)
make fetch-data

# 4. Run a quick backtest to confirm everything works
make backtest DAYS=90

# 5. Launch the dashboard
make ui
```

That's it. The dashboard opens at `http://localhost:8501`.

**No Robinhood account?** The backtester and research tools work on historical CSV data — skip steps 2–3 and run `make backtest` or `make ui` directly after seeding `data/` with your own CSV files.

---

## Key Features

- **Multi-Factor Scoring** — Value (P/E + P/B, sector-relative), quality, income, and momentum → single `value_metric`
- **Momentum** — Relative strength vs SPY (3m/6m), risk-adjusted return, DMA trend structure, short-term momentum — all cross-sectionally percentile-ranked per day, causal
- **Value** — Sector-relative winsorized percentile ranking with distress penalties; replaces ratio-based value scoring
- **Three-Tier Market Regime** — Bullish / Neutral / Defensive via SPY 200DMA + VIX; raises ETF allocation, limits active buys, tightens stops in defensive mode
- **Factor Research Platform** — `FactorResearchEngine`: multi-horizon IC (5/20/60/120/252d), factor decay curves, decile monotonicity, rolling ICIR, cumulative IC
- **Distribution Regime Analysis** — Bimodality detection (GMM + BC test), local IC, cluster analysis, conditional alpha, threshold simulation — investigates whether alpha concentrates in score tails
- **Parquet Snapshot Store** — Each scoring run saves `data/snapshots/YYYY_MM_DD.parquet` for rolling IC and forward-return validation
- **Exposure Analytics** — Factor tilts (z-score vs universe), sector weights, HHI concentration, rolling exposure drift
- **Disciplined Sell Engine** — Hard sells (stop-loss, yield trap, quality floor) execute immediately; soft sells (take-profit, weak value) require Claude confirmation
- **Anti-Lookahead Backtest** — All rolling features computed causally; contribution-adjusted TWR (chain-link) for portfolio and benchmark
- **Validation-Aware Auto-Tune** — `scipy.differential_evolution` across Sharpe and Calmar feeds a multi-source candidate tournament (optima, blends, incumbent blends, `--random-topk` robust-search candidates, `--leads` saved vectors); the winner must pass held-out split gates, incumbent-relative excess/turnover gates, a paired random-window gate, a regime-symmetric 90/180/365/730d multi-horizon confirmation (catastrophe-scale tolerances — no single window holds a fine-grained veto), and a stress gauntlet through named historical bear/stress episodes (GFC '08 → 2022) before config.yaml is written. The tournament winner is also saved to `data/leads_selected_<days>d.npy` so a gate-blocked near-miss is re-testable via `--leads`. A churn penalty inside the DE objective steers the search away from turnover regions the gates reject
- **Optional LLM Tune Review** — Routes optimizer candidates through Claude for a second-opinion before applying
- **Batch AI Sentiment** — Async concurrent Claude calls with exponential backoff
- **Contribution-Timing Overlay** *(config-gated, ships disabled)* — Buy-the-dip weekly contribution sizing: a causal dip score (1w/1m returns, 20/60d drawdowns, 50/200DMA gaps) maps to a contribution multiplier under a rolling monthly budget with carry-forward; defensive-regime cap prevents knife-catching. `contribution_timing` tuning preset; compare via `python scripts/contribution_timing_compare.py` (flat vs default vs tuned across 90/180/365/730d + random windows, reporting MWR/ending value)
- **Streamlit Dashboard** — Five-section interactive UI covering operations, portfolio, research, validation, and system config

---

## Project Structure

```
daily_investor/
├── cfg/
│   ├── config.yaml                   # All tunable parameters (never commit credentials)
│   └── ratios.yaml                   # Industry valuation benchmarks (auto-updated)
├── data/
│   ├── agg_data_YYYY_MM_DD.csv       # Scored universe (newest always used)
│   ├── robinhood_data_YYYY_MM_DD.csv # Raw Robinhood fundamentals cache
│   ├── news_YYYY_MM_DD.csv           # News sentiment cache
│   ├── stock_tickers_YYYY_MM_DD.csv  # Universe ticker list cache
│   ├── holdings_YYYY_MM_DD.csv       # Portfolio snapshots
│   ├── buy_history.csv               # All-time buy log (wash-sale tracking)
│   ├── sell_history.csv              # All-time sell log
│   ├── peak_prices.json              # Per-symbol all-time-high tracker (trailing stop)
│   └── snapshots/
│       └── YYYY_MM_DD.parquet        # Daily scored universe snapshots (IC store)
├── src/
│   ├── cli/
│   │   ├── main.py                   # Argument parsing + command dispatch
│   │   └── commands.py               # Per-command handlers (fetch-data, run, backtest, …)
│   ├── core/
│   │   ├── types.py                  # Shared dataclasses: SimResult, TradeRecord, SellDecision
│   │   ├── logging.py                # Centralized logging configuration
│   │   ├── paths.py                  # Canonical path constants
│   │   └── utils.py                  # safe_float, run_async
│   ├── config/
│   │   ├── schema.py                 # Frozen dataclasses for all YAML sections
│   │   └── manager.py                # Singleton ConfigManager with cached_property sections
│   ├── data/
│   │   ├── cache.py                  # CSV read/write helpers
│   │   ├── universe.py               # Universe builder (scrapes Wikipedia + Robinhood sources)
│   │   ├── fundamentals.py           # Fundamentals fetch + scoring (yfinance + Robinhood)
│   │   ├── market.py                 # get_data(): full scored universe pipeline
│   │   ├── valuation.py              # Industry ratio fetching (FinViz)
│   │   └── sentiment.py              # Async Claude batch sentiment
│   ├── strategy/
│   │   ├── factor_interactions.py    # Research-only interaction variants (IC engine + UI; not in live scoring or the sim)
│   │   ├── snapshots.py              # Parquet snapshot store: save, load, prune, backfill, rescore
│   │   ├── scoring/                  # Unified peer-relative factor scoring engine (peer-3)
│   │   │   ├── composite.py          # compute_metric: blends factors → value_metric
│   │   │   ├── value.py              # Sector-relative winsorized percentile value scoring
│   │   │   ├── quality.py            # Fundamentals quality (ROE/FCF/accruals/margins/leverage, PIT)
│   │   │   ├── income.py             # Dividend factor: yield + payout sustainability, trap detection
│   │   │   ├── momentum.py           # Momentum factor scoring
│   │   │   ├── growth.py             # Growth factor scoring
│   │   │   └── peer.py               # Peer-relative ranking + anchor blending
│   │   └── regimes/
│   │       ├── models.py             # RegimeState, RegimeHistoryEntry, RegimeLabel
│   │       ├── detector.py           # RegimeDetector: live detect + historical replay
│   │       └── __init__.py
│   ├── research/
│   │   ├── ic_engine.py              # FactorResearchEngine: multi-horizon IC, decay, decile
│   │   └── distribution_regime_analysis.py  # DistributionAnalyzer: bimodality, tail IC, clusters
│   ├── portfolio/
│   │   ├── risk.py                   # RiskManager.can_buy() — position/sector/order gates
│   │   ├── sell_engine.py            # SellDecisionEngine.evaluate() — hard/soft sell logic
│   │   ├── manager.py                # PortfolioManager: sell_cycle, buy_cycle, rebalance
│   │   ├── harvest.py                # Profit harvesting + ETF routing
│   │   ├── decision_logger.py        # Structured decision audit log
│   │   ├── outcome_tracker.py        # Forward-return outcome backfill
│   │   ├── position_rationale.py     # Deterministic position rationale engine
│   │   ├── exit_analysis.py          # Exit signal analysis helpers
│   │   ├── decision_adjustment_engine.py  # HARVEST/TRIM/REVIEW downgrade logic
│   │   └── exposure/
│   │       └── analyzer.py           # ExposureAnalyzer: factor tilts, sector, HHI, drift
│   ├── execution/
│   │   ├── base.py                   # BrokerAdapter ABC
│   │   ├── paper.py                  # PaperBroker — in-memory, no API
│   │   └── robinhood.py              # RobinhoodBroker — live orders with retry backoff
│   ├── backtesting/
│   │   ├── types.py                  # PrecomputedData, SimResult, BacktestReport, TradeRecord
│   │   ├── data_loader.py            # load_and_precompute(), select_backtest_universe()
│   │   ├── simulator.py              # run_simulation(), score_stocks_at_day(), select_candidates()
│   │   ├── reports.py                # print_backtest_report(), compare_candidate_selection_modes()
│   │   ├── engine.py                 # BacktestEngine.run(): load → split → report
│   │   ├── validator.py              # WalkForwardValidator: absolute validation gate checks
│   │   └── results.py                # BacktestResult typed wrapper
│   ├── tuning/
│   │   ├── constants.py              # PARAM_NAMES, PARAM_BOUNDS, _CONFIG_PATH_TO_PARAM_IDX
│   │   ├── objective.py              # _objective(), run_simulation_for_objective()
│   │   ├── reports.py                # print_config_diff(), _diff_table()
│   │   ├── tuner.py                  # ParameterTuner: tune, auto_tune, apply_params
│   │   ├── stability.py              # StabilityAnalyzer: multi-window parameter scan
│   │   └── results.py                # TuneResult, AutoTuneResult, StabilityReport
│   ├── reporting/
│   │   ├── attribution.py            # Parameter stability classification
│   │   ├── diagnostics.py            # Stability summary CSV + robustness TXT
│   │   └── plots.py                  # Stability heatmaps and validation charts
│   ├── ui/
│   │   ├── streamlit_app.py          # Dashboard entry point
│   │   ├── utils.py                  # Shared UI helpers, path constants, CSV loaders
│   │   ├── layout/sidebar.py         # Navigation sidebar
│   │   ├── sections/                 # Top-level page sections (one per sidebar entry)
│   │   │   ├── operations.py
│   │   │   ├── portfolio.py
│   │   │   ├── research.py
│   │   │   ├── validation.py
│   │   │   └── system.py
│   │   └── components/               # Reusable tab components
│   │       ├── home.py               # System dashboard / status
│   │       ├── run_control.py        # CLI command builder + subprocess runner
│   │       ├── intents.py            # Order intent dry-run preview
│   │       ├── execution.py          # Live execution panel
│   │       ├── portfolio.py          # Holdings display
│   │       ├── exposure.py           # Factor tilts and sector exposure
│   │       ├── regime.py             # Regime inspector + effective config by regime
│   │       ├── scoring.py            # Scored universe explorer
│   │       ├── value_diagnostics.py  # Value distribution and decile analysis
│   │       ├── factor_analysis.py    # Factor correlation and orthogonalization
│   │       ├── rolling_ic.py         # Single-horizon rolling IC time series
│   │       ├── factor_lab.py         # Multi-horizon IC, decay curves, decile spread
│   │       ├── distribution_intelligence.py  # Bimodality, tail IC, clusters, threshold sim
│   │       ├── data_explorer.py      # Raw CSV/parquet explorer
│   │       ├── backtests.py          # Backtest runner + results
│   │       ├── stability.py          # Stability scan runner + heatmaps
│   │       ├── reliability.py        # Data pipeline integrity diagnostics
│   │       ├── config_viewer.py      # Config viewer + live editor (gated write)
│   │       └── logs.py               # Log tail + audit CSVs
│   ├── main.py                       # Live trading loop
│   └── util.py                       # Config constants, schema, CSV helpers
├── tests/                            # pytest test suite (no API credentials required)
│   ├── conftest.py
│   ├── test_config.py
│   ├── test_scoring.py
│   ├── test_risk.py
│   ├── test_sell_engine.py
│   ├── test_execution.py
│   ├── test_backtesting.py
│   ├── test_tuning.py
│   ├── test_reporting.py
│   └── test_cli.py
├── Makefile
├── pyproject.toml
└── .env                              # Credentials (never commit)
```

---

## CLI

```
daily-investor COMMAND [OPTIONS]
```

| Command | Description |
|---------|-------------|
| `fetch-data` | Fetch all data (valuations, dividends, holdings, fundamentals, news, snapshot) — **no trades placed** |
| `run` | Live trading run (sell + buy cycle) |
| `backtest DAYS` | Run backtest simulation |
| `tune DAYS` | Single-objective parameter tune — prints diff, no write |
| `auto-tune [DAYS]` | Dual-objective tune + multi-source candidate tournament (`--random-topk N`, `--leads a.npy`) gated by split, incumbent-relative, random-window, multi-horizon, and stress-gauntlet tiers (default: 90d) |
| `auto-tune-all` | Staged coordinate-ascent over interaction clusters + full windowed validation (`--profile`, `--clusters`) — research only. Prints its projected simulation cost before loading data; use `--checkpoint NAME` (resume with `--resume`) and `--max-seconds N` for anything above `--profile quick` — `standard` is ~14M sim-runs across six stages |
| `interaction-screen` | Screen which param clusters synergize/clash when co-tuned (`--profile quick\|standard\|deep`) — research only |
| `list-presets` | Print available tuning presets and exit (presets compose with `+`) |
| `stability-scan` | Parameter stability scan across multiple windows — research only, no writes |
| `report` | Run a quick 90-day backtest and print results |
| `update-outcomes` | Backfill realized future returns for past decisions — calibration only, never touches live scoring |
| `factor-map` | 3-D PCA/UMAP factor-space scatter of the scored universe |
| `experiment` | Side-by-side backtest of control variants A–G across windows (`--days 90,180,365`, `--variants A_baseline,...`, `--scope`) — in-memory overrides, no writes |
| `fmp <SUB>` | FMP cache operations: `status`, `validate-cache`, `backfill-prices`, `backfill-statements`, `backfill-delisted`, `build-dead-universe` |
| `snapshots <SUB>` | Snapshot maintenance — sub: `rescore` (re-score on-disk snapshots to the current model, with FMP fundamental/valuation/price backfill as-of each stem date) |
| `tune-etf-allocation` | Gated ETF/core sleeve allocation tournament (`--days`, `--mode regime\|defensive`, `--universe configured_only`, `--random-topk N`, `--apply`) — writes only the `etf_allocation` config section if all gates pass |
| `report-etf-allocation` | Print ETF/core sleeve diagnostics for the current config (`--days`) |

Research scripts:

```bash
make regime-sizing REGIME=neutral
# runs scripts/regime_sizing_random_window.py; read-only random-window exposure grid
```

**Key options:**

```
run:
  --op-mode safe|automated|no-sentiment
  --skip-data              Reuse existing CSVs (skip fetch)

auto-tune:
  --apply                  Write config.yaml if validation passes
  --force-apply            Write config.yaml unconditionally (debugging only)
  --llm-review             Claude second-opinion before applying
  --mode MODE              Backtest universe mode

all:
  --mode MODE              liquid_universe_full | walk_forward_price_only_test | current_universe_stress_test
  --objective sharpe|calmar|info_ratio   (info_ratio = excess-vs-SPY / tracking-error; active scope)
  --output-dir PATH
```

**Survivorship-free backtesting.** Set `backtest.survivorship_free: true` in `cfg/config.yaml`
(or tick the "🧬 Survivorship-free data" box in the UI Validation tab) to run every backtest and
tune against split-adjusted prices for the current universe **plus the delisted names** from the
FMP cache (`data/fmp_cache_adj/`), removing the ~35% survivorship inflation. Requires the cache to
be populated; falls back to yfinance with a warning if it is absent. Use the first-class FMP cache
commands to maintain it:

```bash
make fmp-status                       # daily-investor fmp status
make prepare-data                     # one-shot fetch + every backfill below (resumable)
daily-investor fmp backfill-prices --symbols current --start 2015-01-01
daily-investor fmp backfill-statements --symbols current --max-symbols 500
daily-investor fmp backfill-delisted
daily-investor fmp build-dead-universe
daily-investor fmp validate-cache
```

### Data Freshness

`make fetch-data` and fresh `make run` reuse public research inputs. Press **k** in
an interactive run to see hits, misses, expired entries, refreshes, deferrals,
failures, skipped calls, ages, and scoring warnings. The same breakdown is in the
Markdown and JSON run reports. Counts are per input, not unique companies. Saved
calls are counted where measurable (e.g. provider batches or Yahoo symbol requests),
not estimated HTTP traffic. Parallel worker times overlap.

```bash
make data-status                       # Offline inventory; cache-status is an alias
make fetch-data                        # Normal incremental refresh and scored snapshot
make fetch-data FORCE_REFRESH=1        # Bypass positive TTLs, not quota/cooldown limits
make fetch-data REFRESH_ONLY=prices    # Yahoo history + bounded FMP prices
make fetch-data REFRESH_ONLY=fundamentals # Broker research + bounded FMP dividends/filings
```

Targeted passes use the last `robinhood_data` universe. They update only research
inputs, not holdings, valuations, news, outcomes or scores. Run the full pipeline to
publish a new scored snapshot. The usual fetch-data notification wrapper still applies.
`SKIP_DATA=1` is a separate, explicitly cached scoring path.

- A fresh SPY reference anchors Yahoo adjusted histories. Per-symbol Parquet keeps
  up to 230 completed bars. A top-up overlaps ten bars; missing overlap or a material
  adjustment triggers a full download. The current day's bar isn't persisted before
  17:00 Eastern. The local reuse window is at most seven days. Broker-range and
  coverage checks still apply.
- Robinhood research fields and average volume: six hours at most, within the same
  Eastern date. Live quote, eligibility, order, account and execution checks never
  come from this store. Market structure and the shortlist share provider responses.
- Ratings and earnings: 24 hours, with early invalidation on relevant newer headlines.
  Earnings checks shorten to one hour near reporting dates. Empty responses get a
  15-minute retry window. Wikipedia index lists refresh daily; parse failures can
  fall back to the last successful list for up to seven days, with a warning.
- Sentiment requests validate FMP earnings (24 hours, one hour around earnings)
  and consensus (12 hours) on demand. Expired responses are omitted on failure,
  not silently served. Legacy date-only metadata is due on first use.
- Holdings and prior candidates are prioritized for refresh; the rest of the
  eligible universe is not dropped. Histories and public inputs live under
  `data/research_inputs_v1/`; existing FMP and news stores stay separate.

### Automatic FMP maintenance

With `FMP_KEY`, `make fetch-data` and fresh `make run` invocations check scored symbols
before loading features. Prices are due after 10 days, dividend histories after 30 days
(for payers or existing histories), and quarterly income, balance and cash-flow statements
after 45 days. These are ages of **successful checks**, not the company's last filing
or payment. Held symbols go first. Each pass interleaves prices, dividends and grouped
statements, prioritizing existing overdue files within each group before missing ones.
This reuses the existing refresh; there is no separate schedule or notification.

- `make fetch-data` attempts **all due checks once** by default, without a local
  call ceiling or maintenance deadline. A large backlog can take hours. `make run`
  retains a 120-second default for starting checks. After the first probe, up to
  `FMP_AUTO_WORKERS=4` requests overlap (range 1–8), sharing `FMP_THROTTLE_S`
  spacing (0.4 seconds by default). `FMP_DAILY_CAP` is off unless explicitly positive.
  Maintenance overlaps Yahoo prices unless `DAILY_INVESTOR_SERIAL=1` (one worker).
- `make fmp-plan` counts due checks and cooldowns offline against the last scored
  universe. `make fmp-catch-up` refreshes those FMP inputs alone, without publishing
  scores or calling the broker. It exits nonzero if interrupted by a provider error,
  a competing refresh or an operator limit. A 429 stops new requests; completed
  writes survive. Rerun to resume. The full fetch can finish with degraded FMP data:
  inspect the FMP summary, not just the process exit code.
- Step 4, **Data Freshness**, shows pending work and per-dataset outcomes. A successful response with
  no filing strictly before the run date in the last 135 days counts as **old filing**,
  not updated. It's eligible again after 7 days instead of 45. These are checks, not
  unique symbols. Deferred checks resume on the next fresh run. Provider failures keep the
  last good history; a partial batch does **not** clear stale-input safeguards.
- `FMP_AUTO_REFRESH=0 make fetch-data` uses local FMP files only. To tune one batch:
  `FMP_AUTO_MAX_CALLS=200 FMP_AUTO_MAX_SECONDS=180 make fetch-data`.
- Cached runs (`SKIP_DATA=1`) and backtest reads do not launch maintenance. Use the
  explicit quota-aware backfill commands above for deep history and delisted symbols.

---

## Run dashboard and local reports

The interactive `run` command follows the active phase: pipeline → portfolio and
recorded decisions → review. `fetch-data` is data-only. Press `?` for all controls;
`Esc` returns to automatic mode. No view submits or cancels an order.

| Keys | View |
| --- | --- |
| `d` / `b` / `s` / `r` | All decisions / candidates / holdings / rejected candidates |
| `o`, arrows | Cycle priority, score, rank or symbol; navigate columns and rows |
| `a` / `e` / `g` | Allocation and limits / broker order observations / candidate funnel |
| `c` / `h` / `t` | Claude usage and verdicts / source health / runtime comparisons |
| `k` | Data Freshness: provider reuse, work, ages and degraded inputs |
| `z` / `l` / `w` | Run review / full log / warnings |
| `f` / `q` twice | Follow the log / abort the run (does **not** cancel broker orders) |

Each decision row is the latest evaluation for a symbol and role, not a fill.
`Checks` includes repeated passes. Rejection counts refer to evaluations. Execution
counts are by broker order, including ETF orders. Unverified amounts stay unknown;
never infer executions from a decision, a submission or the absence of an open order.
Check unresolved orders directly at the broker before considering another run.

Both commands write a UTC-stamped `.md` + `.json` pair in `data/run_reports/`,
including under plain/cron output. Set `DAILY_INVESTOR_REPORT_DIR` to override the
local directory. Reports contain private portfolio data. They are diagnostic, never
inputs to the strategy, and do not trigger additional notifications. The timing view
compares command, mode and observed cache paths with up to ten earlier comparable
completions; missing history is shown as a dash. Overlap is the sum of concurrent
stage durations minus their union, **not** a benchmark against a serial run.
Claude cost is an estimate from reported input/output tokens at standard 5.6 rates;
unknown rates are not estimated. Provider unavailability is not a negative verdict.

### Decision diagnostics (read-only)

- `b` shows candidate risk as **pass**, **block**, or **not run**. A sentiment skip,
  budget stop, or early cap is not a risk approval. An order failure after approval
  is not a risk denial. A whole-share fallback shows its own recheck; the original
  fractional approval is recorded separately. Old ledgers are not rewritten.
- `c` shows frozen sentiment comparisons. Each run JSON keeps the final ranked
  bench per buy pass under `sentiment.shadow_passes`, including unused ranks,
  cache provenance, unavailable verdicts and local capacity checks. A selected
  fractional buy can be paired with the first higher-ranked genuine decline
  since the previous selection that could cover the same dollars locally. Missing
  checks, unavailable verdicts and whole-share orders never supply alternatives.
  No extra broker or model requests. These are decisions, **not fills**.
- `make sentiment-shadow` reads those reports and local adjusted closes from
  `FMP_CACHE_DIR/prices` (default `data/fmp_cache_adj/prices`). It reports the
  alternative minus selected price return in percentage points, averaging within
  ET dates before weighting dates equally. Both legs use the next SPY session's
  close and the first SPY close on/after 7, 30 or 90 calendar days from the
  decision date. Missing endpoints are excluded, not replaced. Versions, modes
  and thresholds are kept separate. Overlapping dates are not independent;
  this is not portfolio P&L, a causal test or a reason to change the gate.
- Backtest reports separate stock **opens** from **repeat adds**. Each simulated
  stock buy records shares and average basis before and after, notional including
  slippage, and commission separately. `trades_made` still counts opens, not all
  buys. ETF accounting and existing saved results are unchanged.

## Makefile Targets

Run `make` for everyday commands or `make help` for the full reference.
Neither starts a job. `make tui` opens the interactive backtest launcher.

```bash
# Data
make fetch-data            # Fetch fresh fundamentals + news, save CSVs + snapshot (no trades)
make fetch-data SKIP_NEWS=1 # Same, but reuse cached news (skip the slow news scrape)
make update-outcomes       # Backfill future return labels for past decisions (calibration only)
make fmp-status            # FMP cache/key/quota/coverage status
make prepare-data          # One-shot fetch + deep backfill of all survivorship-free data (FMP_SYMBOLS, FMP_START, FMP_MAX, ...)

# Live trading
make run                                    # Safe mode — manual confirmation at each step
make run OP_MODE=automated                  # Automated mode — no prompts (deposits the weekly shortfall on its own)
make run SKIP_DATA=1                        # Safe mode, reuse cached CSVs (faster)
make run OP_MODE=no-sentiment SKIP_DATA=1   # No sentiment, no trades — scoring + logic preview only
make run SKIP_NEWS=1                        # Refresh data but reuse cached news (skip slow news scrape)
# Every `daily-investor` command (so every make target that calls one: run, fetch-data,
# backtest, tune, auto-tune, auto-tune-all, stability, interaction-screen, report,
# update-outcomes, prepare-data, fmp-*) opens a full-screen dashboard in an interactive
# terminal once it has run for 2 seconds: stages, a live bar + ETA per step, the coloured
# log. For `run` and `fetch-data`, the top bar counts completed or skipped stages.
# Parallel tasks (∥) have independent counters; the ETA counts overlapping time once.
# Stale price, dividend and filing warnings stay visible through the exit summary.
# Whatever a command prints (a backtest report, a tune diff) is printed again on exit.
# Keys: q (twice) abort · w warnings · d decisions only · f pause/follow the log.
# Decisions show recorded signals, changes, scores, sentiment and reasons — not broker fills.
DAILY_INVESTOR_TUI=0 make run               # No dashboard — scrolling line output with inline progress bars
DAILY_INVESTOR_PLAIN=1 make run             # Plain line output — no bars or colour (automatic when piped or under cron)
DAILY_INVESTOR_LOG_LEVEL=DEBUG make run     # Also show per-symbol detail (classification overrides, benchmark changes)

# Backtesting
make tui                   # Pick days, scope and universe; preview command or Esc to cancel
make backtest DAYS=720 SCOPE=active_sleeve_compounding
# Single backtests open an interactive chart on completion. Validation is shown
# first when available. Returns exclude deposits. Zoom keeps the original basis.
# Click / ← →: inspect a session   +/-: zoom   0: reset zoom   Home/End: jump
# Tab: train/validation   d: return/drawdown   a: active/portfolio (active scope)
# q or Esc: return to the printed report. Comparisons and pipes stay text-only.
DAILY_INVESTOR_TUI=0 make backtest DAYS=720  # Skip the chart and dashboard
make backtest              # 365-day backtest (default mode)
make backtest DAYS=180
make backtest BT_MODE=walk_forward_price_only_test   # Walk-forward mode (low lookahead)
make backtest COMPARE=1    # A/B/C candidate selection mode comparison

# Parameter tuning (also available via make tui)
# Launcher auto-tune uses RESEARCH_ONLY=1 and refuses automatic config writes or LLM review.
# Live: best penalized score vs incumbent, recent convergence, evaluations,
# estimated time to the optimizer budget (early convergence and polish vary).
# After tuning, use 1–4 to explore results; q returns to the full text report.
# 1 Search: Tab cycles objectives/stages. Scores are not returns.
# 2 Compare: Tab switches train/validation, d drawdown, a sleeve where available.
#   Click or ← → to inspect, +/- zoom, 0 reset. Costs/turnover are portfolio-wide.
# 3 Parameters: ↑ ↓ inspect raw vector values. ◆ = move ≥10% of parameter range,
#   not statistical significance. Stability uses this scan or the newest local
#   reports[/stability]/stability_summary_*.csv, not necessarily the same settings.
# 4 Reliability: ↑ ↓ scroll reasons, lagged regime returns and paired differences.
#   [ ] switches stability horizons (separate fits). Only matching windows count;
#   spans can overlap. Staged replication is training evidence, not a holdout.
#   PASS/REJECT describes the checks run, not permission to apply. Single-objective
#   tune has no holdout (INCONCLUSIVE); auto-tune uses validation for selection.
# Non-TTY and DAILY_INVESTOR_TUI=0 retain the normal noninteractive workflow.
make tune                  # Single-objective tune, no write  (TUNE_DAYS=120  OBJ=sharpe)
make auto-tune             # Dual-objective tune, walk-forward validation, no write
make auto-tune APPLY=1     # auto-tune + write config.yaml if validation passes
make auto-tune LLM=1       # auto-tune + Claude second-opinion + apply
make auto-tune PRESET=active_core_weights  # Tune a single active-sleeve preset (names: make list-presets)
make list-presets          # List tunable presets

# Research & diagnostics
make stability             # Parameter stability scan across multiple windows
make interaction-screen    # Screen which param clusters synergize/clash (PROFILE=quick|standard|deep)
make auto-tune-all         # Staged tune over interaction clusters + windowed validation (PROFILE=, CLUSTERS=)
make report                # Quick 90-day backtest → reports/
make regime                # Print current market regime (live SPY + VIX)
make regime-sizing REGIME=neutral  # Random-window sizing/exposure grid; writes reports/regime_sizing_neutral.csv
make ic                    # Print IC summary across default horizons (needs ≥ 2 snapshots)
make snapshot-info         # Show snapshot store status (count, date range)
make snapshot-backfill     # Backfill parquet snapshots from existing agg_data CSVs

# Dashboard
make ui                    # Launch Streamlit dashboard

# Development
make check                 # Run both gates: test + hygiene
make install               # Install / reinstall package in editable mode
make install-system        # Install editable, bypassing Homebrew protection (macOS Homebrew Python)
make test                  # Run full pytest suite
make test-watch            # Re-run tests on file changes (requires pytest-watch)
make lint                  # Run ruff linter over src/ and tests/
make format                # Auto-format src/ with ruff
make arch-check            # Import-linter layer boundary contracts
make hygiene               # lint + arch-check (blocking gate)
make type-check            # MyPy (advisory)
make dead-code             # Vulture dead-code scan (advisory)
make complexity            # Radon complexity report (advisory)
make pre-commit-install    # Install pre-commit hooks
```

### Data refresh performance

On a full refresh, news and market structure overlap fundamentals and price history.
The news cache reuses recent long-tail results and checks newly shortlisted symbols
once the current scores are available. `DAILY_INVESTOR_SERIAL=1` restores serial
stages; `PRICE_HISTORY_THREADS=1` separately restores serial Yahoo price downloads.
Price history retries missing symbols and stops a broad refresh before it publishes
new scores if too few usable histories remain. Prices still fetch full adjusted
history; there is no incremental on-disk price cache.

---

## Architecture

```
ui/          renders
ui/services/ orchestrates
cli/         dispatches
backtesting/ simulates
tuning/      searches parameters
portfolio/   decides buys/sells
strategy/    scores stocks
research/    evaluates offline (read-only)
reporting/   summarizes results
config/      loads and validates config
core/        shared types, paths, utils
execution/   broker adapters
```

Import rules: no `streamlit` in core packages; no `ui/` imports in core packages.
See `AGENTS.md` for the full architecture contract.

---

## Scoring Model

### Factor Scores

| Score | What it measures |
|-------|-----------------|
| `value_score` | Sector-relative P/E and P/B cheapness (winsorized percentile ranking, distress penalties) — sole owner of valuation |
| `income_score` | Dividend factor: peer-ranked yield weighted with FMP payout sustainability (FCF coverage, growth, payment streak); 0 if yield trap or no yield |
| `quality_score` | Statement fundamentals (peer-3): ROE, FCF/assets, accrual discipline, gross margin + trend, leverage, share-count discipline — PIT from the FMP cache |
| `momentum_score` | Multi-factor: relative strength, risk-adjusted return, DMA trend, short-term momentum |

The four factors are deliberately orthogonal (peer-3, 2026-08): dividends live only in
income, valuation only in value, tradability only in the reliability layer, price
geometry only in momentum. `scoring_model_version` stamps every snapshot; historical
snapshots and the decision ledger were migrated with `snapshots rescore` plus a
one-time ledger migrator, since removed (verify: `scripts/verify_peer3_migration.py`).

### Composite Score

```
value_metric = sw_value    × value_score
             + sw_quality  × quality_score
             + sw_income   × income_score
             + sw_momentum × momentum_score
```

Current weights (`score_weights` in `config.yaml`):

```yaml
score_weights:
  value:    0.05
  quality:  0.45
  income:   0.05
  momentum: 0.45
```

### Momentum Score

All sub-scores are **cross-sectionally percentile-ranked** across the live universe each day. Causal — no lookahead.

| Sub-factor | Default weight | What it captures |
|---|---|---|
| `rs_3m` | 0.25 | Return_3m − SPY_3m (relative strength, 3-month) |
| `rs_6m` | 0.25 | Return_6m − SPY_6m (relative strength, 6-month) |
| `risk_adj_3m` | 0.20 | return_3m / realized_vol_3m (Sharpe-like, 63-day) |
| `trend_structure` | 0.15 | Price vs 50 DMA and 200 DMA |
| `return_1m` | 0.10 | Raw 21-day return, percentile-ranked |
| `return_5d` | 0.05 | 5-day short-term check |

Penalties after weighting: falling-knife (3m return < −15%), overextension (52w position > 97%), high volatility (annualized vol > 50%). Final score clamped to [−1.0, 1.5].

### Value Score

1. Within each sector (min 5 stocks), winsorize P/E and P/B at 5th/95th percentile
2. Percentile-rank each stock against its sector peers (low PE → high rank)
3. Blend: `0.60 × pe_rank + 0.40 × pb_rank`, scaled to [−1.0, 1.5]
4. Distress penalties: PE ≤ 5 → −0.30; negative EPS → −0.25
5. Falls back to global ranking for sectors with fewer than 5 stocks

---

## Market Regime

| Regime | Trigger | ETF alloc | Max stock buys | Stop adjustment |
|--------|---------|-----------|---------------|-----------------|
| **Bullish** | SPY above 200DMA AND VIX < 20 | 72% (base) | 4 (base) | none |
| **Neutral** | SPY below 200DMA OR VIX 20–30 | 77% | 4 | none |
| **Defensive** | VIX ≥ 30 | 85% | 3 | +0.05 tighter; ETF MA filter on |

All thresholds configurable under `regime:` in `config.yaml`. `RegimeDetector` also exposes confidence scores calibrated by distance from VIX thresholds.

```python
from strategy.regimes import RegimeDetector

state = RegimeDetector().detect()             # live fetch
state = RegimeDetector().detect_from_data(    # pure computation, testable
    spy_price=580.0, spy_ma200=540.0, vix=18.0
)
history = RegimeDetector().classify_history(days=365)   # historical replay
```

---

## Factor Research Platform

### Snapshot Store

Every scoring run saves a dated Parquet file to `data/snapshots/YYYY_MM_DD.parquet`. These are the foundation for all rolling IC and forward-return validation.

```bash
make snapshot-info          # count + date range
make snapshot-backfill      # migrate existing agg_data CSVs to parquets
make ic                     # quick IC summary (needs ≥ 2 snapshots)
```

### FactorResearchEngine

```python
from research.ic_engine import FactorResearchEngine

engine = FactorResearchEngine()
ic_df  = engine.compute_multi_horizon_ic(horizons=[5, 20, 60, 120])
summ   = engine.compute_ic_summary(ic_df)
decay  = engine.compute_factor_decay()
spread = engine.compute_decile_spread("momentum_score", horizon_days=20)
```

| Method | Returns |
|---|---|
| `compute_multi_horizon_ic(factors, horizons, ic_type)` | `[date, factor, horizon_days, ic, n_stocks, p_value]` |
| `compute_ic_summary(ic_df)` | `[factor, horizon_days, mean_ic, icir, hit_rate, t_stat]` |
| `compute_factor_decay(factors)` | IC vs horizon per factor — the decay curve |
| `compute_decile_spread(factor, horizon_days)` | Mean forward return by score decile |
| `compute_rolling_icir(factor, horizon_days, window)` | Trailing ICIR over time |
| `compute_regime_conditioned_ic(factors, horizon_days)` | IC per factor × market regime |

IC > 0.05 = moderate signal. ICIR > 0.5 = actionable.

### Distribution Regime Analysis

Tests whether the bimodal peer-relative value score distribution contains predictive information.

```python
from research.distribution_regime_analysis import DistributionAnalyzer

ana = DistributionAnalyzer(agg_df)
bm  = ana.test_bimodality("value_metric")        # BC coefficient + GMM BIC k=1 vs k=2
buckets = ana.compute_tail_buckets(               # returns by top/mid/bottom percentile
    "value_metric", "return_1m"
)
local_ic = ana.compute_local_ic("value_metric")  # IC in sliding windows — reveals nonlinearity
clusters = ana.compute_clusters(n_clusters=2)    # GMM regime clustering
cond_ic  = ana.compute_conditional_ic(           # IC of value within momentum quartiles
    "value_score", "momentum_score"
)
sim = ana.simulate_threshold_modes(              # rank-based vs threshold-gated selection
    "value_metric", "return_1m"
)
```

---

## Portfolio Risk Controls

| Rule | Config key | Default | Behaviour |
|------|-----------|---------|-----------|
| Liquidity gate | `min_liquidity_volume` | 500,000 | Skip if avg volume below threshold |
| Order size cap | `max_order_pct_of_cash` | 10% | Cap single order to 10% of available cash |
| Position cap | `max_single_position_pct` | 5% | Reduce buy so total position ≤ 5% of portfolio |
| Sector cap | `max_sector_pct` | 25% | Reduce buy so sector exposure ≤ 25% |
| Minimum order | `min_order_amount` | $5.00 | Skip if reduced amount falls below this |
| ETF floor | `min_index_pct` | 65% | ETF allocation floor; optimizer cannot breach |

When a cap is hit the allocation is **reduced** to the maximum allowed. The buy is skipped only if the reduced amount falls below `min_order_amount`.

---

## Sell Decision Engine

### Hard Sells — execute immediately, sentiment cannot override

| Trigger | Condition |
|---------|-----------|
| Stop loss | `percent_change ≤ stop_loss_pct` (default −20%) |
| Trailing stop | `price / peak_price − 1 ≤ trailing_stop_pct` (default −8%), profit-armed: only once `peak_price ≥ cost × (1 + trailing_stop_arm_gain)` |
| Yield trap | `yield_trap_flag=True` and `value_metric < sell_weak_value_below` |
| Quality floor | `quality_score < sell_low_quality_below` (default −0.25) |

### Soft Sells — Claude can override with HOLD

| Trigger | Condition |
|---------|-----------|
| Take profit | `percent_change ≥ take_profit_pct` (default +60%) and `value_metric` below floor |
| Weak value | `value_metric < sell_weak_value_below` and held ≥ `min_days_held_before_value_exit` days |

Soft sells are sent to Claude. `HOLD` with confidence ≥ `sell_sentiment_override_confidence` (default 85%) keeps the position. Profit harvesting routes take-profit proceeds to core ETFs rather than idle cash.

---

## Backtest Engine

### Modes

| Mode | Lookahead | Universe |
|------|-----------|----------|
| `liquid_universe_full` | MEDIUM | Full liquid universe, deterministic (default; `max_symbols: 0`) |
| `walk_forward_price_only_test` | LOW | Full liquid universe; fundamental arrays zeroed, momentum only |
| `current_universe_stress_test` | HIGH | Current `value_metric` top-N — **not predictive**, stress test only |

### Causal Rolling Features

| Feature | Lookback |
|---------|---------|
| `return_1m` | 21 bars |
| `return_5d` | 5 bars |
| `return_3m / rs_3m` | 63 bars |
| `return_6m / rs_6m` | 126 bars |
| `realized_vol_3m` | 63 bars |
| `above_50dma` | 50 bars |
| `above_200dma / position_52w` | 200 / 252 bars |

Cross-sectional percentile ranking across stocks at one point in time is **not** a lookahead bias.

---

## Parameter Tuner

`scipy.optimize.differential_evolution` maximizes Sharpe or Calmar ratio over a back-simulation window.

### Tunable Parameters

```
score_weights (quality, momentum)
index_pct                   — ETF allocation fraction
trailing_stop_pct           — trailing stop distance from peak
trailing_stop_arm_gain      — gain from cost the peak must reach before the trail is live (0 = always)
scoring.momentum_inputs.weights sub-weights:
  rs_3m, rs_6m, risk_adj_3m, trend_structure, return_1m
```

Safety parameters (hard stop-loss, position caps, order caps) are never touched by the optimizer. `score_weights.value` and `score_weights.income` are frozen by default.

### Validation Gates (auto-tune)

Before writing any changes to `config.yaml`, the selected tournament candidate must clear every tier in order:

| Tier | Gate | Config keys (defaults) |
|------|------|------------------------|
| 1. Absolute floors | excess vs benchmark / max drawdown / Sharpe on the held-out split | `min_validation_excess_return` (0.0%), `max_validation_drawdown` (−20%), `min_validation_sharpe` (0.25) |
| 2. Incumbent-relative | must beat the current config's validation excess; turnover capped | `min_excess_vs_incumbent` (0.0), `max_turnover_multiple` (2.0) |
| 3. Random-window | paired win rate + median excess + robust score vs incumbent on shared random sub-windows | `random_window_gate.*` (12×120d over 730d, `min_win_rate` 0.5) |
| 4. Multi-horizon confirm | regime-symmetric trailing windows; catastrophe-scale tolerances only — no single window holds a fine-grained veto | `multi_horizon_confirm.*` (`regress_tolerance` 0.04 sub-400d; `long_catastrophe_excess` 0.10 / `long_catastrophe_drawdown` 0.05) |
| 5. Stress gauntlet | must SURVIVE named historical stress regimes vs the incumbent (falsification, not win-requirements); skipped episodes are reported, never silent | `stress_gauntlet.*` (episodes GFC '08, 2011, 2015, Q4 '18, COVID '20, 2022; pre-2021 episodes are survivor-biased — dead-name coverage starts 2021) |

---

## Streamlit Dashboard

Five top-level sections, each with tabs. Launch: `make ui`

### ⚡ Operations

| Tab | Description |
|-----|-------------|
| 🏠 Dashboard | System status, config summary, data freshness, log tail |
| 🚀 Run Control | Build any CLI command with full options; streams subprocess output live |
| 🎯 Order Intents | Dry-run preview of proposed buys/sells/harvests without placing orders |
| ⚡ Execute | Direct execution panel for live order placement |

### 💼 Portfolio

| Tab | Description |
|-----|-------------|
| 📊 Holdings | Current positions from Robinhood with cost basis and P&L |
| ⚖️ Exposure | Factor tilts, sector allocation, HHI concentration, rolling exposure drift |
| 🌡️ Regime | Current regime thresholds; effective config (ETF %, max buys, stops) under each regime |

### 🔬 Research

| Tab | Description |
|-----|-------------|
| 📊 Overview | Synthesized IC conclusions; factor signal strength by horizon |
| 🔍 Factors | Scoring universe explorer + Value diagnostics (PE/PB ranks, sector comparison) |
| 📡 IC Analysis | Multi-horizon IC, factor decay curves, cumulative IC, ICIR; rolling IC time series |
| 📊 Rank & Deciles | Decile monotonicity — does higher score predict better returns? |
| 🔗 Correlations | Pairwise factor IC, VIF, OLS residualization, variance decomposition |
| 🌡️ Regime | IC conditioned on market regime (bull/bear/high-vol/sideways) |
| 🧬 Distribution | Bimodality test, tail analysis, local IC, GMM clusters, conditional alpha, threshold simulation |
| 🔎 Single Stock | **Decision-support only — places NO orders.** Single-name deep dive (Universe tab): latest holdings exposure, cached factor scores, yfinance price/trend/fundamentals/news + options surface, Reddit/X social evidence (spam-filtered, with provenance), leveraged-ETF diagnostics (realized beta/correlation + cumulative vs daily-reset 2× with risk notes), and a hypothetical position-structure helper. Fails closed if yfinance/network is unavailable. |
| 🧪 Experimental | Raw CSV/parquet explorer; prototype analyses |

### ✅ Validation

| Tab | Description |
|-----|-------------|
| 📈 Backtests | Run `BacktestEngine` interactively; full results, benchmark comparison, validation split |
| 🔭 Stability & Robustness | Multi-window parameter stability scan; heatmaps; Sharpe vs Calmar spread |
| 🩺 Reliability | Data pipeline integrity: NaN rates, zero-score coverage, liquidity failures |
| ⚙️ Tuning | Dual-objective auto-tune; view diff and validation status; apply with gate |

### ⚙️ System

| Tab | Description |
|-----|-------------|
| 🛠️ Config | Interactive `config.yaml` viewer with section-by-section display; live edit mode (gated) |
| 📋 Logs & Audit | Application log tail; order history; audit CSVs |

### Safety

- The UI starts in **read-only mode** by default
- The live-execution toggle is locked unless `ui.allow_live_execution: true` in config
- All paths go through the same `RiskManager` and audit logging as the CLI

```yaml
# cfg/config.yaml — enable controlled live execution from the UI
ui:
  allow_live_execution: true
  allow_config_writes: true      # enables the Config tab edit mode
  allow_force_apply: false
```

---

## Setup

**Requirements:** Python 3.10+, Robinhood account, Anthropic API key

```bash
git clone https://github.com/lukaselsrode/daily_investor.git
cd daily_investor

python -m venv .venv
source .venv/bin/activate

pip install -e ".[ui,dev]"     # installs CLI + Streamlit + dev tools
```

`.env` file (at project root):
```
RB_ACCT=your_robinhood_email
RB_CREDS=your_robinhood_password
RB_MFA_SECRET=your_totp_secret         # optional: skips interactive MFA prompt
RB_DEPOSIT_BANK=TOTAL CHECKING         # optional: bank nickname for weekly deposits (default: first linked)
ANTHROPIC_API_KEY=your_anthropic_key   # required for sentiment and LLM tune review

# Optional — social-sentiment enrichment (Reddit/X). All optional; absence just
# downgrades the Reddit fetch to public JSON, then the Atom/RSS feed.
REDDIT_CLIENT_ID=your_reddit_app_id        # official Reddit app-only OAuth (preferred)
REDDIT_CLIENT_SECRET=your_reddit_app_secret
REDDIT_USER_AGENT=your-app/1.0 by u/you    # optional; Reddit asks for a descriptive UA
X_BEARER_TOKEN=your_x_api_bearer_token     # optional; enables X via the official API only
```

Reddit OAuth uses the **app-only `client_credentials`** grant (no user login) against
`oauth.reddit.com` — it is ToS-clean and avoids the 403s/rate-limits anonymous server
requests hit. No browser automation or HTML scraping is used anywhere. (This is the same
read-only application-only OAuth that PRAW would use under the hood, done directly with
`requests` — so **PRAW is not a dependency**.)

Optional Reddit comments and the social-news opt-out are configured under `social_news` in `cfg/config.yaml`.

```bash
daily-investor --help
make fetch-data                        # verify credentials + save first snapshot
make ui                                # launch dashboard
pytest                                 # runs all tests — no credentials needed
```

---

## Typical Workflow

```bash
# Day-to-day: fetch data, review in dashboard, then run
make fetch-data            # pulls fresh fundamentals + news, saves snapshot
make ui                    # review scored universe, regime, and portfolio

make run                   # execute live strategy (safe mode)

# Research (after accumulating ≥ 2 snapshots)
make ic                    # quick IC check
make ui                    # Research → IC Analysis, Distribution Intelligence tabs

# Periodic maintenance
make auto-tune             # review tuning diff
make auto-tune APPLY=1     # apply if satisfied
make stability             # check parameter sensitivity
```

---

## Configuration Reference

Key sections in `cfg/config.yaml`:

```yaml
# Factor weights (quality + momentum drive most of the signal)
score_weights:
  value:    0.05
  quality:  0.45
  income:   0.05
  momentum: 0.45

# ETF allocation by regime
index_pct: 0.72     # bullish baseline

regime:
  spy_ma_period: 200
  vix_neutral_threshold: 20.0
  vix_defensive_threshold: 30.0
  neutral:
    index_pct_override: 0.77    # slight ETF tilt vs bullish
    max_buys_override: 4        # unchanged from base
  defensive:
    index_pct_override: 0.85
    max_buys_override: 3
    stop_loss_tighten: 0.05

# Peer-relative factor scoring (unified `scoring` block — replaces the
# legacy value_v2/momentum_v2/scoring_v3 top-level keys)
scoring:
  factors:
    value:
      enabled: true
      peer_relative: true
      pe_weight: 0.7
      pb_weight: 0.3
      anchor_blend: 0.5

# Backtest
backtest:
  default_mode: liquid_universe_full
  starting_capital: 5000.0
  weekly_contribution: 400.0
  slippage_bps: 10.0
  train_pct: 0.70

# Snapshot store
snapshots:
  enabled: true
  retention_days: 365

# Optimizer control — these parameters are never tuned
tuning:
  frozen_parameters:
    - score_weights.value
    - score_weights.income
    - metric_threshold
```

### Operating Modes

| Mode | `--op-mode` | `auto_approve` | `use_sentiment` |
|------|-------------|---------------|-----------------|
| Safe | `safe` | false | true |
| Automated | `automated` | true | true |
| No Sentiment | `no-sentiment` | false | false |

**Weekly deposit.** Every run compares available cash with `weekly_investment` (or the
contribution-timing recommendation) and pulls the shortfall from the linked bank via ACH.
Safe / no-sentiment modes ask `[y/n]`; automated mode requests it without a prompt. Both
paths share the same guards: at most one request per calendar day (`data/last_deposit.json`
remembers the last accepted transfer, so a re-run never pulls twice), never more than
`contribution_timing.max_weekly_contribution` in one request, and the run waits up to 90s
for Robinhood's instant credit before sizing orders. The source account is the first linked
bank unless `RB_DEPOSIT_BANK=<nickname>` is set in `.env`.

---

## Troubleshooting

**Portfolio page crashes with `Unknown format code '%' for object of type 'str'`** — A config value under `regime.neutral` was saved as the string `"None"` (YAML quirk) instead of a number. Use YAML `null` or a real float. The `regime.neutral` block should have numeric overrides.

**Inflated `value_metric` from stale CSVs** — The bot always loads the most-recently dated CSV. Delete stale files from `data/` or run without `--skip-data` to regenerate.

**"All stocks show NEUTRAL"** — Batch Claude call failed. Check `investment_bot.log`. Common causes: missing `ANTHROPIC_API_KEY`, or Python < 3.10 event loop. Use `--op-mode no-sentiment` to bypass.

**"Config NOT written: validation gates failed"** — Tuned parameters didn't pass the held-out validation window. Use `--force-apply` only for manual inspection — not production.

**"⚠ unstable" in the diff table** — A parameter's Sharpe-opt and Calmar-opt values differ by > 5%. The averaged value may not be robust; review manually before applying.

**Not enough snapshots for IC computation** — `FactorResearchEngine` needs ≥ 2 dated parquets in `data/snapshots/`. Run the bot (or `make fetch-data`) on at least two separate days, or backfill: `make snapshot-backfill`.

**GMM test unavailable** — Install `scikit-learn`: `pip install -e ".[ui]"` (it's included in the `ui` extras).

---

## Security

- Never commit `.env` or any file containing credentials
- All sensitive values are read from environment variables at runtime
- The LLM review payload contains only performance metrics and parameter candidates — never account IDs, balances, or PII
- Safety parameters (stop-loss, position caps, order caps) are excluded from the optimizer
- `--op-mode` affects only the current process — it never writes to `config.yaml`

---

## Disclaimer

This software is for educational purposes only. Use at your own risk. The authors are not responsible for any financial losses. Always conduct your own research and consider consulting a licensed financial advisor before making investment decisions.

## License

MIT License — see [LICENSE](LICENSE) for details.
