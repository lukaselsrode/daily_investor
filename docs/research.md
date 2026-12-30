# Research guide

[README](../README.md) · [Data setup](operations.md#first-refresh) · [Contributing](../CONTRIBUTING.md)

[Backtests](#backtests) · [Scoring and portfolio rules](#scoring-and-portfolio-rules) · [Factor research](#factor-research) · [Tuning](#tuning)

## Backtests

Start with `make tui` to choose the job, horizon and universe interactively.
Review the command before launching it. For repeatable comparisons, record the
exact command, code revision, configuration, snapshot date and cache coverage.

```bash
make backtest DAYS=365
make backtest DAYS=365 SCOPE=active_sleeve_compounding
make backtest DAYS=365 COMPARE=1
```

The first run tests the portfolio, including its ETF allocation. The second
isolates the active stock sleeve and compounds its proceeds. The third compares
candidate selection modes. None submits orders. A simulation can still download
market data and write local results.

### Reading results

- **Check data first.** Verify the effective universe, dates, number of symbols,
  trades, benchmark and warnings. A flat curve with zero trades is not evidence
  that a stock strategy reduced risk. Short samples can be dominated by warm-up.
- **Compare like with like.** Use contribution-adjusted returns, not the change
  in account value. Compare with the benchmark over the same dates. Inspect
  drawdown and turnover alongside return. Don't attribute ETF gains to stock picks.
- **Separate selection from evaluation.** A validation window used to select a
  winner isn't an untouched test. Reserve a later period for the final comparison.
  For random windows, use the same eligible starts for both versions and report
  overlap and failures; overlapping windows aren't independent trials.

### Data and bias

| `BT_MODE` | What the test can tell you |
| --- | --- |
| `liquid_universe_full` | Default full liquid universe. Check historical membership and point-in-time coverage before drawing conclusions. |
| `walk_forward_price_only_test` | Price-only diagnostic. Removing fundamentals can prevent the active stock filters from admitting any names. |
| `current_universe_stress_test` | Uses today's ranking to select historical names. A stress test, not predictive evidence. |

The [loader](../src/backtesting/data_loader.py) reads scored `agg_data` and uses
`backtest.survivorship_free` to request adjusted historical prices including
delisted names. An absent FMP prices directory can trigger a warning and a
fallback to Yahoo. That is a different universe. Verify actual delisted-name
coverage, not just a configuration flag. With point-in-time fundamentals enabled,
check that filings were available by the evaluation date. A present-day statement
cannot stand in for a missing historical one. See [historical data](operations.md#historical-data).

### Terminal charts

Single backtests open an interactive chart on supported terminals. Use `Tab` for
training/validation, `d` for return/drawdown and `a` for active/portfolio when
available. Click or use the arrow keys to inspect dates. `+` / `-` zoom, `0`
resets and `Home` / `End` jump to the edges. Zoom doesn't change the return basis.
Use `q` or `Esc` to return to the printed report. Comparisons and pipes use text;
`DAILY_INVESTOR_TUI=0 make backtest DAYS=365` skips the charts explicitly.

## Scoring and portfolio rules

[Scoring](../src/strategy/scoring/) combines four signals into `value_metric`.
Despite its name, this is the composite ranking, not just the valuation factor.

| Factor | Inputs |
| --- | --- |
| Value | P/E and P/B relative to peers, with distress checks. |
| Quality | Profitability, cash flow, accruals, margins, leverage and share-count discipline. |
| Income | Dividend yield and sustainability, including coverage and payment history. |
| Momentum | Strength relative to SPY, volatility-adjusted returns, moving averages and recent price action. |

The composite starts with `score_weights`. [Regime detection](../src/strategy/regimes/)
uses SPY trend and volatility to distinguish bullish, neutral and defensive
conditions. Depending on configuration, a regime can affect effective factor
weights, ETF allocation, the number of new buys or exit rules. See
[cfg/config.yaml](../cfg/config.yaml) for thresholds rather than assuming that
weights or limits from a previous run still apply.

A rank is not an order. [Portfolio management](../src/portfolio/manager.py) applies
eligibility and sizing rules; [risk checks](../src/portfolio/risk.py) can reduce or
block a proposed order. [Sell decisions](../src/portfolio/sell_engine.py),
[partial harvesting](../src/portfolio/harvest.py) and [funding](../src/portfolio/funding.py)
are distinct. When changing a rule, verify it reaches both the live decision and
the [simulator](../src/backtesting/simulator.py). Not all configuration fields are
simulated. See [the architecture contract](../AGENTS.md) for known differences.

## Factor research

A scored snapshot records what the model saw on one date. Compare snapshots to
later returns to measure information coefficient (IC): the association between a
factor and subsequent performance across stocks. A positive IC alone doesn't
establish that a portfolio can capture the effect after filters, costs and turnover.

```bash
make snapshot-info
make snapshot-backfill     # writes Parquet snapshots from existing scored CSVs
make ic                    # needs multiple dates and usable forward returns
```

- [FactorResearchEngine](../src/research/ic_engine.py) computes multi-horizon IC,
  decay, rolling ICIR, decile spreads and regime-conditioned summaries. Check sample
  size, dates and whether the result persists outside the discovery period.
- [Distribution analysis](../src/research/distribution_regime_analysis.py) explores
  tails, clusters and conditional relationships. A bimodal distribution need not
  predict future returns.
- `make ui` provides factor diagnostics, exposure analysis and validation. The CLI
  also exposes `factor-map`, `experiment`, `report-etf-allocation` and
  `tune-etf-allocation`. Check `.venv/bin/daily-investor --help` for options.
- `snapshots rescore` rewrites historical scores with the current model. Preserve
  the previous snapshots before using it; don't mix rescored and original results.

## Tuning

```bash
make list-presets              # one line per preset
make list-presets DETAIL=1     # full descriptions and caveats
make tune TUNE_DAYS=120 OBJ=sharpe
make auto-tune RESEARCH_ONLY=1 AUTO_DAYS=180 PRESET=active_core_weights
make stability
```

`make tune` searches a single objective without a separate holdout. `auto-tune`
compares candidates from multiple objectives. The Make preset example targets the
active sleeve. Presets define which parameters can move. `RESEARCH_ONLY=1`
requests the CLI guard against automatic application or LLM review. The interactive
launcher uses it for auto-tune as well.

**Configuration writes are separate from research.** Tuning commands reject
`--apply` and `--force-apply` before search. `LLM=1` is advisory only. The random
tuner can export weights to `cfg/config_research_safe.yaml`. Production requires
the serialized arms from `tuning.promotion.prepare` and paired ladder measurements
verified by `tuning.promotion.promote`; tournament verdicts cannot authorize it.

### Tuning speed and the optimizer display

The live optimizer shows **eval/s** (completed objective calls per second),
including any reused proposals. The DE estimate covers the current search,
not data preparation, final polishing, later stages or validation. In results,
press `1` for the measured search time and average rate, `Tab` for another
search. Compare the same preset, data, scope, seeds and window matrix: one
robust evaluation can represent many backtests.

- Large CLI loads use up to six workers for point-in-time histories and
  cross-sectional scoring, with a serial path for small loads or unsupported
  hosts. Complete peer groups stay together on each date.
- The search keeps the seeded differential-evolution update order. Simulations
  reuse exact ranks and fit each overlapping session's market clusters once per
  cluster count while cached. The portfolio still starts fresh in every distinct
  window; duplicate draws retain their original weight.
- Auto-tune shares training metrics for identical proposals across Sharpe and
  Calmar, not across holdouts. Tournament ties retain their candidate IDs.
  Streamlit's robust optimizer searches only active slots, leaving frozen values
  at the incumbent. No cache is written to disk by these optimizations.

### Validation and long runs

Review the checks that actually ran: held-out floors, performance and turnover
relative to the incumbent, paired random windows, multiple horizons and historical
stress episodes. Note skipped periods and incomplete coverage. An optimizer score
is not a return, and a passing run is not permission to change production settings.
Follow the [promotion criteria](../AGENTS.md) for a proposal.

`make interaction-screen` tests parameter interactions. Staged tuning compares
clusters against a fixed incumbent and tests replication. Check the projected cost
before committing to a run. For a resumable job, use the CLI directly:

```bash
.venv/bin/daily-investor auto-tune-all --profile quick --checkpoint trial --max-seconds 600
```

The time budget applies per stage. Add `--resume` with the same checkpoint,
configuration and code revision to continue. In the terminal results view use
`1` for search progress, `2` for performance, `3` for parameter changes and `4`
for reliability. `Tab` cycles available comparisons; `q` returns to text. A large
parameter move is not statistical significance, and replication on training data
is not an independent holdout.
