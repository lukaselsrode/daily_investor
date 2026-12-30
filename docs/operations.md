# Data and operations

[README](../README.md) · [Research](research.md) · [Contributing](../CONTRIBUTING.md)

[First refresh](#first-refresh) · [Cache maintenance](#automatic-fmp-maintenance) · [Live execution](#live-execution) · [Reports and keys](#run-dashboard-and-local-reports) · [Troubleshooting](#troubleshooting)

## First refresh

Run commands from the repository root after `make setup`. Use the direct CLI for
an initial refresh without broker login or the Makefile's Telegram wrapper:

```bash
make data-status
.venv/bin/daily-investor fetch-data --skip-account-data
make data-status
make snapshot-info
```

The refresh makes network requests, updates local research inputs and attempts to
publish a scored snapshot. It does not place orders or request a bank transfer.
`--skip-account-data` preserves local holdings and dividends; it does **not**
replace Robinhood as a source of research data. Check for provider errors and
verify the newest snapshot date before relying on a run. The first refresh can
take substantially longer than an incremental update.

- `make fetch-data` also attempts account login and refreshes account snapshots
  when available. It uses `hermes send` for start and end notifications. A missing
  notifier produces a warning; inspect the fetch result separately.
- `make fetch-data SKIP_ACCOUNT_DATA=1` skips login but retains notifications.
- `make fetch-data SKIP_NEWS=1` reuses the last news scrape. It doesn't skip login.
- `make update-outcomes` backfills labels for past decisions, not live scores.

### Credentials and configuration

Set only the variables required for your workflow in your environment or a private
`.env` at the repository root. **Do not share this file, session caches or logs.**

| Workflow | Variables |
| --- | --- |
| Offline inventory, menu and tests | None |
| Robinhood account access | `RB_ACCT`, `RB_CREDS`, optional `RB_MFA_SECRET` for time-based codes |
| Linked bank selection | `RB_DEPOSIT_BANK` names the bank for funding; otherwise the first linked bank is used |
| Financial Modeling Prep (FMP) cache updates | `FMP_KEY`; `FMP_CACHE_DIR` overrides the cache location |
| Claude sentiment or tune review | `ANTHROPIC_API_KEY`; `SENTIMENT_MODEL` overrides the sentiment model |
| Optional social inputs | `REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET`, `REDDIT_USER_AGENT`, `X_BEARER_TOKEN` |

See [cfg/config.yaml](../cfg/config.yaml) for strategy settings, `social_news`,
UI permissions and backtest policy. `DAILY_INVESTOR_CONFIG` selects an alternate
configuration file for a process. It does **not** isolate your account or data.
Provider requests may consume quotas or incur costs. For all CLI options, use
`.venv/bin/daily-investor --help`.

### WallStreetBets: no login needed

`make fetch-data` includes WSB in the normal news refresh. No extra command,
Reddit account, browser session or API key is needed for the activity summary.
`make data-status` shows the last snapshot checked today (Eastern time), offline.

- [Tradestie](https://tradestie.com/apps/reddit/api/) supplies daily comment counts and
  its own sentiment labels for up to 50 tickers. When unavailable or empty, the
  [ApeWisdom WSB feed](https://apewisdom.io/api/) supplies its first page of
  mention counts instead. Mentions aren't comments. Neither is a feed of individual posts.
- The refresh reuses `data/wsb_activity.json` for up to 15 minutes on the same ET date.
  Only a successful response updates it. The check time isn't the time of the last comment.
  These summaries never become headlines, sentiment model inputs or trading signals.
- With existing authorized Reddit app credentials, the collector requests actual posts
  through OAuth and renews expiring tokens in memory. A successful listing takes priority
  over the summary. No anonymous Reddit scraping or browser cookies are used.
- Set `social_news.wsb_activity_fallback: false` to skip third-party summaries, or
  `social_news.disable_social_news_enrichment: true` to skip all social enrichment.

## Local data layout

`data/` is private to this checkout. Don't commit it. For a quick inventory use
`make data-status`; it doesn't log in, refresh prices or send notifications.

| Look here | Contents |
| --- | --- |
| `data/history/scores/` | Scored universes (`agg_data_*.csv`) |
| `data/history/holdings/` | Account snapshots (`holdings_*.csv`) |
| `data/history/fundamentals/` | Broker fundamentals (`robinhood_data_*.csv`) |
| `data/history/universe/` | Ticker lists (`stock_tickers_*.csv`) |
| `data/history/news/` | News and sentiment (`news_*.csv`) |
| `data/snapshots/` | Scored Parquet snapshots used for research |
| `data/run_reports/` | Run summaries and order records |
| `data/backups/` | Recovery copies and migration manifests, never active inputs |

Single files at the root include the account ledgers, journals, current state,
research database and tuning inputs. **Do not clear `data/` to refresh a cache.**
The manual trade ledger, order registry and deposit marker are not disposable.

New CSV exports go straight into the matching history folder. Older checkouts
can keep dated CSVs in the root: readers combine both locations by filename,
not file modification time. An identical filename in `history/` takes precedence.
If organizing an older checkout, move only dated exports into the matching
folders above, without renaming or overwriting files. Stop writers first.
For scripts, use `core.paths.csv_files(DATA_DIR, "agg_data")` rather than a
recursive glob that could accidentally include a backup.

## Historical data

The backtester needs a scored `agg_data` dataset. A snapshot by itself is not a
substitute for historical prices and filings. For research that includes delisted
companies, check the adjusted FMP cache and its coverage of your chosen dates.

```bash
make fmp-status
make fmp-plan
.venv/bin/daily-investor fmp validate-cache
```

`make fmp-catch-up` handles due inputs. `make prepare-data` is a separate, potentially
expensive historical build. It starts with an account-aware fetch, then backfills
and validates the cache. It is **not** required for the offline quickstart. For
individual datasets, choose only the backfills you need:

```bash
.venv/bin/daily-investor fmp backfill-delisted
.venv/bin/daily-investor fmp backfill-prices --symbols current --start 2015-01-01
.venv/bin/daily-investor fmp backfill-statements --symbols current --max-symbols 500
.venv/bin/daily-investor fmp build-dead-universe
```

### Data Freshness

`make data-status` counts cached entries, not unique symbols. **Fresh** means the
entry is within that source's refresh window. **Due** includes expired entries
and those without a usable timestamp. The median and oldest ages use known ages
only. They describe the last cache check or coverage date, not the age of the
underlying filing, dividend or news article. For example, `5 days` can be fresh
for a quarterly statement but overdue for an earnings check. An entry marked due
isn't necessarily part of the next refresh.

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
`SKIP_DATA=1` belongs to the live workflow, not the data refresh.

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

### Refresh performance

News and market structure can overlap fundamentals and price history. Set
`DAILY_INVESTOR_SERIAL=1` for serial stages and `PRICE_HISTORY_THREADS=1` for serial
Yahoo price downloads. A broad refresh can stop before publishing new scores if
price coverage is insufficient. Check the report rather than assuming yesterday's
snapshot was replaced.

## Live execution

**A run is not a preview.** Only use the live workflow if you intend to interact
with a real Robinhood account. Check your account, linked bank, cash, positions,
open orders and configuration before starting. Research and tests do not require it.

| Make setting | Effect |
| --- | --- |
| `make run` or `OP_MODE=safe` | Live with manual approval and sentiment enabled. This is the Make default. |
| `OP_MODE=no-sentiment` | Live with manual approval, without sentiment. Not paper trading. |
| `OP_MODE=automated` | Live with automatic approval, including eligible bank transfers. |
| `SKIP_DATA=1` | Reuse cached inputs and skip the initial deposit step; orders are still possible. |
| `SKIP_NEWS=1` | Reuse cached news only. Does not disable funding or trading. |

The direct CLI can inherit approval settings from configuration when `--op-mode`
is omitted. A fresh run checks cash against the weekly target or contribution-timing
recommendation. A shortfall can trigger an ACH deposit. Review the selected bank,
`weekly_investment`, `contribution_timing`, and the local deposit record
`data/last_deposit.json`. A local record is not proof of settlement. Confirm
unresolved transfers or orders at the broker before considering a repeat run.

### Browser dashboard

`make ui` opens Streamlit. Use Portfolio for holdings and exposure, Research for
factor diagnostics and single-stock analysis, Validation for backtests and tuning,
and System for configuration and logs. The UI has separate live-execution and
configuration-write permissions. Treat Run Control as capable of starting live CLI
jobs. The [Execute panel](../src/ui/components/execution.py) does not currently
dispatch orders itself. Do not expose a dashboard with private data publicly.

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
Claude cost is an estimate based on reported input/output tokens;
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

### Terminal output

For a scrolling log, set `DAILY_INVESTOR_TUI=0`. For plain output without bars or
colour, use `DAILY_INVESTOR_PLAIN=1`. `DAILY_INVESTOR_LOG_LEVEL=DEBUG` adds detail;
review the output for private information before sharing it.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| `.venv` stopped working after a Python upgrade | `make venv` rebuilds it, moving the previous environment aside. |
| No data on a fresh checkout | Use [first refresh](#first-refresh); `make data-status` only inspects existing files. |
| Missing or old scores | Check the last successful snapshot, provider warnings and any targeted refresh flags. |
| Missing sentiment | Check the model key, provider availability and logs. Do not infer a neutral verdict from a failed request. |
| Not enough history for IC | Run `make snapshot-info`. Backfill existing scored CSVs with `make snapshot-backfill` or collect more distinct dates. |
| A tune did not write configuration | Inspect validation and research-only settings. Don't bypass failed checks. |
