# AGENTS.md — Architecture Contract for Daily Investor

Read this before making changes to the codebase. It describes ownership boundaries, safety rules, and the definition of done.

---

## Project Purpose

Daily Investor is a portfolio research, scoring, backtesting, and validation system built on top of Robinhood. It is **not financial advice**. It is a tool for disciplined, reproducible portfolio decision support.

---

## Module Ownership

| Package | Owns |
|---------|------|
| `core/` | Shared types (`TradeRecord`, `SellDecision`), path constants, logging setup, generic utilities (`safe_float`, `run_async`) |
| `config/` | Config schema (frozen dataclasses), config loading, singleton `ConfigManager`, validation |
| `strategy/` | Production factor scoring: value, quality, income, momentum, composite, regimes, snapshots. (`factor_interactions.py` is RESEARCH-ONLY — consumed by `research/ic_engine` and one UI page, never by live scoring or the simulator) |
| `portfolio/` | Portfolio state, sleeves, risk rules, buy/sell/trim/harvest decisions, position rationale, exposure analysis |
| `backtesting/` | Historical simulation engine, random-window walk-forward testing, cluster tracking (walk-forward only), backtest artifacts/results/types, validation |
| `tuning/` | Parameter search, objective functions, tuning results/reports, stability summaries. Calls `backtesting/`, never duplicates its logic |
| `research/` | Offline analyses and calibration only. IC analytics (`ic_engine.py`), distribution/regime analysis. Read-only — never writes config or orders |
| `reporting/` | Reusable report generation, plots, attribution summaries. No business logic |
| `execution/` | Broker/paper/live execution adapters only |
| `ui/` | Streamlit rendering only. UI components should call `ui/services/` or domain engines — never reimplement business logic |
| `ui/services/` | Thin workflow/service layer. Orchestrates calls from UI and CLI into `backtesting/`, `tuning/`, `portfolio/`. The preferred seam for UI decoupling |
| `cli/` | Command parsing and help text. Calls services or domain modules — not low-level internals |

---

## Import Boundary Rules

These must never be violated:

1. **No `streamlit` in core packages.** `backtesting`, `strategy`, `portfolio`, `tuning`, `config`, `research`, `reporting`, `execution` must never import `streamlit`.
2. **No `ui` imports in core packages.** Core packages must not import from `ui/`.
3. **`core/` is the base layer.** It must not import from `strategy/`, `portfolio/`, `backtesting/`, `tuning/`, `research/`, `reporting/`, `ui/`, or `cli/`.
4. **`research/` is read-only.** It must never write config files, orders, or live data.
5. **All UI imports are lazy.** UI components import from core modules inside functions (not at module level) — this is intentional Streamlit practice.

---

## Canonical Backtest Execution Path

All "run a single backtest" calls in UI and CLI should go through:

```python
from backtesting.engine import BacktestEngine
result = BacktestEngine().run(n_days=..., mode=..., params=...)
```

Or via the service wrapper:

```python
from ui.services.backtest_service import run_single_backtest
result = run_single_backtest(n_days=..., mode=..., params=...)
```

The only justified exception is `config_variants.py` (`_run_variant`), which calls `run_simulation()` directly because it needs raw simulation with params built from arbitrary config files. This bypass is documented inline.

Random-window execution goes through:

```python
from ui.services.backtest_service import run_random_windows
summary = run_random_windows(n_days=..., n_windows=..., window_days=..., mode=...)
```

---

## Backtesting Safety Rules

1. **No lookahead bias.** All rolling features (`rs_3m`, `vol_3m`, `return_1m`, etc.) must be computed from data available only up to day `d`. Cross-sectional percentile ranking at one point in time is not lookahead.
2. **Walk-forward cluster fitting only.** When `cluster_tracker.py` is used in backtests, PCA+KMeans must be fitted only from data available at each rebalance date — never from future data.
3. **Backtest modes:** `liquid_universe_full` (MEDIUM lookahead), `walk_forward_price_only_test` (LOW lookahead), `current_universe_stress_test` (HIGH — not predictive, stress test only).
4. **Random-window methodology (2026-12-29).** Window starts exclude the 200-day feature warm-up; regime-scoped window ELIGIBILITY is classified with FROZEN default regime thresholds (never the active config), so both arms of a config A/B draw identical windows at the same seed; a failed window RAISES by default (`on_window_error="skip"` is for exploration only — never score a comparison on survivor windows); a broken benchmark is a failed window, not a 0% benchmark; summaries carry `config_hash`, requested-vs-failed window counts and overlap stats. The stability scan follows the same rule: a failed window raises; `run_stability_scan(on_window_error="skip")` reports requested and failed windows and gives no table, no verdict and no files.
5. **Full-load runs have a warm-up artifact.** Day-0-anchored runs (standard matrix, gauntlet train splits) trade almost nothing for the first ~63 days (rolling momentum features are NaN and the trend term bottoms every name) and regime labels default to bullish for the first 200 days. The handicap is equal across arms, but never read absolute excess off the head of a full run.
6. **Cash routing is scope-specific (D02, D12).** `overall_strategy` and `etf_allocation` (the same whole portfolio, scored for its ETF leg) route cash like the live run (`backtesting/cash_routing.py`, default `live_resplit`): cash a rebalance could not spend is new money at the next one and goes through the deficit-aware ETF/stock split (`rebalance.proportional_deficit_routing`, `drift_tolerance_pct`), proceeds of a same-day full exit are recycled whole into the stock budget, and an end-of-run sweep fills the ETF shortfall against `index_pct` of portfolio value. `active_sleeve_compounding` keeps unspent cash inside the book ON PURPOSE (`hold_in_sleeve`): the isolated book must carry the drag of cash it could not deploy. In `etf_allocation` the split reads the ETF sleeve's value, so two ETF candidates no longer hold identical stock books (their stock PARAMETERS are identical); every ETF tune scored before D12 is void. Never compare a cash balance, idle-cash share or cash drag between the isolated book and the other two scopes; `run_simulation(carried_cash_routing="hold_in_sleeve")` reproduces the old accounting of either whole-portfolio scope as a "before" arm, and the re-split is refused for the isolated book. The repair bounds the ETF shortfall; it does NOT promise less idle cash (a sleeve that cannot deploy holds cash under live rules too, and idle cash can be slightly higher after the repair). Known differences that remain: the simulator adds a FIXED contribution (live tops cash up to the weekly target, so carried cash replaces part of the deposit; modelling it would make the contribution stream depend on the arm and break paired comparisons), ETF transfers are costless in every scope, the first day of a run has no end-of-run sweep, trim proceeds reach ETFs at `trim_to_etfs_pct` (0.85), where live also applies `harvest_to_etfs_pct` on top (0.7225; dormant while `trim_enabled: false`), no regime `index_pct_override`, no 2% broker cash buffer. The defensive-regime buy gate was a further difference at D02; the simulator now has it (rule 7, D08).
7. **Defensive-regime buy gate (D08).** Live makes no individual stock buy in a defensive regime (`buy_cycle`, hard-coded, no config key). The simulator mirrors it in every scope: on a session labelled `defensive` (`_detect_regime`, the label the stop tightening already uses) the stock pass is skipped, including day 0; ETF buys of the contribution and exits still run, and the unspent budget follows the scope's cash routing (rule 6). `run_simulation(defensive_buy_gate=False)` reproduces the ungated simulator as a "before" arm. The gate is as live-faithful as the label: every session uses the shared classifier, and a session without a finite VIX gets live's missing-VIX label (bullish or neutral, never `defensive`), so the gate is OFF on it (D14). Such sessions are not allowed in evidence: strict, tuning and validation loads (`strict_tuning` or `require_vix=True`) raise when any session past the 200-day warm-up lacks VIX; a plain backtest warns with the count. Dashboard pages that tune load with `load_precomp(..., require_vix=True)`, which has its own cache entry. A VIX close fills at most 5 later sessions. `regime_labels(precomp, legacy_missing_vix=True)` is the "before" arm (the old SPY-5%-below-its-200-day-mean "defensive"). This is unrelated to `regime.defensive.backtest_derisk_frac` (rotating the HELD book; off because live never does it) and to `max_buys_override` (dead in live: the gate returns first).
8. **Regime cap on buys per rebalance (D10).** The simulator replaces the per-rebalance buy cap with `regime.<label>.max_buys_override` on a session with that label, as live `_resolve_regime_params` does (`run_simulation(regime_max_buys=False)` = the old single cap). **Slot 44 (`risk.max_buys_per_rebalance`) is therefore a bullish-session cap, in the simulator as in live:** it is inert on neutral sessions (the override replaces it, also upwards when the base is lower) and on defensive sessions (rule 7: no buys). Moving slot 44 alone is NOT a valid positive control: a span without a bullish decision day does not react. The valid control on the default engine sets slot 44 AND `regime.neutral.max_buys_override` both to 1 (it needs one bullish or neutral decision day in the span); `regime_max_buys=False` in both arms is the alternative. A study that varies the buy limit INSIDE one regime must pass `regime_max_buys=False` (`research/regime_sizing.py` does), otherwise its variants silently coincide. The trailing-stop peak and the post-sale cooldown, open here until D26, are mirrored now (rule 16). Vetoes: (1) trailing stops: which names a weekly run sells may be compared between arms, as the peak, its start, the arming and the run days are live's. Still no claim about the exact day or price of a trailing sale (live decides on a price during the day, the simulator on the close), about a stop that acts between runs, or about any result from before D26; (2) cooldown: slot 58 may be compared in calendar days, but slot 59 has almost no effect while the wash-sale block is on (rule 16), so no claim about it; (3) no claim about slot 44 as an all-regime cap.
9. **Dollar-volume gate basis (D19).** The cached close is lowered by every dividend paid since, so past turnover of payers read too small. `load_and_precompute` multiplies the trailing mean of row d by as-traded / cached close at session d-1 (`data/price_levels.py`): what the live cache would have shown that day. Cells without a grounded dividend basis keep the cached close, a lower bound; the count is logged. `level_dollar_volume=False` is the "before" arm; `DollarVolumeCache(level_close=True)` does the same when a past snapshot is filled. Returns, relative volume and live never use it. Volume and close are on the same split basis.
10. **Quoted exit levels (D18).** Dashboard advice and watch alerts take their levels from `portfolio/exit_levels.py` (the type's trail, take-profit and wider stop, the arm level, the defensive tightening). It is display only. The dashboard shows EXIT only when the live decision function itself sells the holding: `sale_outlook()` calls `evaluate_sell_candidate` with the inputs the sell cycle gives it, and the weak-score review gets the same inputs as in live. `tests/test_exit_levels.py` compares the announcement with a real `sell_cycle` on a grid, in both directions. A signal the bot does not act on (pinned, core ETF, minimum hold, a second weak check still due, the dashboard's own review score or rank level) is WATCH and starts with "The bot is not selling". The saved holdings file has no broker purchase date; where that date decides, the dashboard says "Cannot tell if the bot will sell". Low data reliability is a note, never a reason to hide a sale. Not covered: the live news check (soft sells), an open sell order, prices and scores that change before the run. It also assumes that you did not sell and re-buy a name outside the bot without recording it: if you did, EXIT can be shown too early, but a sale is never hidden. The holdings page says so.
11. **Unclassified names (D18).** A name whose type cannot be computed trades on the general exit levels. The simulator counts them (`SimResult.archetype_classification_failures`, also on each window and the window summary), warns once per run and adds a report note. Anything but 0 is a broken input: fix it before reading the result.
12. **One data vintage per run (D22).** Live refreshes the data, then sells, then buys. So at each rebalance the simulator reads day `d`'s scores once, before the sell checks, and reads every held name's and buy candidate's type anew from the same day, with the value score as an input. Before D22 it sold on the previous rebalance's scores, kept the type of the window's day 0 and gave the classifier no value score. `run_simulation(same_run_exit_scores=, type_every_rebalance=, type_value_score=)` restores each part for a before arm; robust scores from before D22 are not comparable. Exit checks between rebalances read the last rebalance's scores and types. The scores of day `d` use its finished close, volume and closing regime, while live decides on a partial day (buys and stops already worked so): make no claim that rests on the exact day of a sale. Still different from live: `benchmark_blend` inside the value score, and the broker's fields (margin ratios, analyst share, description, raw PE/PB), which no panel holds.
13. **Small live rules (D23).** Each has a switch in `run_simulation`; `False` is the "before" arm. (a) `below_200dma_penalty`: a name at or under its own 200-day mean is gated, ranked and sized on score x `contrarian_penalty.score_multiplier`, and gets at most `max_position_multiplier` of an equal share of the stock budget. The percentile entry line comes from the plain scores, and sell checks use them too. Names without a six-month return are left alone, as the panel cannot tell a short history from a name below. (b) `harvest_etfs_only`: take-profit, harvest and trim proceeds buy `harvest.harvest_etfs` only; a panel without any of them keeps the basket. (c) `wash_sale_block`: no buy for 30 calendar days after a full sale at a loss. (d) `calendar_hold_days`: minimum holds are compared in CALENDAR days, as in live. (e) `any_weak_score_counts`: the second weak check counts from the first weak score past the minimum hold, whatever the adjustment floors said. **Changed unit, same numbers:** the six `archetype_management.<type>.minimum_hold_days` slots, `risk.minimum_hold_days` and `sell_rules.min_days_held_before_value_exit` were sessions in the simulator before D23. Checkpoints and V5 runs refuse another code version; the V5 archive has no hold gene; `--leads` refuses a vector that moves a minimum hold unless its sidecar says `"hold_unit": "calendar_days"`. The cooldowns after a sale followed in D26 (rule 16). Still in SESSIONS: the run cadence (slot 57), the opportunity-cost stall clock (slot 54), and `hold_days` in the trade log.
14. **Buy passes (D24).** A rebalance buys in up to `max_iterations` passes, as live `rebalance()` does; `run_simulation(live_buy_passes=False)` is the "before" arm (one pass down all ranks). When the stock budget is too small to spread, only the top max(3, 2 x affordable orders) names are offered it. A name that was bought, blocked, capped or left over at the buy limit is out for the whole run; names below the bench, or not reached for lack of budget, stay available. Every later pass offers ALL cash left to stocks, ETF slices below the minimum order included. The run ends at the first pass that buys nothing, unless it is the first pass and something was sold. Recently sold names leave before the ranking. The ranking ignores the type's `score_multiplier`, which only sizes the order, and cluster caps read the holdings at the start of the pass: both as live does. `tests/test_sim_live_buy_passes.py` puts invented accounts to the real `rebalance()`. NOT mirrored: the news check (in live a rejected name uses a bench seat and is out for the run, so live can buy less), the 5% noise in live's ranking, the 21-day buy cooldown, a broker refusal, the 2% cash buffer, and a sale on a later pass. The simulator has sale proceeds at once; live can spend only what has filled, so in a week with sales live can buy less stock (rule 6, recycled proceeds).
15. **Candidate pool (D25).** Every buy pass takes the `risk.max_sentiment_candidates` (20) best-ranked names that pass the gates, are not cooling down after a sale and are not out for the run. So the pool refills on each pass and a recently sold name takes no place. A name its type keeps out (switched off, or under the type's minimum score) does take one, on every pass, as in live. `run_simulation(live_candidate_pool=False)` is the "before" arm: one cut per rebalance to `candidate_selection.max_candidates` (12), before the cooldown; the simulator from before D24 needs `live_buy_passes=False` as well. That key is dead now (table below); every earlier result, tuned values of it included, describes a pool live never used. `tests/test_sim_live_candidate_pool.py` puts accounts of 20 to 60 names to the real `rebalance()`. Still different: live's entry line is a fixed number with fallbacks, the simulator's a percentile. With these settings the pool size binds and not the line.
16. **Run days, trailing peak, cooldown (D26).** Live updates the stored peak, sells and buys only inside `rebalance()`, once a week; the dashboard and the position watch only read. Each part has a switch in `run_simulation`; `False` is the "before" arm. (a) `live_run_peak`: the peak is the highest price on a run day, starting at max(average cost, price at the first run that sees the holding). It starts afresh after a full sale and is kept through adds and partial sales. The stall clock (slot 54) reads it and is reset on run days only. (b) `live_exit_days`: exits happen on run days and follow slot 57. Before D26 there was one more check on the last day of every window, and a moved slot 57 left the exits on their own five-day cadence, so earlier results that move slot 57 describe sales on days without a run. `backtest.exit_check_frequency_days` is now read by the "before" arm only; an explicit `exit_check_frequency_days=1` still gives daily checks. A window can end with a breached position, marked at its price. (c) `live_sale_cooldown`: `backtest.cooldown_days_after_sell` and `_after_stopout` (slots 58, 59) count CALENDAR days; before D26 they were sessions. The stop-out one applies to every full sale at a LOSS, whatever the reason, as in live; a trailing stop at a gain waits the ordinary time. With `dividends.block_rebuy_on_wash_sale_risk` on, a loss already blocks the name for 30 days, so slot 59 (at most 30) only decides whether the blocked name takes a place in the pool: 0 against 30 days moved 7 trades in five active paths and none in five whole-portfolio paths. Slot 57 stays in SESSIONS and is frozen (D27, table below). `--leads` refuses a vector that moves slot 58 or 59 unless its sidecar says `"cooldown_unit": "calendar_days"`. `tests/test_sim_live_run_peak.py` puts nine-week paths to the real `rebalance()` with its own peak store. NOT mirrored: a sale on a later pass of the same run. An add that lowers the average cost can arm the trail on the old peak, and live then sells what it has just bought; the simulator sells at the next run. This assumes one live run a week, which is a habit and not enforced anywhere: if live runs more often, set the same cadence in the simulator and hold the weekly deposit constant. **Exit basis (D31):** everything live derives from the broker's gain or its stored peak is read on quoted prices: stop, trail and arming, take-profit, harvest, trim, the gain in the weak-score review, progress behind the stall clock, and the loss flag behind the wash-sale block and the cooldown. Quoted price = cached close x `PrecomputedData.level_multiplier_daily` (`data/price_levels.py`), cost = dollars paid / quoted shares bought, peak = quoted prices. Fills, marks, returns and the trade log stay on the cached close, so `pnl` in the log can be a gain on a sale the rules treat as a loss. `run_simulation(live_exit_basis=False)` is the "before" arm. Parity is claimed for ORDINARY CASH DIVIDENDS only: nobody has checked what the broker does to cost or peak after a special payout, a return of capital or a spin-off, so make no claim there, and none about the size of the repair. A holding that meets a check day without a grounded level, its purchase day included, is judged wholly on the cached close from that day until it is sold; such holdings are counted (`cached_basis_holdings` on the result, each window and the summary, a report note and the log), and the load logs the cells. The yfinance load has no levels, so there every holding is. Later data: a level between two past ex-dates does not depend on later rows, but the level of a name early in its dividend history, or of one that stopped paying, and whether it is grounded at all, is read from ex-dates after the day, also after the window. `--leads` refuses a vector that moves a take-profit, harvest, trim or trail level or `reclaim_band` unless its sidecar says `"exit_basis": "quoted_price"`. Checkpoints and V5 runs refuse another code version; a saved panel without the field is refused wherever it is listed, planned or loaded (`snapshot.check_fields`), the V4 panel included, and `scripts/evolution_dataset.py --rebuild` makes a new one over the same dates; a recorded V2-V5 strategy still loads, but its flag `positive_pnl_exit_downgrade` and its `thesis_intact_review_floor` now read the quoted gain.
17. **Stored trailing peak and stock splits (D28, live).** `peak_prices.csv` also keeps the share count, average cost and price of the run that wrote it (`portfolio/peak_store.py`; the sell cycle, the dashboard and the watch all read it there). The peak is rescaled only if count, cost and price all moved by one plain ratio and the money paid is the same. A split together with a trade, cash for part of a share, or fields updated at different times is UNCLEAR: the row with the old peak is kept, and the trailing stop is judged on a floor, the old peak divided by the largest ratio that fits (not judged at all if none fits). Dashboard and watch then say so, and since when. If the next run shows that there was no split, the old peak is used again. The first run 5 or more calendar days after the first unclear one ends the wait: the floor becomes the stored peak (without a floor: max(average cost, price)), and the old peak is gone. NOT covered: a split before the first run with these columns; a run that sees only the new price (a 3:2 split then looks like a fall of a third; larger ones hit the stop-loss); a small split in a week in which the price also rose, or with a purchase as large as the holding, which can pass for an ordinary trade (also a 3:2 split with a purchase of twice the holding or more, and a 2:1 with three times); spin-offs; ratios not in the list. Without a split a holding that was sold AND bought in a week of a fall can be unclear, and its trailing sale then comes later or not at all; weeks without both are almost never affected. `_FALL` sets the balance of these two errors. The simulator needs none of this: its prices are split-adjusted.

### Sim-invisible / live-only knobs — backtest A/B of these is theater

| Knob | Side that honors it |
|------|---------------------|
| `candidate_selection.entry_threshold_override` + `fallback_thresholds`, `min_candidates`, `min_post_cooldown_candidates` | LIVE only (sim entry = `top_percentile`, next row) |
| `candidate_selection.top_percentile` (slot 40) | SIM only (D26): the percentile entry line; live never reads it. In `_NON_PROMOTABLE_SLOTS`, so it is frozen, pinned and refused exactly like slot 45 (below). The simulator still uses the configured value as its line |
| `backtest.exit_check_frequency_days` | NEITHER side (D26): exits follow the run days. Only the "before" arm `live_exit_days=False` reads it |
| `backtest.rebalance_frequency_days` (slot 57) | SIM only (D27): live runs when it is started. Each simulated run brings a deposit, so a moved cadence gives the arms different money (126 sessions: 24,800 dollars at 2, 10,000 at 5, 4,800 at 10). Frozen, pinned and refused like slots 40 and 45. To study a cadence by hand, hold the deposits per week constant |
| `etf_allocation.regime_weights.*` (slots 81-101) | Searched in the `etf_allocation` scope only: a stock scope does not read them and now freezes them even when an ETF preset is named (D27). Live reads them after a promotion, which sets `mode: regime_weights` |
| `candidate_selection.mode`, `use_absolute_score_floor`, `absolute_score_floor`, `allow_income_defensive_exception` (no slot) | SIM only and frozen (D27, `_ONE_SIDED_SETTINGS`): out of the gene list and the V4/V5 searches; recorded strategies load only at today's values |
| `archetype_management.<type>.trim_profit_threshold` (slots 17, 21, ... 37) | Both sides, but only with `exit_decision.trim_enabled: true`; off as shipped, so a search of them is a search of noise |
| `contribution_timing.*` (slots 72-79) | Both sides, but off: the owner rejected the feature. Switched on, it changes the deposits, so arms would not get the same money; its tuning preset stops with that message (D27) |
| Slots 19, 23, 31, 35, 36, 38, 39, 43, 51, 53, 55, 59, 64, 65, 68, 70, 71 | Both sides and searchable, but moved alone at today's settings they changed no or few trades (D27): a gain there is noise until shown otherwise |
| `exit_decision.trim_requires_positive_momentum` (no slot) | SIM only and frozen (D29): live trims without this veto. Same rules as the four settings above |
| `candidate_rotation.*` | LIVE only (sim cooldowns = `backtest.cooldown_days_*`, slots 58-59) |
| `regime.defensive.falling_knife_guard` / `falling_knife_top_frac` | LIVE only (currently off) |
| `scoring.factors.value.benchmark_blend` (slot 103) | LIVE only — FROZEN in `tuning.frozen_parameters` 2026-12-29 |
| `regime.defensive.mean_reversion_blend` (slot 47) | SIM only (no live consumer) |
| `exit_decision.opportunity_cost.*` thresholds (slots 54-56) | Plain backtests honor them only when `exit_decision.opportunity_cost.enabled: true`. The TUNER entry points (staged tune, auto-tune, gates, validation) force-enable the exit for the whole run when these slots are actively tuned (`constants.oc_force_enable_for` → `oc_enabled_override`), both arms, every tier — so the preset is a live search and OC can be re-enabled on evidence. Shipping tuned thresholds still requires `enabled: true` in the config bundle, confirmed by a challenger-config A/B vs the OC-off incumbent |
| `risk.min_liquidity_volume` (share floor) | LIVE pre-filter; the sim's universe filter reads `backtest.min_volume` — keep the two aligned |
| `sell_rules.take_profit_pct`, `sell_rules.trailing_stop_pct` (slots 6, 8) | While `archetype_management.enabled` is true the sim ignores both (each type has its own levels); live still reads the general trail in the weak-score veto. So `_get_active_indices` freezes the two slots with a warning in every scope and preset, the tournament pins them and promotion refuses them (`constants.typed_exit_level_frozen_paths`, D18). Searchable again when per-type levels are off. `trailing_stop_arm_gain` applies to every type and has no tuner slot, so no search ever moves it: compare configs instead The genetic gene list (`tuning/genetic/domains.genes`) applies the same freeze, and leaves out every one-sided slot (`_NON_PROMOTABLE_SLOTS`) even if `tuning.frozen_parameters` is emptied (D20). |
| `candidate_selection.max_candidates` (slot 45) | NEITHER side (D25): both take the pool size from `risk.max_sentiment_candidates`, which has no slot. Only the "before" arm `live_candidate_pool=False` reads it. In `_NON_PROMOTABLE_SLOTS`, so no scope, preset or gene list searches it (a sizing preset logs a warning), the tournament pins it, and promotion, `--leads` and supplied vectors that move it are refused. A recorded V2-V5 strategy is read at today's value of it; one that differs is refused unless the plan says `project` |
| yield-trap entry gate | Sim uses the ETL-stamped static flag (time-constant); PIT income scores move, the gate does not |

---

## Config Safety Rules

1. **`cfg/config.yaml`** is the production config. Never overwrite it from UI code except through the explicit write-gate in `config_viewer.py` (requires `ui.allow_config_writes: true` and a user-typed confirmation phrase).
2. **`cfg/config_research_safe.yaml`** is the writable research config. Auto-tune writes here by default unless `--apply` is passed.
3. **Config hash.** `BacktestReport.config_hash` is a SHA-256[:12] of the canonical JSON of the config dict at run time. Use it to track which config produced which result.

---

## Scoring Model Conventions (peer-3, 2026-08)

- **Factor ownership is exclusive:** dividends → income, valuation (PE/PB + distress) → value, statement fundamentals → quality, price geometry/trend → momentum, tradability → the reliability layer + hard volume gates. Do not add a raw input to a second factor — cross-factor correlation is the failure mode peer-3 removed.
- **Rescore is regime-NEUTRAL.** `snapshots rescore` calls `compute_metric` without a regime, while live snapshots are regime-tilted. A rescored file is intentionally not bit-comparable to the live snapshot of the same day.
- **Snapshot store guards.** `save_snapshot` refuses frames below `MIN_SNAPSHOT_ROWS` or missing `symbol`/`value_metric`; malformed parquets are skipped by `list_snapshots`/`rescore_snapshots` and belong in `data/snapshots_quarantine/`.
- **Absolute score thresholds are scale-bound.** Any engine change that shifts score distributions must percentile-remap `metric_threshold`, `entry_threshold_override` (+fallbacks), the sell floors, DAE floors, and archetype floors (`scripts/recalibrate_peer3_thresholds.py` is the template) and re-verify tuner BOUNDS containment (`tests/test_bounds_containment.py`).
- **Thresholds map on the population their gate filters.** Entry thresholds run AFTER the manager's liquidity pre-filter, so they must be percentile-matched on the liquidity-eligible subset — full-universe mapping starved the eligible pool 225 → 36 when peer-3 stopped burying illiquid ADRs inside quality (corrected 2026-08-06). Raw universe rankings (UI, snapshots) legitimately surface untradeable names; the "Tradeable only" view in the Scoring Explorer mirrors the buy path's gate.
- **Liquidity gate = share ADV floor AND `risk.min_dollar_volume` (dollar_vol_21d).** Share counts alone are price-skewed (sub-$1 names pass 500k shares on ~$1.6k/day of turnover). Tradability stays a hard GATE, never a score input or a sizing tilt — `size_by_dollar_volume` remains off (market impact is irrelevant at this account's $5–40 orders, and cap-proxy sizing drags the experimental sleeve toward the SPY core).
- **Valuation unit contract (D01, containment):** every research path that divides a listing price by a statement value (PIT panels, `fundamentals_asof`, the snapshot fill `add_valuation_ratios_asof`) goes through `data/valuation_units.py`. PE/PB exist only when every statement row behind them has `reportedCurrency` equal to the USD listing currency, read per vintage; foreign, mixed or unknown-currency cells are unavailable (counted by reason) and score as the existing neither-ratio floor. This is NOT a conversion: no dated FX or ADR share-basis data is cached. Do not add a rate, an ADS ratio or a "missing means USD" default without that data. Quality/income/market cap and the live broker ratios are unaffected.
- **Statement availability contract (D04):** research paths never read the vendor's `filingDate` as a publication date. Every historical / point-in-time consumer of the statement cache (PIT panels via `panel_history`, `fundamentals_asof`, the snapshot back-fill in `rescore_snapshots`, `add_valuation_ratios_asof`, and the offline script `scripts/pit_factor_ic_peer3.py`) builds its timelines with `FundamentalsCache(AVAILABILITY_RESEARCH)`: availability = max(`filingDate`, `acceptedDate`), and a stamp less than 10 days after the period end (a vendor placeholder: 30% of cached rows, 87% of non-USD rows) is replaced by period end + a reporting-lag floor, capped by a later period's credible date. Rule, constants and their measured basis live in ONE place, `data/filing_availability.py`; ordering, TTM windows and the 400-day staleness clock all run on that date. LIVE scoring (`data/fundamentals.py`) keeps the default `AVAILABILITY_LIVE` (raw stamp: a row in today's cache is already public) and must not select the research policy. ONE offline exception: `scripts/recalibrate_peer3_thresholds.py` names `AVAILABILITY_LIVE`, because the thresholds it proposes gate live scores and must be matched on the scores live produces; run it on the CURRENT snapshot only (on a past as-of the live policy can admit a placeholder-stamped filing before it was public). Do not add a config key for the floors, and do not look up a filer's cadence from its whole history (prefix invariance).
- **TTM contiguity (D07):** under the research policy (`FundamentalsCache(AVAILABILITY_RESEARCH)`) a trailing-year figure is the sum of CONSECUTIVE fiscal periods only: four quarters, or two halves for a half-year filer, judged on period-end steps (70-115 / 150-215 days: holds 12-, 13-, 14- and 16-week quarters, rejects a missing period, a stub after a fiscal-year-end change and two rows on one period end; KNOWN LIMIT: the 17-week quarter (119 days) of a 16-week-long-quarter filer in a 53-week year is outside the band, so that filer is held on its previous consecutive year, 6 steps / PEP, AZO, HCCI / 65 priced training cells; widening the band changes panel cells and is a separate decision). An income event that cannot close such a window publishes nothing: the last consecutive state stays in force and ages out through the 400-day staleness clock, which runs on `_income_fd` of the held state and never on the event that re-stamps it: vector consumers take the served row from `fundamental_features.timeline_rows_asof` (the IC script) or the panel builder's own equivalent, the scalar ones from `_timeline_row_asof` (`_ttm_gap` names the reason; counted in the PIT log); cash-flow sums of a broken window are blank. No annual fallback, no ticker exceptions. LIVE keeps the old assembly (the 4 newest known rows) and is bit-identical.
- **Price-basis contract (D06):** `data/fmp_cache_adj/prices` holds ONE close per day, the vendor's split-AND-dividend-adjusted close. It is the RETURNS series (momentum, fills, marks; the simulator has no dividend cash flow, so it must stay) and is never a price LEVEL. The exit rules read the level close (backtesting safety rule 16, D31). Every research path that sets a price against statement values or cash dividends (PIT panels, `fundamentals_asof`, `dividend_yield_asof`, the cache-priced rows of `add_valuation_ratios_asof`) uses the level close = cached close × the step multiplier of `data/price_levels.py` (split-adjusted, dividend-UNadjusted), read from the vendor's per-ex-date `yield` anchors and carried between ex-dates by the additive back-adjustment rule. A payer whose anchors are missing or disagree is NOT guessed: PE, PB, market cap and yield are unavailable for the cell (neither-ratio floor, non-payer income, trap flag kept on the cached-close upper bound). Non-payers are bit-identical. Do not anchor the level at the end of the price series (the cache is topped up in place; its body keeps an older adjustment basis), and do not "fix" returns onto the level close. Live takes PE/PB/yield from the broker and never reads this module.
- **Statement share-basis contract (D13):** the vendor divides past prices AND `adjDividend` by a spin-off factor but leaves old share counts and EPS as filed. Research PE, PB and market cap therefore use `level close × M` (`data/statement_basis.py`); the dividend yield stays on the level close, because both its sides carry the factor. Event and size come only from the cache (`dividend / adjDividend` per ex-date), and whether the statements are as filed is measured (cash dividends paid ÷ shares against `adjDividend`). Repaired only when the evidence matches one basis and clearly rejects the other; masked when the event date or the basis of a ≥10% event is unknown, or when a smaller step is contradicted by the evidence (a split and a spin-off can cancel in the net factor) (counted by reason in the `PIT statement share basis` log line). Plain split ratios are never touched: there the vendor's `adjDividend` is itself wrong for some names. NOT covered: spin-offs by companies without a dividend record around the event; make no claim that a non-payer's pre-spin-off ratios are right. `build_pit_factor_panels(statement_basis=False)` is the "before" arm. Live takes its ratios from the broker and never reads this.
- **Split-basis contract (D15):** the cached close is adjusted for every split; some old quarters keep the share count and EPS as filed, and some dividend rows keep the amount as paid (`data/split_basis.py`, research only). Per fiscal quarter, a share-count jump equal to a plain split on record is undone by the RECORDED ratio (repair; every split used must be later than the older quarter); a fall to 1/n without a record, a count that leaves and returns, and a jump that does not fit the record give no PE, PB or market cap (containment). A jump of the diluted count that the basic count does not share is no split and changes nothing. Dividend rows off by a recorded split, by quarter and not contradicted over whole years, are corrected when other rows before that split carry the right factor; otherwise there is no yield. Rows older than a recorded split and its exact inverse, which carry the same factor as the rows after the pair, never got that split (D21), provided the rows between carry more adjustment: no yield from them, when a statement repair of that split confirms it or, from 4:1, the amounts themselves show the gap (`never_adjusted_dividends=False` is the "before" arm). The correction is applied where the yield is formed, NEVER inside `FundamentalsCache.dividends()`: the price-level anchors need the vendor's own amounts. A price as traded (broker quote) is divided by the figures as filed. NOT covered: a share-count RISE without a recorded split (it cannot be told from an issue), quality inputs such as `share_count_shrink_yoy`, and records without any trace of the split. Both use later filings because the vendor's unit change is itself later; a hidden cell therefore carries hindsight (reverse splits follow falling prices): never use the reason as a feature or filter, and report the hidden counts with any comparison of the arms. `build_pit_factor_panels(split_basis=False)` is the "before" arm; counts are in the `PIT split basis` log line. Every hidden cell is hidden by filings made after the date, and hidden names lean towards later losers: a comparison of arms must therefore report, per arm, the admitted slots that sit on hidden cells AND the slots a hidden name held in the "before" arm; if either is not 0, the comparison is void.
- **Share growth across a split (D19b):** in research, `share_count_shrink_yoy` (quality) compares both share counts on the split basis of D15: a split restated on one side only is neither dilution nor buyback. Across an unsettled quarter a change larger than `split_basis.JUMP` gives no figure; a smaller one is real and stays. `build_pit_factor_panels(share_growth_basis=False)` is the "before" arm; it also needs `split_basis=True` to have any effect. KNOWN LIVE GAP: live scoring still compares the counts as filed.
- **ETF slot seed (D17):** the `etf_allocation` scope reads the vector's ETF slots, and `_current_params()` fills them with the mix production trades: under `static_weights`, `default_weights` summed by bucket. The slots split a bucket equally; `run_etf_allocation_tune` refuses to start when the configured mix cannot be written that way. ETF-scope scores made before this seed used a code default (core 40%, six funds 10% each) as the incumbent and are not comparable. `_current_params(etf_seed_from_config=False)` is the "before" arm; no other scope reads these slots.
- **Decision-ledger returns (D30):** `future_Nd_return` and SPY's are TOTAL returns (splits and dividends). `outcome_tracker.fetch_prices` asks for split-adjusted close, fully adjusted close and recorded splits; the price stored at the decision is as traded and is moved to the adjusted basis with the same series' figures for that day. No close for that day, a stored price more than a factor 1.15 from it, or an unexpected answer leaves the return empty (counted in the log); the daily run asks for a row again for 35 days past the horizon. Returns filled before D30 are wrong across a split and mixed for dividend payers. `update-outcomes` measures to the horizon day like the daily run (before D30 it used the day it was started). The 1.15 limit also drops rows with a large true move on the decision day, up and down alike: make no claim about the biggest winners or losers. A missing adjusted close gives a return without dividends. Measurement only: the `KeyError` in `research/decision_calibration.py` keeps these returns away from live selling (they would set `premature_exit_threshold`); repairing it needs the owner.
- **Sim/live parity:** the simulator's value factor reproduces live `apply_value` via the pit_precompute component panels + additive penalty panel (`tests/test_sim_live_value_parity.py`); `benchmark_blend` stays live-only (IC-validated). Param slot 49 (`momentum_residual_blend`) is sim-only and permanently frozen; slot 48 (`quality_low_vol_blend`) is implemented on both sides.
- **Ended price series (D11).** A held name with no REAL print for more than `TERMINAL_GRACE_SESSIONS` (10) consecutive sessions is sold on that session at its last real close (`exit_type="delisted_or_acquired"`), in every scope; the proceeds are ordinary carried cash (backtesting safety rule 6), not same-run exit proceeds. A real print = native positive close, positive volume, not an exact (close, volume) repeat of the previous row (`simulator.real_print_panel`, built causally on the full load as `real_print_mask_daily`); vendor-padded rows stay in the scoring peer pool (`tradeable_mask_daily`) but can never be bought. The decision may read prints up to the current session only: never date an ending from the roster's `delist_date` or from the last cached row. NOT modelled: deal consideration, acquirer shares, bankruptcy recovery, payout delay; no claim about any of them transfers to live. `run_simulation(terminal_liquidation=False)` is the "before" arm; `SimResult.terminal_liquidation` / `WindowResult.terminal_liquidation` count frozen position-value-days and padded-row buys in both arms; `forced_liquidations` and `padded_row_universe_blocks` count what the rule itself does, so they are 0 by construction in the "before" arm (never read that 0 as "no padded rows").

---

## Service-Layer Guidance

The service layer (`ui/services/`) is the preferred interface between UI/CLI and core engines. Use it when:
- Multiple UI components call the same engine in the same way
- You want to make the engine call testable without starting Streamlit

Services are thin wrappers — they do not contain business logic. They orchestrate: load data → call engine → return result.

---

## The Promotion Ladder — how a config change earns its way into cfg/config.yaml

Every change to `cfg/config.yaml` climbs all of this. No step is skippable, and "it is
obviously better" is not a step. Five independent searches (2026-08) all held at the
incumbent; the ladder exists because each one looked like a winner before the last rung.

- **Tier 0 — Generation.** DE, IC study, random search, intuition. Anything goes, and
  **nothing from this tier is ever a claim.** The 2026-08-14 quality-component study had
  t-stats of 8-11, stable across halves, and still lost the system test.
- **Tier 1 — Marginals vs a FROZEN incumbent.** `run_staged_tune` tunes every cluster
  against the same starting vector, never an evolving one. Coordinate ascent let stage 1
  move momentum 0.10 → 0.85 with the other weights frozen and every later stage inherited it.
- **Tier 2 — Replication.** The winner must also beat the incumbent on a disjoint seed draw.
- **Tier 3 — Noise band.** The winner's gain must exceed the largest gain posted by a
  cluster that did NOT replicate. Those are measured noise draws, they are free, and they
  are the price of taking a max over N clusters. `active_breadth_turnover` once posted the
  single largest gain of a whole gauntlet and was pure noise.
- **Tier 4 — System confirmation.** Standard matrix, temporally-disjoint holdout, judged on
  **robust score — never validation excess.** A tie loses. In the quality-variant gauntlet
  the arm with the BEST validation excess (+19.8% vs +13.7%) had the WORST robust score.
- **Tier 5 — Controls.** Weight changes must beat the equal-weight control
  (`validate_full_windowed`, automatic). Factor-internals changes are controlled by the
  unmodified incumbent.
- **Tier 6 — Scale coherence.** If score distributions move, percentile-remap every absolute
  threshold **on the population its gate actually filters** (entry gates on the
  liquidity-eligible subset, not the full universe), then re-verify BOUNDS containment.

**Anti-ratchet.** A run's final vector is re-scored against the ORIGINAL incumbent before
promotion; if it does not beat it the promotion is withdrawn and the incumbent returned
unchanged. Without this, running rounds back-to-back re-baselines against a vector that was
itself selected as a maximum, and walks uphill on noise.

**Re-tune on triggers, not schedules.** Re-tune when the ENGINE changes (peer-3 shipping was
a legitimate trigger), when new data lands, or on a documented regime break. Never "it has
been a month" — with no trigger you are resampling the same noise until a draw clears.

**IC is not P&L here.** Three separate signal-level winners (`quality_low_vol_blend`,
`momentum_residual_blend`, the 4-component quality blend) all failed the system test. Rank
correlation scores the whole cross-section; P&L only sees the dozen names that clear the
entry gate and get sized. Treat every IC study as a Tier 0 generator.

---

## Long-Running Tune Rules

- **Announce the cost before spending it.** `tuning.profiles.projected_tune_cost` = run-matrix simulations (`n_windows × cells`) × the DE evaluation budget; `auto-tune-all` prints it before loading data. (The pre-2026-12-29 projection multiplied in `weight_samples` — a UI-only knob — and overstated the DE cost 20-150×; the "~2.4M per cluster" figure that used to live here was that bug.) For reference: `--profile standard` is ~180 sims per objective call, ~59k per cluster. Still a long job at real sim costs: a 2026-08-06 standard run was killed at 39 hours having not finished its first cluster.
- **Any tune that can outlive a coffee break takes `--checkpoint`.** State persists per stage AND per DE generation (`tuning/checkpoint.py`, atomic writes via `core.paths.atomic_write_text`); `--resume` skips completed stages and warm-starts the in-flight one. Checkpoints from a different code revision or run configuration RAISE — `tuning.constants` appends param slots at import time, so stale indices silently describe different parameters.
- **Prefer `--max-seconds` over `kill`.** It stops DE cleanly through the scipy callback with the checkpoint intact.
- **`workers=1` at every `differential_evolution` call site is deliberate.** Parallel DE would pickle the closure — and the multi-hundred-MB `precomp` — to each worker, and every child would spawn its own Accelerate BLAS thread pool and oversubscribe the machine. The multi-core usage you see is numpy/Accelerate inside a single process, not DE parallelism.
- **Search cheap, confirm rigorously.** `scripts/gauntlet_tune_peer3.py` is the template: DE searches on the quick matrix, then the winner *and* the incumbent are confirmed on the full standard matrix over the temporally-disjoint holdout. Search precision is second-order; the confirmation decides adopt/reject.

---

## research/ Module Rules

- `research/` is for **offline evaluation and calibration only**.
- All analysis is read-only (never writes config or orders).
- `ic_engine.py` (IC analytics) lives in `research/`, not `strategy/`: `from research.ic_engine import FactorResearchEngine`.
- `strategy/` contains only production scoring logic.

---

## README / Makefile / CLI Consistency Rule

**Whenever you add, rename, or remove a CLI command or Streamlit entrypoint:**

1. Update `README.md` — the CLI table and any workflow instructions
2. Update `Makefile` — the relevant target
3. Update `src/cli/main.py` — the help text / command dispatch
4. Update tests if CLI dispatch is tested

A command that exists in code but not in README is undocumented. A command in README that no longer exists is misleading. Both are bugs.

---

## Code Quality Tools

Run before opening a PR:

```bash
make hygiene          # lint + architecture contracts (blocking)
make type-check       # mypy type check (advisory — fix errors incrementally)
make complexity       # radon complexity report (advisory — note grade D+ files)
make dead-code        # vulture dead-code scan (advisory — review before deleting)
```

| Tool | Config | Enforcement |
|------|--------|------------|
| ruff | `[tool.ruff]` in pyproject.toml | Blocking pre-commit hook + `make lint` |
| mypy | `[tool.mypy]` in pyproject.toml | Advisory: `make type-check`; excludes `ui/` |
| import-linter | `[tool.importlinter]` in pyproject.toml | Blocking pre-commit hook + `make arch-check` |
| vulture | `[tool.vulture]` in pyproject.toml | Advisory: `make dead-code`; whitelist in `vulture_whitelist.py` |
| radon | CLI only | Advisory: `make complexity` |

Other useful commands:

```bash
make test          # pytest tests/ -q
make format        # ruff format src/
make ui            # launch Streamlit dashboard
```

Test isolation (`tests/conftest.py`): a test that tries a non-local connection or writes into `data/` FAILS, even when the code under test swallows the error. The FMP cache is a temporary directory; an inherited `FMP_CACHE_DIR` is ignored. Patch the provider call, or opt out of the network block with `@pytest.mark.allow_network`. Child processes get the temporary cache but not the network block.

Architecture boundary tests:

```bash
pytest tests/test_architecture.py -v
```

### Pre-commit setup (first time)

```bash
make pre-commit-install
```

### Import-linter contracts

Enforce that bottom-layer packages (`core`, `config`, `data`, `execution`) cannot import from
higher domain layers. Run `make arch-check` to verify. Add new contracts incrementally in
`[tool.importlinter]` as the architecture grows — see `lint-imports --help` for contract types.
When a contract fails, fix the source code rather than weakening the contract; if an exception is
truly necessary, document it with `ignore_imports` and a comment explaining why.

### Expanding type coverage

`make type-check` checks all core packages except `ui/` and `util.py`. To expand coverage,
remove entries from the `exclude` list in `[tool.mypy]` and fix errors incrementally.
Never add `# type: ignore` without a brief inline comment explaining why.

---

## Definition of Done

A change is done when:

- [ ] Behavior is preserved (tests pass, same pass count as before)
- [ ] No new import boundary violations
- [ ] README.md is accurate (commands, module paths, workflows)
- [ ] Makefile targets point to real modules/commands
- [ ] CLI help reflects actual command structure
- [ ] Architecture tests pass
- [ ] No new `streamlit` imports in core packages
- [ ] No new direct `run_simulation()` calls from UI (except `config_variants.py`)
