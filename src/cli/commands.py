"""
cli/commands.py — Command handler functions.

Each command is a standalone function that accepts parsed args and
delegates to the appropriate service. No business logic lives here.

Commands:
  run              → main.run_daily_strat()            (live trading)
  backtest DAYS    → backtesting.BacktestEngine.run()
  auto-tune [DAYS] → tuning.ParameterTuner.auto_tune()
  tune DAYS        → tuning.ParameterTuner.tune()
  stability-scan   → tuning.StabilityAnalyzer.scan()
  report           → backtesting.BacktestEngine + stability-scan hint
"""

from __future__ import annotations

import logging
import os
import signal
import textwrap
from collections.abc import Callable
from typing import Any

import tuning.reports as _t
from core.display import elapsed
from core.progress import DATA_FRESHNESS

logger = logging.getLogger(__name__)


# Stage plans: (title, typical seconds). The titles must match the `progress.stage()`
# calls in the pipeline; the seconds only weight the end-to-end bar and its estimate
# (taken from the 2026-12 run logs).
# News: 1,100 s = a FULL ~4,800-ticker liquid scrape at 3 concurrent fetches with the
# per-ticker retry sleeps removed (data/news.py): 0.25 s jitter + one ~0.33 s Robinhood
# request per ticker ≈ 0.67 s/slot → 4,803 × 0.67 / 3 ≈ 1,080 s, reproduced with a
# sleep-stub fetcher calibrated on the log (the old ladder measured 12,800–13,200 s on
# 2026-11-18 / 12-02 / 12-17, 88% of it sleep). A scrape inside the 72 h tail TTL only
# fetches the ~570-ticker priority tier (~130 s), so this is the weekly/cold-cache bound.
_DATA_PLAN: list[tuple[str, float]] = [
    ("Account", 25),
    ("Universe", 60),
    ("Fundamentals", 20),
    (DATA_FRESHNESS, 0),  # size determined by due checks after fundamentals
    ("Price history", 780),
    ("Scoring", 80),
    ("News", 1100),
    ("Market structure", 180),
    ("Snapshot", 30),
]
_FETCH_PLAN = [*_DATA_PLAN, ("Wrap-up", 10)]
_TRADE_PLAN: list[tuple[str, float]] = [("Sell phase", 120), ("Buy phase", 300), ("Wrap-up", 10)]
_RUN_PLAN = [*_DATA_PLAN, *_TRADE_PLAN]
_RUN_PLAN_CACHED = _TRADE_PLAN


def _login_with_timeout(login_fn: Callable[[], Any], timeout_seconds: float | None = None) -> Any:
    """Bound legacy login so a device challenge cannot stall data refresh."""
    if timeout_seconds is None:
        raw_timeout = os.getenv("FETCH_DATA_LOGIN_TIMEOUT_SECONDS", "90")
        try:
            timeout_seconds = max(0.0, float(raw_timeout))
        except ValueError:
            timeout_seconds = 90.0

    if timeout_seconds <= 0 or not hasattr(signal, "SIGALRM"):
        return login_fn()

    def _raise_timeout(_signum: int, _frame: Any) -> None:
        raise TimeoutError(f"Robinhood login timed out after {timeout_seconds:g} seconds")

    previous_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, _raise_timeout)
    signal.setitimer(signal.ITIMER_REAL, timeout_seconds)
    try:
        return login_fn()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)


def cmd_refresh_only(target, *, skip_account_data=False):
    from cli.run_dashboard import capture_run, run_with_dashboard
    from data.data_status import refresh_only

    with capture_run("fetch-data", "inputs-" + target):
        if target == "fundamentals" and not skip_account_data:
            from main import login

            _login_with_timeout(login)
        run_with_dashboard(
            lambda: refresh_only(target),
            title=DATA_FRESHNESS,
            subtitle=target + " · inputs only · no trades",
        )


def cmd_fetch_data(*, skip_account_data: bool = False) -> None:
    from cli.run_dashboard import capture_run

    with capture_run("fetch-data", "public" if skip_account_data else "account"):
        _fetch_data(skip_account_data=skip_account_data)


def _fetch_data(*, skip_account_data: bool) -> None:
    """
    Fetch all market data and save CSVs + snapshot — no trades placed.

    Pipeline:
      1. Industry valuation benchmarks  (ratios.yaml)
      2. Dividends                       (dividends CSV)
      3. Holdings                        (holdings CSV — current positions + enriched open dates)
      4. Universe + fundamentals + news  (stock_tickers, robinhood_data, news, agg_data CSVs)
      5. Parquet snapshot                (data/snapshots/YYYY_MM_DD.parquet for IC analysis)
      6. Outcome backfill                (decision_outcomes.parquet — if fill_returns_on_run is set)

    Requires Robinhood login.
    """
    from data.market import get_data as generate_daily_undervalued_stocks
    from data.valuation import update_industry_valuations
    from main import (
        _broker,
        _fetch_and_save_dividends,
        _maybe_fill_outcomes,
        login,
        save_holdings_csv,
    )

    if skip_account_data:
        authed = False
        logger.warning(
            "Account data explicitly skipped — preserving existing dividends and holdings "
            "without attempting Robinhood login."
        )
    else:
        try:
            _login_with_timeout(login)
            authed = True
        except Exception as exc:
            # Unauthenticated mode still refreshes valuations/universe/fundamentals;
            # account-bound steps are SKIPPED so a dead session can't overwrite good
            # snapshots (a failed login once saved a 0-position holdings CSV).
            authed = False
            logger.warning(
                "Robinhood login failed (%s) — running UNAUTHENTICATED: "
                "dividends and holdings steps will be skipped.",
                exc,
            )
    from cli.run_dashboard import run_with_dashboard
    from core import progress as _progress

    def _pipeline() -> None:
        _progress.reset_run_clock()
        _progress.plan(_FETCH_PLAN)
        _progress.observe(
            "health",
            source="Account login",
            status="healthy" if authed else "skipped" if skip_account_data else "degraded",
            detail="Authenticated" if authed else "Account snapshots preserved",
        )
        logger.info("=== Fetch-Data run (no trades) ===")

        _progress.stage("Account", "valuation benchmarks · dividends · holdings")
        logger.info("Step 1/5: industry valuations")
        update_industry_valuations(verbose=True)

        logger.info("Step 2/5: dividends")
        if authed:
            _fetch_and_save_dividends()
        else:
            logger.warning("Skipped (not logged in)")

        logger.info("Step 3/5: holdings")
        if not authed:
            logger.warning("Skipped (not logged in) — existing holdings snapshot preserved")
        else:
            try:
                holdings = _broker.get_holdings()
                _broker.enrich_holdings_created_at(holdings)
                if holdings:
                    save_holdings_csv(holdings)
                    logger.info("Holdings saved: %d positions", len(holdings))
                    # Daily watchtower: execution is weekly (Wednesday), so breaches,
                    # near-stops, profit levels, and regime transitions are surfaced
                    # HERE — the human is the intra-week circuit breaker.
                    from reporting.position_watch import run_position_watch

                    run_position_watch(holdings)
                else:
                    logger.warning("0 holdings returned — snapshot NOT overwritten")
            except Exception as exc:
                logger.warning("Holdings fetch failed (continuing): %s", exc)

        logger.info("Step 4/5: universe + fundamentals + news + scoring")
        df = generate_daily_undervalued_stocks(refresh=True)
        if df.empty:
            _progress.observe("outcome", status="FAILED", reason="Data refresh returned no symbols")
            logger.error(
                "Data fetch returned an empty DataFrame — check credentials and connectivity"
            )
        else:
            logger.info("Saved scores and a snapshot for %s symbols.", f"{len(df):,}")

        _progress.stage("Wrap-up", "outcome backfill")
        logger.info("Step 5/5: outcome backfill")
        _maybe_fill_outcomes()

    # Login above stays on the main thread (its deadline uses SIGALRM); everything
    # after it runs under the dashboard when the terminal is interactive.
    run_with_dashboard(
        _pipeline,
        title="Fetch data",
        subtitle="no trades" + ("" if authed else " · UNAUTHENTICATED"),
    )


def cmd_run(
    skip_data: bool = False,
    op_mode: str | None = None,
) -> None:
    """Live trading run."""
    if op_mode:
        from main import _apply_op_mode

        _apply_op_mode(op_mode)
    import main as _main
    from cli.run_dashboard import run_with_dashboard
    from core import progress as _progress

    def _pipeline() -> None:
        _progress.reset_run_clock()
        _progress.plan(_RUN_PLAN if not skip_data else _RUN_PLAN_CACHED)
        for _k in ("Cash", "Regime"):
            _progress.metric(_k, "—")
        for _k in ("Buy fills", "Sell fills"):
            _progress.bump(_k, 0)
        _main.run_daily_strat()

    mode = op_mode or ("automated" if _main.AUTO_APPROVE else "safe")
    from cli.run_dashboard import capture_run

    with capture_run("run", mode, skip_data):
        _main.login()
        run_with_dashboard(
            _pipeline,
            title="Daily Investor",
            subtitle=f"live run · {mode}" + (" · cached data" if skip_data else ""),
        )


def cmd_backtest(
    n_days: int,
    mode: str | None = None,
    params: dict | None = None,
    compare: bool = False,
    archetype_compare: bool = False,
    scope: str = "overall_strategy",
    regime_scope: str = "all",
) -> None:
    """Run a single backtest and print results.

    --scope overall_strategy        Tests the full deployed ETF + active portfolio,
                                    including harvest-to-ETF routing and total drawdown.
    --scope active_sleeve_compounding  Tests whether the stock-picking engine compounds
                                    when all active proceeds are recycled into future picks.
    """
    from backtesting.data_loader import load_and_precompute
    from backtesting.engine import BacktestEngine
    from backtesting.reports import print_backtest_report, print_comparison_report
    from backtesting.simulator import (
        compare_archetype_modes,
        compare_candidate_selection_modes,
        get_default_params,
    )

    engine = BacktestEngine()

    if archetype_compare:
        precomp = load_and_precompute(n_days, mode=mode)
        default_params = get_default_params()
        result = compare_archetype_modes(precomp, default_params)
        _print_archetype_comparison(result, n_days)
    elif compare:
        precomp = load_and_precompute(n_days, mode=mode)
        default_params = get_default_params()
        comparison = compare_candidate_selection_modes(precomp, default_params)
        print_comparison_report(comparison)
    else:
        from core import progress

        progress.metric(
            "Scope",
            {"active_sleeve_compounding": "Active", "overall_strategy": "Portfolio"}.get(
                scope, scope
            ),
        )
        progress.metric("Requested", f"{n_days}d")
        result = engine.run(
            n_days=n_days, params=params, mode=mode, scope=scope, regime_scope=regime_scope
        )
        print_backtest_report(result.report)
        progress.observe("backtest_result", result=result)


def _print_archetype_comparison(result: dict, n_days: int) -> None:
    """Print a side-by-side uniform vs archetype-aware comparison table."""
    u = result["uniform"]
    a = result["archetype_aware"]
    d = result["_delta"]
    bench = result["_benchmark_return"]
    actual_days = result["_n_days"]

    def _fmt_pct(v):
        return f"{v:+.2%}" if v is not None else "n/a"

    def _fmt_f(v):
        return f"{v:+.3f}" if v is not None else "n/a"

    def _fmt_d(v, pct=True):
        return (_fmt_pct(v) if pct else _fmt_f(v)) if v is not None else "n/a"

    print(f"\n{'=' * 60}")
    print(f"  Archetype A/B comparison — {n_days}d window ({actual_days} trading days)")
    print(f"  Benchmark return: {bench:+.2%}")
    print(f"{'=' * 60}")
    print(f"  {'Metric':<22}  {'Uniform':>10}  {'Arch-Aware':>10}  {'Delta':>10}")
    print(f"  {'-' * 22}  {'-' * 10}  {'-' * 10}  {'-' * 10}")

    rows = [
        (
            "Total return",
            _fmt_pct(u.total_return),
            _fmt_pct(a.total_return),
            _fmt_d(d["total_return"]),
        ),
        ("Sharpe", _fmt_f(u.sharpe), _fmt_f(a.sharpe), _fmt_d(d["sharpe"], pct=False)),
        ("Calmar", _fmt_f(u.calmar), _fmt_f(a.calmar), _fmt_d(d["calmar"], pct=False)),
        (
            "Max drawdown",
            _fmt_pct(u.max_drawdown),
            _fmt_pct(a.max_drawdown),
            _fmt_d(d["max_drawdown"]),
        ),
        ("Trades made", str(u.trades_made), str(a.trades_made), str(d["trades_made"] or "")),
    ]
    for label, uv, av, dv in rows:
        print(f"  {label:<22}  {uv:>10}  {av:>10}  {dv:>10}")

    print(f"{'=' * 60}\n")


def cmd_list_presets(*, brief: bool = False) -> None:
    """Print available tuning presets and exit."""
    from tuning.presets import list_presets

    presets = list_presets(brief=brief)
    print(f"Tuning presets  ·  {len(presets)} available")
    print("Use PRESET=name with make tune or make auto-tune. Join names with +.")
    if brief:
        print("For all descriptions and caveats: make list-presets DETAIL=1\n")
        for name, summary in presets:
            print(f"  {name:<31}  {summary}")
        return
    for name, desc in presets:
        print(f"\n{name}")
        print(
            textwrap.fill(
                desc,
                width=78,
                initial_indent="  ",
                subsequent_indent="  ",
                break_on_hyphens=False,
                break_long_words=False,
            )
        )


def cmd_tune(
    n_days: int,
    objective: str = "sharpe",
    mode: str | None = None,
    scope: str = "overall_strategy",
    preset: str | None = None,
    regime_scope: str = "all",
) -> None:
    """Single-objective tune — prints diff, does NOT write config.

    --preset <name>  Restrict tunable parameters to a named preset.
                     Use --list-presets to see available presets.
    """
    from tuning.tuner import ParameterTuner

    tuner = ParameterTuner()
    result = tuner.tune(
        n_days=n_days,
        objective=objective,
        mode=mode,
        scope=scope,
        preset=preset,
        regime_scope=regime_scope,
    )
    _t.print_config_diff(result.params, result.sim)


def cmd_auto_tune(
    n_days: int = 90,
    mode: str | None = None,
    apply: bool = False,
    force_apply: bool = False,
    llm_review: bool = False,
    scope: str = "overall_strategy",
    preset: str | None = None,
    regime_scope: str = "all",
    random_topk: int = 0,
    lead_vector_paths: list[str] | None = None,
) -> None:
    """Dual-objective auto-tune with candidate tournament + validation gates.

    --scope active_sleeve_compounding  freezes index_pct and ETF routing params,
    optimizes only stock-picking parameters, ranks by active sleeve metrics.
    --preset <name>  Restrict tunable parameters to a named preset.
                     Use --list-presets to see available presets.
    --random-topk N  Add the top-N robust-random-search candidates to the tournament.
    --leads a.npy,b.npy  Add saved lead param vectors to the tournament.
    """
    from tuning.tuner import ParameterTuner

    tuner = ParameterTuner()
    result = tuner.auto_tune(
        n_days=n_days,
        apply=apply,
        force_apply=force_apply,
        mode=mode,
        llm_review=llm_review,
        scope=scope,
        preset=preset,
        regime_scope=regime_scope,
        random_topk=random_topk,
        lead_vector_paths=lead_vector_paths,
    )
    _t._diff_table(
        result.avg_params,
        label=f"comparison over {n_days} days",
        sharpe_ref=result.sharpe_result,
        calmar_ref=result.calmar_result,
        sharpe_params=result.sharpe_params,
        calmar_params=result.calmar_params,
    )
    sim = result.avg_result
    print(f"\nValidation: {'PASSED' if result.validation_passed else 'FAILED'}")
    print(f"Configuration: {'WRITTEN' if result.config_written else 'unchanged'}")
    for reason in result.validation_reasons:
        print(textwrap.fill(f"  - {reason}", width=78, subsequent_indent="    "))
    print(f"Candidate return: {sim.total_return:+.1%}  ·  Maximum drawdown: {sim.max_drawdown:.1%}")
    print(
        f"Sharpe: {sim.sharpe:+.3f}  ·  Calmar: {sim.calmar:+.3f}  ·  New positions: {sim.trades_made:,}"
    )


def cmd_stability_scan(
    windows: list[int] | None = None,
    mode: str | None = None,
    output_dir: str | None = None,
) -> None:
    """Stability scan — RESEARCH ONLY, never writes config."""
    from tuning.stability import StabilityAnalyzer

    analyzer = StabilityAnalyzer()
    result = analyzer.scan(windows=windows, mode=mode, output_dir=output_dir)
    print(f"\nCompleted windows: {result.n_windows:,}. Configuration unchanged.")
    if result.stability_df is not None and result.unstable_params:
        print(textwrap.fill("Unstable settings: " + ", ".join(result.unstable_params), width=78))


def cmd_auto_tune_all(
    profile: str = "standard",
    n_days: int = 730,
    mode: str | None = None,
    clusters: list[str] | None = None,
    regime_scope: str = "all",
    checkpoint: str | None = None,
    resume: bool = False,
    max_seconds: float | None = None,
) -> None:
    """
    Auto-tune All — staged coordinate-ascent over interaction clusters, then a full
    windowed validation confirmation. RESEARCH ONLY — never writes config (review the
    trace + verdict, then apply via the UI or auto-tune --apply on a chosen preset).

    Long runs: pass --checkpoint NAME so progress survives a kill (resume with
    --resume), and --max-seconds to bound each stage's DE. The projected cost is
    printed BEFORE the data load — a 2026-08-06 standard-profile run burned 39 hours
    without finishing one cluster because nobody had a number in front of them.
    """
    import time

    from backtesting.data_loader import load_and_precompute
    from tuning.interaction_screen import DEFAULT_CLUSTERS
    from tuning.profiles import expand_run_matrix, projected_tune_cost
    from tuning.staged_tune import run_staged_tune, validate_full_windowed

    _profiles = {
        "quick": dict(robustness="quick", horizon="short", maxiter=6, popsize=4),
        "standard": dict(robustness="standard", horizon="mixed", maxiter=10, popsize=6),
        "deep": dict(robustness="deep", horizon="mixed", maxiter=14, popsize=8),
    }
    cfg = _profiles.get(profile, _profiles["standard"])
    sel = clusters or list(DEFAULT_CLUSTERS)
    run_matrix = expand_run_matrix(cfg["robustness"], cfg["horizon"])

    print(f"\nStaged tuning  ·  {profile}  ·  {n_days:,} days  ·  Market regime: {regime_scope}")
    print(textwrap.fill("Groups: " + ", ".join(sel), width=78, subsequent_indent="  "))

    # Per-stage DOF: each cluster's true active-dimension count (they span 3-10 dims —
    # the old flat n_params=5 misstated the total), plus the final joint re-tune
    # projected at its worst case (the union of every selected cluster).
    from tuning.constants import _get_active_indices

    _scope = "active_sleeve_compounding"
    stage_dims = [len(_get_active_indices(_scope, preset=c)) for c in sel]
    stage_dims.append(len(_get_active_indices(_scope, preset="+".join(sel))))
    cost = projected_tune_cost(
        run_matrix,
        maxiter=cfg["maxiter"],
        popsize=cfg["popsize"],
        n_params=stage_dims,  # clusters + the final joint re-tune
    )
    print(f"Expected work: about {cost['sims_total']:,} simulations in {cost['stages']} stages.")
    print(f"Each evaluation uses {cost['sims_per_objective_call']:,} simulations.")
    print(
        f"Per stage: {min(cost['evals_per_stage']):,}–{max(cost['evals_per_stage']):,} evaluations"
        f" for {min(stage_dims)}–{max(stage_dims)} settings."
    )
    if cost["sims_total"] > 1_000_000 and not checkpoint:
        print("This may take days. No checkpoint: interrupted work cannot be resumed.")
        print("Consider PROFILE=quick, fewer groups or the CLI option --checkpoint NAME.")
    if checkpoint:
        print(f"Checkpoint: {checkpoint}{' (resuming)' if resume else ''}")
        if max_seconds:
            print(f"Time budget per stage: {elapsed(max_seconds)}")

    from core import progress as _progress

    _progress.plan([("Load data", 120), ("Tune clusters", 3600), ("Validate", 600)])
    print("Loading full-universe data …", flush=True)
    precomp = load_and_precompute(n_days, mode=mode)

    _t = [time.time()]
    _progress.stage("Tune clusters", f"{len(sel)} clusters + final joint re-tune · {profile}")
    _stage_bar = _progress.open_track(len(sel) + 1, "Tune stages", "stages")
    _seen = [0]

    def _cb(done: int, total: int, label: str) -> None:
        now = time.time()
        print(f"  [{done}/{total}] {label}  ({elapsed(now - _t[-1])})", flush=True)
        _t.append(now)
        _stage_bar.advance(max(done - _seen[0], 0), note=label)
        _seen[0] = max(done, _seen[0])

    staged = run_staged_tune(
        precomp,
        clusters=sel,
        run_matrix=run_matrix,
        scope="active_sleeve_compounding",
        maxiter=cfg["maxiter"],
        popsize=cfg["popsize"],
        progress_callback=_cb,
        regime_scope=regime_scope,
        checkpoint=checkpoint,
        resume=resume,
        max_seconds=max_seconds,
    )
    print("\nGroup scores before and after tuning (scores are not returns)")
    for row in staged.trace_df().to_dict("records"):
        print(f"{row['stage']}. {row['cluster']}  ·  {row['result']}")
        print(
            f"   {row['score before']:.4f} → {row['score after']:.4f}  "
            f"Change: {row['Δ']:+.4f}  Noise band: {row['noise band']:.4f}"
        )
    print(f"Robustness score: {staged.baseline_score:.4f} → {staged.final_score:.4f}")
    print(f"Noise band: {staged.noise_band:.4f} (largest improvement that did not repeat)")
    if staged.promotion_blocked_reason:
        print(
            textwrap.fill("Keeping current settings: " + staged.promotion_blocked_reason, width=78)
        )
    elif staged.accepted_clusters:
        print(
            textwrap.fill(
                "Groups selected for validation: " + ", ".join(staged.accepted_clusters), width=78
            )
        )
    else:
        print("Keeping current settings. No repeatable gain exceeded the noise band.")

    _stage_bar.close()
    _progress.stage("Validate", "checking results across time windows")
    print("\nChecking the selected settings across time windows …")
    # Same OC environment as the staged run: slots 54-56 actively tuned with the
    # exit disabled force-enable it, so validation scores what the tune searched.
    from tuning.constants import _get_active_indices as _gai_v
    from tuning.constants import oc_force_enable_for as _oc_force_v

    _oc_ov_v = _oc_force_v(_gai_v("active_sleeve_compounding", preset="+".join(sel)))
    v = validate_full_windowed(
        precomp,
        staged.final_params,
        run_matrix=run_matrix,
        scope="active_sleeve_compounding",
        regime_scope=regime_scope,
        oc_enabled_override=_oc_ov_v,
    )
    from tuning import telemetry

    if (study := telemetry.current()) is not None and "report" in v:
        with telemetry.diagnostic():
            data = precomp
            if regime_scope != "all":
                from backtesting.regime_scope import apply_regime_scope

                data, _ = apply_regime_scope(data, regime_scope)
            reasons = list(v.get("oos_reasons", []))
            passed = v["confirmed"]
            if not staged.promotable:
                reasons.insert(
                    0,
                    staged.promotion_blocked_reason
                    or "No cluster cleared replication and noise checks. Incumbent retained.",
                )
                passed = False if staged.stages else None
            elif "scan_error" in v or "failed:" in v.get("weight_control", ""):
                reasons.append(v.get("scan_error") or v["weight_control"])
                passed = None
            elif v.get("overfit_score", 0) > 0.5:
                reasons.append(f"Overfit warning score {v['overfit_score']:.0%} exceeds 50%.")
            study.report(
                data,
                staged.final_params,
                v["report"],
                "Staged" if staged.promotable else "Incumbent retained",
                passed,
                reasons,
                note=v.get("validation_note", ""),
            )
    _print_validation(v, staged.promotable)


def _print_validation(v, candidate):
    subject = "Proposed settings" if candidate else "Current settings (no replacement selected)"
    if "scan_error" in v or "failed:" in v.get("weight_control", ""):
        verdict = "INCOMPLETE"
    else:
        verdict = "CONFIRMED" if v["confirmed"] else "NOT CONFIRMED"
    print(f"\n{subject}: {verdict}")
    print("Out-of-sample check:", "passed" if v.get("oos_passed") else "failed")
    for reason in v.get("oos_reasons", []):
        print(textwrap.fill(f"  - {reason}", width=78, subsequent_indent="    "))
    if v.get("validation_note"):
        print(textwrap.fill(v["validation_note"], width=78))
    if v.get("weight_control"):
        print(textwrap.fill("Equal-weight comparison: " + v["weight_control"], width=78))
    if "scan_error" in v:
        print(textwrap.fill(f"No reliable score. Scan failed: {v['scan_error']}", width=78))
        return
    print(
        f"Robustness score: {v['robust_score']:.3f}  ·  Overfit warning score: {v['overfit_score']:.0%}"
    )
    frame = v.get("horizon_df")
    if frame is not None and not frame.empty:
        print("\nExcess = return above benchmark. Win rate = share of windows ahead.")
        table = frame.rename(
            columns={
                "horizon (days)": "Days",
                "median excess": "Med. excess",
                "median Sharpe": "Med. Sharpe",
                "% beating": "Win rate",
                "worst-decile DD": "Worst 10% drop",
                "median DD": "Median drop",
                "robust score": "Score",
            }
        )
        formats = {
            col: "{:.1%}".format
            for col in table
            if col in ("Med. excess", "Win rate", "Worst 10% drop", "Median drop")
        }
        print(
            table.to_string(
                index=False, formatters=formats, float_format="{:.3f}".format, na_rep="n/a"
            )
        )


def cmd_interaction_screen(
    profile: str = "standard",
    n_days: int = 730,
    mode: str | None = None,
    output_dir: str | None = None,
    regime_scope: str = "all",
) -> None:
    """
    Parameter-interaction screener — RESEARCH ONLY, never writes config.

    Measures which interaction-cluster pairs SYNERGIZE vs CLASH when co-tuned, on
    the full universe with the robust multi-window objective. The full screen is an
    overnight job; --profile quick runs a fast smoke version.
    """
    from backtesting.data_loader import load_and_precompute
    from tuning.interaction_screen import DEFAULT_CLUSTERS, screen_interactions
    from tuning.profiles import expand_run_matrix

    _profiles = {
        "quick": dict(robustness="quick", horizon="short", maxiter=5, popsize=4),
        "standard": dict(robustness="standard", horizon="mixed", maxiter=8, popsize=6),
        "deep": dict(robustness="deep", horizon="mixed", maxiter=12, popsize=8),
    }
    cfg = _profiles.get(profile, _profiles["standard"])
    run_matrix = expand_run_matrix(cfg["robustness"], cfg["horizon"])

    print(
        f"\nInteractions: {len(DEFAULT_CLUSTERS)} groups · {profile} · {n_days:,} days · Regime: {regime_scope}"
    )
    from core import progress as _progress

    _progress.plan([("Load data", 120), ("Screen clusters", 3600)])
    print("Loading full-universe data …")
    precomp = load_and_precompute(n_days, mode=mode)

    _progress.stage("Screen clusters", f"{len(DEFAULT_CLUSTERS)} clusters · solo + pairwise tunes")
    _tune_bar = _progress.open_track(None, "Tunes", "tunes")
    _seen = [0]

    def _cb(done: int, total: int) -> None:
        print(f"  [{done}/{total}] tunes complete", flush=True)
        _tune_bar.advance(max(done - _seen[0], 0), note=f"{done}/{total}")
        _seen[0] = max(done, _seen[0])

    result = screen_interactions(
        precomp,
        run_matrix=run_matrix,
        scope="active_sleeve_compounding",
        maxiter=cfg["maxiter"],
        popsize=cfg["popsize"],
        progress_callback=_cb,
        regime_scope=regime_scope,
    )

    _tune_bar.close()
    print("\nScore for each group tuned alone (scores are not returns)")
    for name, fit in result.marginals.items():
        print(f"  {name:<36} {fit.score:+.4f}")
    print("\nPairs ranked by improvement over the better group alone")
    pairs = result.pairs_df()
    for row in pairs.to_dict("records"):
        print(textwrap.fill(f"{row['pair']}  ·  {row['verdict']}", width=78))
        print(
            f"  Joint score: {row['joint']:+.4f}  Change: {row['interaction']:+.4f}  "
            f"Parameter shift: {row['param shift']:.3f}"
        )

    out_dir = output_dir or "reports"
    try:
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, "interaction_screen.csv")
        pairs.to_csv(path, index=False)
        print(f"\nWrote {path}")
    except Exception as exc:
        print(f"Could not write CSV: {exc}")


def cmd_report(output_dir: str = "reports") -> None:
    """Run a quick 90-day backtest and print results."""
    from backtesting.engine import BacktestEngine
    from backtesting.reports import print_return_summary

    engine = BacktestEngine()
    result = engine.run(n_days=90)

    print(f"90-day simulation  ·  {result.universe_size:,} symbols")
    print(
        f"Universe: {result.mode.replace('_', ' ')}  ·  Lookahead risk: {result.report.lookahead_bias_level}"
    )
    print_return_summary(result.report)
    sim = result.report.train_result
    print(
        f"Training: {sim.buy_count:,} stock buys, including {sim.repeat_buy_count:,} repeat buys."
    )
    print(f"Buy-and-hold benchmark: {result.benchmark_return:+.2%}")
    print(f"\nCheck stability: make stability OUTPUT_DIR={output_dir}")


def cmd_update_outcomes() -> None:
    """
    Backfill future return outcomes for past decisions in decision_outcomes.parquet.

    Fetches current prices + SPY price history via yfinance, then fills:
      future_7d_return / future_30d_return / future_90d_return
      future_7d_vs_spy / future_30d_vs_spy / future_90d_vs_spy
      outperformed_hold / premature_exit / bad_hold / good_trim / good_exit

    Only fills rows where enough calendar time has elapsed.
    NEVER modifies live factor weights or decision logic.
    """
    import datetime

    import yfinance as yf

    from portfolio.outcome_tracker import fill_future_returns, load_outcomes

    logger.info("=== update-outcomes: backfilling realized outcomes ===")

    df = load_outcomes()
    if df.empty:
        print("No recorded decisions to update. Nothing was changed.")
        return

    # Collect unique symbols that need outcome backfill
    sym_col = "symbol" if "symbol" in df.columns else "ticker"
    symbols = [s for s in df[sym_col].dropna().unique() if str(s).strip()]
    if not symbols:
        print("No symbols found in outcome log.")
        return

    # Add SPY for benchmark comparison
    fetch_syms = sorted(set(symbols) | {"SPY"})
    print(f"Fetching prices for {len(fetch_syms):,} symbols...")

    # Download last 120 days of history to cover all horizons
    today = datetime.date.today()
    start = (today - datetime.timedelta(days=125)).isoformat()
    try:
        hist = yf.download(fetch_syms, start=start, auto_adjust=True, progress=False)
        close = hist["Close"] if "Close" in hist.columns else hist
    except Exception as exc:
        print(f"Price download failed: {exc}")
        return

    current_prices: dict[str, float] = {}
    spy_price_history: dict[str, float] = {}
    spy_current_price: float | None = None

    for sym in fetch_syms:
        try:
            col = close[sym] if sym in close.columns else None
            if col is None or col.dropna().empty:
                continue
            current_prices[sym] = float(col.dropna().iloc[-1])
        except Exception:
            continue

    # Build SPY daily history dict for VS-SPY computation
    if "SPY" in close.columns:
        spy_series = close["SPY"].dropna()
        spy_current_price = float(spy_series.iloc[-1])
        for ts, px in spy_series.items():
            date_str = str(ts)[:10]  # YYYY-MM-DD
            spy_price_history[date_str] = float(px)

    n_updated = fill_future_returns(
        current_prices=current_prices,
        spy_current_price=spy_current_price,
        spy_price_history=spy_price_history,
    )

    print(f"Filled {n_updated:,} missing returns across {len(df):,} recorded decisions.")
    logger.info("update-outcomes: %d cells updated", n_updated)


# ---------------------------------------------------------------------------
# Experiment runner — compare control variants across multiple time windows
# ---------------------------------------------------------------------------

# Variants A-G from the spec. Each holds a list of (cfg_path, value) overrides
# applied to live config copies during the experiment.
EXPERIMENT_VARIANTS: dict[str, dict] = {
    "A_baseline": {
        "description": "Current live config — baseline",
        "overrides": {},
    },
    "B_no_defensive_income_buys": {
        "description": "Disable defensive_income archetype management (no new DI buys)",
        "overrides": {"archetype_management.defensive_income.enabled": False},
    },
    "C_defensive_income_strict_gate": {
        "description": "Strict defensive_income gate (require yield, quality, momentum)",
        "overrides": {
            "archetype_classifier.enabled": True,
            "archetype_classifier.defensive_income.require_yield": True,
        },
    },
    "D_quality_compounder_only": {
        "description": "Only allow quality_compounder new buys (other archetypes off)",
        "overrides": {
            "archetype_management.legacy_turnaround.enabled": False,
            "archetype_management.speculative_momentum.enabled": False,
            "archetype_management.value_recovery.enabled": False,
            "archetype_management.defensive_income.enabled": False,
            "archetype_management.core_default.enabled": False,
        },
    },
    "E_cluster_cap_60": {
        "description": "Enforce cluster cap at 60%",
        "overrides": {
            "concentration_limits.warn_only": False,
            "concentration_limits.max_cluster_weight": 0.60,
        },
    },
    "F_cluster_cap_50": {
        "description": "Enforce cluster cap at 50%",
        "overrides": {
            "concentration_limits.warn_only": False,
            "concentration_limits.max_cluster_weight": 0.50,
        },
    },
    "G_cluster_cap_plus_strict_di": {
        "description": "Cluster cap 60% + strict defensive_income gate",
        "overrides": {
            "concentration_limits.warn_only": False,
            "concentration_limits.max_cluster_weight": 0.60,
            "archetype_classifier.enabled": True,
            "archetype_classifier.defensive_income.require_yield": True,
        },
    },
}


def cmd_experiment(
    days: str = "90,180,365",
    scope: str = "active_sleeve_compounding",
    variants: str | None = None,
    mode: str | None = None,
) -> None:
    """Run side-by-side backtest variants A–G across one or more time windows.

    Each variant patches the live config in-memory (the live cfg/config.yaml is
    not modified) and runs `run_simulation()` against the same precomp window.
    Output is a plain-text comparison table.

    --days 90,180,365              Comma-separated trading-day windows.
    --scope ...                    overall_strategy | active_sleeve_compounding (default).
    --variants A,E,F               Comma-separated variant IDs (defaults to all).
    --mode liquid_universe_full   Optional precomp mode override.
    """
    import copy as _copy

    from backtesting.data_loader import load_and_precompute
    from backtesting.simulator import (
        get_default_params,
        run_simulation,
        split_price_window,
    )
    from util import ARCHETYPE_CLASSIFIER_PARAMS, ARCHETYPE_PARAMS, CONCENTRATION_LIMIT_PARAMS

    # Filter variants
    selected_ids = (
        [v.strip() for v in variants.split(",")] if variants else list(EXPERIMENT_VARIANTS)
    )
    bad = [v for v in selected_ids if v not in EXPERIMENT_VARIANTS]
    if bad:
        print(f"Unknown variants: {bad}. Available: {list(EXPERIMENT_VARIANTS)}")
        return

    window_days = [int(d.strip()) for d in days.split(",")]

    # Build precomp once per window
    print(f"\nExperiment runner: variants={selected_ids} windows={window_days} scope={scope}\n")
    print(
        f"{'window':>7}  {'variant':<30}  {'TWR':>7}  {'bench':>7}  {'excess':>7}  "
        f"{'Sharpe':>7}  {'Calmar':>7}  {'maxDD':>7}  {'trades':>6}  {'clust_viol':>10}  "
        f"{'arch_mix':<40}"
    )
    print("-" * 145)

    for n_days in window_days:
        precomp = load_and_precompute(n_days=n_days, mode=mode)
        train_slice, _ = split_price_window(precomp.prices.shape[0], train_pct=0.70)

        # The canonical slicer — the hand-rolled field list that lived here left newer
        # per-day panels (PIT factors, dollar volume, VIX, dates) in full-load coordinates.
        from backtesting.regime_scope import slice_precomp

        train_pc = slice_precomp(precomp, train_slice)
        params = get_default_params()

        # Snapshot original globals so we can restore between variants
        _globals = (ARCHETYPE_PARAMS, CONCENTRATION_LIMIT_PARAMS, ARCHETYPE_CLASSIFIER_PARAMS)
        _originals = _copy.deepcopy(_globals)

        def _restore(_globals=_globals, _originals=_originals) -> None:
            for live, orig in zip(_globals, _originals, strict=True):
                live.clear()
                live.update(orig)

        try:
            for variant_id in selected_ids:
                spec = EXPERIMENT_VARIANTS[variant_id]
                _apply_overrides(spec["overrides"])
                try:
                    sim = run_simulation(
                        train_pc,
                        params,
                        starting_capital=10_000.0,
                        slippage_bps=10.0,
                        weekly_contribution=400.0,
                        rebalance_frequency_days=5,
                        archetype_aware=True,
                        cluster_tracking=True,
                        scope=scope,
                    )
                    _print_experiment_row(n_days, variant_id, sim, precomp)
                except Exception as exc:
                    print(f"{n_days:>5}d  {variant_id:<30}  ERROR: {exc}")
                finally:
                    _restore()  # between variants
        finally:
            _restore()
        print()  # blank line between windows


def _apply_overrides(overrides: dict) -> None:
    """Apply dotted-path overrides to the in-memory config dicts."""
    from util import ARCHETYPE_CLASSIFIER_PARAMS, ARCHETYPE_PARAMS, CONCENTRATION_LIMIT_PARAMS

    for path, value in overrides.items():
        parts = path.split(".")
        root = parts[0]
        if root == "archetype_management":
            d = ARCHETYPE_PARAMS
        elif root == "concentration_limits":
            d = CONCENTRATION_LIMIT_PARAMS
        elif root == "archetype_classifier":
            d = ARCHETYPE_CLASSIFIER_PARAMS
        else:
            continue
        cur = d
        for part in parts[1:-1]:
            cur = cur.setdefault(part, {}) if isinstance(cur, dict) else cur
        if isinstance(cur, dict):
            cur[parts[-1]] = value


def _print_experiment_row(n_days: int, variant_id: str, sim, precomp) -> None:
    """Print one row of the experiment comparison table."""
    import numpy as np

    bench_prices = precomp.benchmark_prices[: int(precomp.prices.shape[0] * 0.70)]
    bench_ret = (
        float(bench_prices[-1] / bench_prices[0] - 1.0)
        if (len(bench_prices) >= 2 and np.isfinite(bench_prices).all() and bench_prices[0] > 0)
        else 0.0
    )
    excess = sim.total_return - bench_ret
    arch_total = sum(sim.archetype_pnl.values()) or 1.0
    arch_mix_parts = []
    for archetype, pnl in sorted(sim.archetype_pnl.items(), key=lambda kv: -kv[1])[:3]:
        arch_mix_parts.append(f"{archetype[:8]}{pnl / arch_total:+.2f}")
    arch_mix = " ".join(arch_mix_parts) or "—"
    print(
        f"{n_days:>5}d  {variant_id:<30}  "
        f"{sim.total_return:+6.1%}  {bench_ret:+6.1%}  {excess:+6.1%}  "
        f"{sim.sharpe:+6.2f}  {sim.calmar:+6.2f}  {sim.max_drawdown:+6.1%}  "
        f"{sim.trades_made:>6}  {sim.cluster_violations_count:>10}  {arch_mix:<40}"
    )


def cmd_snapshots(
    action: str,
    *,
    input_dir: str | None = None,
    output_dir: str | None = None,
    dry_run: bool = False,
    in_place_with_backup: bool = False,
    overwrite_existing: bool = False,
) -> None:
    """Snapshot maintenance commands.

    Currently supports:
      rescore — rescore historical snapshots under the unified peer engine.
                Canonical column names (value_score, value_metric, …) are
                written and any legacy `*_v3` columns are stripped.
                Use --in-place-with-backup to overwrite source files (with
                .bak.parquet copies created first), or --output PATH to write
                a parallel tree.
    """
    if action != "rescore":
        print(f"Unknown snapshots action: {action!r} (expected: rescore)")
        return

    from strategy.snapshots import rescore_snapshots

    report = rescore_snapshots(
        input_dir=input_dir,
        output_dir=output_dir,
        dry_run=dry_run,
        in_place_with_backup=in_place_with_backup,
        overwrite_existing=overwrite_existing,
    )
    print(report.pretty())


def cmd_fmp(
    action: str,
    *,
    symbols_source: str = "current",
    start: str = "2015-01-01",
    end: str = "2030-01-01",
    kinds: list[str] | None = None,
    limit: int = 44,
    max_symbols: int | None = None,
    max_pages: int = 50,
    min_adv: float = 500_000.0,
    force: bool = False,
    allow_fetch_prices: bool = False,
    dry_run: bool = False,
) -> None:
    """FMP cache operations: status, backfill, dead-universe build, validation."""
    from data import fmp_ops

    if action == "catch-up":
        from data.fmp_refresh import catch_up

        report, finished = catch_up(dry_run=dry_run)
        title = "FMP refresh plan  ·  Offline, no downloads" if dry_run else "FMP refresh"
        print(f"{title}\n{report}")
        if not finished and not dry_run:
            print("Refresh incomplete. Check the reason above before resuming.")
        if not finished:
            raise SystemExit(1)
        return
    if action == "status":
        print(fmp_ops.fmp_cache_status().pretty())
        return
    if action == "validate-cache":
        print(fmp_ops.validate_cache().pretty())
        return
    if action == "backfill-delisted":
        print(fmp_ops.backfill_delisted_roster(max_pages=max_pages).pretty())
        return
    if action == "build-dead-universe":
        print(
            fmp_ops.build_dead_universe(
                min_adv=min_adv,
                start=start,
                end=end,
                max_symbols=max_symbols,
                allow_fetch_prices=allow_fetch_prices,
            ).pretty()
        )
        return

    if action in {"backfill-prices", "backfill-statements"}:
        symbols = fmp_ops.load_symbol_list(symbols_source, max_symbols=max_symbols)
        print(f"Loaded {len(symbols)} symbols from {symbols_source!r}")
        if action == "backfill-prices":
            print(fmp_ops.backfill_prices(symbols, start=start, end=end, force=force).pretty())
        else:
            print(
                fmp_ops.backfill_statements(
                    symbols,
                    kinds=kinds,
                    limit=limit,
                    force=force,
                ).pretty()
            )
        return

    print(f"Unknown fmp action: {action!r}")


def cmd_factor_map(
    method: str = "pca",
    color_by: str | None = None,
    kmeans_clusters: int | None = None,
    output: str | None = None,
    owned_only: bool = False,
    actions: list[str] | None = None,
    sectors: list[str] | None = None,
    show: bool = False,
) -> None:
    """
    Build a 3-D factor-map of the scored universe and save to HTML.

    Loads today's agg_data, merges owned/equity from holdings, then runs
    PCA (or UMAP) dimensionality reduction and optional KMeans clustering.

    SAFE: read-only.  Never modifies config, factor scores, or portfolio state.
    """
    from portfolio.visualization.factor_map import build_factor_map, load_universe_with_holdings

    df = load_universe_with_holdings()
    logger.info("factor-map: loaded %d symbols", len(df))

    out_path = output or "reports/factor_map.html"
    color = "cluster" if kmeans_clusters else color_by

    fig, df_out, diags = build_factor_map(
        df,
        method=method,
        color_by=color,
        kmeans_clusters=kmeans_clusters,
        owned_only=owned_only,
        actions=actions,
        sectors=sectors,
        output_html=out_path,
        show=show,
    )

    if "cluster_summary" in diags:
        print("\n── Cluster Summary ─────────────────────────────────────────────")
        print(diags["cluster_summary"].to_string(index=False))

    if "sector_exposure" in diags:
        print("\n── Sector Exposure (owned) ──────────────────────────────────────")
        print(diags["sector_exposure"].to_string(index=False))

    print(f"\nFactor map saved → {out_path}")
