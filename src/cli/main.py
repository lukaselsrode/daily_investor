"""
cli/main.py — Thin CLI dispatcher.

New-style invocation:
  python -m cli run
  python -m cli backtest 365
  python -m cli auto-tune 180 --research-only
  python -m cli tune 120 --objective calmar
  python -m cli stability-scan
  python -m cli report

Old-style invocation via src/main.py is preserved for backward compatibility.

Dispatch is table-driven: each command's body lives in a `_cmd_<name>(rest)`
handler and `_COMMANDS` maps command names (including aliases) to handlers.
Handlers import from `cli.commands` lazily (at call time) so tests can patch
`cli.commands.cmd_*` before invoking `main`.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable

from core.logging import configure_logging


def main(argv: list[str] | None = None) -> None:
    args = argv if argv is not None else sys.argv[1:]
    # Strictly offline: bypass the log file, dotenv, config and dashboard bootstrap.
    if args and args[0] == "sentiment-shadow":
        _COMMANDS[args[0]](args[1:])
        return

    configure_logging()
    # Load .env so provider commands have API keys/creds (FMP_KEY, etc.). Previously only
    # src/main.py (the live-trading entry) loaded it, so `fmp`/`tune`/`backtest` ran
    # without FMP_KEY and silently failed every fetch.
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except Exception:
        pass
    if not args or args[0] in ("-h", "--help"):
        _print_help()
        return

    cmd = args[0]
    rest = args[1:]

    # --skip-fetch-news: reuse the most-recent cached news scrape instead of the
    # (slow) full news fetch, even on a fresh-data run. Surfaced as an env var so
    # the data layer (data/news.py) honors it without coupling to sys.argv.
    if "--skip-fetch-news" in rest:
        os.environ["SKIP_FETCH_NEWS"] = "1"

    _apply_config_override(rest)

    handler = _COMMANDS.get(cmd)
    if handler is None:
        print(f"Unknown command: {cmd!r}")
        _print_help()
        sys.exit(1)
    if cmd in _OWN_DASHBOARD:
        handler(rest)
        return
    # Every other command gets the same full-screen dashboard on an interactive
    # terminal. It opens only if the command is still running after 2 seconds, and
    # whatever the command printed (a backtest report, a tune diff) is printed again
    # after the screen closes so the result stays in the scrollback.
    from cli.run_dashboard import run_with_dashboard

    run_with_dashboard(
        lambda: handler(rest),
        title=f"daily-investor {cmd}",
        subtitle=" ".join(rest),
        grace_s=2.0,
        replay_output=True,
    )


# `run` and `fetch-data` log in on the main thread first (the login deadline uses
# SIGALRM) and then open the dashboard themselves, with their own stage plan.
_OWN_DASHBOARD = frozenset({"run", "fetch-data", "backfill-manual"})


def _apply_config_override(rest: list[str]) -> None:
    """--config <path> — override which YAML the run reads.

    Must be applied BEFORE importing cli.commands so core/paths.CONFIG_FILE
    picks up the override at import time.
    """
    _cfg_override = _flag_value(rest, "--config")
    if _cfg_override:
        if not os.path.isabs(_cfg_override):
            _cfg_override = os.path.abspath(_cfg_override)
        if not os.path.isfile(_cfg_override):
            print(f"--config: file not found: {_cfg_override}")
            sys.exit(2)
        os.environ["DAILY_INVESTOR_CONFIG"] = _cfg_override
        print(f"[config override] {_cfg_override}")


def _cmd_list_presets(rest: list[str]) -> None:
    from cli.commands import cmd_list_presets

    cmd_list_presets(brief="--brief" in rest)


def _cmd_data_status(rest: list[str]) -> None:
    from data.data_status import inventory

    print("\n".join(inventory()))


def _cmd_fetch_data(rest: list[str]) -> None:
    if "-h" in rest or "--help" in rest:
        print(
            "usage: daily-investor fetch-data [--skip-fetch-news] [--skip-account-data] [--force-refresh] [--refresh-only prices|fundamentals]\n\n"
            "Fetch valuations, dividends, holdings, fundamentals, news, and a "
            "scored snapshot. Places no trades. --skip-account-data preserves "
            "existing dividends/holdings and avoids local Robinhood login.\n"
            "With FMP_KEY, stale FMP inputs are refreshed automatically. "
            "FMP_AUTO_REFRESH=0 disables this; FMP_AUTO_MAX_CALLS and "
            "FMP_AUTO_MAX_SECONDS are optional. Default: all due checks."
        )
        return
    from cli.commands import cmd_fetch_data
    from data.freshness import force_scope

    if any(arg.startswith("--refresh-only=") for arg in rest):
        raise SystemExit("Use --refresh-only prices or --refresh-only fundamentals")
    target = _flag_value(rest, "--refresh-only")
    if "--refresh-only" in rest and target not in ("prices", "fundamentals"):
        raise SystemExit("--refresh-only requires prices or fundamentals")
    with force_scope("--force-refresh" in rest):
        if target:
            from cli.commands import cmd_refresh_only

            cmd_refresh_only(target, skip_account_data="--skip-account-data" in rest)
        else:
            cmd_fetch_data(skip_account_data="--skip-account-data" in rest)


def _cmd_run(rest: list[str]) -> None:
    from cli.commands import cmd_run

    # Don't turn an interactive trading run into a deep maintenance pass.
    # Explicit operator limits win; never leak this default to a later fetch.
    supplied = "FMP_AUTO_MAX_SECONDS" in os.environ
    os.environ.setdefault("FMP_AUTO_MAX_SECONDS", "120")
    try:
        cmd_run(skip_data="--skip-data" in rest, op_mode=_flag_value(rest, "--op-mode"))
    finally:
        if not supplied:
            os.environ.pop("FMP_AUTO_MAX_SECONDS", None)


def _cmd_backtest(rest: list[str]) -> None:
    from cli.commands import cmd_backtest

    n_days = int(rest[0]) if rest and rest[0].isdigit() else 365
    mode = _flag_value(rest, "--mode")
    if "--compare-etf-allocation" in rest:
        # ETF sleeve before/after: forced equal-weight vs the current config allocation.
        from backtesting.reports import format_etf_sleeve_diagnostics
        from tuning.constants import _ETF_ENABLED_SLOT, _current_params

        _eq = _current_params().copy()
        _eq[_ETF_ENABLED_SLOT] = 0.0
        _cfg = _current_params().copy()  # reflects config etf_allocation.enabled
        _r_eq, _r_cfg = _etf_sleeve_reports(n_days, mode, _eq, _cfg)
        print(
            format_etf_sleeve_diagnostics(
                _r_eq.validation_result or _r_eq.train_result, label="BEFORE: equal-weight"
            )
        )
        print(
            format_etf_sleeve_diagnostics(
                _r_cfg.validation_result or _r_cfg.train_result,
                label="AFTER: current config",
                current_weights=(_r_eq.train_result.etf_final_weights or {}),
            )
        )
        return
    cmd_backtest(
        n_days=n_days,
        mode=mode,
        compare="--compare" in rest,
        archetype_compare="--archetype-compare" in rest,
        scope=_flag_value(rest, "--scope") or "overall_strategy",
        regime_scope=_flag_value(rest, "--regime-scope") or "all",
    )


def _etf_sleeve_reports(n_days: int, mode: str | None, *param_sets):
    """One etf_allocation-scope backtest report per param vector, on a shared 70/30 split."""
    from backtesting.data_loader import load_and_precompute
    from backtesting.simulator import run_backtest_report, split_price_window

    _pc = load_and_precompute(n_days, mode=mode, require_vix=True)
    _tr, _vl = split_price_window(_pc.prices.shape[0], 0.70)
    return [run_backtest_report(_pc, p, _tr, _vl, scope="etf_allocation") for p in param_sets]


def _reject_tune_write(rest: list[str]) -> None:
    if set(rest) & {"--apply", "--force-apply"}:
        sys.exit("Tuning is research only. Production requires separate promotion evidence.")


def _cmd_tune(rest: list[str]) -> None:
    _reject_tune_write(rest)
    from cli.commands import cmd_tune

    if not rest or not rest[0].isdigit():
        print(
            "Usage: tune DAYS [--objective sharpe|calmar|info_ratio] [--scope ...] [--preset ...] [--regime-scope all|bullish|neutral|defensive]"
        )
        sys.exit(1)
    cmd_tune(
        n_days=int(rest[0]),
        objective=_flag_value(rest, "--objective") or "sharpe",
        mode=_flag_value(rest, "--mode"),
        scope=_flag_value(rest, "--scope") or "overall_strategy",
        preset=_flag_value(rest, "--preset"),
        regime_scope=_flag_value(rest, "--regime-scope") or "all",
    )


def _cmd_auto_tune(rest: list[str]) -> None:
    _reject_tune_write(rest)
    from cli.commands import cmd_auto_tune

    if "--research-only" in rest:
        from util import BACKTEST_PARAMS

        if (
            "--llm-review" in rest
            or BACKTEST_PARAMS.get("auto_apply_if_valid")
            or BACKTEST_PARAMS.get("llm_review_enabled")
        ):
            sys.exit("Research launcher requires auto-apply and LLM review to be disabled.")
    cmd_auto_tune(
        n_days=int(rest[0]) if rest and rest[0].isdigit() else 90,
        mode=_flag_value(rest, "--mode"),
        apply=False,
        force_apply=False,
        llm_review="--llm-review" in rest,
        scope=_flag_value(rest, "--scope") or "overall_strategy",
        preset=_flag_value(rest, "--preset"),
        regime_scope=_flag_value(rest, "--regime-scope") or "all",
        random_topk=int(_flag_value(rest, "--random-topk") or 0),
        lead_vector_paths=[p for p in (_flag_value(rest, "--leads") or "").split(",") if p] or None,
    )


def _cmd_tune_etf_allocation(rest: list[str]) -> None:
    _reject_tune_write(rest)
    n_days = int(_flag_value(rest, "--days") or 1250)
    _mode = _flag_value(rest, "--mode") or "regime"
    if _flag_value(rest, "--universe") == "curated_exploration":
        print(
            "curated_exploration is Milestone B — not yet available. "
            "Use --universe configured_only."
        )
        return
    # --seed changes the random candidate pool. The winner of a 29-candidate tournament
    # is a maximum over noisy draws, so re-running with a different seed is the cheapest
    # test of whether a winning allocation is structural or one seed's luck.
    from tuning.etf_tune import run_etf_allocation_tune

    run_etf_allocation_tune(
        n_days=n_days,
        preset="etf_defensive_only" if _mode == "defensive" else "etf_allocation",
        random_topk=int(_flag_value(rest, "--random-topk") or 10),
        seed=int(_flag_value(rest, "--seed") or 42),
    )


def _cmd_report_etf_allocation(rest: list[str]) -> None:
    n_days = int(_flag_value(rest, "--days") or 1250)
    from backtesting.reports import format_etf_sleeve_diagnostics
    from tuning.constants import _current_params

    (_rep,) = _etf_sleeve_reports(n_days, None, _current_params())
    print(
        format_etf_sleeve_diagnostics(
            _rep.validation_result or _rep.train_result, label=f"current config ({n_days}d)"
        )
    )


def _cmd_stability_scan(rest: list[str]) -> None:
    from cli.commands import cmd_stability_scan

    cmd_stability_scan(
        mode=_flag_value(rest, "--mode"), output_dir=_flag_value(rest, "--output-dir")
    )


def _cmd_interaction_screen(rest: list[str]) -> None:
    from cli.commands import cmd_interaction_screen

    cmd_interaction_screen(
        profile=_flag_value(rest, "--profile") or "standard",
        n_days=int(_flag_value(rest, "--days") or 730),
        mode=_flag_value(rest, "--mode"),
        output_dir=_flag_value(rest, "--output-dir"),
        regime_scope=_flag_value(rest, "--regime-scope") or "all",
    )


def _cmd_auto_tune_all(rest: list[str]) -> None:
    _reject_tune_write(rest)
    from cli.commands import cmd_auto_tune_all

    _cl = _flag_value(rest, "--clusters")
    _ms = _flag_value(rest, "--max-seconds")
    cmd_auto_tune_all(
        profile=_flag_value(rest, "--profile") or "standard",
        n_days=int(_flag_value(rest, "--days") or 1300),
        mode=_flag_value(rest, "--mode"),
        clusters=[c.strip() for c in _cl.split(",") if c.strip()] if _cl else None,
        regime_scope=_flag_value(rest, "--regime-scope") or "all",
        checkpoint=_flag_value(rest, "--checkpoint"),
        resume="--resume" in rest,
        max_seconds=float(_ms) if _ms else None,
    )


def _cmd_report(rest: list[str]) -> None:
    from cli.commands import cmd_report

    cmd_report(output_dir=_flag_value(rest, "--output-dir") or "reports")


def _cmd_sentiment_shadow(rest: list[str]) -> None:
    import argparse

    argparse.ArgumentParser(
        prog="daily-investor sentiment-shadow",
        description="Offline 7/30/90-day frozen sentiment pairs from local reports and adjusted FMP cache only.",
    ).parse_args(rest)
    from reporting.sentiment_shadow import report

    print(report())


def _cmd_update_outcomes(rest: list[str]) -> None:
    from cli.commands import cmd_update_outcomes

    cmd_update_outcomes()


def _cmd_experiment(rest: list[str]) -> None:
    from cli.commands import cmd_experiment

    cmd_experiment(
        days=_flag_value(rest, "--days") or "90,180,365",
        scope=_flag_value(rest, "--scope") or "active_sleeve_compounding",
        variants=_flag_value(rest, "--variants"),
        mode=_flag_value(rest, "--mode"),
    )


def _cmd_snapshots(rest: list[str]) -> None:
    from cli.commands import cmd_snapshots

    sub = rest[0] if rest else ""
    sub_rest = rest[1:]
    if sub == "rescore":
        cmd_snapshots(
            action="rescore",
            input_dir=_flag_value(sub_rest, "--input"),
            output_dir=_flag_value(sub_rest, "--output"),
            dry_run="--dry-run" in sub_rest,
            in_place_with_backup="--in-place-with-backup" in sub_rest,
            overwrite_existing="--overwrite-existing" in sub_rest,
        )
    else:
        print(
            "Usage: snapshots rescore "
            "[--dry-run] [--input PATH] [--output PATH] [--in-place-with-backup] [--overwrite-existing]"
        )
        sys.exit(2)


def _cmd_fmp(rest: list[str]) -> None:
    from cli.commands import cmd_fmp

    sub = rest[0] if rest else "status"
    sub_rest = rest[1:]
    if sub == "catch-up":
        if sub_rest not in ([], ["--dry-run"]):
            raise SystemExit("Usage: fmp catch-up [--dry-run]")
        cmd_fmp(action=sub, dry_run=bool(sub_rest))
    elif sub in ("status", "validate-cache"):
        cmd_fmp(action=sub)
    elif sub == "backfill-prices":
        cmd_fmp(
            action="backfill-prices",
            symbols_source=_flag_value(sub_rest, "--symbols") or "current",
            start=_flag_value(sub_rest, "--start") or "2015-01-01",
            end=_flag_value(sub_rest, "--end") or "2030-01-01",
            max_symbols=_int_flag(sub_rest, "--max-symbols"),
            force="--force" in sub_rest,
        )
    elif sub == "backfill-statements":
        kinds_s = _flag_value(sub_rest, "--kinds")
        cmd_fmp(
            action="backfill-statements",
            symbols_source=_flag_value(sub_rest, "--symbols") or "current",
            kinds=[k.strip() for k in kinds_s.split(",") if k.strip()] if kinds_s else None,
            max_symbols=_int_flag(sub_rest, "--max-symbols"),
            limit=_int_flag(sub_rest, "--limit") or 44,
            force="--force" in sub_rest,
        )
    elif sub == "backfill-delisted":
        cmd_fmp(action="backfill-delisted", max_pages=_int_flag(sub_rest, "--max-pages") or 50)
    elif sub == "build-dead-universe":
        cmd_fmp(
            action="build-dead-universe",
            start=_flag_value(sub_rest, "--start") or "2015-01-01",
            end=_flag_value(sub_rest, "--end") or "2030-01-01",
            min_adv=float(_flag_value(sub_rest, "--min-adv") or 500_000.0),
            max_symbols=_int_flag(sub_rest, "--max-symbols"),
            allow_fetch_prices="--fetch-prices" in sub_rest,
        )
    else:
        print(
            "Usage: fmp status | catch-up | validate-cache | backfill-prices | backfill-statements | "
            "backfill-delisted | build-dead-universe"
        )
        sys.exit(2)


def _cmd_factor_map(rest: list[str]) -> None:
    from cli.commands import cmd_factor_map

    clusters_str = _flag_value(rest, "--clusters")
    cmd_factor_map(
        method=_flag_value(rest, "--method") or "pca",
        color_by=_flag_value(rest, "--color"),
        kmeans_clusters=int(clusters_str) if clusters_str and clusters_str.isdigit() else None,
        output=_flag_value(rest, "--output"),
        owned_only="--owned-only" in rest,
        show="--show" in rest,
    )


def _cmd_backfill_manual(rest: list[str]) -> None:
    from cli.backfill_manual import cmd_backfill_manual

    cmd_backfill_manual(rest)


# Command name → handler.
_COMMANDS: dict[str, Callable[[list[str]], None]] = {
    "list-presets": _cmd_list_presets,
    "data-status": _cmd_data_status,
    "cache-status": _cmd_data_status,
    "fetch-data": _cmd_fetch_data,
    "run": _cmd_run,
    "backtest": _cmd_backtest,
    "tune": _cmd_tune,
    "auto-tune": _cmd_auto_tune,
    "tune-etf-allocation": _cmd_tune_etf_allocation,
    "report-etf-allocation": _cmd_report_etf_allocation,
    "stability-scan": _cmd_stability_scan,
    "interaction-screen": _cmd_interaction_screen,
    "auto-tune-all": _cmd_auto_tune_all,
    "report": _cmd_report,
    "sentiment-shadow": _cmd_sentiment_shadow,
    "update-outcomes": _cmd_update_outcomes,
    "experiment": _cmd_experiment,
    "snapshots": _cmd_snapshots,
    "fmp": _cmd_fmp,
    "factor-map": _cmd_factor_map,
    "backfill-manual": _cmd_backfill_manual,
}


def _flag_value(args: list[str], flag: str) -> str | None:
    try:
        i = args.index(flag)
        if i + 1 < len(args):
            return args[i + 1]
    except ValueError:
        pass
    return None


def _int_flag(args: list[str], flag: str) -> int | None:
    value = _flag_value(args, flag)
    if value is None:
        return None
    try:
        return int(value)
    except ValueError:
        print(f"{flag} requires an integer, got {value!r}")
        sys.exit(2)


def _print_help() -> None:
    print("""
daily-investor CLI

COMMANDS
  data-status              Data Freshness inventory (offline)
  fetch-data               Fetch fresh data only — no trades (fundamentals, news, snapshot)
  run                      Live trading run (requires Robinhood credentials)
  backtest DAYS            Run backtest simulation (--archetype-compare for A/B vs uniform)
  tune DAYS                Single-objective parameter tune (prints diff, no write)
  auto-tune [DAYS]         Dual-objective tune with walk-forward validation (default: 90d)
  auto-tune-all            Staged coordinate-ascent over interaction clusters + windowed
                           validation (--profile quick|standard|deep, --clusters a,b; research only)
  interaction-screen       Screen which param clusters synergize/clash when co-tuned
                           (--profile quick|standard|deep; research only)
  list-presets [--brief]   Show tuning presets. Join names with + to combine them.
  stability-scan           Parameter stability scan (research only, no writes)
  report                   Quick 90-day backtest, printed (no files written)
  sentiment-shadow         Frozen sentiment pairs at 7/30/90 days (offline, read-only; no options)
  update-outcomes          Backfill future returns for past decisions (calibration only)
  backfill-manual          Log manual broker trades into the bot's ledgers
                           (dry run by default; --since, --from-csv, --apply,
                           --bootstrap-registry)
  factor-map               3-D PCA/UMAP factor-space scatter of the scored universe
  experiment               Side-by-side backtest of control variants A-G across windows
                           (--days 90,180,365, --variants A_baseline,..., --scope; no writes)
  fmp <SUB>                FMP cache operations (status, backfill, validate)
  snapshots <SUB>          snapshot maintenance (sub: rescore)
  tune-etf-allocation      Gated ETF/core sleeve allocation tournament (--days, --mode regime|defensive,
                           --universe configured_only, --random-topk N; no writes)
  report-etf-allocation    Print ETF/core sleeve diagnostics for the current config (--days)

TUNING CHARTS (interactive terminals; DAILY_INVESTOR_TUI=0 disables)
  auto-tune --research-only refuses apply and LLM review, including config defaults.
  1 Search · 2 Compare · 3 Parameters · 4 Reliability · q return to text
  Tab objective/window · d drawdown · a sleeve · [ ] stability horizon

OPTIONS (run)
  --skip-data              Reuse existing CSV data
  --op-mode safe|automated|no-sentiment

OPTIONS (run / fetch-data)
  ?                        Dashboard views; Esc resumes automatic phase switching.
  DAILY_INVESTOR_REPORT_DIR Local Markdown and JSON reports (default data/run_reports).
  --refresh-only GROUP     Warm prices or fundamentals only; no account writes or scored snapshot.
  --force-refresh          Bypass positive research TTLs; retain budgets and cooldowns.
  FMP_AUTO_REFRESH=0       Disable automatic stale FMP checks (requires FMP_KEY).
  FMP_AUTO_MAX_CALLS       Optional attempt cap including retries (unset: all due checks).
  FMP_AUTO_WORKERS         Concurrent checks (1–8, default 4); shared throttle and quota.
  FMP_AUTO_MAX_SECONDS     Optional time cap (run defaults to 120s; fetch-data has none).
  --skip-fetch-news        Refresh all other data but reuse the latest cached news
                           scrape (skips the slowest stage; any age). NEWS_FORCE_REFETCH=1 overrides
                           the default 8h news-freshness reuse window.
  --skip-account-data      fetch-data only: preserve existing dividends/holdings and
                           skip local Robinhood login; useful for public-data recovery runs.

OPTIONS (tune / auto-tune)
  --apply / --force-apply  Rejected: production requires separate promotion evidence
  --llm-review             Advisory second opinion only; never writes config
  --scope SCOPE            overall_strategy (default) or active_sleeve_compounding
  --regime-scope SCOPE     all (default), bullish, neutral, or defensive (bearish accepted as an alias for defensive)
  --preset NAME[+NAME...]  Restrict tunable params to a preset; compose several with '+'
                           to co-tune their union (e.g. active_exits+active_exit_floors)
  --random-topk N          auto-tune only: add the top-N robust-random-search candidates
                           to the selection tournament (default 0 = off)
  --leads a.npy,b.npy      auto-tune only: add saved lead param vectors to the tournament

OPTIONS (auto-tune-all / interaction-screen)
  --profile P              quick | standard | deep  (default: standard)
  --days N                 history (auto-tune-all: 1300, interaction-screen: 730)
  --clusters a,b,c         auto-tune-all only: which interaction clusters to co-tune
  --checkpoint NAME        auto-tune-all only: persist resumable state to
                           data/tune_checkpoints/NAME.json (per stage AND per DE
                           generation). Strongly recommended for non-quick profiles.
  --resume                 auto-tune-all only: continue a --checkpoint run, skipping
                           completed stages. Refuses loudly if the code revision or
                           run configuration changed since the checkpoint was written.
  --max-seconds N          auto-tune-all only: wall-clock budget per stage; DE stops
                           cleanly with best-so-far instead of needing a kill

OPTIONS (fmp)
  fmp status
  fmp catch-up [--dry-run]   Check all due FMP inputs for the last scored universe.
  fmp validate-cache
  fmp backfill-prices --symbols current|AAPL,MSFT|path.csv [--start YYYY-MM-DD] [--end YYYY-MM-DD]
                      [--max-symbols N] [--force]
  fmp backfill-statements --symbols current|AAPL,MSFT|path.csv [--kinds income-statement,...]
                          [--limit N] [--max-symbols N] [--force]
  fmp backfill-delisted [--max-pages N]
  fmp build-dead-universe [--start YYYY-MM-DD] [--end YYYY-MM-DD] [--min-adv N]
                          [--fetch-prices] [--max-symbols N]

OPTIONS (any command)
  --config PATH            Use a different YAML config (default: cfg/config.yaml).
                           Useful for cfg/config_<name>.yaml A/B comparisons.

OPTIONS (tune only)
  --objective sharpe|calmar|info_ratio  Optimization target (default: sharpe). info_ratio = excess-vs-SPY
                             / tracking-error (active scope). NOTE: `auto-tune` is dual-objective
                             (averages sharpe+calmar) and ignores --objective.

OPTIONS (all)
  --mode MODE                Backtest universe selection mode. One of:
                               liquid_universe_full          (default; full liquid universe)
                               walk_forward_price_only_test  (low lookahead; price/momentum only)
                               current_universe_stress_test  (high lookahead; current-score ranking)
  --output-dir PATH          Report output directory
""")


if __name__ == "__main__":
    main()
