"""
cli/backfill_manual.py — `backfill-manual`: reconcile manual broker fills.

Manual actions taken in the Robinhood app (or executed on another platform) are
invisible to the bot's ledgers until they are backfilled: buy/sell cooldowns
miss the trade, the wash-sale window cannot account for the sale, and sleeve
accounting drifts from the real account. This command pulls fills — broker
order history by default, or a cross-broker CSV via --from-csv — classifies
them against the bot's ledgers, and (only with --apply) writes the backfill.

The command lives in its own module rather than cli/commands.py so it stays an
isolated unit: cli/main.py dispatches here lazily, and the engine pieces are
imported at call time —
  * `portfolio.manual_actions`  (scan/backfill core)
  * `execution.manual_imports`  (cross-broker CSV adapter)
both built in parallel lanes, so this module must not import them at load time.
"""

from __future__ import annotations

import argparse
import logging
import shlex
import sys
from datetime import date, datetime, timedelta, timezone
from typing import Any

logger = logging.getLogger(__name__)

# Default --since window. Old enough to cover a quarter of statements without
# rescanning years of bot history on every run.
DEFAULT_SINCE_DAYS = 90

_TABLE_COLUMNS = (
    "date",
    "symbol",
    "side",
    "qty",
    "price",
    "amount",
    "classification",
    "match_reason",
)


def cmd_backfill_manual(rest: list[str]) -> None:
    """Scan broker/CSV fills, print the classification table, backfill on --apply."""
    args = _parse_args(rest)
    try:
        _reconcile(args)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Manual trade reconciliation stopped: {exc}", file=sys.stderr)
        raise SystemExit(1) from None


def _reconcile(args: argparse.Namespace) -> None:
    if args.bootstrap_registry:
        # Registry-only maintenance write; runs before the scan on every path
        # (broker or CSV, dry-run or --apply).
        from portfolio.manual_actions import bootstrap_bot_registry_from_run_reports

        n_registered = bootstrap_bot_registry_from_run_reports()
        print(f"{n_registered} archived bot order ids persisted")

    holdings: dict | None = None
    if args.from_csv:
        # The 90-day default is a broker-history window, NOT a CSV filter:
        # an exported file without --since is imported whole.
        since = args.since
        fills = _csv_fills(args.from_csv, broker=args.broker)
    else:
        since = (
            args.since
            or (datetime.now(timezone.utc).date() - timedelta(days=DEFAULT_SINCE_DAYS)).isoformat()
        )
        # Holdings are fetched for the dry-run too, so the previewed was_loss
        # estimates match what --apply would write.
        fills, holdings = _robinhood_fills(since)

    if not fills:
        print(f"No fills found{f' since {since}' if since else ''} — nothing to reconcile.")
        return

    from portfolio.manual_actions import backfill_manual_actions, scan_manual_actions

    scan_df = scan_manual_actions(fills, since=since)
    n_excluded = int(getattr(scan_df, "attrs", {}).get("n_dropped_since", 0))
    if n_excluded:
        print(f"NOTE: {n_excluded} fill(s) before {since} excluded by --since.")
    if len(scan_df) == 0:
        print(f"No fills found{f' since {since}' if since else ''} — nothing to reconcile.")
        return
    if args.include_probable:
        scan_df = _reclassify_probable(scan_df)
    _print_scan(scan_df)

    result = backfill_manual_actions(scan_df, apply=args.apply, holdings=holdings)
    if result.get("errors"):
        print("\nBackfill incomplete. Check the errors below before retrying.")
    elif args.apply:
        print(
            "\nBackfill written — per-store counts:"
            if result.get("n_manual", 1)
            else "\nNothing new to write."
        )
    else:
        print("\nDry run — NOTHING was written. Planned writes per store:")
    field = "written" if args.apply else "planned"
    for store, counts in result["stores"].items():
        print(f"  {store.replace('_', ' ').capitalize()}: {counts[field]}")
    n_already = len(result.get("skipped_already_processed", []))
    if n_already:
        print(f"  Skipped: {n_already} fill(s) already processed (done in the ledger)")
    for skip in result.get("skips", []):
        print(f"  Skipped: {skip}")
    for note in result.get("notes", []):
        print(f"  Note: {note}")
    for warning in result.get("approximations", []):
        print(f"  Estimate: {warning}")
    if result.get("errors"):
        for error in result["errors"]:
            print(f"  Error: {error}")
        raise SystemExit(1)
    if not args.apply and result.get("n_manual", 1):
        print(f"\nTo write these, rerun:\n  daily-investor {_rerun_command(args, since)}")


def _rerun_command(args: argparse.Namespace, since: str | None) -> str:
    """The exact invocation that writes what this dry run previewed."""
    parts = ["backfill-manual"]
    if since:
        parts += ["--since", since]
    if args.from_csv:
        parts += ["--from-csv", args.from_csv]
    if args.broker:
        parts += ["--broker", args.broker]
    if args.include_probable:
        parts.append("--include-probable")
    parts.append("--apply")
    return shlex.join(parts)


def _reclassify_probable(scan_df: Any) -> Any:
    """--include-probable: treat probable_bot fills as manual for this run.

    Safe because every store write in the engine is idempotent and same-day
    duplicates of bot rows are skipped; the original heuristic reason is kept
    in match_reason for the audit trail.
    """
    mask = scan_df["classification"] == "probable_bot"
    n = int(mask.sum())
    if n:
        scan_df = scan_df.copy()
        scan_df.loc[mask, "match_reason"] = "--include-probable override; was: " + scan_df.loc[
            mask, "match_reason"
        ].astype(str)
        scan_df.loc[mask, "classification"] = "manual"
        print(
            f"--include-probable: treating {n} probable_bot fill(s) as manual "
            "(idempotent writes; same-day duplicates are skipped)."
        )
    return scan_df


def _parse_args(rest: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="daily-investor backfill-manual",
        allow_abbrev=False,
        description=(
            "Classify broker fills against the bot's ledgers (bot / backfilled / "
            "manual / probable_bot) and backfill manual trades so cooldowns, the "
            "wash-sale window and sleeve accounting see them. Dry-run by default: "
            "nothing is written without --apply."
        ),
    )
    parser.add_argument(
        "--since",
        metavar="YYYY-MM-DD",
        default=None,
        help=(
            f"only consider fills on/after this date (broker history default: "
            f"{DEFAULT_SINCE_DAYS} days back; --from-csv default: the whole file)"
        ),
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="write the backfill to the ledgers (default: dry-run, print only)",
    )
    parser.add_argument(
        "--include-probable",
        dest="include_probable",
        action="store_true",
        help=(
            "treat probable_bot fills as manual for this run (writes are idempotent; "
            "same-day duplicates of existing bot rows are skipped, never double-written)"
        ),
    )
    parser.add_argument(
        "--from-csv",
        dest="from_csv",
        metavar="PATH",
        default=None,
        help=(
            "import fills from a cross-broker CSV (schema: symbol,side,quantity,"
            "price,executed_at [,amount][,order_id]) instead of Robinhood order history"
        ),
    )
    parser.add_argument(
        "--broker",
        metavar="NAME",
        default=None,
        help="stable source label for CSV order IDs; use the same label every time",
    )
    parser.add_argument(
        "--bootstrap-registry",
        dest="bootstrap_registry",
        action="store_true",
        help=(
            "persist archived bot order ids from run reports into the bot-order "
            "registry before the scan (writes ONLY the registry — it runs even "
            "on a dry run; works with broker history and --from-csv alike)"
        ),
    )
    args = parser.parse_args(rest)
    if args.from_csv is not None and not args.from_csv.strip():
        parser.error("--from-csv needs a file path")
    if args.broker is not None and not args.from_csv:
        parser.error("--broker only applies to --from-csv imports")
    if args.since is not None:
        try:
            if date.fromisoformat(args.since).isoformat() != args.since:
                raise ValueError
        except ValueError:
            parser.error(f"--since must be YYYY-MM-DD, got {args.since!r}")
    return args


def _csv_fills(path: str, *, broker: str | None) -> list[Any]:
    """Delegate CSV parsing/validation to the cross-broker import adapter.

    The adapter (`execution.manual_imports`, separate lane) owns the schema,
    broker labels and validation; its contract is to raise ValueError with
    a per-row error listing and never return partial results.
    """
    try:
        from execution.manual_imports import load_fills_from_csv
    except ImportError:
        print("cross-broker import adapter not available — see README")
        raise SystemExit(2) from None
    try:
        return list(load_fills_from_csv(path, broker=broker))
    except FileNotFoundError:
        print(f"--from-csv: file not found: {path}")
        raise SystemExit(2) from None
    except ValueError as exc:
        print(f"--from-csv: invalid rows in {path} — nothing processed:\n{exc}")
        raise SystemExit(2) from None


def _robinhood_fills(since: str) -> tuple[list[Any], dict | None]:
    """Login and read order history the same way other account commands do."""
    from cli.commands import _login_with_timeout
    from main import _broker, login

    try:
        _login_with_timeout(login)
    except Exception as exc:
        print(f"Robinhood login failed: {exc}")
        print(
            "backfill-manual needs an authenticated session to read order history; "
            "use --from-csv for fills exported from another platform."
        )
        raise SystemExit(1) from None
    fills = list(_broker.get_order_history(since=since))
    # Holdings refine the was_loss estimate — fetched for dry-run AND apply so
    # the preview matches what apply writes; never fatal.
    holdings: dict | None = None
    try:
        holdings = _broker.get_holdings() or None
    except Exception as exc:
        logger.warning("Holdings fetch failed (backfilling without them): %s", exc)
    return fills, holdings


def _print_scan(scan_df: Any) -> None:
    rows = [_table_row(rec) for rec in scan_df.to_dict("records")]
    widths = [
        max(len(head), *(len(row[i]) for row in rows)) for i, head in enumerate(_TABLE_COLUMNS)
    ]

    def _line(cells: tuple[str, ...]) -> str:
        return "  ".join(cell.ljust(width) for cell, width in zip(cells, widths)).rstrip()

    print(_line(_TABLE_COLUMNS))
    print(_line(tuple("-" * width for width in widths)))
    for row in rows:
        print(_line(row))
    counts = scan_df["classification"].astype(str).value_counts().to_dict()
    known = ("manual", "backfilled", "probable_bot", "conflict", "bot")
    ordered = [k for k in known if k in counts]
    ordered += [k for k in counts if k not in ordered]
    print(f"\n{len(rows)} fills · " + " · ".join(f"{k}: {counts[k]}" for k in ordered))


def _table_row(rec: dict) -> tuple[str, ...]:
    return (
        str(rec.get("executed_at", ""))[:10],
        str(rec.get("symbol", "")),
        str(rec.get("side", "")),
        _num(rec.get("quantity"), "{:.6g}"),
        _num(rec.get("price"), "{:,.2f}"),
        _num(rec.get("amount"), "{:,.2f}"),
        str(rec.get("classification", "")),
        str(rec.get("match_reason", "")),
    )


def _num(value: Any, fmt: str) -> str:
    try:
        return fmt.format(float(value))
    except (TypeError, ValueError):
        return "" if value is None else str(value)


if __name__ == "__main__":  # pragma: no cover — `python -m cli.backfill_manual`
    cmd_backfill_manual(sys.argv[1:])
