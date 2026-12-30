"""Small Make diagnostics. Keep provider imports lazy for offline commands."""

import argparse
from math import isfinite
from textwrap import fill


def regime():
    from strategy.regimes import RegimeDetector

    state = RegimeDetector().detect()
    print(f"Market conditions: {state.regime.title()} (model confidence: {state.confidence:.0%})")
    vix = state.vix
    change = state.spy_vs_200dma_pct
    print(
        "Volatility index (VIX):",
        f"{vix:.2f}" if vix is not None and isfinite(vix) else "unavailable",
    )
    print(
        "SPY vs. 200-day average:",
        f"{change:+.2%}" if change is not None and isfinite(change) else "unavailable",
    )
    for note in state.notes:
        print(fill(str(note), width=78, initial_indent="- ", subsequent_indent="  "))


def snapshot_info():
    from strategy.snapshots import list_snapshots

    snapshots = list_snapshots()
    if not snapshots:
        print("No valid snapshots yet. Use make snapshot-backfill if you have scored CSVs.")
        return
    dates = {day for day, _ in snapshots}
    print(f"Saved snapshots: {len(snapshots):,}    Distinct dates: {len(dates):,}")
    print(f"Earliest: {min(dates):%b %d, %Y}    Latest: {max(dates):%b %d, %Y}")


def snapshot_backfill():
    from strategy.snapshots import backfill_from_csvs

    print("Building missing snapshots from local scored CSVs.")
    print(
        f"New snapshots written: {backfill_from_csvs():,}. Run make snapshot-info to check dates."
    )


def print_ic(summary):
    print("Factor ranks vs. later returns  ·  Local snapshots")
    if summary.empty:
        print("Not enough paired dates. Check snapshot coverage with make snapshot-info.")
        return
    print("IC (information coefficient) compares factor ranks with return ranks.")
    print("Positive IC means higher-ranked stocks tended to earn higher returns.")
    print("Positive = share of periods above zero. ICIR = mean IC / standard deviation.")
    print("Periods can overlap. The sum of correlations is not an investment return.\n")
    print(
        f"{'Factor':<12} {'Days':>5} {'Mean IC':>9} {'Positive %':>10} {'Periods':>8} "
        f"{'ICIR':>8} {'t-stat':>8} {'Sum IC':>9}"
    )
    for row in summary.sort_values(["factor", "horizon_days"]).itertuples():
        name = (
            "Composite"
            if row.factor == "value_metric"
            else row.factor.removesuffix("_score").title()
        )
        print(
            f"{name:<12} {row.horizon_days:>5} {row.mean_ic:>+9.4f} {row.hit_rate:>10.1%} "
            f"{row.n_periods:>8,} {row.icir:>8.3f} {row.t_stat:>8.3f} {row.cumulative_ic:>9.3f}"
        )


def ic():
    from research.ic_engine import FactorResearchEngine

    print("Comparing factor scores across saved snapshots...", flush=True)
    engine = FactorResearchEngine()
    print_ic(engine.compute_ic_summary(engine.compute_multi_horizon_ic()))


if __name__ == "__main__":
    commands = {
        "regime": regime,
        "snapshot-info": snapshot_info,
        "snapshot-backfill": snapshot_backfill,
        "ic": ic,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=commands)
    commands[parser.parse_args().command]()
