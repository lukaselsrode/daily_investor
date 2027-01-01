"""Register a training-only panel for the evolution workbench, or rebuild an outdated one.

  evolution_dataset.py /path/to/panel --name corrected     register a panel of this version
  evolution_dataset.py --rebuild corrected --name rebuilt  new panel from the local price and
                                                           statement cache, over the same dates

A rebuild reads only the dates of the old panel, which may be a registered name or a folder, and
never changes it. Needs the cache that `make tune` uses. Loads through the last cached session,
because the price levels of some names need later ex-dates, and saves only the old panel's dates.
"""

import argparse
import json
from pathlib import Path

from research.evolution import worker
from research.evolution.planning import slug
from research.evolution.service import home
from tuning.genetic import snapshot


def _destination(name):
    dest = home() / "datasets" / slug(name)
    if name == "max" or dest.exists():
        raise ValueError(f"Choose a new name: {name} is taken")
    return dest


def register(source, name):
    dest = _destination(name)
    info = worker.describe(source)
    snapshot.save(snapshot.load(source, info["dataset"]), dest)
    return worker.describe(dest)


def rebuild(source, name):
    from backtesting.data_loader import load_and_precompute
    from backtesting.regime_scope import slice_precomp
    from backtesting.survivorship import _load_series

    dest = _destination(name)
    registered = home() / "datasets" / source
    folder = registered if registered.is_dir() else Path(source).expanduser()
    dates = json.loads((folder / "panel.json").read_bytes())["fields"]["dates"]["data"]
    first, last = dates[0], dates[-1]
    if last > worker.LAST:
        raise ValueError("Training panels end by " + worker.LAST)
    prices = _load_series("SPY")
    sessions = [] if prices is None else [str(d)[:10] for d in prices.index]
    if first not in sessions or last not in sessions:
        raise ValueError(f"The price cache has no SPY session on {first} or {last}")
    panel = load_and_precompute(len(sessions) - sessions.index(first), strict_tuning=True)
    panel = slice_precomp(panel, slice(0, panel.dates.index(last) + 1))
    snapshot.save(panel, dest)
    return worker.describe(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("source", type=Path, nargs="?", help="folder of a panel of this version")
    which.add_argument("--rebuild", metavar="PANEL", help="outdated panel: name or folder")
    p.add_argument("--name", required=True, help="new dataset name")
    args = p.parse_args()
    run = rebuild if args.rebuild else register
    try:
        print(json.dumps(run(args.rebuild or args.source, args.name)))
    except (ValueError, OSError) as exc:
        p.error(str(exc))
