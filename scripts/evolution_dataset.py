"""Register a training-only panel for the evolution workbench, or rebuild an outdated one.

  evolution_dataset.py /path/to/panel --name corrected     register a panel of this version
  evolution_dataset.py --rebuild corrected                 new panel from the local price and
                                                           statement cache, over the same dates

A rebuild reads only the dates of the old panel, which may be a registered name or a folder, and
never changes it. Needs the cache that `make tune` uses. Loads through the last cached session,
because the price levels of some names need later ex-dates, and saves only the old panel's dates.
Without --name a rebuilt panel gets the first free name of rebuilt, rebuilt-2, rebuilt-3, ...

A panel gets its name when it is complete. A killed run can leave a folder .partial-* in the data
directory (DI_EVOLUTION_HOME); delete it when no run is active.
"""

import argparse
import itertools
import json
import tempfile
from pathlib import Path

from research.evolution import worker
from research.evolution.planning import slug
from research.evolution.service import home
from tuning.genetic import snapshot


def _destination(name):
    dest = home() / "datasets" / slug(name)
    if name != "max" and dest.is_dir() and not (dest / "panel.json").exists():
        raise ValueError(
            f"{dest} is an unfinished save. Choose a new name, or delete that folder if no other "
            "run is writing it"
        )
    if name == "max" or dest.exists():
        raise ValueError(f"Choose a new name: {name} is taken")
    return dest


def _free_name():
    names = itertools.chain(["rebuilt"], (f"rebuilt-{n}" for n in itertools.count(2)))
    return next(n for n in names if not (home() / "datasets" / n).exists())


def _save(panel, dest):
    """The name appears with the complete panel, so a broken save never blocks it."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".partial-", dir=home()) as partial:
        snapshot.save(panel, Path(partial) / dest.name)
        (Path(partial) / dest.name).rename(dest)
    return worker.describe(dest)


def register(source, name):
    dest = _destination(name)
    info = worker.describe(source)
    return _save(snapshot.load(source, info["dataset"]), dest)


def rebuild(source, name=None):
    from backtesting.data_loader import load_and_precompute
    from backtesting.regime_scope import slice_precomp
    from backtesting.survivorship import _load_series

    dest = _destination(name or _free_name())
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
    return _save(panel, dest)


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("source", type=Path, nargs="?", help="folder of a panel of this version")
    which.add_argument("--rebuild", metavar="PANEL", help="outdated panel: name or folder")
    p.add_argument("--name", help="new dataset name; needed to register a panel")
    args = p.parse_args(argv)
    if not (args.rebuild or args.name):
        p.error("--name is needed to register a panel")
    run = rebuild if args.rebuild else register
    try:
        print(json.dumps(run(args.rebuild or args.source, args.name)))
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
