"""Register an already training-only full-universe snapshot, never a live data folder."""

import argparse
import json
from pathlib import Path
from research.evolution import worker
from research.evolution.service import home
from research.evolution.planning import slug
from tuning.genetic import snapshot


def register(source, name):
    info = worker.describe(source)
    if info["dataset"] == worker.PREFIX:
        raise ValueError(
            "The V4 training panel has no price levels for the exit rules (D31). "
            "Build a panel with this version and register that."
        )
    panel = snapshot.load(source, info["dataset"])
    dest = home() / "datasets" / slug(name)
    snapshot.save(panel, dest)
    return worker.describe(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--name", required=True)
    args = p.parse_args()
    print(json.dumps(register(args.source, args.name)))
