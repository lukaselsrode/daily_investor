"""Register an already training-only full-universe snapshot, never a live data folder."""

import argparse
import json
from pathlib import Path
import numpy as np
from backtesting.types import PrecomputedData
from research.evolution import worker
from research.evolution.service import home
from research.evolution.planning import slug
from tuning import checkpoint
from tuning.genetic import snapshot


def register(source, name):
    info = worker.describe(source)
    if info["dataset"] == worker.PREFIX:
        fields = json.loads((source / "panel.json").read_bytes())["fields"]
        if set(fields) != set(PrecomputedData._fields) - {"real_print_mask_daily"}:
            raise ValueError("Unexpected V4 snapshot layout")
        values = {
            k: np.load(source / (k + ".npy"), mmap_mode="r", allow_pickle=False)
            if v["kind"] == "array"
            else np.array(v["data"], dtype=object)
            if v["kind"] == "object"
            else tuple(v["data"])
            if v["kind"] == "tuple"
            else v["data"]
            for k, v in fields.items()
        }
        if checkpoint._digest(values) != worker.PREFIX:
            raise ValueError("Corrupt historical training panel")
        panel = PrecomputedData(**values)
    else:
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
