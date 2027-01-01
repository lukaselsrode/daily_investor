"""Evidence exports and separately budgeted training-only factorial experiments."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml

from core.paths import CONFIG_FILE, atomic_write_text
from tuning.genetic.run import key

from . import archive, worker
from .planning import generate
from .seed_domain import Space, retired


def compare(root, uid=None, ids=()):
    if isinstance(ids, str):
        ids = ids.split(",")
    names = list(dict.fromkeys(([uid] if uid else []) + list(ids)))
    if not names:
        raise ValueError("Select an archived individual")
    base = Space({}).effective({}, original=True)[0] | retired()
    rows = [archive.inspect(root, i) for i in names]
    for r in rows:
        r["versusIncumbent"] = {
            k: [base.get(k), v] for k, v in r["genes"].items() if k not in base or base[k] != v
        }
    same = len({r["context"] for r in rows}) == 1 and bool(rows[0]["context"])
    return dict(
        items=rows,
        incumbent=base,
        comparable=same,
        notice="Training records only. bp is relative to each original reference."
        if same
        else "Different or unknown contexts. Compare settings, not performance.",
    )


def _folder(root, kind):
    folder = root / kind / generate()
    if folder.resolve().is_relative_to(Path(CONFIG_FILE).resolve().parent):
        raise ValueError("Not a research location")
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    return folder


def export(root, uid):
    report = compare(root, uid)
    row = report["items"][0]
    full, sparse, _ = Space({}).effective(row["genes"], original=True)
    config = yaml.safe_load(Path(CONFIG_FILE).read_bytes())
    delta = {}
    for name, value in full.items():
        if value is not None:
            group, field = name.split(".", 1)
            config[group][field] = value
            if name in sparse:
                delta.setdefault(group, {})[field] = value
    config["auto_approve"] = False
    config.setdefault("ui", {})["allow_config_writes"] = False
    dest = _folder(root, "exports")
    for filename, obj in [("research", config), ("diff", delta)]:
        (dest / (filename + ".yaml")).write_text(
            "# Retrospective research only; never install automatically.\n"
            + yaml.safe_dump(obj, sort_keys=False)
        )
    for name, obj in [
        ("genome", {"genes": full}),
        ("comparison", report),
        ("family", archive.lineage(root, row["uid"])),
    ]:
        (dest / (name + ".json")).write_text(key(obj))
    lines = [
        f"# Research only: {row['uid']}",
        report["notice"],
        "Projected onto current baseline; unrecorded historical fields are not reconstructed.",
        f"Context: {row['context']}. Validation: {row.get('validation')}",
        f'Recreate a founder: make auto-tune ARGS="plan --from-archive {row["uid"]}"',
        "",
        "## Current incumbent → recorded strategy",
    ]
    lines.extend(f"- {k}: {a} → {b}" for k, (a, b) in row["versusIncumbent"].items())
    (dest / "README.md").write_text("\n".join(lines) + "\n")
    return dict(
        path=str(dest / "research.yaml"), folder=str(dest), uid=row["uid"], notice=report["notice"]
    )


def interactions(root, uid, budget=0):
    from .interactions import analyze
    from .service import _manifest, _path

    row = archive.inspect(root, uid)
    if type(budget) is not int or not 0 <= budget <= 1024:
        raise ValueError("Expected separate simulator budget 0–1024")
    manifest = root / "campaigns" / row["campaign"] / "manifest.json"
    if manifest.exists():
        m = _manifest(_path(root, row["campaign"]))
        panel = m["context"]["panel"]
        worker.describe(Path(panel["path"]), panel["start"], panel["end"])  # still usable?
        cap = m["options"]["interaction_budget"]
        if cap and budget > cap:
            raise ValueError(f"Campaign interaction cap: {cap}")
    else:
        from .workspace import resolve

        panel = worker.describe(root / "datasets" / resolve(root, "max"))
    space = Space({})
    baseline = space.effective({}, original=True)[0]
    genes = space.effective(row["genes"], original=True)[0]
    ctx = dict(
        panel=panel,
        environment=worker.environment(),
        baseline=baseline,
        kind="retrospective",
        source=row["uid"],
        budget=budget,
    )
    if not budget:
        return dict(context=ctx, plan=analyze(genes, baseline, None, 0))
    dest = _folder(root, "interactions")
    (dest / "plan.json").write_text(key(ctx))
    done = {}
    with ProcessPoolExecutor(
        1, mp_context=mp.get_context("spawn"), initializer=worker.initialize, initargs=(ctx,)
    ) as pool:

        def measure(g):
            _, candidate, gid = space.effective(g, original=True)
            if gid not in done:
                if len(done) >= budget:
                    raise ValueError("Interaction budget exhausted")
                if candidate and not done:
                    raise ValueError("Measure reference first")
                anchor = next(iter(done.values())) if done else {}
                task = dict(candidate=candidate, anchor=anchor.get("turnover"), details=True)
                (dest / (gid + ".task.json")).write_text(key(task))
                result = pool.submit(worker.evaluate, task).result()
                result["bp"] = 10000 * (
                    result["portfolio"] - anchor.get("portfolio", result["portfolio"])
                )
                atomic_write_text(dest / (gid + ".json"), key(result))
                done[gid] = result
            return done[gid]

        report = analyze(genes, baseline, measure, budget)
    payload = dict(context=ctx, actual=len(done), report=report, path=str(dest / "analysis.json"))
    atomic_write_text(dest / "analysis.json", key(payload))
    return payload
