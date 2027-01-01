"""Combine user intent and immutable input identities without calling the simulator."""

from __future__ import annotations

import json
import math
import re
import secrets
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from core.paths import CONFIG_FILE
from research.v4_base import token
from tuning.genetic.run import key

from . import worker
from .choices import DEFAULT_HISTORY
from .choices import PROFILES as PROFILE_CHOICES

PROFILES = tuple(p[0] for p in PROFILE_CHOICES)


def defaults(preset="quick"):
    if preset not in PROFILES:
        raise ValueError("Unknown preset: " + str(preset))
    opt = dict(
        id="",
        description="",
        preset=preset,
        arms=["F"],
        seeds=[42],
        islands=3,
        capacity=8,
        rounds=8,
        batch=12,
        workers=2,
        limit=160,
        seconds=900,
        retries=1,
        cache=True,
        interval=2,
        isolation=0,
        migrants=1,
        selection="crowding",
        roles=[],
        crossover=0.9,
        cross_mode="uniform",
        mutation=1.0,
        weights=[1, 1, 1],
        magnitude=0.1,
        boolean=0.25,
        integer=1,
        immigrants=0.0,
        tournament=2,
        fields={},
        files=[],
        project=False,
        archive=[],
        criteria={},
        assignment="balanced",
        placements={},
        allocation={},
        retention=["survivor", "pareto", "imported", "champion", "distinct"],
        finalists=5,
        start="",
        end="",
        dataset=DEFAULT_HISTORY,
        interaction_budget=0,
    )
    if preset == "balanced":
        opt.update(arms=["D", "F"], seeds=[42, 7, 21, 99], limit=1000, seconds=3600)
    if preset == "experimental":
        opt.update(arms=["G", "H"], limit=260)
    if preset == "continuity":
        opt.update(immigrants=0.1)
    if preset == "manual":
        opt.update(cross_mode="block")
    return opt


def slug(s):
    if not isinstance(s, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", s):
        raise ValueError("Expected a short name using letters, digits, underscores or hyphens")
    return s


def generate():
    return datetime.now(timezone.utc).strftime("evo-%Y%m%d-%H%M%S-") + secrets.token_hex(3)


def options(home, changes):
    from . import archive

    opt = defaults(changes.get("preset", "quick"))
    extra = {"from_campaign", "source", "founders_dir", "from_archive"}
    if bad := changes.keys() - opt.keys() - extra:
        raise ValueError(f"Unsupported settings: {sorted(bad)}")
    opt.update({k: v for k, v in changes.items() if k not in extra})
    if changes.get("founders_dir"):
        opt["files"] = [*opt["files"], changes["founders_dir"]]
    opt["archive"] = [*opt["archive"], *changes.get("from_archive", [])]
    if changes.get("from_campaign"):
        source = changes.get("source", "survivors")
        field = {
            "survivors": "survivor",
            "pareto": "pareto",
            "champions": "champion",
            "distinct": "distinct",
        }.get(source)
        if not field:
            raise ValueError("Choose survivors, pareto, champions or distinct")
        seen = set()
        offset = 0
        filters = {"campaign": changes["from_campaign"], field: True}
        opt["criteria"] = dict(opt["criteria"])
        while page := archive.list_rows(home, filters, limit=500, offset=offset):
            offset += len(page)
            for r in page:
                if r["genome"] in seen:
                    continue
                seen.add(r["genome"])
                if r["uid"] not in opt["archive"]:
                    opt["archive"].append(r["uid"])
                    opt["criteria"][r["uid"]] = source
                if len(opt["archive"]) > opt["capacity"] * opt["islands"]:
                    raise ValueError(
                        "Historical selection exceeds capacity; increase it or select fewer individuals"
                    )
        if not seen:
            raise ValueError("No matching archived individuals")
    elif changes.get("source"):
        raise ValueError("source requires from_campaign")
    if not opt["id"]:
        opt["id"] = generate()
    slug(opt["id"])
    slug(opt["dataset"])
    for k, lo, hi in [
        ("islands", 1, 26),
        ("capacity", 2, 256),
        ("rounds", 1, 500),
        ("batch", 1, 1024),
        ("workers", 1, 8),
        ("limit", 1, 1000000),
        ("seconds", 1, 604800),
        ("retries", 0, 5),
        ("interval", 1, 500),
        ("isolation", 0, 500),
        ("migrants", 0, opt["capacity"]),
        ("integer", 1, 10000),
        ("tournament", 1, 256),
        ("finalists", 1, 1000),
        ("interaction_budget", 0, 1024),
    ]:
        if type(opt[k]) is not int or not lo <= opt[k] <= hi:
            raise ValueError(f"{k} must be an integer in [{lo},{hi}]")
    for k in ("seeds", "arms"):
        a = opt[k]
        if not isinstance(a, list) or not a or len(a) > 256 or len(set(a)) != len(a):
            raise ValueError("Require nonempty unique " + k)
    if any(type(s) is not int for s in opt["seeds"]):
        raise ValueError("Seeds must be integers")
    if opt["arms"] == ["A"] or opt["arms"] == ["B"]:
        if "islands" not in changes:
            opt.update(islands=1, capacity=changes.get("capacity", 24), migrants=0)
    if set(opt["arms"]) - set("ABCDEFGH"):
        raise ValueError("Unknown arm")
    if any(type(opt[k]) is not bool for k in ["cache", "project"]):
        raise ValueError("Require true/false")
    if not isinstance(opt["retention"], list) or set(opt["retention"]) - set(
        "survivor pareto imported champion distinct all favorite incumbent sharpe calmar portfolio extinct founder".split()
    ):
        raise ValueError("Unknown retention rule")
    if not isinstance(opt["weights"], list) or len(opt["weights"]) != 3 or sum(opt["weights"]) <= 0:
        raise ValueError("Three mutation weights required")
    for x in [*opt["weights"], opt["magnitude"]]:
        if type(x) not in (int, float) or not math.isfinite(x) or x < 0:
            raise ValueError("Invalid mutation size or weight")
    for k in ("crossover", "mutation", "boolean", "immigrants"):
        if type(opt[k]) not in (int, float) or not 0 <= opt[k] <= 1:
            raise ValueError(f"{k} must be a probability")
    if (
        opt["batch"] % opt["islands"]
        or opt["capacity"] + opt["rounds"] * opt["batch"] // opt["islands"] > 9999
    ):
        raise ValueError("Require equal batches per island and at most 9999 births per island")
    if opt["finalists"] > opt["capacity"] * opt["islands"]:
        raise ValueError("Reduce finalist count to fit population")
    if opt["preset"] == "continuity" and not opt["archive"]:
        raise ValueError("Choose historical genomes for continuity")
    if opt["preset"] == "manual" and not opt["files"]:
        raise ValueError("Choose YAML files for a manual tournament")
    return opt


def implementation():
    package = Path(__file__).parent
    sources = [
        *package.glob("*.py"),
        *package.parent.glob("v4_*.py"),
        package.parent / "v3_records.py",
    ]
    return token({str(p.relative_to(package.parent)): p.read_text() for p in sources})


def budget_warning(forecast):
    limit, upper = forecast["limit"], forecast["upper"]
    if limit >= upper:
        return ""
    return (
        f"Partial run risk: cap {limit}, up to {upper} calls before retries. "
        "Later seeds or rounds may not finish. Increase the cap or reduce the schedule."
    )


def plan(home, changes):
    from . import archive, engine, seeding

    o = options(home, changes)
    from .archive_store import database

    with database(home) as db:
        if db and db.execute("select 1 from campaigns where id=?", (o["id"],)).fetchone():
            raise ValueError("ID already archived; choose a fresh campaign ID")
    engine.validate(o)
    from .workspace import resolve

    dataset = resolve(home, o["dataset"])
    meta = worker.describe(home / "datasets" / dataset, o["start"], o["end"])
    ref, _, cid = seeding.canonical({}, {})
    context = dict(
        panel=meta,
        environment=worker.environment(),
        baseline=ref,
        domain=seeding.registry(),
        controls=o["fields"],
        objectives=["penalized active Sharpe", "penalized active Calmar"],
        benchmark="SPY",
        kind="retrospective",
        execution=worker.ROUTING,
    )
    context["digest"] = token(context)
    sources = [archive.inspect(home, x) for x in o["archive"]]
    o["archive"] = [s["uid"] for s in sources]
    o["criteria"] = {
        s["uid"]: o["criteria"][s["uid"]] for s in sources if s["uid"] in o["criteria"]
    }
    for s in sources:
        rule = o["criteria"].get(s["uid"])
        if rule is not None and not s.get(
            {
                "survivors": "survivor",
                "champions": "champion",
                "pareto": "pareto",
                "distinct": "distinct",
            }.get(rule)
        ):
            raise ValueError("Unverified historical selection rule")
    warnings = [
        "Training only; no unseen evaluation or promotion. Incumbent and research choices are retrospective.",
        "Some historical selection gates have no live equivalent. See fields.live.",
    ]
    if o["files"]:
        warnings.append(
            "Manual founder selection dates are unknown. Not eligible for confirmation."
        )
    if any(
        s.get("knowledgeIncomplete") or not s.get("knownThrough") or s["knownThrough"] > meta["end"]
        for s in sources
    ):
        warnings.append("Future or unknown ancestry: prohibited for walk-forward confirmation.")
    if o["project"]:
        warnings.append(
            "Explicit projection requested; inspect founder differences before training."
        )
    founders = {str(s): seeding.founders(o, s, sources) for s in o["seeds"]}
    counts = {s: dict(Counter(x["source"] for x in rows)) for s, rows in founders.items()}
    size = o["capacity"] * o["islands"]
    children = o["rounds"] * o["batch"]
    n = len(o["seeds"]) * len(o["arms"])
    unique = {cid}
    for rows in founders.values():
        if len(rows) != size:
            raise ValueError("Incomplete generation zero")
        unique.update(f["configId"] for f in rows)
    upper = len(unique) + children * n
    forecast = dict(
        slots=n * (size + children),
        reference=1,
        initialDistinctIncludingReference=len(unique),
        upper=upper,
        limit=o["limit"],
        withRetries=upper * (1 + o["retries"]),
        workers=o["workers"],
        seconds=o["seconds"],
        counts=counts,
    )
    if warning := budget_warning(forecast):
        warnings.append(warning)
    code = implementation()
    data = dict(
        version=5,
        id=o["id"],
        kind="training",
        options=o,
        context=context,
        limit=o["limit"],
        workers=o["workers"],
        forecast=forecast,
        founders=founders,
        reference=dict(genes=ref, configId=cid),
        warnings=warnings,
        code=code,
        baselinePath=str(CONFIG_FILE),
        knownThrough=max(
            [meta["end"], *[s["knownThrough"] for s in sources if s.get("knownThrough")]]
        ),
        provenance=[
            {
                k: r.get(k)
                for k in (
                    "uid",
                    "context",
                    "start",
                    "end",
                    "knownThrough",
                    "knowledgeIncomplete",
                    "validation",
                )
            }
            for r in sources
        ],
        streams="SHA256 counter-based by seed, purpose and logical location; recorded births are checkpoints",
    )
    data["signature"] = token(data)
    data["command"] = (
        f'make auto-tune ARGS="run --preset preview-{data["signature"][:16]} --expected {data["signature"]} --headless"'
    )
    return json.loads(key(data))
