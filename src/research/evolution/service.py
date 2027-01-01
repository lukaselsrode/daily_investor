"""One command boundary for the terminal UI and noninteractive research clients."""

from __future__ import annotations

import fcntl
import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

from core.paths import CONFIG_FILE, atomic_write_text
from research.v4_base import token
from research.v4_store import events, project
from tuning.genetic.run import key

from . import worker
from .planning import PROFILES, budget_warning, implementation, plan, slug
from .planning import defaults as defaults


def home():
    root = (
        Path(os.environ.get("DI_EVOLUTION_HOME", "~/.local/share/daily-investor/evolution"))
        .expanduser()
        .resolve()
    )
    if root == Path("/") or root.is_relative_to(Path(CONFIG_FILE).resolve().parent):
        raise ValueError("Use an isolated evolution data directory")
    return root


def _path(root, ident):
    p = root / "campaigns" / slug(ident)
    if p.is_symlink():
        raise ValueError("Campaign cannot be a symbolic link")
    return p


def _manifest(p):
    m = json.loads((p / "manifest.json").read_bytes())
    if m["id"] != p.name or m["signature"] != token(
        {k: v for k, v in m.items() if k not in ("signature", "command")}
    ):
        raise ValueError("Manifest changed")
    return m


def _read(p):
    _manifest(p)
    if not (p / "ledger.sqlite").exists():
        state = _status(p)
        return dict(
            version=1,
            campaign=p.name,
            status=state["status"],
            problem=state.get("problem"),
            stats={},
            runs=[],
            seq=0,
            kind="training",
        )
    result = project(events(p))
    if result["status"] in ("running", "failed", "interrupted"):
        state = _status(p)
        if result["status"] == "running":
            result["status"] = state["status"]
        if state.get("problem"):
            result["problem"] = state["problem"]
    return result


def _status(p):
    m = _manifest(p)
    status = "prepared"
    problem = None
    lock = p / ".startup"
    if lock.exists():
        with lock.open("rb") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                status = "starting"
            else:
                status = "interrupted"
                if (p / "startup-error.json").is_file():
                    status = "failed"
                    problem = json.loads((p / "startup-error.json").read_bytes())["problem"]
    stats = {}
    if (p / "ledger.sqlite").is_file():
        with closing(sqlite3.connect((p / "ledger.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
            last = db.execute("select body from events order by seq desc limit 1").fetchone()
            if last:
                e = json.loads(last[0])
                stats = e["stats"]
                status = e.get("status") if e["type"] == "status" else "running"
        if status == "running":
            with (p / ".writer").open("rb") as f:
                try:
                    fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    status = "interrupted"
    summary = p / "summary.json"
    return dict(
        id=p.name,
        problem=problem,
        status=status,
        stats=stats,
        options=m["options"],
        summary=json.loads(summary.read_bytes()) if summary.exists() else [],
    )


def _history(root):
    records = []
    for path in sorted(
        (root / "campaigns").glob("*/manifest.json"), key=lambda x: x.stat().st_mtime, reverse=True
    ):
        try:
            records.append(_status(_path(root, path.parent.name)))
        except (OSError, ValueError, sqlite3.Error, KeyError) as e:
            records.append(
                dict(
                    id=path.parent.name, status="unavailable", problem=str(e), options={}, stats={}
                )
            )
    return records


def _summary(bundle):
    rows = []
    for r in bundle["runs"]:
        if not r["frames"]:
            continue
        f = r["frames"][-1]
        c = r["candidates"]
        ids = {i for g in f["members"] for i in g}
        seen = set()
        ancestry = {f["id"]: f.get("lineage") for f in r.get("founders", []) if f.get("sourceUid")}
        roots = set()
        todo = list(ids)
        while todo:
            i = todo.pop()
            if i in seen:
                continue
            seen.add(i)
            if not c[i]["parents"]:
                roots.update(ancestry.get(i) or [i])
            todo.extend(c[i]["parents"])
        rows.append(
            dict(
                arm=r["arm"],
                seed=r["seed"],
                generation=f["generation"],
                survivors=len(ids),
                lineages=len(roots),
                patterns=len({c[i]["pattern"] for i in ids}),
                hv=f["hv"],
                distance=f["distance"],
                frontier=f["frontier"],
                bestFeasibleBp=max((c[i]["bp"] for i in ids if c[i]["feasible"]), default=None),
            )
        )
    return rows


def _execute(p, resume):
    with (p / ".startup").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Campaign already starting or running") from exc
        failure = p / "startup-error.json"
        failure.unlink(missing_ok=True)
        try:
            return _guarded_execute(p, resume)
        except Exception as exc:
            atomic_write_text(failure, key(dict(problem=str(exc)[:350])))
            raise


def _guarded_execute(p, resume):
    from .runner import execute

    m = _manifest(p)
    if m["context"]["environment"] != worker.environment() or m["code"] != implementation():
        raise ValueError("Revision or runtime drift. Clone as a new campaign.")
    # Revalidate content even on a fully cached warm start.
    worker.load(m["context"]["panel"])
    bundle = execute(p, resume=resume)
    rows = _summary(bundle)
    atomic_write_text(p / "summary.json", key(rows))
    return dict(id=p.name, status=bundle["status"], stats=bundle["stats"], summary=rows)


def _launch(p, resume, detach):
    if resume:
        state = _status(p)
        if state["status"] in ("running", "starting"):
            raise ValueError("Already running; use attach")
        if state["status"] == "completed":
            if not state["summary"]:
                state["summary"] = _summary(_read(p))
                atomic_write_text(p / "summary.json", key(state["summary"]))
            return state
        resume = (p / "ledger.sqlite").exists()
    if not detach:
        return _execute(p, resume)
    with (p / "worker.log").open("ab") as log:
        proc = subprocess.Popen(
            [sys.executable, "-m", __spec__.name, p.name, str(int(resume))],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env={
                **os.environ,
                "DI_EVOLUTION_HOME": str(home()),
                "PYTHONPATH": str(Path(__file__).resolve().parents[2]),
            },
        )
    return dict(id=p.name, pid=proc.pid, status="starting", log=str(p / "worker.log"))


def _preset(root, name):
    return root / "presets" / (slug(name) + ".json")


def _save(root, name, opt):
    p = _preset(root, name)
    p.parent.mkdir(parents=True, exist_ok=True)
    if name in PROFILES:
        raise ValueError("Use a new name, not a built-in preset")
    with p.open("x") as f:
        f.write(key(opt))
    return dict(
        name=name, path=str(p), command=f'make auto-tune ARGS="run --preset {name} --headless"'
    )


def _api(action, **kw):
    from . import archive, seeding

    root = home()
    ident = kw.pop("id", None)
    uid = kw.pop("uid", None)
    from . import workspace

    if action == "standard":
        return workspace.standard(root, **kw)
    if action == "standard-status":
        return workspace.status(root, ident) if ident else dict(items=workspace.history(root))
    if action == "datasets":
        return workspace.catalog(root)
    if action == "fields":
        return {"items": seeding.registry()}
    if action == "history":
        return {"items": _history(root)}
    if action == "home":
        history = _history(root)
        last = next((r for r in history if r["status"] == "completed"), None)
        panels = workspace.catalog(root)
        data = next(iter(panels["items"]), None)
        return dict(
            incumbent=str(CONFIG_FILE),
            last=last,
            running=[r["id"] for r in history if r["status"] == "running"],
            genomes=archive.storage(root)["genomes"],
            lineages=[x["lineages"] for x in last["summary"]] if last else [],
            dataset=workspace.coverage(data),
            panels=panels,
            standard=workspace.history(root),
            cpu=os.cpu_count(),
            home=str(root),
        )
    if action == "presets":
        return {"items": sorted(p.stem for p in (root / "presets").glob("*.json"))}
    if action == "save":
        return _save(root, kw["name"], kw["options"])
    if action == "load":
        name = kw["name"]
        return {
            "options": defaults(name)
            if name in PROFILES
            else json.loads(_preset(root, name).read_bytes())
        }
    if action in ("plan", "run"):
        changes = kw.get("options", {}).copy()
        if ident:
            changes["id"] = ident
        m = plan(root, changes)
        p = _path(root, m["id"])
        if p.exists():
            raise ValueError("ID already used. Clone or resume; history is immutable.")
        tag = "preview-" + m["signature"][:16]
        file = _preset(root, tag)
        if not file.exists():
            _save(root, tag, m["options"])
        if json.loads(file.read_bytes()) != m["options"]:
            raise ValueError("Preview preset modified; choose a new ID")
        if action == "plan":
            return m
        if kw.get("expected") and kw["expected"] != m["signature"]:
            raise ValueError("Preview changed. Review the founders and context again.")
        warning = budget_warning(m["forecast"])
        if warning and kw.get("allow_partial") is not True:
            raise ValueError(warning + " To accept this risk explicitly, use --allow-partial.")
        p.mkdir(mode=0o700, parents=True, exist_ok=False)
        atomic_write_text(p / "manifest.json", key(m))
        (p / "manifest.json").chmod(0o400)
        return _launch(p, False, kw.get("detach", False))
    if action == "archive":
        return {"items": archive.list_rows(root, **kw)}
    if action in ("inspect", "lineage", "annotate"):
        return getattr(archive, action)(root, uid, **kw)
    if action == "basket":
        return {"items": archive.basket(root, **kw)}
    if action in ("backup", "restore", "import_history", "cleanup", "storage"):
        if "path" in kw:
            kw["path"] = Path(kw["path"]).expanduser()
        return getattr(archive, action)(root, **kw)
    if action == "tree":
        from .visual import tree

        return {"path": str(tree(root, uid))}
    if action in ("export", "interactions", "compare") and not ident:
        from . import evidence

        return getattr(evidence, action)(root, uid, **kw)
    p = _path(root, ident)
    m = _manifest(p)
    if action == "clone":
        return {"options": m["options"] | {"id": ""}}
    if action == "resume":
        state = _status(p)
        if state["status"] == "failed" and state.get("problem") == "call ceiling reached":
            raise ValueError(
                "No calls left. Clone this campaign and review the new limit; resume cannot refill it."
            )
        return _launch(p, True, kw.get("detach", False))
    if action == "attach":
        return _read(p)
    if action == "compare":
        return {"id": ident, "summary": _summary(_read(p)), "context": m["context"]["digest"]}
    if action == "validation":
        from research.v3_history import plan as calendar

        checks = calendar(worker.load(m["context"]["panel"]))
        return dict(
            status="retrospective only; no independent confirmation",
            eligible=False,
            calendar=checks,
            warnings=m["warnings"],
            provenance=m["provenance"],
        )
    if action in ("replay", "browser"):
        from . import visual

        if action == "replay":
            return {"path": str(visual.replay(p))}
        return {"url": visual.serve(p, kw.get("port", 0))}
    raise ValueError("Unknown evolution action")


def api(action, **kw):
    try:
        return _api(action, **kw)
    except (KeyError, TypeError, IndexError, OSError, sqlite3.Error) as exc:
        raise ValueError(f"{action}: {exc}") from exc


if __name__ == "__main__":
    print(key(_execute(_path(home(), sys.argv[1]), bool(int(sys.argv[2])))))
