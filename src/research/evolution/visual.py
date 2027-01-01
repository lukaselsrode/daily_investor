"""Read-only V5 observers. No scheduler imports or simulator access required."""

from __future__ import annotations

import json
import select
import sqlite3
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Thread
from urllib.parse import parse_qs, urlsplit

_ASSETS = Path(__file__).resolve().parents[3] / "scripts"
# Whitelist fields: never ship manifests, YAML contents, paths, raw books, user
# notes, worker tasks or diagnostic exception payloads in a browser snapshot.
_FIELDS = frozenset(
    """id uid arm seed campaign version born origin slot parents parentIsland status role operator
    genes mask inheritance mutation changes crossover name source sourceUid variantOf founderKey key
    island diff projected projectedFrom duplicate duplicateOf configId genome lineage validation knownThrough
    start end context survivor removed pareto islands membership moves frontiers retained favorite
    sharpe calmar fitness portfolio active bp drawdown exposure turnover trades entries exits
    concentration pattern tradePattern overlap holdingsChanged tradeChanged feasible cache attemptId""".split()
)
_EVENT_FIELDS = frozenset(
    """type kind campaign seq ts arm seed runId experiment generation phase stats run children
    frame id status result referenceStatus attempt island slot parents""".split()
)


def _row(row: dict) -> dict:
    result = {k: v for k, v in row.items() if k in _FIELDS}
    # JS numbers cannot distinguish all legal Python RNG seeds.
    if isinstance(result.get("seed"), int) and abs(result["seed"]) >= 2**53:
        result["seed"] = str(result["seed"])
    return result


def _history(path: Path, after: int = 0) -> dict:
    from research.v4_store import events

    if not (path / "ledger.sqlite").is_file() and (path / "manifest.json").is_file():
        return dict(campaign=path.name, seq=0, events=[])
    history = events(path, after)
    for i, record in enumerate(history["events"]):
        event = {k: v for k, v in record.items() if k in _EVENT_FIELDS}
        history["events"][i] = event
        if "run" in event:
            fields = (
                "runId",
                "experiment",
                "arm",
                "seed",
                "roles",
                "frames",
                "founders",
                "candidates",
            )
            run = {k: v for k, v in event["run"].items() if k in fields}
            event["run"] = run
            run["founders"] = [_row(f) for f in run.get("founders", [])]
            run["candidates"] = {k: _row(c) for k, c in run["candidates"].items()}
            run["seed"] = _row(run)["seed"]
        if "children" in event:
            event["children"] = [_row(c) for c in event["children"]]
        if "result" in event:
            event["result"] = _row(event["result"])
        if event.get("seed") is not None:
            event["seed"] = _row(event)["seed"]
    return history


def _plan(path: Path) -> dict:
    file = path / "manifest.json"
    if not file.exists():
        if not (path / "ledger.sqlite").is_file():
            raise ValueError("Campaign not found")
        return {}
    manifest = json.loads(file.read_bytes())
    return dict(
        slots=manifest.get("forecast", {}).get("slots"),
        limit=manifest.get("limit"),
        context=manifest.get("context", {}).get("digest"),
    )


def _json(data) -> str:
    return json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")


def _render(template: str, data: dict | None) -> str:
    return (
        (_ASSETS / template)
        .read_text(encoding="utf-8")
        .replace("__CSP_CONNECT__", "'self'" if data is None else "'none'")
        .replace("__TREE_JS__", (_ASSETS / "v5_tree.js").read_text(encoding="utf-8"))
        .replace("__BUNDLE__", _json(data))
    )


def _save(path: Path, html: str) -> Path:
    # Separate observers can export the same view concurrently.
    output = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    tmp = Path(output.name)
    try:
        with output as f:
            f.write(html)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def replay(path: Path) -> Path:
    """Export a standalone snapshot, including in-flight births when available."""
    from research.v4_store import project

    try:
        plan = _plan(path)
        bundle = project(_history(path))
        return _save(path / "replay.html", _render("v5_view.html", bundle | {"plan": plan}))
    except (KeyError, TypeError, OSError, sqlite3.Error) as exc:
        raise ValueError(f"Cannot read campaign replay: {exc}") from exc


def tree(home: Path, uid: str) -> Path:
    """Export the requested instance's family; never merge by genome or local ID."""
    from research.v4_base import token

    from . import archive

    try:
        family = archive.lineage(home, uid)
        nodes = [_row(n) for n in family["nodes"]]
        if not any(n["uid"] == uid for n in nodes):
            uid = archive.inspect(home, uid)["uid"]
        if not any(n["uid"] == uid for n in nodes):
            raise ValueError("Individual not in recorded family")
        data = dict(focus=uid, nodes=nodes, edges=family["edges"])
        output = home / "trees"
        output.mkdir(mode=0o700, exist_ok=True)
        return _save(output / f"{token(uid)}.html", _render("v5_tree.html", data))
    except (KeyError, TypeError, OSError, sqlite3.Error) as exc:
        raise ValueError(f"Cannot export family: {exc}") from exc


def _handler(path: Path):
    page = _render("v5_view.html", None).encode()
    plan = _plan(path)

    class Observer(BaseHTTPRequestHandler):
        server: ThreadingHTTPServer
        timeout = 10

        def log_message(self, *_):
            pass

        def do_GET(self):
            host = f"127.0.0.1:{self.server.server_port}"
            if (
                self.headers.get("Host") != host
                or self.headers.get("Origin", f"http://{host}") != f"http://{host}"
                or self.headers.get("Sec-Fetch-Site") not in (None, "none", "same-origin")
            ):
                return self.send_error(403)
            parts = urlsplit(self.path)
            if parts.path == "/":
                raw = page
                kind = "text/html"
            elif parts.path == "/events":
                query = parse_qs(parts.query, keep_blank_values=True)
                after = query.get("after", ["0"])[0]
                if not after.isdecimal() or len(after) > 16:
                    return self.send_error(400)
                try:
                    raw = _json(_history(path, int(after)) | {"plan": plan}).encode()
                except (ValueError, KeyError, TypeError, OSError, sqlite3.Error):
                    return self.send_error(503)
                kind = "application/json"
            else:
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            try:
                self.wfile.write(raw)
            except (ConnectionError, TimeoutError):
                pass

    return Observer


class _IdleServer(ThreadingHTTPServer):
    timeout = 900
    idle = False

    def handle_timeout(self):
        self.idle = True


def _listen(path: Path, port: int) -> None:
    # Close stdout after the handshake so CLI callers can detach immediately.
    with _IdleServer(("127.0.0.1", port), _handler(path)) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        sys.stdout.close()
        while not server.idle:
            server.handle_request()


def serve(path: Path, port: int = 0) -> str:
    """Start a loopback observer; it exits after fifteen minutes without requests."""
    if type(port) is not int or not 0 <= port <= 65535:
        raise ValueError("Invalid observer port")
    try:
        _plan(path)
        child = subprocess.Popen(
            [sys.executable, "-m", __name__, str(path.resolve()), str(port)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            text=True,
        )
        assert child.stdout is not None
        with child.stdout as pipe:
            if select.select([pipe], [], [], 10)[0]:
                url = pipe.readline().strip()
                if url.startswith("http://127.0.0.1:"):
                    # Reap idle observers while a long-running TUI stays open.
                    Thread(target=child.wait, daemon=True).start()
                    return url
        child.kill()
        child.wait()
        raise ValueError("Observer failed to start; check port and campaign")
    except OSError as exc:
        raise ValueError(f"Cannot start observer: {exc}") from exc


if __name__ == "__main__":
    _listen(Path(sys.argv[1]), int(sys.argv[2]))
