"""Read-only Textual projection of committed evolution events. No optimizer controls."""

from __future__ import annotations

import asyncio
from collections import Counter, defaultdict
from graphlib import TopologicalSorter
from statistics import fmean, median
from typing import ClassVar

from textual.app import ComposeResult
from textual.binding import Binding
from textual.screen import Screen
from textual.widgets import DataTable, Static, Tab, Tabs

from cli.evo_archive import Details, api, archive_rows, cell, display

_TABS = ("Overview", "Islands", "Fitness", "Genetics", "Behavior", "Archive")
_HELP = """Read-only training monitor • nothing here starts, pauses or resumes a search.
1–6, Tab / Shift-Tab, or click a tab. Arrows scroll rows and columns.
Enter inspects a snapshot of the highlighted individual or parameter.
Space pauses just this view. [ ] step through committed frames, including the
before / after migration phases. L returns to the newest run and live state.
N / P cycle arm and seed. O opens the live browser. Esc detaches.

Overview: counters are campaign-wide at last poll; population is per run.
ETA extrapolates completed slots, including cache hits, not the call ceiling.
Islands: offspring decisions are before migration; movers are copies, not births.
Fitness: training returns are fractions. Δ bp is versus the incumbent. Frontier
and hypervolume (HV) are the last committed selection, not pending results.
Genetics: distributions count resident slots. Mutation frequencies count births,
not survivors; steps are absolute effective changes in native units. A lineage
is a genealogical connection, not proof that an allele was retained.
Behavior: holdings overlap is Jaccard vs first parent. Trade match is exact
fingerprint equality, not partial overlap. Distance covers resident pairs.
Archive: source survival is historical; new means absent from other archived
campaigns at lookup time, not a claim of independent discovery. Retention is
reported only once recorded. A dash denotes unmeasured or unavailable data.
"""


def _progress(bundle, options):
    stats = bundle.get("stats", {})
    calls, elapsed = stats.get("calls", 0), stats.get("elapsed", 0)
    done = stats.get("finished", 0)
    busy = stats.get("workers", 0)
    maximum = stats.get("maxWorkers", options.get("workers"))
    remaining = stats.get("remaining")
    if remaining is None and options.get("limit") is not None:
        remaining = options["limit"] - calls
    rate = (calls - busy) * 60 / elapsed if elapsed else None
    eta = None
    if bundle.get("status") == "completed":
        eta = 0
    elif (
        bundle.get("status") == "running"
        and done
        and elapsed
        and all(k in options for k in ("arms", "seeds", "capacity", "islands", "rounds", "batch"))
    ):
        total = (
            len(options["arms"])
            * len(options["seeds"])
            * (options["capacity"] * options["islands"] + options["rounds"] * options["batch"])
        )
        eta = round(max(0, total - done) * elapsed / done)
    return (
        f"Campaign • evaluated {done} • cache {stats.get('hits', 0)} • failures {stats.get('failures', 0)} • workers {busy}/{display(maximum)}\n"
        f"Reserved {calls} / sent {stats.get('submitted', '?')} / complete {stats.get('completedCalls', '?')} • remaining {display(remaining)} • {display(rate)}/min • ETA {display(eta)}s • elapsed {round(elapsed)}s"
    )


def _ancestry(candidates):
    """Allow a variant to precede its original in founder placement order."""
    graph = {i: c.get("parents", []) for i, c in candidates.items()}
    roots: dict[str, set[str]] = {}
    for i in TopologicalSorter(graph).static_order():
        parents = graph.get(i, [])
        roots[i] = set().union(*(roots[p] for p in parents)) if parents else {i}
    return roots


def _migrations(frames, generation):
    moves = []
    decisions = {}
    for f in frames:
        if f["generation"] != generation:
            continue
        moves.extend(f.get("moves", []))
        if f.get("phase") != "after":
            decisions.update({d["id"]: d for d in f.get("decisions", [])})
    return moves, decisions


def _islands(candidates, members, frames, generation, roles):
    roots = _ancestry(candidates)
    moves, decisions = _migrations(frames, generation)
    rows = []
    for island, role in enumerate(roles):
        group = members[island] if island < len(members) else []
        proposals = [
            i
            for i, c in candidates.items()
            if c["origin"] == island and c["born"] == generation and generation > 0
        ]
        accepted = [i for i in proposals if decisions.get(i, {}).get("kept")]
        rejected = [i for i in proposals if decisions.get(i, {}).get("kept") is False]
        incoming = [m for m in moves if m["to"] == island]
        counts = Counter(p for i in group for p in sorted(roots[i]))
        scores = [candidates[i]["sharpe"] for i in group if candidates[i].get("sharpe") is not None]
        diversity = len({candidates[i]["configId"] for i in group})
        summary = dict(
            role=role,
            residents=group,
            proposed=proposals,
            accepted=accepted,
            rejected=rejected,
            migrants=incoming,
            lineageCounts=dict(counts),
        )
        rows.append(
            (
                summary,
                [
                    island,
                    role,
                    len(group),
                    len(proposals),
                    len(accepted),
                    len(rejected),
                    len(incoming),
                    fmean(scores) if scores else None,
                    diversity,
                    counts.most_common(1),
                ],
            )
        )
        for i in dict.fromkeys([*group, *proposals]):
            state = (
                "accepted"
                if i in accepted
                else "rejected"
                if i in rejected
                else "proposed"
                if i in proposals
                else "resident"
            )
            c = candidates[i]
            rows.append(
                (
                    c,
                    [
                        island,
                        i,
                        "yes" if i in group else "no",
                        state,
                        None,
                        None,
                        None,
                        c.get("sharpe"),
                        c.get("status"),
                        sorted(roots[i]),
                    ],
                )
            )
        for move in incoming:
            rows.append(
                (
                    move,
                    [
                        island,
                        move["id"],
                        None,
                        "migrant",
                        None,
                        None,
                        f"{move['from']} → {move['to']} {move['status']}",
                        None,
                        None,
                        None,
                    ],
                )
            )
    return (
        f"G{generation} • {len(moves)} migration slots • individual rows follow each island\nSummary: mean active Sharpe, unique genomes and most common root (slot count)",
        (
            "Isle",
            "Role / ID",
            "Here",
            "Proposed",
            "Kept",
            "Out",
            "Inbound",
            "Sharpe",
            "Unique",
            "Roots",
        ),
        rows,
    )


def _fitness(candidates, frames):
    last = frames[-1] if frames else {}
    front = set(last.get("frontier", []))
    rows = []
    for i in sorted(candidates, key=lambda x: x not in front):
        c = candidates[i]
        rows.append(
            (
                c,
                [
                    i,
                    i in front if frames and c["born"] <= last["generation"] else None,
                    c.get("sharpe"),
                    c.get("calmar"),
                    *(c.get("fitness") or [None, None]),
                    c.get("portfolio"),
                    c.get("bp"),
                    c.get("drawdown"),
                    c.get("turnover"),
                    c.get("trades"),
                    c.get("feasible"),
                ],
            )
        )
    for f in frames:
        rows.append(
            (f, [f"G{f['generation']} {f['phase']}", len(f.get("frontier", [])), "HV", f.get("hv")])
        )
    recent = " → ".join(display(f.get("hv")) for f in frames[-6:])
    return (
        f"Active objectives • Pareto {len(front)} • HV {display(last.get('hv'))} • full history below\nHV trend: {recent or 'awaiting selection'}",
        (
            "ID",
            "Pareto",
            "Sharpe",
            "Calmar",
            "Pen. S",
            "Pen. C",
            "Return",
            "Δ bp",
            "Max DD",
            "Turnover",
            "Trades",
            "Feasible",
        ),
        rows,
    )


def _genetics(candidates, residents):
    genes = defaultdict(list)
    for i in residents:
        for k, v in candidates[i]["genes"].items():
            genes[k].append(v)
    attempts: Counter[str] = Counter()
    effects: Counter[str] = Counter()
    steps = defaultdict(list)
    for c in candidates.values():
        mutation = c.get("mutation") or {}
        attempts.update(set(mutation.get("attempted", [])))
        effects.update(set(mutation.get("effective", [])))
        for k, delta in mutation.get("steps", {}).items():
            steps[k].append(abs(delta))
    rows = []
    fixed = 0
    for name, values in sorted(genes.items()):
        active = [v for v in values if v is not None]
        numbers = [v for v in active if type(v) in (int, float)]
        true = fmean(active) if active and all(type(v) is bool for v in active) else None
        fixed += len(set(values)) == 1 and bool(active)
        detail = dict(
            parameter=name,
            distribution=Counter(map(str, values)),
            absoluteSteps=steps[name],
            attempted=attempts[name],
            effective=effects[name],
        )
        rows.append(
            (
                detail,
                [
                    name,
                    len(active),
                    len(set(active)),
                    true,
                    attempts[name],
                    effects[name],
                    fmean(steps[name]) if steps[name] else None,
                    min(numbers) if numbers else None,
                    median(numbers) if numbers else None,
                    max(numbers) if numbers else None,
                ],
            )
        )
    founders = {i for i, c in candidates.items() if not c["born"]}
    unique = len({candidates[i]["configId"] for i in residents})
    return (
        f"{unique} unique genomes • founders alive {len(founders.intersection(residents))}/{len(founders)} • {fixed} fixed active fields\nResident slots • mutation counts over all births • Enter for distribution",
        (
            "Parameter",
            "Active",
            "Alleles",
            "True frac",
            "Tried",
            "Effective",
            "Mean |Δ|",
            "Min",
            "Median",
            "Max",
        ),
        rows,
    )


def _behavior(candidates, residents, frame):
    patterns = Counter(candidates[i].get("pattern") for i in residents)
    trades = Counter(candidates[i].get("tradePattern") for i in residents)
    patterns.pop(None, None)
    trades.pop(None, None)
    rows = []
    for i in residents:
        c = candidates[i]
        changed = c.get("tradeChanged")
        rows.append(
            (
                c,
                [
                    i,
                    c.get("overlap"),
                    not changed if changed is not None else None,
                    c.get("concentration"),
                    c.get("exposure"),
                    c.get("entries"),
                    patterns.get(c.get("pattern")),
                    trades.get(c.get("tradePattern")),
                    c.get("pattern"),
                    c.get("tradePattern"),
                ],
            )
        )
    return (
        f"Holdings distance {display(frame.get('distance'))} • within {display(frame.get('within'))} • between {display(frame.get('between'))}\n{len(patterns)} holdings / {len(trades)} trade histories • {sum(n - 1 for n in patterns.values())} duplicate holdings slots",
        (
            "ID",
            "Parent overlap",
            "Trade match",
            "Top share",
            "Stock",
            "Entries",
            "Held copies",
            "Trade copies",
            "Holdings",
            "Trades",
        ),
        rows,
    )


def _history_index(campaign):
    known, history = set(), {}
    for row in archive_rows():
        if row["campaign"] != campaign:
            known.add(row["genome"])
        history[row["uid"]] = {
            k: row.get(k) for k in ("survivor", "preserve", "favorite", "retention", "retained")
        }
    return known, history


def _archive(candidates, residents, prefix, index: tuple[set[str], dict[str, dict]] | None):
    known: set[str] = index[0] if index else set()
    history: dict[str, dict] = index[1] if index else {}
    roots = _ancestry(candidates)
    represented, surviving, novel, retained = set(), set(), set(), set()
    descendants = 0
    active = set(residents)
    rows = []
    for i, c in candidates.items():
        source = c.get("sourceUid") if not c.get("variantOf") else None
        sources = sorted(
            {candidates[p]["sourceUid"] for p in roots[i] if candidates[p].get("sourceUid")}
        )
        if i in active:
            represented.update(sources)
            if source and history.get(source, {}).get("survivor"):
                surviving.add(source)
            if sources and not source:
                descendants += 1
        if c["configId"] not in known:
            novel.add(c["configId"])
        item = history.get(prefix + i, {})
        if item.get("retained") or item.get("preserve") or item.get("favorite"):
            retained.add(i)
        detail = dict(candidate=c, historicalSources=sources, retention=item)
        rows.append(
            (
                detail,
                [
                    i,
                    i in active,
                    sources,
                    history.get(source, {}).get("survivor") if source else None,
                    c["configId"] not in known if index else None,
                    item.get("preserve"),
                    item.get("favorite"),
                    item.get("retention"),
                ],
            )
        )
    summary = (
        f"{len(represented)} archived roots represented • {descendants} resident descendants\n"
    )
    summary += (
        f"{len(surviving)} historical survivors left • {len(novel)} new genomes • {len(retained)} retained"
        if index
        else "Archive metadata not loaded"
    )
    return (
        summary,
        ("ID", "Here", "Sources", "Past survivor", "New", "Permanent", "Favorite", "Retention"),
        rows,
    )


def _pane(tab, run, frame_index, prefix, history):
    frames = run["frames"] if frame_index is None else run["frames"][: frame_index + 1]
    frame = frames[-1] if frames else {}
    candidates = {
        i: c
        for i, c in run["candidates"].items()
        if frame_index is None or c["born"] <= frame["generation"]
    }
    generation = max((c["born"] for c in candidates.values()), default=0)
    members = frame.get("members", [])
    if not members:
        members = [
            [i for i, c in candidates.items() if c["origin"] == island and not c["born"]]
            for island in range(len(run["roles"]))
        ]
    residents = [i for group in members for i in group]
    if tab == "Islands":
        return _islands(candidates, members, frames, generation, run["roles"])
    if tab == "Fitness":
        return _fitness(candidates, frames)
    if tab == "Genetics":
        return _genetics(candidates, residents)
    if tab == "Behavior":
        return _behavior(candidates, residents, frame)
    if tab == "Archive":
        return _archive(candidates, residents, prefix, history)
    locations = defaultdict(list)
    for island, group in enumerate(members):
        for i in group:
            locations[i].append(island)
    challengers = [c for c in candidates.values() if c["born"]]
    done = sum(c["status"] in ("complete", "cached") for c in challengers)
    rows = [
        (
            c,
            [
                i,
                c["status"],
                locations.get(i),
                c["born"],
                c["origin"],
                c.get("operator"),
                c.get("parents"),
                c.get("bp"),
                c.get("configId"),
            ],
        )
        for i, c in candidates.items()
    ]
    return (
        f"G{generation} • population {len(residents)} • evaluated challengers {done}/{len(challengers)}\n{frame.get('summary', 'Evaluating initial placements…')}",
        ("ID", "Status", "Residents", "Born", "Origin", "Operator", "Parents", "Δ bp", "Genome"),
        rows,
    )


class MonitorScreen(Screen):
    """Follow the most recent run, or pin an arm/seed and rewind its selection frames."""

    DEFAULT_CSS = """
    MonitorScreen #monitor-title { text-style: bold; color: $accent; height: 2; }
    MonitorScreen #monitor-progress { height: 2; background: $panel; }
    MonitorScreen #monitor-summary { height: 3; }
    MonitorScreen #monitor-grid { height: 1fr; }
    MonitorScreen #monitor-error { color: $warning; height: auto; max-height: 2; }
    MonitorScreen.mono, MonitorScreen.mono Static, MonitorScreen.mono DataTable {
        background: black; color: white; }
    MonitorScreen.mono DataTable > .datatable--cursor { background: white; color: black; }
    """
    BINDINGS: ClassVar = [
        ("escape", "dismiss", "Detach"),
        ("question_mark", "panel_help", "Help"),
        ("space", "pause", "Pause view"),
        ("l", "live", "Live"),
        ("o", "browser", "Browser"),
        ("left_square_bracket", "step(-1)", "Back"),
        ("right_square_bracket", "step(1)", "Forward"),
        ("n", "run_step(1)", "Next run"),
        ("p", "run_step(-1)", "Previous run"),
        Binding("tab", "cycle(1)", "Next tab", priority=True),
        Binding("shift+tab", "cycle(-1)", "Previous tab", priority=True),
        *((str(i + 1), f"tab_at({i})", title) for i, title in enumerate(_TABS)),
    ]

    def __init__(self, id: str):
        super().__init__()
        self.campaign = id
        self.bundle: dict = {}
        self.options: dict | None = None
        self.run_index: int | None = None
        self.frame_index: int | None = None
        self.paused = False
        self.tab_name = _TABS[0]
        self.details: list[dict] = []
        self.polling = False
        self.history: tuple[set[str], dict[str, dict]] | None = None
        self.loading_history = False

    def compose(self) -> ComposeResult:
        yield Static("Connecting to campaign…", id="monitor-title", markup=False)
        yield Static(id="monitor-progress", markup=False)
        yield Tabs(*(Tab(t, id=t.lower()) for t in _TABS))
        yield Static(id="monitor-summary", markup=False)
        yield DataTable(id="monitor-grid", zebra_stripes=True, fixed_columns=1)
        yield Static(id="monitor-error", markup=False)
        yield Static("1–6 / Tab panels • Enter inspect • N/P run • O browser • ? help • Esc detach")
        yield Static(
            "Space pause view • [ ] rewind / step • L latest live • optimizer unaffected",
            markup=False,
        )

    def on_mount(self):
        self.set_class(getattr(self.app, "mono", False), "mono")
        self.grid = self.query_one(DataTable)
        self.grid.focus()
        self.set_interval(2, self._poll)
        self._poll()

    def _text(self, target, value):
        self.query_one(f"#monitor-{target}", Static).update(value)

    def _poll(self):
        if not self.paused and not self.polling:
            self.polling = True
            self.run_worker(self._read())

    async def _read(self):
        try:
            bundle = await asyncio.to_thread(api, "attach", id=self.campaign)
            # A dead writer can leave the last projected status as 'running'.
            # History checks the writer lock; consult it on initial/idle snapshots.
            if self.options is None or (
                bundle.get("status") == "running" and self.bundle.get("seq") == bundle.get("seq")
            ):
                items = (await asyncio.to_thread(api, "history"))["items"]
                record: dict = next((item for item in items if item["id"] == self.campaign), {})
                self.options = record.get("options", {})
                if record.get("status") == "interrupted":
                    bundle = dict(bundle, status="interrupted")
            if self.paused:
                return
            problem = bundle.get("problem")
            if problem == "call ceiling reached":
                problem = "Call limit reached. Partial results saved. Clone to change budget."
            self._text("error", problem or "")
            if (
                self.bundle
                and bundle.get("seq") == self.bundle.get("seq")
                and bundle.get("status") == self.bundle.get("status")
            ):
                return
            if bundle.get("status") == "completed":
                self.history = None
            self.bundle = bundle
            self._draw()
        except (ValueError, OSError) as exc:
            self._text("error", f"Snapshot unavailable • {exc} • retrying")
        finally:
            self.polling = False

    async def _read_history(self):
        try:
            self.history = await asyncio.to_thread(_history_index, self.campaign)
            if self.tab_name == "Archive":
                self._draw()
        except (ValueError, OSError) as exc:
            self._text("error", f"Archive unavailable: {exc}")
        finally:
            self.loading_history = False

    def _run(self):
        runs = self.bundle.get("runs", [])
        if not runs:
            return None
        return runs[-1 if self.run_index is None else self.run_index]

    def _draw(self, reset=False):
        if not self.bundle:
            return
        run = self._run()
        status = self.bundle["status"]
        mode = "PAUSED VIEW" if self.paused else "LIVE" if status == "running" else "SNAPSHOT"
        title = f"{mode} • {status} • {self.campaign} • seq {self.bundle['seq']}"
        self._text("progress", _progress(self.bundle, self.options or {}))
        if not run:
            self._text("title", title)
            self._text("summary", "Waiting for the first committed population…")
            return
        frames = run["frames"]
        index = len(frames) - 1 if self.frame_index is None else self.frame_index
        frame = frames[index] if frames else {}
        marker = f"G{frame['generation']} {frame['phase']}" if frame else "initializing"
        title += (
            f"\nArm {run['arm']} • seed {run['seed']} • frame {index + 1}/{len(frames)} • {marker}"
        )
        self._text("title", title)
        if self.tab_name == "Archive" and self.history is None and not self.loading_history:
            self.loading_history = True
            self.run_worker(self._read_history())
        prefix = f"{self.campaign}/{run['arm']}/{run['seed']}/"
        summary, columns, rows = _pane(self.tab_name, run, self.frame_index, prefix, self.history)
        self._text("summary", summary)
        cursor = self.grid.cursor_coordinate
        self.grid.clear(columns=True)
        self.grid.add_columns(*columns)
        self.details = []
        for detail, values in rows:
            self.details.append(detail)
            self.grid.add_row(*(cell(v, 38) for v in values))
        if not reset and rows:
            self.grid.move_cursor(row=min(cursor.row, len(rows) - 1), column=cursor.column)

    def action_panel_help(self):
        self.app.push_screen(Details("Dashboard controls", _HELP))

    def action_tab_at(self, index):
        self.query_one(Tabs).active = _TABS[index].lower()

    def action_cycle(self, delta):
        self.action_tab_at((_TABS.index(self.tab_name) + delta) % len(_TABS))

    def on_tabs_tab_activated(self, event):
        self.tab_name = event.tab.id.title()
        self._draw(reset=True)
        self.grid.focus()

    def action_pause(self):
        self.paused = not self.paused
        if not self.paused:
            self.frame_index = None
            self._poll()
        self._draw()

    def action_live(self):
        self.frame_index = self.run_index = None
        self.paused = False
        self._draw()
        self._poll()

    def action_run_step(self, delta):
        if runs := self.bundle.get("runs"):
            current = self.run_index if self.run_index is not None else len(runs) - 1
            self.run_index = (current + delta) % len(runs)
            self.frame_index = None
            self._draw(reset=True)

    def action_step(self, delta):
        run = self._run()
        if run and run["frames"]:
            self.paused = True
            last = len(run["frames"]) - 1
            pending = any(
                c["born"] > run["frames"][last]["generation"] for c in run["candidates"].values()
            )
            current = self.frame_index if self.frame_index is not None else last + int(pending)
            self.frame_index = min(last, max(0, current + delta))
            self._draw()

    def on_data_table_cell_selected(self, event):
        if event.coordinate.row < len(self.details):
            self.app.push_screen(Details(self.tab_name, self.details[event.coordinate.row]))

    async def action_browser(self):
        try:
            result = await asyncio.to_thread(api, "browser", id=self.campaign)
            self.app.open_url(result["url"])
            self.app.push_screen(Details("Campaign browser", result["url"]))
        except (ValueError, OSError) as exc:
            self._text("error", str(exc))
