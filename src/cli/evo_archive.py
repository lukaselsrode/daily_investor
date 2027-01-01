"""Keyboard-first archive picker. Selection is by historical instance, never by score."""

from __future__ import annotations

import asyncio
import json
import shlex
from pathlib import Path
from typing import ClassVar

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import VerticalScroll
from textual.screen import ModalScreen, Screen
from textual.widgets import Button, DataTable, Input, Static


def api(action, **kwargs):
    from research.evolution.service import api as call

    return call(action, **kwargs)


def display(value):
    if value is None or value == "":
        return "—"
    if isinstance(value, float):
        return f"{value:.5g}"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def cell(value, width=32):
    s = " ".join(display(value).splitlines())
    return Text(s if len(s) <= width else s[: width - 1] + "…", no_wrap=True)


class Details(ModalScreen):
    """Scrollable, literal text: annotation content must not be treated as markup."""

    BINDINGS: ClassVar = [("escape", "dismiss", "Return")]
    DEFAULT_CSS = """
    Details { padding: 1 2; }
    Details VerticalScroll { border: round $accent; background: $surface; padding: 0 1; }
    Details #detail-title { color: $accent; text-style: bold; background: $surface; }
    """

    def __init__(self, title, value):
        super().__init__()
        self.heading = title
        self.body = (
            value if isinstance(value, str) else json.dumps(value, indent=2, ensure_ascii=False)
        )

    def compose(self):
        yield Static(f"Esc: back  •  {self.heading}", markup=False, id="detail-title")
        with VerticalScroll():
            yield Static(self.body, markup=False)


class _Edit(ModalScreen):
    BINDINGS: ClassVar = [("escape", "dismiss", "Cancel")]
    DEFAULT_CSS = """
    _Edit { align: center middle; padding: 1 2; }
    _Edit Static { background: $surface; padding: 0 1; }
    """

    def __init__(self, label, value):
        super().__init__()
        self.label = label
        self.initial = value

    def compose(self):
        yield Static(f"{self.label}  •  Enter saves / Esc cancels", markup=False)
        yield Input(value=self.initial)

    def on_input_submitted(self, event):
        self.dismiss(event.value)


class _Compare(ModalScreen):
    BINDINGS: ClassVar = [("escape", "dismiss", "Back")]
    DEFAULT_CSS = """
    _Compare { padding: 1; background: $surface; }
    _Compare DataTable { height: 1fr; }
    """

    def __init__(self, rows, notice):
        super().__init__()
        self.rows = rows
        self.notice = notice
        self.values: list[dict] = []

    def compose(self):
        yield Static(self.notice, markup=False)
        yield Static("Arrows scroll • Enter full values and IDs • Esc back")
        yield DataTable(fixed_columns=1, zebra_stripes=True)

    def on_mount(self):
        table = self.query_one(DataTable)
        table.add_columns(
            "Metric / changed gene",
            *(cell(f"{i}: {r.get('id') or r['uid']}", 18) for i, r in enumerate(self.rows, 1)),
        )

        def add(field, values):
            self.values.append(
                {field: {r["uid"]: v for r, v in zip(self.rows, values, strict=True)}}
            )
            table.add_row(cell(field, 31), *(cell(v, 18) for v in values))

        for field in (
            "campaign",
            "name",
            "context",
            "validation",
            "knownThrough",
            "genome",
            "sharpe",
            "calmar",
            "fitness",
            "portfolio",
            "bp",
            "turnover",
            "trades",
            "exposure",
            "entries",
            "drawdown",
        ):
            add(field, [r.get(field) for r in self.rows])
        genes = [r.get("genes") or {} for r in self.rows]
        differences = 0
        for field in sorted(set().union(*genes)):
            values = [json.dumps(g[field]) if field in g else "(absent)" for g in genes]
            if len(set(values)) > 1:
                add(field, values)
                differences += 1
        if not differences:
            table.add_row("No gene differences" if all(genes) else "Genes unavailable")
        table.focus()

    def on_data_table_cell_selected(self, event):
        if event.coordinate.row < len(self.values):
            self.app.push_screen(Details("Comparison", self.values[event.coordinate.row]))


_COLUMNS = {
    "selected": "Pick",
    "name": "Name",
    "campaign": "Campaign",
    "id": "ID",
    "arm": "Arm",
    "seed": "Seed",
    "born": "Gen",
    "origin": "Island",
    "survivor": "Alive",
    "pareto": "Pareto",
    "favorite": "Star",
    "preserve": "Keep",
    "sharpe": "Sharpe",
    "calmar": "Calmar",
    "portfolio": "Return",
    "bp": "Δ bp",
    "drawdown": "Max DD",
    "turnover": "Turnover",
    "exposure": "Stock",
    "entries": "Entries",
    "period": "Training",
    "validation": "Validation",
    "lineage": "Lineage",
    "descendants": "Desc.",
    "reused": "Reused",
    "cluster": "Behavior",
    "tags": "Tags",
    "genome": "Genome",
    "optimizer": "Optimizer",
    "date": "Date",
    "uid": "Individual",
}
_ALIASES = {
    "island": "origin",
    "generation": "born",
    "tag": "tags",
    "behavior": "cluster",
    "survival": "survivor",
}
_PAGE = 50
_HELP = """Arrows navigate; PgUp/PgDn scroll. Enter inspects the full historical record.
/  Search words, or combine filters: campaign:pilot seed:42 tag:steady survivor:true
   Use = for an exact match, : for contains, quotes for spaces. Empty clears.
   Fields: campaign date island generation seed optimizer arm founder lineage pareto
   survivor cluster tag validation favorite genome uid name selected. Islands start at 0.
S  Sort by cursor column (also click header); press again to reverse.
[ ] Previous / next page     R Reload     B Basket only     Esc Back

Space toggles an instance. Picks persist across campaigns and pages.
A  Add all matches (all pages)    U  All survivors of cursor campaign
P  Entire Pareto set of cursor campaign (all arms and seeds)
L  First per recorded lineage in current sort order, across all matches
D  First per behavior cluster / holdings fingerprint across all matches
X  Clear basket (confirm)         G  Add selected genomes to Generation 0

C Compare basket (or cursor) and incumbent • F Favorite • K Keep permanently
N Notes • T Tags • M Rename
Y Export research YAML • H Ancestry records • O Open interactive ancestry graph
Scores are historical, not validation. A dash means unavailable. Returns are fractions.
Reused counts other campaigns with descendants, not independent discoveries.
"""


def archive_rows():
    """Page through a stable UID order. Never silently bulk-select just the visible page."""
    offset = 0
    last = None
    while True:
        page = api("archive", filters={}, limit=1000, offset=offset, sort="uid")["items"]
        if not page:
            return
        if page[-1]["uid"] == last:
            raise ValueError("Archive pagination stalled; reload to retry")
        yield from page
        last = page[-1]["uid"]
        offset += len(page)
        if len(page) < 1000:
            return


def _record(row):
    context = row.get("context") or {}
    if not isinstance(context, dict):
        context = {}
    start, end = (context.get(k) or row.get(k) for k in ("start", "end"))
    period = (
        row.get("period")
        or context.get("period")
        or (f"{display(start)} – {display(end)}" if start or end else None)
    )
    founder = row.get("founderKey") or row.get("sourceUid")
    lineage = row.get("lineage") or row.get("founders") or founder
    ancestors = lineage if isinstance(lineage, list) else [lineage]
    # Keep only searchable metadata; fetch the full immutable record on demand.
    data = {k: row.get(k) for k in _COLUMNS}
    data.update(
        founder=[row.get("founder"), founder, *ancestors],
        notes=row.get("notes"),
        sourceUid=row.get("sourceUid"),
        lineage=lineage,
        cluster=row.get("cluster")
        if row.get("cluster") is not None
        else row.get("behavior") or row.get("pattern"),
        date=row.get("date") or row.get("created") or end or row.get("knownThrough"),
        period=period,
        optimizer=row.get("optimizer") or row.get("version") or row.get("arm"),
        drawdown=row.get("drawdown", row.get("maxDrawdown")),
    )
    return data


def _index():
    rows = {r["uid"]: _record(r) for r in archive_rows()}
    return rows, api("basket")["items"]


def _terms(query):
    terms = []
    for part in shlex.split(query.casefold()):
        sep = "=" if "=" in part else ":"
        key, op, value = part.partition(sep)
        key = _ALIASES.get(key, key)
        if op and key not in _COLUMNS and key not in ("notes", "founder", "sourceuid"):
            raise ValueError(f"Unknown filter: {key}. Press ? for fields.")
        terms.append(("sourceUid" if key == "sourceuid" else key, op, value if op else part))
    return terms


def _matches(row, terms):
    for key, op, value in terms:
        field = row.get(key) if op else list(row.values())
        values = field if isinstance(field, list) else [field]
        texts = (display(v).casefold() for v in values)
        if not any(value == t if op == "=" else value in t for t in texts):
            return False
    return True


class ArchiveScreen(Screen[list[str] | None]):
    """Persistent historical instance picker shared by home and the campaign wizard."""

    DEFAULT_CSS = """
    ArchiveScreen #archive-title { text-style: bold; color: $accent; height: 1; }
    ArchiveScreen #archive-query { height: 2; }
    ArchiveScreen #archive-grid { height: 1fr; }
    ArchiveScreen #archive-add { width: 100%; }
    ArchiveScreen #archive-info { height: 2; background: $panel; }
    ArchiveScreen.mono, ArchiveScreen.mono Static, ArchiveScreen.mono DataTable {
        background: black; color: white; }
    ArchiveScreen.mono DataTable > .datatable--cursor { background: white; color: black; }
    """
    BINDINGS: ClassVar = [
        ("escape", "dismiss", "Back"),
        ("question_mark", "help_panel", "Help"),
        ("slash", "search", "Find"),
        ("s", "sort", "Sort"),
        ("r", "reload", "Reload"),
        ("left_square_bracket", "page(-1)", "Prev"),
        ("right_square_bracket", "page(1)", "Next"),
        ("space", "pick('one')", "Pick"),
        ("a", "pick('all')", "All matches"),
        ("u", "pick('survivor')", "Survivors"),
        ("p", "pick('pareto')", "Pareto"),
        ("l", "pick('lineage')", "Lineages"),
        ("d", "pick('cluster')", "Distinct"),
        ("b", "basket", "Basket"),
        ("x", "clear_picks", "Clear"),
        ("g", "add", "Generation 0"),
        ("f", "edit('favorite')", "Favorite"),
        ("k", "edit('preserve')", "Keep"),
        ("n", "edit('notes')", "Notes"),
        ("t", "edit('tags')", "Tags"),
        ("m", "edit('name')", "Rename"),
        ("c", "compare", "Compare"),
        ("y", "view('export')", "YAML"),
        ("o", "view('tree')", "Graph"),
        ("h", "view('lineage')", "Ancestry"),
        ("i", "view('inspect')", "Inspect"),
    ]

    def __init__(self, capacity: int):
        super().__init__()
        self.capacity = capacity
        self.records: dict[str, dict] = {}
        self.picks: list[str] = []
        self.matches: list[dict] = []
        self.page_rows: list[dict] = []
        self.page_number = 0
        self.sort_key = "uid"
        self.reverse = False
        self.query_text = ""
        self.basket_only = False
        self.ready = False

    def compose(self) -> ComposeResult:
        yield Static("Genetic archive • loading…", id="archive-title", markup=False)
        yield Static(id="archive-query", markup=False)
        yield DataTable(id="archive-grid", fixed_columns=1, zebra_stripes=True)
        yield Static(id="archive-info", markup=False)
        yield Button("G  Add selected genomes to Generation 0", id="archive-add", variant="primary")
        yield Static(
            "Space pick • Enter inspect • / filter • S sort • [ ] pages • B basket • ? help",
            markup=False,
        )
        yield Static("U survivors • P Pareto • L lineages • D distinct • C compare • Esc back")

    def on_mount(self):
        self.set_class(getattr(self.app, "mono", False), "mono")
        self.grid = self.query_one(DataTable)
        self.grid.add_columns(*_COLUMNS.values())
        self.grid.focus()
        self.action_reload()

    def _info(self, text):
        self.query_one("#archive-info", Static).update(text)

    def action_reload(self):
        self.ready = False
        self._info("Reading archive…")
        self.run_worker(self._load(), exclusive=True)

    async def _load(self):
        try:
            self.records, self.picks = await asyncio.to_thread(_index)
            self.ready = True
            self._refresh_rows()
            self._info("F favorite • N notes • T tags • M rename • H ancestry • O graph • Y YAML")
        except (ValueError, OSError) as exc:
            self._info(f"{exc} • R to retry")

    def _current(self):
        if self.ready and self.page_rows:
            return self.page_rows[self.grid.cursor_row]
        self._info("No individual here. Use / to change filters or R to refresh.")
        return None

    def _refresh_rows(self):
        picked = set(self.picks)
        terms = _terms(self.query_text)
        rows = []
        for row in self.records.values():
            row["selected"] = row["uid"] in picked
            if (not self.basket_only or row["selected"]) and _matches(row, terms):
                rows.append(row)
        key = self.sort_key
        present = [r for r in rows if r[key] is not None]

        def order(row):
            value = row[key]
            return (0, value) if isinstance(value, (float, int)) else (1, display(value).casefold())

        self.matches = sorted(present, key=order, reverse=self.reverse) + [
            r for r in rows if r[key] is None
        ]
        pages = max(1, (len(rows) + _PAGE - 1) // _PAGE)
        self.page_number = max(0, min(self.page_number, pages - 1))
        start = self.page_number * _PAGE
        self.page_rows = self.matches[start : start + _PAGE]
        pos = self.grid.cursor_coordinate
        self.grid.clear()
        for row in self.page_rows:
            values = dict(
                row, selected="[x]" if row["selected"] else "[ ]", name=row["name"] or row["id"]
            )
            self.grid.add_row(
                *(cell(values[k], 64 if k == "genome" else 26) for k in _COLUMNS), key=row["uid"]
            )
        self.grid.move_cursor(row=min(pos.row, max(0, len(self.page_rows) - 1)), column=pos.column)
        remaining = self.capacity - len(picked)
        space = f"{remaining} remaining" if remaining >= 0 else f"{-remaining} over capacity"
        self.query_one("#archive-title", Static).update(
            f"Genetic archive  •  {len(picked)}/{self.capacity} founders  •  {space}"
        )
        scope = "Basket" if self.basket_only else "Archive"
        self.query_one("#archive-query", Static).update(
            f"{scope}: {len(rows)} matches • page {self.page_number + 1}/{pages} • {key} {'↓' if self.reverse else '↑'}\nFilter: {self.query_text or 'all'}"
        )

    def action_help_panel(self):
        self.app.push_screen(Details("Archive controls", _HELP))

    def action_search(self):
        def apply(value):
            if value is not None:
                try:
                    _terms(value)
                except ValueError as exc:
                    self._info(str(exc))
                    return
                self.query_text = value
                self.page_number = 0
                self._refresh_rows()

        self.app.push_screen(
            _Edit("Search / filters, e.g. campaign:pilot survivor:true", self.query_text), apply
        )

    def action_sort(self, index=None):
        key = list(_COLUMNS)[self.grid.cursor_column if index is None else index]
        self.reverse = not self.reverse if self.sort_key == key else False
        self.sort_key = key
        self.page_number = 0
        self._refresh_rows()

    def on_data_table_header_selected(self, event):
        self.action_sort(event.column_index)

    async def on_data_table_cell_selected(self, event):
        await self.action_view("inspect")

    def action_page(self, delta):
        self.page_number += delta
        self._refresh_rows()
        self.grid.move_cursor(row=0)

    def action_basket(self):
        self.basket_only = not self.basket_only
        self.page_number = 0
        self._refresh_rows()

    def _save(self, ids):
        if not self.ready:
            return
        try:
            self.picks = api("basket", ids=list(dict.fromkeys(ids)))["items"]
        except ValueError as exc:
            self._info(str(exc))
            return
        self._refresh_rows()
        self._info(
            f"Basket saved: {len(self.picks)} individuals • B toggles basket view • X clears"
        )

    def action_clear_picks(self):
        self.app.push_screen(
            _Edit("Type CLEAR to empty the saved basket", ""),
            lambda v: self._save([]) if v == "CLEAR" else None,
        )

    def action_pick(self, mode):
        current = self._current()
        if not current:
            return
        uid = current["uid"]
        if mode == "one":
            self._save(
                [x for x in self.picks if x != uid] if uid in self.picks else [*self.picks, uid]
            )
            return
        rows = self.matches
        if mode in ("survivor", "pareto"):
            rows = [
                r for r in self.records.values() if r["campaign"] == current["campaign"] and r[mode]
            ]
        if mode in ("lineage", "cluster"):
            representatives: dict[str, dict] = {}
            for row in rows:
                if row[mode] not in (None, "", []):
                    representatives.setdefault(display(row[mode]), row)
            rows = list(representatives.values())
        if rows:
            self._save([*self.picks, *(r["uid"] for r in rows)])
        else:
            self._info(f"No recorded {mode} matches.")

    def action_add(self):
        if not self.ready or not self.picks or len(self.picks) > self.capacity:
            self._info(f"Select between 1 and {self.capacity} founders before adding.")
        elif any(uid not in self.records for uid in self.picks):
            self._info("Basket includes missing records. Refresh or clear the basket first.")
        else:
            self.dismiss(list(self.picks))

    def on_button_pressed(self, event):
        event.stop()
        self.action_add()

    def action_edit(self, key):
        row = self._current()
        if not row:
            return

        def save(value):
            if value is None:
                return
            if key == "tags":
                value = [s.strip() for s in value.split(",") if s.strip()]
            try:
                updated = api("annotate", uid=row["uid"], **{key: value})
                self.records[row["uid"]] = _record(
                    updated if "uid" in updated else api("inspect", uid=row["uid"])
                )
                self._refresh_rows()
                self._info(f"Saved {key} • {row['uid']}")
            except ValueError as exc:
                self._info(str(exc))

        if key in ("favorite", "preserve"):
            save(not row[key])
        else:
            value = row[key] or ""
            if key == "tags":
                value = ", ".join(value)
            self.app.push_screen(
                _Edit("Tags, comma separated" if key == "tags" else key.title(), value), save
            )

    async def action_compare(self):
        ids = list(self.picks)
        if len(ids) < 2 and (row := self._current()) and row["uid"] not in ids:
            ids.append(row["uid"])
        if not ids:
            return
        try:
            result = await asyncio.to_thread(api, "compare", ids=ids)
            rows = list(result["items"])
            if result.get("incumbent"):
                rows.append(dict(uid="Incumbent", genes=result["incumbent"]))
            notice = result.get("notice", "Historical training results • contexts may differ")
            self.app.push_screen(_Compare(rows, notice))
        except ValueError as exc:
            self._info(str(exc))

    async def action_view(self, action):
        if not (row := self._current()):
            return
        try:
            result = await asyncio.to_thread(api, action, uid=row["uid"])
            if action == "tree":
                self.app.open_url(Path(result["path"]).resolve().as_uri())
            self.app.push_screen(Details(f"{action} • {row['uid']}", result))
        except (OSError, ValueError) as exc:
            self._info(str(exc))
