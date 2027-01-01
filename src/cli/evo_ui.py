"""Shared presentation primitives for the evolution workbench (no optimizer state)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

from rich.text import Text
from textual import events, work
from textual.app import ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen, Screen
from textual.widgets import Input, OptionList, Static
from textual.widgets.option_list import Option


def api(action: str, **kwargs) -> dict:
    from research.evolution.service import api as dispatch

    return dispatch(action, **kwargs)


def defaults(preset: str = "quick") -> dict:
    from research.evolution.service import defaults as make_options

    return make_options(preset)


def show(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, str):
        return value or "—"
    return json.dumps(value, default=str, ensure_ascii=False)


def pretty(value) -> str:
    return json.dumps(value, indent=2, default=str, ensure_ascii=False)


@dataclass
class Row:
    label: str
    select: Callable
    detail: str | Callable[[], str] = ""
    keywords: str = ""


class Prompt(ModalScreen):
    DEFAULT_CSS = """
    Prompt { align: center middle; background: $background 65%; }
    Prompt > Vertical { width: 70; max-width: 96%; height: auto; max-height: 94%;
        padding: 0 1; border: round $accent; background: $surface; overflow-y: auto; }
    Prompt .question { text-style: bold; color: $accent; }
    Prompt .problem { color: $error; height: auto; }
    Prompt .guidance { max-height: 7; overflow-y: auto; }
    Prompt.mono > Vertical, Prompt.mono Static, Prompt.mono Input { color: white; background: black; }
    Prompt.mono > Vertical, Prompt.mono Input:focus { border: double white; }
    """

    def __init__(self, title, value, hint, parse):
        super().__init__()
        self.question, self.value, self.hint, self.parse = title, value, hint, parse

    def compose(self) -> ComposeResult:
        with Vertical():
            yield Static(self.question, markup=False, classes="question")
            yield Static(self.hint, markup=False, classes="guidance")
            yield Input(self.value, id="answer")
            yield Static("", markup=False, classes="problem")
            yield Static("Enter  Apply      Esc  Cancel")

    def on_mount(self):
        self.set_class(getattr(self.app, "mono", False), "mono")

    def on_key(self, event: events.Key):
        if event.key == "escape":
            event.stop()
            self.dismiss()

    def on_input_submitted(self, event: Input.Submitted):
        try:
            value = self.parse(event.value.strip())
        except (TypeError, ValueError, OverflowError) as exc:
            self.query_one(".problem", Static).update(str(exc))
        else:
            self.dismiss(value)


class Page(Screen):
    """A searchable action rail with independently scrollable inspector."""

    DEFAULT_CSS = """
    Page { background: $background; padding: 0 1; }
    Page .mast { height: 1; background: $accent; color: $text-primary; text-style: bold reverse; }
    Page .subtitle { height: auto; max-height: 3; padding: 0 1; color: $text; }
    Page .panes { height: 1fr; }
    Page #rail { width: 1fr; min-width: 36; height: 1fr; padding: 0;
        border: round $panel; background: $surface; scrollbar-size: 1 1; }
    Page #rail:focus, Page #inspect:focus { border: round $accent; }
    Page #rail > .option-list--option-highlighted { text-style: bold reverse; }
    Page #inspect { width: 1fr; height: 1fr; border: round $panel; padding: 0 1;
        background: $surface; scrollbar-size: 1 1; }
    Page #detail { height: auto; }
    Page .keys { height: auto; max-height: 3; color: $accent; text-style: bold; }
    Page.narrow .panes { layout: vertical; }
    Page.narrow #rail, Page.narrow #inspect { width: 100%; min-width: 0; }
    Page.report #rail { display: none; }
    Page.mono, Page.mono #rail, Page.mono #inspect, Page.mono Static {
        background: black; color: white; }
    Page.mono #rail:focus, Page.mono #inspect:focus { border: double white; }
    Page.mono #rail > .option-list--option-highlighted { color: black; background: white; text-style: bold; }
    """
    keys = "↑↓ Move   Enter/Space Select   Tab Panel   / Filter   ? Help   Esc Back"
    help_text = (
        "Use arrows, Home/End and PgUp/PgDn to move. Click a row or press Enter. "
        "Tab to read long details. Press / to filter by text, Esc to clear the filter "
        "or return. No training starts from browsing or planning."
    )

    def __init__(self, title="", rows=(), subtitle="", detail=""):
        super().__init__()
        self.heading, self.subtitle_text = title, subtitle
        self.rows = list(rows)
        self.overview = detail
        self.visible_rows = []
        self.filter_text = ""
        self.busy = False
        self.report_only = not rows and bool(detail)

    def compose(self) -> ComposeResult:
        yield Static("", classes="mast", markup=False)
        yield Static("", classes="subtitle", markup=False)
        with Horizontal(classes="panes"):
            yield OptionList(id="rail")
            with VerticalScroll(id="inspect", can_focus=True):
                yield Static("", id="detail", markup=False)
        yield Static("", classes="keys", markup=False)

    def on_resize(self, event: events.Resize):
        self.set_class(event.size.width < 74, "narrow")

    def on_mount(self):
        self.set_class(getattr(self.app, "mono", False), "mono")
        self.set_class(self.report_only, "report")
        self.draw()
        self.query_one("#inspect" if self.report_only else "#rail").focus()

    @property
    def rail(self):
        return self.query_one("#rail", OptionList)

    def draw(self, index=None):
        self.query_one(".mast", Static).update("  DI   /   " + self.heading)
        self.query_one(".keys", Static).update(
            "↑↓ Scroll    Esc Back" if self.report_only else self.keys
        )
        if index is None:
            index = self.rail.highlighted or 0
        self.visible_rows = [
            r
            for r in self.rows
            if self.filter_text.casefold() in (r.label + " " + r.keywords).casefold()
        ]
        self.rail.set_options(Option(Text(r.label)) for r in self.visible_rows)
        if self.visible_rows:
            self.rail.highlighted = min(index, len(self.visible_rows) - 1)
        self.caption()
        self.inspect_row()

    def caption(self, message=""):
        prefix = (
            f"Filter: {self.filter_text}  ·  {len(self.visible_rows)} matches  ·  Esc clears\n"
            if self.filter_text
            else ""
        )
        self.query_one(".subtitle", Static).update(message or prefix + self.subtitle_text)

    def current(self):
        index = self.rail.highlighted
        if index is not None and index < len(self.visible_rows):
            return self.visible_rows[index]
        return None

    def inspect_row(self):
        row = self.current()
        content = self.overview
        if row and row.detail:
            detail = row.detail() if callable(row.detail) else row.detail
            content = "\n\n".join(filter(None, (content, detail)))
        self.query_one("#detail", Static).update(content or "No matches. Press Esc to return.")
        self.query_one("#inspect").scroll_home(animate=False)

    def on_option_list_option_highlighted(self):
        self.inspect_row()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected):
        if not self.busy and event.option_index < len(self.visible_rows):
            self.invoke(self.visible_rows[event.option_index].select)

    def invoke(self, callback, *args):
        try:
            callback(*args)
        except (ImportError, ValueError, OSError, KeyError) as exc:
            self.report("Cannot continue", str(exc))

    def push(self, screen, callback=None):
        self.app.push_screen(screen, callback)

    def report(self, title, detail):
        self.push(Page(title, detail=detail or "No results."))

    def ask(self, title, value, hint, apply, parse=str):
        def accept(answer):
            if answer is not None:
                self.invoke(apply, answer)

        self.push(Prompt(title, value, hint, parse), accept)

    def confirm(self, word, message, callback):
        def verify(value):
            if value != word:
                raise ValueError(f"Type {word} exactly, or Escape to cancel.")
            return value

        self.ask(
            "Confirm  /  " + word,
            "",
            message + "\nType " + word + " to continue.",
            lambda _: callback(),
            verify,
        )

    def choose(self, title, choices, callback, subtitle=""):
        picker = Page(title, subtitle=subtitle)
        picker.rows = [
            Row(label, partial(picker.dismiss, key), detail) for key, label, detail in choices
        ]
        if not picker.rows:
            self.report(title, "Nothing available yet.")
            return
        self.push(picker, lambda key: self.invoke(callback, key) if key is not None else None)

    def filter(self, text):
        self.filter_text = text
        self.draw(0)

    def back(self):
        self.dismiss()

    def shortcut(self, key):
        pass

    def on_key(self, event: events.Key):
        if self.busy:
            return
        key = event.key
        if key == "escape":
            event.stop()
            if self.filter_text:
                self.filter("")
            else:
                self.back()
        elif key in ("question_mark", "f1") and not self.report_only:
            self.report(self.heading + "  /  Help", self.keys + "\n\n" + self.help_text)
        elif key == "slash" and not self.report_only:
            self.ask(
                "Filter rows",
                self.filter_text,
                "Search labels and keywords. Empty clears.",
                self.filter,
            )
        elif key == "space" and self.rail.has_focus and (row := self.current()):
            self.invoke(row.select)
        else:
            self.invoke(self.shortcut, key)

    def request(self, action, callback=None, **kwargs):
        """Serialize explicit operations. Keep expensive reads off Textual's event loop."""
        if not self.busy:
            self.busy = True
            self.caption(f"{action.capitalize()} in progress…")
            self.dispatch(action, callback, kwargs)

    @work
    async def dispatch(self, action, callback, kwargs):
        try:
            result = await asyncio.to_thread(api, action, **kwargs)
        except (ImportError, ValueError, OSError, RuntimeError) as exc:
            self.report(action.capitalize() + " failed", str(exc))
        else:
            if callback:
                self.invoke(callback, result)
            else:
                self.report(action.capitalize(), pretty(result))
        finally:
            self.busy = False
            if self.is_mounted:
                self.caption()

    def archive(self, capacity, callback):
        from cli.evo_archive import ArchiveScreen

        screen = ArchiveScreen(capacity)
        screen.set_class(self.app.mono, "mono")
        self.push(screen, lambda ids: self.invoke(callback, ids) if ids else None)

    def monitor(self, campaign_id):
        from cli.evo_monitor import MonitorScreen

        self.push(MonitorScreen(campaign_id))

    def launched(self, result):
        # Do not leave a reusable launch button behind the detached observer.
        while len(self.app.screen_stack) > 2:
            self.app.pop_screen()
        campaign_id = result["id"]
        self.app.notify(f"Detached: {campaign_id}. Reconnect from Home.")
        self.monitor(campaign_id)
