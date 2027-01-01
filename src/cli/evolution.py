"""Offline evolution workbench. Only a bare, interactive invocation opens Textual."""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import sys
from contextlib import redirect_stdout

_PRESETS = ("quick", "balanced", "continuity", "manual", "experimental", "custom")

_EXAMPLES = """Examples:
  make auto-tune ARGS="plan --preset quick"
  make auto-tune ARGS="run --preset balanced --headless --detach"
  make auto-tune ARGS="archive survivors --campaign run-001"
  make auto-tune ARGS="plan --from-campaign run-001 --source pareto"
  make auto-tune ARGS="compare --ids run-001/F/42/B27,run-001/F/7/B23"

Use COMMAND --help for options. Headless commands print JSON; diagnostics go
on stderr. DI_EVOLUTION_HOME selects the research store. For the separate
legacy optimizer use make auto-tune AUTO_DAYS=90 RESEARCH_ONLY=1."""


class _Parser(argparse.ArgumentParser):
    def __init__(self, **kwargs):
        # Absent flags must not overwrite presets, including false and zero values.
        super().__init__(allow_abbrev=False, argument_default=argparse.SUPPRESS, **kwargs)


def _csv(text: str) -> list[str]:
    values = [v.strip() for v in text.split(",")]
    if not all(values):
        raise argparse.ArgumentTypeError("expected a nonempty comma-separated list")
    return values


def _seeds(text: str) -> list[int]:
    return [int(v) for v in _csv(text)]


def _weights(text: str) -> list[float]:
    return [float(v) for v in _csv(text)]


def _mapping(text: str) -> dict:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f"expected a JSON object: {exc}") from exc
    if not isinstance(data, dict):
        raise argparse.ArgumentTypeError("expected a JSON object")
    return data


def _campaign(p):
    base = p.add_mutually_exclusive_group()
    base.add_argument("--preset", help=", ".join(_PRESETS) + " or saved name (default: quick)")
    base.add_argument("--clone", metavar="ID", help="start from another campaign's settings")
    p.add_argument("--id", help="new campaign ID; generated if omitted from settings")
    p.add_argument("--description")
    p.add_argument(
        "--dataset", help="registered training dataset; max picks the longest eligible history"
    )
    p.add_argument("--start", metavar="YYYY-MM-DD")
    p.add_argument("--end", metavar="YYYY-MM-DD")
    p.add_argument("--arms", type=_csv, help="comma-separated; e.g. D,F for matched starts")
    p.add_argument("--seeds", type=_seeds, help="comma-separated unique integer RNG seeds")

    g = p.add_argument_group("generation zero")
    g.add_argument(
        "--founder", dest="files", action="append", metavar="YAML", help="repeat to add files"
    )
    g.add_argument(
        "--founders-dir",
        dest="files",
        action="append",
        metavar="DIR",
        help="add all YAML strategies in DIR (repeatable)",
    )
    g.add_argument(
        "--from-archive", action="extend", type=_csv, help="comma-separated UIDs or genome IDs"
    )
    g.add_argument("--from-basket", action="store_true", help="add the current archive basket")
    g.add_argument("--from-campaign", metavar="ID", help="add archived founders by selection rule")
    g.add_argument(
        "--source",
        choices=("survivors", "pareto", "champions", "distinct"),
        help="default: survivors",
    )
    g.add_argument(
        "--project",
        action=argparse.BooleanOptionalAction,
        help="explicitly project imported settings onto the search space",
    )
    g.add_argument("--assignment", choices=("balanced", "manual", "random", "lineage", "source"))
    g.add_argument(
        "--placements", type=_mapping, metavar="JSON", help="founder name to zero-based island"
    )
    mix = g.add_mutually_exclusive_group()
    mix.add_argument(
        "--population",
        dest="allocation",
        choices=("cold", "incumbent", "manual", "survivor", "pareto", "hybrid", "custom"),
        help="founder composition preset",
    )
    mix.add_argument(
        "--allocation",
        type=_mapping,
        metavar="JSON",
        help="incumbent/manual/archive/variant/random/broad counts or percentages",
    )
    g.add_argument(
        "--fields",
        type=_mapping,
        metavar="JSON",
        help="dotted field to freeze, evolve, pinned number/boolean or [low,high]",
    )

    g = p.add_argument_group("population and operators")
    g.add_argument("--islands", type=int)
    g.add_argument("--capacity", type=int, help="residents per island")
    g.add_argument("--rounds", type=int, help="offspring generations")
    g.add_argument("--batch", type=int, help="total offspring per generation per arm and seed")
    g.add_argument(
        "--roles", type=_csv, help="one per island: Refine,Combine,Explore,Mixed,Standard"
    )
    g.add_argument("--interval", type=int, help="migration interval in generations")
    g.add_argument("--isolation", type=int, help="initial isolated generations")
    g.add_argument("--migrants", type=int)
    g.add_argument("--selection", choices=("crowding", "crowdingSlot"))
    g.add_argument("--tournament", type=int, help="parent tournament size")
    g.add_argument("--cross-mode", choices=("uniform", "block"))
    g.add_argument("--crossover", type=float, help="crossover probability")
    g.add_argument("--mutation", type=float, help="mutation probability")
    g.add_argument("--weights", type=_weights, metavar="SMALL,JOINT,LARGE", help="mutation weights")
    g.add_argument("--magnitude", type=float, help="mutation magnitude")
    g.add_argument("--boolean", type=float, help="boolean flip probability")
    g.add_argument("--integer", type=int, help="integer mutation step")
    g.add_argument("--immigrants", type=float, help="random immigrant fraction")

    g = p.add_argument_group("resources and retention")
    g.add_argument("--workers", type=int)
    g.add_argument("--limit", type=int, help="simulator call cap, not proposal slots")
    g.add_argument("--seconds", type=int, help="wall clock budget")
    g.add_argument("--retries", type=int)
    g.add_argument(
        "--cache", action=argparse.BooleanOptionalAction, help="reuse exact-context evaluations"
    )
    g.add_argument("--interaction-budget", type=int, help="separate interaction analysis budget")
    g.add_argument("--finalists", type=int)
    g.add_argument("--retention", type=_csv, help="comma-separated archive retention rules")


def _individual(p):
    p.add_argument("--uid", "--genome", required=True, help="campaign/arm/seed/member or genome ID")


def _archive(p):
    sub = p.add_subparsers(required=True, metavar="OPERATION")
    for name, help_text in (
        ("list", "filter and page archived individuals"),
        ("survivors", "list final survivors"),
        ("pareto", "list Pareto members"),
    ):
        view = sub.add_parser(name, help=help_text)
        view.set_defaults(action="archive")
        if name != "list":
            view.set_defaults(**{"survivor" if name == "survivors" else "pareto": True})
        for flag in (
            "campaign",
            "arm",
            "genome",
            "search",
            "tag",
            "lineage",
            "validation",
            "optimizer",
            "date",
            "cluster",
        ):
            view.add_argument("--" + flag)
        for flag in ("seed", "island", "generation"):
            view.add_argument("--" + flag, type=int)
        view.add_argument("--favorite", action=argparse.BooleanOptionalAction)
        view.add_argument("--sort", default="uid", help="field name; use --sort=-bp for descending")
        view.add_argument("--limit", type=int, default=100)
        view.add_argument("--offset", type=int, default=0)

    for name, help_text in (
        ("inspect", "show an individual"),
        ("lineage", "trace family links"),
        ("annotate", "edit user metadata only"),
    ):
        item = sub.add_parser(name, help=help_text)
        item.set_defaults(action=name)
        _individual(item)
        if name == "annotate":
            item.add_argument("--name")
            item.add_argument("--notes")
            item.add_argument("--tags", type=_csv)
            item.add_argument("--favorite", action=argparse.BooleanOptionalAction)
            item.add_argument("--preserve", action=argparse.BooleanOptionalAction)

    basket = sub.add_parser("basket", help="read or replace the founder basket")
    basket.set_defaults(action="basket")
    edit = basket.add_mutually_exclusive_group()
    edit.add_argument("--ids", type=_csv, help="replace with these UIDs or genome IDs")
    edit.add_argument("--clear", action="store_const", const=[], dest="ids")
    sub.add_parser("storage", help="show storage usage").set_defaults(action="storage")
    clean = sub.add_parser("cleanup", help="preview trace cleanup")
    clean.set_defaults(action="cleanup")
    clean.add_argument(
        "--apply", action="store_true", help="prune eligible archive traces instead of previewing"
    )
    for name, help_text in (
        ("backup", "snapshot the archive"),
        ("restore", "restore into an empty archive"),
        ("import", "import historical research evidence"),
    ):
        op = sub.add_parser(name, help=help_text)
        op.set_defaults(action="import_history" if name == "import" else name)
        op.add_argument("--path", required=True)
        if name == "import":
            op.add_argument("--version", choices=("v2", "v3", "v4"), default="v4")


def _parser():
    parser = _Parser(
        prog="evolution",
        description="Evolution workbench: retrospective training only. No trades or production changes.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=_EXAMPLES,
    )
    sub = parser.add_subparsers(dest="action", required=True, metavar="COMMAND")
    for name, help_text in (
        ("plan", "preview founders, cost and reproduction command without simulation"),
        ("run", "forecast and launch a training campaign"),
        ("save", "save a named settings preset without training"),
    ):
        p = sub.add_parser(name, help=help_text, description=help_text)
        _campaign(p)
        if name == "save":
            p.add_argument("--name", required=True)
        if name == "run":
            p.add_argument(
                "--allow-partial",
                action="store_true",
                help="accept a call cap below the pre-retry forecast",
            )
            p.add_argument("--expected", help="require this preview signature before launch")
            p.add_argument("--detach", action="store_true", help="run in an independent worker")
            p.add_argument(
                "--headless", action="store_true", help="explicit noninteractive mode (default)"
            )
    for name, help_text in (
        ("resume", "continue an interrupted campaign"),
        ("attach", "read one committed snapshot; does not start workers"),
        ("replay", "export an offline replay"),
        ("browser", "start a read-only local viewer and return its URL"),
        ("validation", "report validation eligibility, not certification"),
        ("clone", "show reusable settings for a new campaign"),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--id", required=True)
        if name == "resume":
            p.add_argument("--detach", action="store_true")
        if name == "browser":
            p.add_argument("--port", type=int)
    sub.add_parser("datasets", help="available training calendars, longest first")
    standard = sub.add_parser(
        "standard", help="Preview standard tuning; --expected SIGNATURE starts the reviewed plan"
    )
    for field in ("dataset", "start", "end", "profile", "effort", "expected"):
        standard.add_argument("--" + field)
    sub.add_parser("standard-status", help="Recent standard searches").add_argument("--id")
    sub.add_parser("home", help="show store and dataset status")
    sub.add_parser("history", help="list campaigns and summaries")
    sub.add_parser("fields", help="list eligible genome fields, bounds and dependencies")
    sub.add_parser("presets", help="list saved preset names")
    sub.add_parser("load", help="show a saved or built-in preset").add_argument(
        "--name", required=True
    )
    _archive(
        sub.add_parser("archive", help="browse, annotate, import or back up historical evidence")
    )
    compare = sub.add_parser(
        "compare", help="compare campaign trajectories or archived individuals"
    )
    choice = compare.add_mutually_exclusive_group(required=True)
    choice.add_argument("--id", help="campaign ID")
    choice.add_argument(
        "--ids",
        "--genome",
        "--uid",
        type=_csv,
        action="extend",
        help="comma-separated archive identities",
    )
    for name, help_text in (
        ("tree", "render an ancestry graph"),
        ("export", "export research YAML and evidence"),
        ("interactions", "plan or measure interactions"),
    ):
        p = sub.add_parser(name, help=help_text)
        _individual(p)
        if name == "interactions":
            p.add_argument(
                "--budget",
                type=int,
                default=0,
                help="separate simulator call cap (default 0: plan only)",
            )
    return parser


def _options(kw, *, saving=False):
    from research.evolution.service import api, defaults

    preset = kw.pop("preset", "quick")
    if "clone" in kw:
        options = api("clone", id=kw.pop("clone"))["options"]
    elif preset in _PRESETS:
        # The planner distinguishes omitted settings (e.g. single-population
        # controls) from explicit overrides. Save full drafts for the TUI.
        options = defaults(preset) if saving else {"preset": preset}
    else:
        options = api("load", name=preset)["options"]
    if kw.pop("from_basket", False):
        selected = api("basket")["items"]
        if not selected:
            raise ValueError("The archive basket is empty")
        kw.setdefault("from_archive", []).extend(selected)
    for key in ("files", "from_archive"):
        if key in kw:
            kw[key] = [*options.get(key, []), *kw[key]]
    draft = options | kw
    if saving:
        # Store sources in the same editable fields shown by the TUI. Resolve
        # campaign membership through the planner, never by ranking rows here.
        if "from_archive" in draft:
            draft["archive"] = [*draft.get("archive", []), *draft.pop("from_archive")]
        if "from_campaign" in draft or "source" in draft:
            resolved = api("plan", options=draft)["options"]
            return resolved | {"id": draft.get("id", "")}
    return draft


def _dispatch(action, **kw):
    from research.evolution.service import api

    if action == "archive":
        page = {k: kw.pop(k) for k in ("sort", "limit", "offset")}
        return api("archive", filters=kw, **page)
    if action == "save":
        name = kw.pop("name")
        return api("save", name=name, options=_options(kw, saving=True))
    if action not in ("plan", "run"):
        if action == "interactions" and kw["budget"] > 0:
            print(
                f"Interaction budget: {kw['budget']} simulator calls", file=sys.stderr, flush=True
            )
        return api(action, **kw)

    kw.pop("headless", None)
    detach = kw.pop("detach", False)
    expected = kw.pop("expected", None)
    allow_partial = kw.pop("allow_partial", False)
    # The service's reproduction command uses a content-addressed preset.
    # Recheck its identity if replaying verbatim, before spending any calls.
    replay = (
        re.fullmatch(r"preview-([0-9a-f]{16})", kw["preset"]) if kw.keys() == {"preset"} else None
    )
    preview = api("plan", options=_options(kw))
    if action == "plan":
        return preview
    if (expected is not None and expected != preview["signature"]) or (
        replay and not preview["signature"].startswith(replay[1])
    ):
        raise ValueError("Preview changed; inspect a new plan before launching")
    print(
        f"{preview['id']} forecast: {json.dumps(preview['forecast'])}", file=sys.stderr, flush=True
    )
    for warning in preview["warnings"]:
        print(warning, file=sys.stderr, flush=True)
    return api(
        "run",
        options=preview["options"],
        expected=preview["signature"],
        detach=detach,
        allow_partial=allow_partial,
    )


def main(argv=None) -> None:
    args = sys.argv[1:] if argv is None else argv
    parser = _parser()
    try:
        if not args:
            from cli.run_dashboard import dashboard_enabled

            if os.environ.get("CI") or not dashboard_enabled():
                parser.print_help()
                return
            from cli.evolution_tui import main as tui

            tui()
            return
        if len(args) == 2 and args[0] == "--make-args":
            args = shlex.split(args[1]) or ["--help"]
        parsed = parser.parse_args(args)
        with redirect_stdout(sys.stderr):
            result = _dispatch(**vars(parsed))
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, OSError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
