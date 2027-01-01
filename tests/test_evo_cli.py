"""CLI and Make compatibility, with a temporary archive and no simulation workers."""

import csv
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from cli import evolution
from research.evolution import service, worker

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    home = tmp_path / "store"
    monkeypatch.setenv("DI_EVOLUTION_HOME", str(home))
    monkeypatch.setattr(worker, "describe", lambda *_: dict(start="2021-01-04", end="2024-12-31"))
    monkeypatch.setattr(worker, "load", lambda *_: pytest.fail("unexpected panel load"))
    monkeypatch.setattr(service, "_launch", Mock(side_effect=AssertionError("unexpected worker")))
    return home


@pytest.fixture
def invoke(capsys):
    def call(*args):
        evolution.main(list(args))
        return json.loads(capsys.readouterr().out)

    return call


def make(*flags, **env):
    environment = os.environ.copy()
    for (
        name
    ) in "AUTO_DAYS PRESET MODE SCOPE APPLY LLM RESEARCH_ONLY ARGS MAKEFLAGS MAKEOVERRIDES".split():
        environment.pop(name, None)
    # Even if a route regresses, the test must not invoke a tuner.
    return subprocess.run(
        ["make", "auto-tune", "DI=false", *flags],
        env=environment | env,
        cwd=ROOT,
        text=True,
        capture_output=True,
        stdin=subprocess.DEVNULL,
        timeout=30,
    )


def test_bare_make_in_pipe_is_help_and_no_work(isolated):
    result = make(ARGS="run --headless")  # ambient ARGS is not an explicit launch
    assert result.returncode == 0, result.stderr
    assert "plan --preset quick" in result.stdout
    assert not isolated.exists()


def test_make_preserves_quoted_arguments_and_json(isolated):
    description = "Lukas' test; not shell syntax | spaces"
    fields = {"candidate_selection.min_quality_score": [0.1, 0.2]}
    args = [
        "save",
        "--name",
        "example",
        "--description",
        description,
        "--fields",
        json.dumps(fields),
    ]
    result = make("ARGS=" + shlex.join(args))
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["name"] == "example"
    options = json.loads((isolated / "presets/example.json").read_text())
    assert options["description"] == description and options["fields"] == fields


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        (["AUTO_DAYS=90"], "90"),
        (["PRESET="], "90"),
        (["SCOPE=overall_strategy"], "90 --scope overall_strategy"),
        (["MODE=liquid_universe_full"], "90 --mode liquid_universe_full"),
        (["RESEARCH_ONLY=1"], "90 --research-only"),
        (["APPLY=1"], "90 --apply"),  # legacy CLI continues to reject this
        (["LLM=1"], "90 --llm-review"),
        (
            ["AUTO_DAYS=180", "PRESET=p", "SCOPE=ignored", "RESEARCH_ONLY=1", "APPLY=1", "LLM=1"],
            "180 --scope active_sleeve_compounding --preset p --research-only",
        ),
    ],
)
def test_explicit_legacy_make_invocation_is_unchanged(flags, expected):
    result = make("-n", *flags)
    assert result.returncode == 0, result.stderr
    command = " ".join(result.stdout.replace("\\\n", " ").split())
    assert command.endswith("false auto-tune " + expected)
    assert "evolution" not in command


def test_legacy_environment_and_mixed_mode_guard():
    assert "false auto-tune 121" in make("-n", AUTO_DAYS="121").stdout
    result = make("-n", "ARGS=plan", "PRESET=quick")
    assert result.returncode and "not both" in result.stderr


def test_only_interactive_bare_invocation_opens_tui(monkeypatch, capsys, isolated):
    from cli import run_dashboard

    tui = Mock()
    monkeypatch.setitem(sys.modules, "cli.evolution_tui", SimpleNamespace(main=tui))
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("DAILY_INVESTOR_PLAIN", raising=False)
    monkeypatch.delenv("DAILY_INVESTOR_TUI", raising=False)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setitem(sys.modules, "textual", SimpleNamespace())
    assert run_dashboard.dashboard_enabled()
    evolution.main([])
    evolution.main(["history"])
    monkeypatch.setenv("CI", "true")
    evolution.main([])
    monkeypatch.delenv("CI")
    monkeypatch.setenv("DAILY_INVESTOR_TUI", "0")
    evolution.main([])
    tui.assert_called_once_with()
    # Python 3.14 colors the usage line when the streams report a TTY.
    assert capsys.readouterr().out.count("plan --preset quick") == 2
    assert not isolated.exists()


def test_preview_command_replays_exact_manifest_with_forecast_first(
    invoke, capsys, isolated, monkeypatch
):
    plan = invoke("plan", "--preset", "quick")
    assert plan["options"] == service.defaults() | {"id": plan["id"]}
    assert len(plan["founders"]["42"]) == 24 and plan["forecast"]["slots"] == 120
    assert not (isolated / "campaigns").exists()
    make_args = shlex.split(plan["command"])[2].removeprefix("ARGS=")
    launches = []

    def launch(path, resume, detach):
        assert "forecast" in capsys.readouterr().err
        launches.append((path.name, resume, detach))
        return {"id": path.name}

    monkeypatch.setattr(service, "_launch", launch)
    evolution.main(["--make-args", make_args])
    assert json.loads(capsys.readouterr().out) == {"id": plan["id"]}
    manifest = isolated / "campaigns" / plan["id"] / "manifest.json"
    assert json.loads(manifest.read_text())["signature"] == plan["signature"]
    assert launches == [(plan["id"], False, False)]
    # A stubbed launcher never creates the writer lock or a worker PID.
    assert invoke("attach", "--id", plan["id"])["status"] == "prepared"
    assert invoke("compare", "--id", plan["id"])["summary"] == []
    assert invoke("clone", "--id", plan["id"])["options"]["id"] == ""
    assert len(launches) == 1


def test_custom_schedule_cannot_accidentally_exhaust_quick_budget(
    invoke, capsys, monkeypatch, isolated
):
    flags = ["--id", "two-seeds", "--seeds", "17,19", "--rounds", "10", "--limit", "160"]
    preview = invoke("plan", *flags)
    f = preview["forecast"]
    assert f["slots"] == 288 and f["upper"] > f["limit"]
    with pytest.raises(SystemExit):
        evolution.main(["run", *flags])
    assert "--allow-partial" in capsys.readouterr().err
    assert not (isolated / "campaigns").exists()
    launch = Mock(return_value={"id": "two-seeds"})
    monkeypatch.setattr(service, "_launch", launch)
    invoke("run", *flags, "--allow-partial")
    launch.assert_called_once()
    assert service._manifest(isolated / "campaigns/two-seeds")["limit"] == 160


def test_wrong_day_variable_explains_auto_tune():
    result = make("TUNE_DAYS=3650")
    assert result.returncode and "TUNE_DAYS" in result.stderr and "AUTO_DAYS" in result.stderr


def test_exhausted_campaign_shows_cause_and_rejects_resume(isolated, monkeypatch):
    plan = service.api("plan", options={"id": "spent"})
    path = isolated / "campaigns/spent"
    path.mkdir(parents=True)
    (path / "manifest.json").write_text(json.dumps(plan))
    (path / "ledger.sqlite").touch()
    monkeypatch.setattr(service, "events", lambda p: [])
    monkeypatch.setattr(service, "project", lambda _: dict(status="failed", stats={"remaining": 0}))
    monkeypatch.setattr(
        service,
        "_status",
        lambda p: dict(status="failed", problem="call ceiling reached", stats={"remaining": 0}),
    )
    assert "call ceiling" in service.api("attach", id="spent")["problem"]
    with pytest.raises(ValueError, match=r"[Cc]lone"):
        service.api("resume", id="spent", detach=True)


def test_balanced_launch_and_stale_preview_guard(invoke, capsys, monkeypatch, isolated):
    opts = ["--id", "example", "--preset", "balanced", "--headless", "--detach"]
    with pytest.raises(SystemExit):
        evolution.main(["run", *opts, "--expected", "stale"])
    assert "Preview changed" in capsys.readouterr().err
    assert not (isolated / "campaigns").exists()
    launch = Mock(return_value={"id": "example"})
    monkeypatch.setattr(service, "_launch", launch)
    invoke("run", *opts)
    path = isolated / "campaigns/example"
    launch.assert_called_once_with(path, False, True)
    options = json.loads((path / "manifest.json").read_text())["options"]
    assert options["arms"] == ["D", "F"] and options["seeds"] == [42, 7, 21, 99]
    invoke("resume", "--id", "example")
    launch.assert_called_with(path, True, False)


def test_reproduction_command_fails_closed_if_founder_changed(invoke, capsys, isolated, tmp_path):
    file = tmp_path / "founder.yaml"
    file.write_text("candidate_selection:\n  min_quality_score: 0.11\n")
    plan = invoke("plan", "--founder", str(file))
    file.write_text("candidate_selection:\n  min_quality_score: 0.1\n")
    with pytest.raises(SystemExit):
        evolution.main(["--make-args", shlex.split(plan["command"])[2].removeprefix("ARGS=")])
    assert "Preview changed" in capsys.readouterr().err
    assert not (isolated / "campaigns").exists()


def test_experimental_and_custom_presets(invoke):
    plan = invoke("plan", "--preset", "experimental", "--roles", "Explore,Combine,Refine")
    assert plan["options"]["roles"] == ["Explore", "Combine", "Refine"]
    assert plan["options"]["arms"] == service.defaults("experimental")["arms"]
    custom = invoke("plan", "--preset", "custom", "--population", "cold", "--arms", "A")
    assert custom["options"]["islands"] == 1
    assert {row["source"] for row in custom["founders"]["42"]} == {"broad"}


def test_saved_manual_preset_with_directory_and_typed_overrides(invoke, tmp_path):
    folder = tmp_path / "my strategies"
    folder.mkdir()
    (folder / "alpha.yaml").write_text("candidate_selection:\n  min_quality_score: 0.11\n")
    beta = tmp_path / "beta.yaml"
    beta.write_text("candidate_selection:\n  min_quality_score: 0.1\n")
    settings = {
        "exit_decision.positive_momentum_exit_downgrade": True,
        "exit_decision.positive_pnl_exit_downgrade": "evolve",
    }
    invoke(
        "save",
        "--name",
        "pair",
        "--preset",
        "manual",
        "--founders-dir",
        str(folder),
        "--seeds",
        "8,37",
        "--no-cache",
        "--fields",
        json.dumps(settings),
        "--weights",
        "0,2,0.5",
    )
    assert invoke("presets")["items"] == ["pair"]
    assert invoke("load", "--name", "pair")["options"]["files"] == [str(folder)]
    plan = invoke(
        "plan", "--preset", "pair", "--founder", str(beta), "--workers", "1", "--retries", "0"
    )
    o = plan["options"]
    assert o["preset"] == "manual" and o["fields"] == settings
    assert o["workers"] == 1 and o["retries"] == 0 and o["cache"] is False
    assert o["weights"] == [0, 2, 0.5] and o["seeds"] == [8, 37]
    for rows in plan["founders"].values():
        assert {r["name"] for r in rows if r["source"] == "manual"} == {"alpha", "beta"}


def test_archive_fixture_to_continuity_plan(invoke, tmp_path):
    path = tmp_path / "audit.csv"
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "train_portfolio_bp"])
        for floor in (0.1, 0.11):
            writer.writerow([json.dumps({"candidate_selection.min_quality_score": floor}), 0])
    assert invoke("archive", "import", "--version", "v3", "--path", str(path))["added"] == 2
    a, b = invoke("archive", "list")["items"]
    assert invoke("archive", "inspect", "--genome", a["genome"])["uid"] == a["uid"]
    invoke("archive", "annotate", "--uid", a["uid"], "--tags", "cli,fixture", "--favorite")
    rows = invoke("archive", "list", "--favorite", "--tag", "cli", "--sort=-bp")["items"]
    assert [r["uid"] for r in rows] == [a["uid"]]
    invoke("archive", "basket", "--ids", b["uid"])
    invoke(
        "save",
        "--name",
        "warm",
        "--preset",
        "continuity",
        "--from-archive",
        a["genome"],
        "--from-basket",
    )
    assert invoke("archive", "basket", "--clear")["items"] == []
    assert invoke("load", "--name", "warm")["options"]["archive"] == [a["genome"], b["uid"]]
    plan = invoke("plan", "--preset", "warm")
    assert plan["options"]["archive"] == [a["uid"], b["uid"]]
    assert {r["sourceUid"] for r in plan["founders"]["42"] if r["sourceUid"]} == {
        a["uid"],
        b["uid"],
    }


@pytest.mark.parametrize(
    ("command", "action", "inputs"),
    [
        (
            "archive survivors --campaign run-001",
            "archive",
            dict(
                filters={"campaign": "run-001", "survivor": True}, limit=100, offset=0, sort="uid"
            ),
        ),
        (
            "plan --from-campaign run-001 --source survivors",
            "plan",
            dict(options=dict(preset="quick", from_campaign="run-001", source="survivors")),
        ),
        (
            "plan --from-archive x,y --seeds 42,7,21,99",
            "plan",
            dict(options=dict(preset="quick", from_archive=["x", "y"], seeds=[42, 7, 21, 99])),
        ),
        ("replay --id run-002", "replay", dict(id="run-002")),
        ("export --genome g", "export", dict(uid="g")),
        ("interactions --uid u", "interactions", dict(uid="u", budget=0)),
        ("compare --ids a,b", "compare", dict(ids=["a", "b"])),
        ("tree --uid u", "tree", dict(uid="u")),
        ("archive cleanup", "cleanup", {}),
    ],
)
def test_dispatch_uses_shared_api_once(invoke, monkeypatch, command, action, inputs):
    call = Mock(return_value={})
    monkeypatch.setattr(service, "api", call)
    invoke(*shlex.split(command))
    call.assert_called_once_with(action, **inputs)


@pytest.mark.parametrize(
    "command",
    [
        "run --apply",
        "run --det",
        "run --seeds 42,,99",
        "run --fields []",
        "run --preset unknown",
        "run --from-basket",
        "run --workers 0",
        "resume",
        "attach --id xx --detach",
        "compare --id x --genome y",
    ],
)
def test_rejects_invalid_inputs_without_launch(command, capsys, isolated):
    with pytest.raises(SystemExit) as exc:
        evolution.main(shlex.split(command))
    assert exc.value.code == 2
    messages = capsys.readouterr()
    assert not messages.out and "error:" in messages.err and "Traceback" not in messages.err
    assert not (isolated / "campaigns").exists()
