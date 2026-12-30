"""
tests/test_backfill_manual_cli.py — `backfill-manual` CLI interface tests.

The engine (`portfolio.manual_actions`) and the cross-broker CSV adapter
(`execution.manual_imports`) are built in parallel lanes, so every test stubs
them via sys.modules injection: these tests pin the CLI's side of the contract
(delegation, flags, dry-run safety) and run with or without the real modules.
CSV parsing/validation itself belongs to the adapter's own tests
(tests/test_manual_imports.py), not here.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import types
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pandas as pd
import pytest

from cli.backfill_manual import DEFAULT_SINCE_DAYS, cmd_backfill_manual
from cli.main import main as cli_main

# ---------------------------------------------------------------------------
# Contract stubs (sys.modules injection — must work before the real modules land)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Fill:
    """Mirrors the execution.fills.BrokerFill contract (frozen dataclass)."""

    order_id: str
    symbol: str
    side: str
    quantity: float
    price: float
    amount: float
    executed_at: str
    source: str


def _fill(**overrides):
    base = dict(
        order_id="rh:1",
        symbol="BRK.B",
        side="buy",
        quantity=0.25,
        price=400.0,
        amount=100.0,
        executed_at="2026-12-01T15:30:00+00:00",
        source="robinhood",
    )
    base.update(overrides)
    return _Fill(**base)


def _scan_frame(fills, classification="manual", match_reason="no ledger match"):
    return pd.DataFrame(
        [{**vars(f), "classification": classification, "match_reason": match_reason} for f in fills]
    )


@pytest.fixture
def manual_actions_stub(monkeypatch):
    mod = types.ModuleType("portfolio.manual_actions")
    mod.scan_calls = []
    mod.backfill_calls = []
    mod.bootstrap_calls = []
    mod.sequence = []  # ordering trace: "bootstrap" / "scan"
    mod.BrokerFill = _Fill
    mod.classification = "manual"  # tests may set e.g. "probable_bot"
    mod.extra_report = {}  # tests may add e.g. skipped_already_processed/errors

    def scan_manual_actions(fills, since=None):
        mod.scan_calls.append({"fills": list(fills), "since": since})
        mod.sequence.append("scan")
        # Mirror the engine contract: `since` drops older fills and the count
        # is reported in attrs (finding 6 — never silently swallowed).
        kept = [f for f in fills if not (since and f.executed_at[:10] < since)]
        frame = _scan_frame(kept, classification=mod.classification)
        frame.attrs["n_dropped_since"] = len(fills) - len(kept)
        return frame

    def backfill_manual_actions(scan_df, *, apply=False, holdings=None):
        mod.backfill_calls.append(
            {
                "apply": apply,
                "holdings": holdings,
                "n": len(scan_df),
                "classifications": list(scan_df.get("classification", [])),
                "match_reasons": list(scan_df.get("match_reason", [])),
            }
        )
        return {
            "n_manual": len(scan_df),
            "skips": [],
            "stores": {
                "manual_actions": {"planned": len(scan_df), "written": len(scan_df) if apply else 0}
            },
            **mod.extra_report,
        }

    def bootstrap_bot_registry_from_run_reports():
        mod.bootstrap_calls.append(True)
        mod.sequence.append("bootstrap")
        return 7

    mod.scan_manual_actions = scan_manual_actions
    mod.backfill_manual_actions = backfill_manual_actions
    mod.bootstrap_bot_registry_from_run_reports = bootstrap_bot_registry_from_run_reports
    mod.load_manual_actions = lambda: pd.DataFrame()
    monkeypatch.setitem(sys.modules, "portfolio.manual_actions", mod)
    return mod


@pytest.fixture
def manual_imports_stub(monkeypatch):
    mod = types.ModuleType("execution.manual_imports")
    mod.calls = []
    mod.result = [_fill(order_id="csv:activity.csv:0", source="csv:activity.csv")]

    def load_fills_from_csv(path, *, broker=None):
        mod.calls.append({"path": path, "broker": broker})
        if isinstance(mod.result, Exception):
            raise mod.result
        return list(mod.result)

    mod.load_fills_from_csv = load_fills_from_csv
    monkeypatch.setitem(sys.modules, "execution.manual_imports", mod)
    return mod


@pytest.fixture
def broker_stub(monkeypatch):
    """Stand-in for src/main.py so the broker path never touches Robinhood."""
    mod = types.ModuleType("main")
    mod.order_history_calls = []
    mod.holdings_calls = []
    mod.fills = [_fill()]
    mod.holdings = {"BRK.B": {"quantity": 0.25}}

    class _Broker:
        def get_order_history(self, since=None):
            mod.order_history_calls.append(since)
            return list(mod.fills)

        def get_holdings(self):
            mod.holdings_calls.append(True)
            return dict(mod.holdings)

    mod._broker = _Broker()
    mod.login = lambda: None
    monkeypatch.setitem(sys.modules, "main", mod)
    return mod


# ---------------------------------------------------------------------------
# CSV path — delegation to the cross-broker adapter (never parsed inline)
# ---------------------------------------------------------------------------


class TestCsvDelegation:
    def test_delegates_path_and_broker_and_pipes_fills_to_scan(
        self, manual_actions_stub, manual_imports_stub, capsys
    ):
        cmd_backfill_manual(
            ["--from-csv", "activity.csv", "--broker", "fidelity", "--since", "2026-01-01"]
        )
        assert manual_imports_stub.calls == [{"path": "activity.csv", "broker": "fidelity"}]
        assert manual_actions_stub.scan_calls == [
            {"fills": manual_imports_stub.result, "since": "2026-01-01"}
        ]
        out = capsys.readouterr().out
        assert "BRK.B" in out and "manual" in out and "no ledger match" in out
        assert "manual: 1" in out  # per-classification summary

    def test_broker_defaults_to_none(self, manual_actions_stub, manual_imports_stub):
        cmd_backfill_manual(["--from-csv", "activity.csv"])
        assert manual_imports_stub.calls == [{"path": "activity.csv", "broker": None}]

    def test_missing_adapter_is_a_clean_error(self, manual_actions_stub, monkeypatch, capsys):
        # None in sys.modules makes `import execution.manual_imports` raise ImportError
        # even once the real module exists — the lanes can land in any order.
        monkeypatch.setitem(sys.modules, "execution.manual_imports", None)
        with pytest.raises(SystemExit) as excinfo:
            cmd_backfill_manual(["--from-csv", "activity.csv"])
        assert excinfo.value.code != 0
        assert "cross-broker import adapter not available — see README" in capsys.readouterr().out
        assert manual_actions_stub.scan_calls == []
        assert manual_actions_stub.backfill_calls == []

    def test_adapter_validation_error_processes_nothing(
        self, manual_actions_stub, manual_imports_stub, capsys
    ):
        manual_imports_stub.result = ValueError("row 3: bad side 'Div'\nrow 5: quantity <= 0")
        with pytest.raises(SystemExit) as excinfo:
            cmd_backfill_manual(["--from-csv", "activity.csv"])
        assert excinfo.value.code != 0
        out = capsys.readouterr().out
        assert "nothing processed" in out and "row 3" in out and "row 5" in out
        assert manual_actions_stub.scan_calls == []
        assert manual_actions_stub.backfill_calls == []

    def test_no_fills_is_a_message_not_a_scan(
        self, manual_actions_stub, manual_imports_stub, capsys
    ):
        manual_imports_stub.result = []
        cmd_backfill_manual(["--from-csv", "activity.csv", "--since", "2026-01-01"])
        assert "No fills found since 2026-01-01" in capsys.readouterr().out
        assert manual_actions_stub.scan_calls == []
        assert manual_actions_stub.backfill_calls == []


# ---------------------------------------------------------------------------
# Dry-run vs --apply
# ---------------------------------------------------------------------------


class TestDryRunSafety:
    def test_dry_run_never_calls_backfill_with_apply_true(
        self, manual_actions_stub, manual_imports_stub, capsys
    ):
        cmd_backfill_manual(["--from-csv", "activity.csv"])
        assert len(manual_actions_stub.backfill_calls) == 1
        assert all(c["apply"] is False for c in manual_actions_stub.backfill_calls)
        out = capsys.readouterr().out
        assert "NOTHING was written" in out
        assert "Manual actions: 1" in out  # planned per-store counts

    def test_dry_run_prints_exact_rerun_command(
        self, manual_actions_stub, manual_imports_stub, capsys
    ):
        cmd_backfill_manual(
            ["--from-csv", "activity.csv", "--broker", "fidelity", "--since", "2026-01-01"]
        )
        out = capsys.readouterr().out
        assert (
            "daily-investor backfill-manual --since 2026-01-01 "
            "--from-csv activity.csv --broker fidelity --apply"
        ) in out

    def test_apply_passes_apply_true_and_prints_written_counts(
        self, manual_actions_stub, manual_imports_stub, capsys
    ):
        cmd_backfill_manual(["--from-csv", "activity.csv", "--apply"])
        assert [c["apply"] for c in manual_actions_stub.backfill_calls] == [True]
        out = capsys.readouterr().out
        assert "Backfill written" in out and "Manual actions: 1" in out
        assert "--apply" not in out.split("Backfill written")[1]  # no rerun hint after apply


# ---------------------------------------------------------------------------
# Report surfacing (F5): skipped/duplicate fills must be visible
# ---------------------------------------------------------------------------


class TestReportSurfacing:
    def test_skipped_already_processed_gets_a_summary_line(
        self, manual_actions_stub, manual_imports_stub, capsys
    ):
        manual_actions_stub.extra_report = {"skipped_already_processed": ["a", "b"]}
        cmd_backfill_manual(["--from-csv", "activity.csv", "--apply"])
        out = capsys.readouterr().out
        assert "2 fill(s) already processed" in out

    def test_no_summary_line_when_nothing_was_skipped(
        self, manual_actions_stub, manual_imports_stub, capsys
    ):
        cmd_backfill_manual(["--from-csv", "activity.csv", "--apply"])
        assert "already processed" not in capsys.readouterr().out

    def test_duplicate_order_id_errors_print_and_fail_the_run(
        self, manual_actions_stub, manual_imports_stub, capsys
    ):
        manual_actions_stub.extra_report = {
            "errors": ["0012 (QQZZ): duplicate order_id within this batch — not processed"]
        }
        with pytest.raises(SystemExit) as excinfo:
            cmd_backfill_manual(["--from-csv", "activity.csv", "--apply"])
        assert excinfo.value.code == 1
        out = capsys.readouterr().out
        assert "duplicate order_id within this batch" in out
        assert "Backfill incomplete" in out

    def test_report_notes_are_printed(self, manual_actions_stub, manual_imports_stub, capsys):
        manual_actions_stub.extra_report = {"notes": ["loss flag added for ZZTQ on 2026-12-20"]}
        cmd_backfill_manual(["--from-csv", "activity.csv", "--apply"])
        assert "Note: loss flag added for ZZTQ on 2026-12-20" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# --bootstrap-registry (registry-only maintenance write, runs before the scan)
# ---------------------------------------------------------------------------


class TestBootstrapRegistry:
    def test_flag_bootstraps_before_the_scan_on_the_csv_path(
        self, manual_actions_stub, manual_imports_stub, capsys
    ):
        cmd_backfill_manual(["--from-csv", "activity.csv", "--bootstrap-registry"])
        assert manual_actions_stub.bootstrap_calls == [True]
        assert manual_actions_stub.sequence[0] == "bootstrap"  # before the scan
        assert "scan" in manual_actions_stub.sequence
        out = capsys.readouterr().out
        assert "7 archived bot order ids persisted" in out
        # Dry run otherwise: only the registry was written.
        assert all(c["apply"] is False for c in manual_actions_stub.backfill_calls)

    def test_flag_works_on_the_broker_path(self, manual_actions_stub, broker_stub, capsys):
        cmd_backfill_manual(["--bootstrap-registry"])
        assert manual_actions_stub.bootstrap_calls == [True]
        assert manual_actions_stub.sequence[0] == "bootstrap"
        assert "7 archived bot order ids persisted" in capsys.readouterr().out

    def test_without_the_flag_no_bootstrap_happens(self, manual_actions_stub, manual_imports_stub):
        cmd_backfill_manual(["--from-csv", "activity.csv"])
        assert manual_actions_stub.bootstrap_calls == []


# ---------------------------------------------------------------------------
# Broker (Robinhood) path
# ---------------------------------------------------------------------------


class TestBrokerPath:
    def test_failed_history_is_not_reported_as_empty(
        self, manual_actions_stub, broker_stub, capsys
    ):
        with patch.object(
            broker_stub._broker,
            "get_order_history",
            side_effect=RuntimeError("History unavailable"),
        ):
            with pytest.raises(SystemExit) as excinfo:
                cmd_backfill_manual(["--apply"])
        assert excinfo.value.code == 1
        assert "History unavailable" in capsys.readouterr().err
        assert not manual_actions_stub.backfill_calls and not broker_stub.holdings_calls

    def test_order_history_receives_since(self, manual_actions_stub, broker_stub):
        cmd_backfill_manual(["--since", "2026-01-01"])
        assert broker_stub.order_history_calls == ["2026-01-01"]
        assert manual_actions_stub.scan_calls[0]["since"] == "2026-01-01"
        assert manual_actions_stub.scan_calls[0]["fills"] == broker_stub.fills

    def test_default_since_is_the_documented_window_back(self, manual_actions_stub, broker_stub):
        before = (
            datetime.now(timezone.utc).date() - timedelta(days=DEFAULT_SINCE_DAYS)
        ).isoformat()
        cmd_backfill_manual([])
        after = (datetime.now(timezone.utc).date() - timedelta(days=DEFAULT_SINCE_DAYS)).isoformat()
        assert broker_stub.order_history_calls[0] in {before, after}

    def test_holdings_fetched_for_dry_run_and_apply(self, manual_actions_stub, broker_stub):
        """Finding 11a: the dry-run previews the same was_loss estimates that
        --apply would write, so holdings are fetched on both paths."""
        cmd_backfill_manual([])
        assert broker_stub.holdings_calls == [True]
        assert manual_actions_stub.backfill_calls[-1]["holdings"] == broker_stub.holdings
        cmd_backfill_manual(["--apply"])
        assert broker_stub.holdings_calls == [True, True]
        assert manual_actions_stub.backfill_calls[-1]["holdings"] == broker_stub.holdings


# ---------------------------------------------------------------------------
# --since semantics (finding 6): broker window vs whole-file CSV import
# ---------------------------------------------------------------------------


class TestSinceSemantics:
    def test_csv_without_since_imports_the_whole_file(
        self, manual_actions_stub, manual_imports_stub, capsys
    ):
        """Probe: /tmp/ma_probe/mixed.csv — the 90-day default is a broker
        window only; a CSV import with no --since must scan every row."""
        manual_imports_stub.result = [
            _fill(order_id="csv:a:0", executed_at="2024-01-05T00:00:00+00:00"),
            _fill(order_id="csv:a:1", executed_at="2026-12-01T15:30:00+00:00"),
        ]
        cmd_backfill_manual(["--from-csv", "activity.csv"])
        assert manual_actions_stub.scan_calls == [
            {"fills": manual_imports_stub.result, "since": None}
        ]
        assert manual_actions_stub.backfill_calls[-1]["n"] == 2
        out = capsys.readouterr().out
        assert "excluded" not in out
        assert "--since" not in out.split("rerun:")[-1]  # rerun hint stays since-free

    def test_since_exclusions_are_loud(self, manual_actions_stub, manual_imports_stub, capsys):
        manual_imports_stub.result = [
            _fill(order_id="csv:a:0", executed_at="2024-01-05T00:00:00+00:00"),
            _fill(order_id="csv:a:1", executed_at="2026-12-01T15:30:00+00:00"),
        ]
        cmd_backfill_manual(["--from-csv", "activity.csv", "--since", "2026-01-01"])
        out = capsys.readouterr().out
        assert "1 fill(s) before 2026-01-01 excluded" in out
        assert manual_actions_stub.backfill_calls[-1]["n"] == 1


# ---------------------------------------------------------------------------
# --include-probable (finding 4 operator escape hatch)
# ---------------------------------------------------------------------------


class TestIncludeProbable:
    def test_reclassifies_probable_bot_for_the_run(
        self, manual_actions_stub, manual_imports_stub, capsys
    ):
        manual_actions_stub.classification = "probable_bot"
        cmd_backfill_manual(["--from-csv", "activity.csv", "--include-probable"])
        call = manual_actions_stub.backfill_calls[-1]
        assert call["classifications"] == ["manual"]
        assert call["match_reasons"][0].startswith("--include-probable override; was: ")
        out = capsys.readouterr().out
        assert "treating 1 probable_bot fill(s) as manual" in out
        assert "--include-probable" in out.split("rerun:")[-1]  # preview/apply parity

    def test_without_flag_probable_bot_is_left_alone(
        self, manual_actions_stub, manual_imports_stub, capsys
    ):
        manual_actions_stub.classification = "probable_bot"
        cmd_backfill_manual(["--from-csv", "activity.csv"])
        call = manual_actions_stub.backfill_calls[-1]
        assert call["classifications"] == ["probable_bot"]
        out = capsys.readouterr().out
        assert "probable_bot: 1" in out
        assert "--include-probable" not in out.split("rerun:")[-1]


# ---------------------------------------------------------------------------
# Flag validation + dispatch
# ---------------------------------------------------------------------------


class TestFlagsAndDispatch:
    def test_bad_since_exits_nonzero(self, manual_actions_stub):
        with pytest.raises(SystemExit) as excinfo:
            cmd_backfill_manual(["--since", "01/01/2026"])
        assert excinfo.value.code == 2
        assert manual_actions_stub.scan_calls == []

    def test_broker_without_from_csv_exits_nonzero(self, manual_actions_stub):
        with pytest.raises(SystemExit) as excinfo:
            cmd_backfill_manual(["--broker", "fidelity"])
        assert excinfo.value.code == 2
        assert manual_actions_stub.scan_calls == []

    def test_help_exits_zero_without_running(self, manual_actions_stub, capsys):
        with pytest.raises(SystemExit) as excinfo:
            cmd_backfill_manual(["--help"])
        assert excinfo.value.code == 0
        assert "daily-investor backfill-manual" in capsys.readouterr().out
        assert manual_actions_stub.scan_calls == []

    def test_cli_main_dispatches_backfill_manual(self):
        with patch("cli.backfill_manual.cmd_backfill_manual") as mock_cmd:
            cli_main(["backfill-manual", "--since", "2026-01-01"])
        mock_cmd.assert_called_once_with(["--since", "2026-01-01"])
