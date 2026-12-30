"""Display contracts only. No providers, configuration writes or live orders."""

import subprocess
from pathlib import Path

import pandas as pd

from cli import commands
from reporting import run_review

ROOT = Path(__file__).resolve().parents[1]


def test_help_fits_a_terminal_and_explains_live_risk():
    text = subprocess.check_output(["make", "help"], text=True, cwd=ROOT)
    assert max(map(len, text.splitlines())) <= 80
    assert "real orders" in text and "deposits" in text and "RESEARCH_ONLY=1" in text


def test_preset_names_and_full_descriptions_survive_wrapping(capsys):
    from tuning.presets import list_presets

    commands.cmd_list_presets()
    text = capsys.readouterr().out
    assert max(map(len, text.splitlines())) <= 80
    for name, desc in list_presets():
        assert name in text and " ".join(desc.split()) in " ".join(text.split())


def test_dashboard_and_saved_review_use_human_ages_without_mutating_data():
    row = {"source": "FMP cash-flow-statement", "median_h": 120, "oldest_h": 4968, "seconds": 3700}
    lines = list(run_review.freshness_lines({"freshness": [row]}))
    text = "\n".join(lines)
    assert "5 days" in text and "207 days" in text and "1 hr 1 min" in text
    assert max(map(len, lines)) <= 80
    assert row["oldest_h"] == 4968 and row["seconds"] == 3700


def test_quick_report_is_not_a_debug_dump(monkeypatch, capsys):
    from backtesting.engine import BacktestEngine
    from tests.test_cli import _bt_result

    monkeypatch.setattr(BacktestEngine, "run", lambda *a, **kw: _bt_result())
    commands.cmd_report()
    text = capsys.readouterr().out
    assert "BacktestResult(" not in text and "20.00%" in text
    assert "Training" in text and "drawdown" in text and "make stability" in text


def test_factor_report_labels_and_units(capsys):
    from cli.diagnostics import print_ic

    print_ic(pd.DataFrame())
    assert "snapshot" in capsys.readouterr().out
    frame = pd.DataFrame(
        [
            dict(
                factor="value_metric",
                horizon_days=20,
                mean_ic=0.052,
                icir=0.4,
                hit_rate=0.625,
                t_stat=2.3,
                n_periods=8,
                cumulative_ic=0.416,
            )
        ]
    )
    print_ic(frame)
    text = capsys.readouterr().out
    assert "Composite" in text and "62.5%" in text and "+0.0520" in text
    assert max(map(len, text.splitlines())) <= 80
    assert frame.at[0, "hit_rate"] == 0.625


def test_regime_missing_prices_and_snapshot_backfill(monkeypatch, capsys):
    from types import SimpleNamespace

    from cli import diagnostics
    from strategy import snapshots
    from strategy.regimes import RegimeDetector

    state = SimpleNamespace(
        regime="neutral", confidence=0.2, vix=None, spy_vs_200dma_pct=None, notes=["Missing inputs"]
    )
    monkeypatch.setattr(RegimeDetector, "detect", lambda self: state)
    diagnostics.regime()
    text = capsys.readouterr().out
    assert text.count("unavailable") == 2 and "Missing inputs" in text
    monkeypatch.setattr(snapshots, "backfill_from_csvs", lambda: 1234)
    diagnostics.snapshot_backfill()
    assert "1,234" in capsys.readouterr().out


def test_incomplete_scan_does_not_print_penalty_as_performance(capsys):
    commands._print_validation(
        {
            "scan_error": "no valid windows",
            "verdict": "INCONCLUSIVE",
            "robust_score": -1e6,
            "oos_passed": False,
            "confirmed": False,
        },
        False,
    )
    text = capsys.readouterr().out
    assert "VERDICT: INCONCLUSIVE" in text and "no valid windows" in text
    assert "1000000" not in text and "Current settings" in text


def test_validation_display_shows_units_and_preserves_source_table(capsys):
    frame = pd.DataFrame(
        [
            {
                "horizon (days)": 30,
                "median excess": 0.025,
                "median Sharpe": 1.1,
                "% beating": 0.75,
                "worst-decile DD": -0.23,
                "robust score": 0.82,
            }
        ]
    )
    commands._print_validation(
        {
            "confirmed": True,
            "verdict": "PASS",
            "oos_passed": True,
            "robust_score": 0.82,
            "overfit_score": 0.19,
            "horizon_df": frame,
        },
        True,
    )
    text = capsys.readouterr().out
    assert "75.0%" in text and "-23.0%" in text and "2.5%" in text
    assert "VERDICT: PASS" in text
    assert frame.at[0, "% beating"] == 0.75


def test_research_verdict_labels_which_excess_it_reports(capsys):
    from types import SimpleNamespace

    report = SimpleNamespace(
        train_result=SimpleNamespace(active_excess_return=-0.03),
        validation_result=SimpleNamespace(active_excess_return=None, total_return=0.09, benchmark_twr=0.05),
    )
    commands._print_validation(
        dict(verdict="PASS", report=report, robust_score=0.1, overfit_score=0, oos_passed=True), True
    )
    text = capsys.readouterr().out
    assert "VERDICT: PASS (research only)" in text
    assert "train: active excess-vs-SPY -3.00 pp" in text
    assert "val: portfolio excess-vs-SPY +4.00 pp" in text


def test_refresh_runtime_compares_like_units():
    report = dict(
        seconds=7210,
        stages=[],
        baseline={"Total": {"previous": 120, "median": None}},
        overlap_seconds=15,
        health=[],
        funnel=[],
    )
    text = "\n".join(run_review.runtime_lines(report))
    assert "2 hr" in text and "2 min" in text and "15.0 sec" in text
    assert "—" in text and "7210" not in text


def test_brief_presets_use_one_line_each(capsys):
    from cli.main import main
    from tuning.presets import list_presets

    main(["list-presets", "--brief"])
    lines = capsys.readouterr().out.splitlines()
    assert max(map(len, lines)) <= 80
    names = [name for name, _ in list_presets()]
    assert [line.split()[0] for line in lines if line.startswith("  ")] == names


def test_sizing_comparison_keeps_returns_distinct_from_scores(capsys):
    from scripts.regime_sizing_random_window import _print_grid

    row = dict(
        variant="current",
        n_windows=3,
        window_days=45,
        index_pct=0.77,
        active_pct=0.23,
        max_buys=4,
        median_strategy_return=0.025,
        median_benchmark_return=0.02,
        median_excess=0.005,
        pct_beating=2 / 3,
        median_drawdown=-0.045,
        median_sharpe=1.3,
        robust_score=0.25,
    )
    frame = pd.DataFrame([row])
    _print_grid(frame)
    text = capsys.readouterr().out
    assert "66.7%" in text and "+0.50%" in text and "+0.2500" in text
    assert frame.to_dict("records") == [row]
