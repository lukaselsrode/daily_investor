"""D14b — the stability scan must not report on the windows that happened to survive."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

import reporting
from tests.test_backtest_fixes import _make_precomp
from tuning import stability
from tuning.constants import _current_params

WINDOWS = [60, 80]
_RESULT = NS(
    total_return=0.0, sharpe=0.0, calmar=0.0, max_drawdown=0.0, trades_made=0, turnover_estimate=0.0
)


def _boom(*a, **kw):
    raise RuntimeError("no finite VIX")


@pytest.fixture
def scan(monkeypatch, tmp_path):
    written = []
    report = NS(validation_result=_RESULT, validation_benchmark_return=0.0, train_result=_RESULT)
    monkeypatch.setattr(stability, "load_and_precompute", lambda n, **kw: _make_precomp(n, 4))
    monkeypatch.setattr(stability, "_run_single", lambda *a, **kw: (_current_params(), _RESULT))
    monkeypatch.setattr(stability, "run_backtest_report", lambda *a, **kw: report)
    monkeypatch.setattr(stability, "validate_tuned_params", lambda *a, **kw: (True, []))
    monkeypatch.setattr(
        reporting, "generate_all_reports", lambda *a: written.append(a) or {"csv": "x"})
    return NS(
        run=lambda **kw: stability.StabilityAnalyzer().scan(
            windows=WINDOWS, output_dir=str(tmp_path), **kw),
        written=written)


def _break(monkeypatch, step):
    if step == "load":  # only the longer horizon, as when VIX starts late
        monkeypatch.setattr(
            stability, "load_and_precompute",
            lambda n, **kw: _boom() if n == 80 else _make_precomp(n, 4))
    elif step == "optimize":  # one objective of one window
        monkeypatch.setattr(
            stability, "_run_single",
            lambda pc, obj, *a: _boom() if obj == "calmar" and len(pc.prices) > 50
            else (_current_params(), _RESULT))
    else:
        keep = stability.run_backtest_report
        monkeypatch.setattr(
            stability, "run_backtest_report",
            lambda pc, *a, **kw: _boom() if len(pc.prices) == 80 else keep(pc))


STEPS = pytest.mark.parametrize("step", ["load", "optimize", "report"])


@STEPS
def test_a_failed_window_raises_by_default(scan, monkeypatch, step):
    _break(monkeypatch, step)
    with pytest.raises(RuntimeError, match=r"80d window failed .*no finite VIX"):
        scan.run()
    assert not scan.written


@STEPS
def test_exploration_counts_failures_and_gives_no_verdict(scan, monkeypatch, step, capsys):
    _break(monkeypatch, step)
    report = scan.run(on_window_error="skip")
    assert report.n_windows == 1 and list(report.failed_windows) == [80]
    assert report.stability_df.empty and not scan.written and not report.output_paths
    assert "1 of 2 windows failed" in report.summary()
    out = capsys.readouterr().out
    assert "1 of 2 requested windows failed: 80d" in out
    assert "scan complete" not in out and "within stability budget" not in out


def test_a_complete_scan_still_reports(scan, capsys):
    report = scan.run()
    assert report.n_windows == 2 and not report.failed_windows
    assert not report.stability_df.empty and len(scan.written) == 1
    assert "2 of 2 requested windows" in capsys.readouterr().out


def test_unknown_switch_is_refused(scan):
    with pytest.raises(ValueError, match="on_window_error"):
        scan.run(on_window_error="ignore")


def test_settings_are_averaged_over_every_objective(scan, monkeypatch):
    base = _current_params()
    monkeypatch.setattr(
        stability, "_run_single",
        lambda pc, obj, *a: (base + (1.0 if obj == "calmar" else 0.0), _RESULT))
    for window in scan.run().window_results:
        assert np.allclose(window["params_avg"], base + 0.5)
