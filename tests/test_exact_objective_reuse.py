"""The search may reuse deterministic evaluations, never evidence across searches."""

from types import SimpleNamespace

import numpy as np
import scipy.optimize

from tuning import robust_scan
from tuning.interaction_screen import _tune_subset


def test_exact_repeat_does_not_hide_failed_or_changed_vectors(monkeypatch):
    scans = []
    calls = []

    def evaluate(data, params, **kwargs):
        scans.append(params.tobytes())
        if len(scans) == 1:
            raise ValueError("failed window")
        return SimpleNamespace(overall_robust_score=0.125, failed_cells=0)

    def optimizer(fn, bounds, **kwargs):
        point = np.array([(lo + hi) / 2 for lo, hi in bounds])
        changed = point.copy()
        changed[-1] = np.nextafter(changed[-1], np.inf)
        calls.extend(fn(v) for v in (point, point.copy(), point, changed))
        return SimpleNamespace(x=point, fun=calls[-1])

    monkeypatch.setattr(robust_scan, "run_robust_scan", evaluate)
    monkeypatch.setattr(scipy.optimize, "differential_evolution", optimizer)
    for _ in range(2):
        _tune_subset(None, "active_quality_stack", [{}], "active_sleeve_compounding", 2, 2)
    assert calls == [1e6] + [-0.125] * 7
    assert len(scans) == 5  # one failure, then two distinct vectors per independent search
    assert scans[0] == scans[1] == scans[3]
    assert scans[1] != scans[2] == scans[4]
