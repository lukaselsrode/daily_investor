"""Performance changes must not change what the search evaluates."""

from types import SimpleNamespace

import numpy as np

from tuning import objective, telemetry


def test_shared_proposals_recompute_metric_and_respect_scope(monkeypatch):
    calls = []

    def run(panel, vector, capital, **kw):
        calls.append(kw["oc_enabled_override"])
        return SimpleNamespace(
            total_return=0.1,
            sharpe=1.5,
            calmar=2.5,
            trades_made=60,
            average_positions=7,
            turnover_estimate=0.1,
        )

    monkeypatch.setattr(objective, "run_simulation", run)
    data = object()
    cache = {}
    a, b = [
        objective.make_objective(data, metric, training_cache=cache, oc_enabled_override=True)
        for metric in ("sharpe", "calmar")
    ]
    x = np.array([0.1])
    assert a(x) - b(x.copy()) == 1.0
    assert calls == [True]
    b(np.nextafter(x, 1.0))
    objective.make_objective(data, training_cache=cache, oc_enabled_override=False)(x)
    assert calls == [True, True, False]


def test_eval_rate_freezes_at_finish(monkeypatch):
    study = telemetry.Study()
    monkeypatch.setattr(telemetry, "current", lambda: study)
    with telemetry.track_search(lambda x: 1.0, "test", None, [(0, 1)], 2, 5) as fn:
        search = study.searches[0]
        monkeypatch.setattr(telemetry.time, "monotonic", lambda: search.started + 2)
        fn(None)
        assert study.live()["rate"] == 0.5
    monkeypatch.setattr(telemetry.time, "monotonic", lambda: search.started + 10)
    assert search.rate == 0.5


def test_window_fit_memo_uses_absolute_session_and_cluster_count(monkeypatch):
    from backtesting import cluster_tracker as ct

    calls = []

    def fit(pc, days, n):
        calls.extend((d, n) for d in days)
        return pc.prices[days].astype(np.int32)

    monkeypatch.setattr(ct, "_compute_cluster_labels", fit)
    prices = np.arange(50).reshape(50, 1)
    cache = {}
    for i in list(range(40)) * 2:
        view = SimpleNamespace(prices=prices[i : i + 10])
        with ct.cluster_window(view, i, cache):
            result = ct.precompute_cluster_labels(view, [0, 5])
            np.testing.assert_equal(result, prices[[i, i + 5]])
            result[:] = -5
    assert len(calls) == 45
    with ct.cluster_window(view, i, cache):
        ct.precompute_cluster_labels(view, [0, 5], 8)
    assert len(calls) == 47
    with ct.cluster_window(view, i, {}):
        ct.precompute_cluster_labels(view, [0, 5])
    assert len(calls) == 49
