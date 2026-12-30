"""
backtesting/cluster_tracker.py — Walk-forward cluster concentration tracking.

Fits PCA+KMeans independently at each rebalance date using ONLY data available
up to that date — no future leakage. Tracks how much of the active sleeve sits
in each factor cluster over the simulation period.

Usage in run_simulation():
    cluster_labels_by_day = precompute_cluster_labels(precomp, rebalance_days)
    # then inside the loop, call record_cluster_snapshot() at each rebalance day
    # after the loop, call build_cluster_result()
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)

_SKLEARN_AVAILABLE: bool | None = None


def _check_sklearn() -> bool:
    global _SKLEARN_AVAILABLE
    if _SKLEARN_AVAILABLE is None:
        try:
            import sklearn  # noqa: F401

            _SKLEARN_AVAILABLE = True
        except ImportError:
            _SKLEARN_AVAILABLE = False
    return _SKLEARN_AVAILABLE


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class ClusterSnapshot:
    day: int
    cluster_weights: dict[int, float]  # cluster_id -> fraction of active equity
    sector_weights: dict[str, float]  # sector -> fraction of active equity
    max_cluster_weight: float
    violation: bool  # exceeded config threshold
    n_held: int  # number of positions at this snapshot


@dataclass
class ClusterTrackingResult:
    snapshots: list[ClusterSnapshot] = field(default_factory=list)
    n_violation_days: int = 0
    avg_max_cluster_weight: float = 0.0
    worst_max_cluster_weight: float = 0.0
    cluster_timeline: np.ndarray | None = None  # (n_snapshots, n_clusters)
    n_clusters: int = 6

    def violation_days(self) -> list[int]:
        return [s.day for s in self.snapshots if s.violation]


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Memoization cache
# ---------------------------------------------------------------------------
# Cluster labels are a pure function of (precomp data, rebalance cadence,
# n_clusters). During parameter tuning, run_simulation() is called hundreds to
# thousands of times with the SAME precomp and rebalance days but different
# strategy params — none of which affect the labels. Refitting PCA+KMeans on
# every call dominates backtest runtime (~50% of a single sim). We memoize on a
# cheap content fingerprint so the fit happens once per (precomp, cadence) pair.
_LABEL_CACHE: dict[tuple, np.ndarray] = {}
_LABEL_CACHE_REFS: dict[tuple, object] = {}  # keep precomp alive so id() can't be reused
_LABEL_CACHE_MAXSIZE = 32
_window_labels = ContextVar("window_labels", default=None)


@contextmanager
def cluster_window(view, start, rows):
    """Share date-local fits only within slices of one immutable full panel."""
    token = _window_labels.set((view, start, rows))
    try:
        yield
    finally:
        _window_labels.reset(token)


def _precomp_fingerprint(precomp, rebalance_days: list[int], n_clusters: int) -> tuple:
    """Cheap, collision-safe key for the inputs precompute_cluster_labels reads.

    Uses object identity of precomp (kept alive via _LABEL_CACHE_REFS) plus the
    shapes/dtypes that would change if a structurally different precomp reused an
    id, plus the rebalance cadence and cluster count. We deliberately avoid
    hashing full arrays — id + shape is sufficient because precomp is immutable
    (a NamedTuple of read-only arrays) for its lifetime.
    """
    prices = precomp.prices
    return (
        id(precomp),
        prices.shape,
        int(prices.dtype.itemsize),
        prices[0, 0].tobytes() if prices.size else 0.0,
        prices[-1, -1].tobytes() if prices.size else 0.0,
        tuple(rebalance_days),
        int(n_clusters),
    )


def precompute_cluster_labels(
    precomp,
    rebalance_days: list[int],
    n_clusters: int = 6,
) -> np.ndarray:
    """Memoized wrapper over _compute_cluster_labels.

    Returns the same (n_rebalances, n_stocks) int32 array as the underlying
    compute, but caches by a content fingerprint so repeated calls during tuning
    (same precomp + cadence, different strategy params) reuse the fitted labels.
    """
    local = _window_labels.get()
    if local is not None and local[0] is precomp and len(rebalance_days):
        # Each fit reads just this session's eligible rows and daily features.
        # Different cadences/windows may thus safely share the same absolute date.
        _, start, rows = local
        keys = [(start + day, n_clusters) for day in rebalance_days]
        missing = [day for day, key in zip(rebalance_days, keys) if key not in rows]
        new = {}
        if missing:
            fitted = _compute_cluster_labels(precomp, missing, n_clusters)
            # Copy admitted rows so a partial hit never retains the whole matrix.
            limit = min(16384, (128 * 1024**2) // max(1, fitted[0].nbytes))
            for day, row in zip(missing, fitted, strict=True):
                key = (start + day, n_clusters)
                if len(rows) < limit:
                    rows[key] = row.copy()
                else:
                    new[key] = row
        return np.stack([rows[key] if key in rows else new[key] for key in keys])

    key = _precomp_fingerprint(precomp, rebalance_days, n_clusters)
    cached = _LABEL_CACHE.get(key)
    if cached is not None:
        return cached

    labels = _compute_cluster_labels(precomp, rebalance_days, n_clusters)

    if len(_LABEL_CACHE) >= _LABEL_CACHE_MAXSIZE:
        # FIFO eviction — drop the oldest entry to bound memory.
        oldest = next(iter(_LABEL_CACHE))
        _LABEL_CACHE.pop(oldest, None)
        _LABEL_CACHE_REFS.pop(oldest, None)
    _LABEL_CACHE[key] = labels
    _LABEL_CACHE_REFS[key] = precomp  # strong ref prevents id() reuse for a live key
    return labels


def _compute_cluster_labels(
    precomp,
    rebalance_days: list[int],
    n_clusters: int = 6,
) -> np.ndarray:
    """
    Fit PCA(2) + KMeans at each rebalance day using only data available at that day.
    Returns (n_rebalances, n_stocks) int32 array. Entries are -1 when unassigned.

    Feature columns used (any that are available):
      quality_scores_daily[d], income_scores_daily[d], rs_3m_daily[d], rs_6m_daily[d],
      vol_3m_daily[d], ret_3m_daily[d], ret_6m_daily[d]
    """
    if not _check_sklearn():
        logger.warning("scikit-learn not installed — cluster tracking disabled")
        n = len(recomp_symbols(precomp))
        return np.full((len(rebalance_days), n), -1, dtype=np.int32)

    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    n_stocks = precomp.prices.shape[1]
    result = np.full((len(rebalance_days), n_stocks), -1, dtype=np.int32)

    # Static scores describe today's snapshot, not a fallback for missing PIT history.
    features = (
        "quality_scores_daily",
        "income_scores_daily",
        "rs_3m_daily",
        "rs_6m_daily",
        "vol_3m_daily",
        "ret_3m_daily",
        "ret_6m_daily",
    )
    panels = [
        arr
        for name in features
        if (arr := getattr(precomp, name, None)) is not None and arr.shape == precomp.prices.shape
    ]
    tradeable = getattr(precomp, "tradeable_mask_daily", None)
    share_adv = getattr(precomp, "share_adv_mask_daily", None)
    excluded = getattr(precomp, "excluded_mask", None)

    for ri, day in enumerate(rebalance_days):
        try:
            if not panels or not 0 <= day < precomp.prices.shape[0]:
                continue
            px = precomp.prices[day]
            eligible = np.isfinite(px) & (px > 0)
            if tradeable is not None:
                eligible &= tradeable[day]
            # Preserve the investable fit universe even though PIT now scores thin names.
            if share_adv is not None:
                eligible &= share_adv[day]
            if excluded is not None:
                eligible &= ~excluded
            # Subset BEFORE imputation, scaling and fitting. Keep the original
            # indices so pre-IPO/delisted columns stay unassigned in cached rows.
            idx = np.flatnonzero(eligible)
            if idx.size < max(n_clusters, 5):
                continue
            X = np.column_stack([arr[day, idx] for arr in panels]).astype(np.float64)
            observed = np.isfinite(X).any(axis=1)
            idx, X = idx[observed], X[observed]
            if idx.size < max(n_clusters, 5):
                continue

            # Replace NaN / inf with column medians
            for j in range(X.shape[1]):
                col_j = X[:, j]
                mask = ~np.isfinite(col_j)
                if mask.all():
                    X[:, j] = 0.0
                elif mask.any():
                    X[mask, j] = float(np.nanmedian(col_j[~mask]))

            if not np.ptp(X, axis=0).any():
                continue

            scaler = StandardScaler()
            Xs = scaler.fit_transform(X)

            n_comp = min(2, X.shape[1])
            pca = PCA(n_components=n_comp, random_state=42)
            Xp = pca.fit_transform(Xs)

            km = KMeans(n_clusters=n_clusters, n_init=3, random_state=42)
            km.fit(Xp)
            result[ri, idx] = km.labels_
        except Exception as exc:
            logger.debug("Cluster fit failed at day %d: %s", day, exc)

    return result


def recomp_symbols(precomp) -> list[str]:
    return precomp.symbols


def record_cluster_snapshot(
    day: int,
    stock_shares: np.ndarray,
    prices: np.ndarray,
    cluster_labels: np.ndarray,
    sector_labels: list[str],
    max_cluster_weight_threshold: float = 0.35,
    max_sector_weight_threshold: float = 0.40,
) -> ClusterSnapshot:
    """
    Compute equity-weighted cluster/sector weights for the current held positions.
    Called once per rebalance day from within run_simulation().
    """
    held = stock_shares > 0
    n_held = int(held.sum())

    if n_held == 0:
        return ClusterSnapshot(
            day=day,
            cluster_weights={},
            sector_weights={},
            max_cluster_weight=0.0,
            violation=False,
            n_held=0,
        )

    equity = stock_shares * prices
    equity = np.where(np.isfinite(equity), equity, 0.0)
    total_active = float(equity[held].sum())
    if total_active <= 0:
        total_active = 1.0

    # Cluster weights
    cluster_eq: dict[int, float] = {}
    for i in np.where(held)[0]:
        cid = (
            int(cluster_labels[i]) if cluster_labels is not None and i < len(cluster_labels) else -1
        )
        if cid >= 0:
            cluster_eq[cid] = cluster_eq.get(cid, 0.0) + float(equity[i])
    cluster_weights = {cid: v / total_active for cid, v in cluster_eq.items()}

    # Sector weights
    sector_eq: dict[str, float] = {}
    for i in np.where(held)[0]:
        sec = sector_labels[i] if i < len(sector_labels) else "Unknown"
        sector_eq[sec] = sector_eq.get(sec, 0.0) + float(equity[i])
    sector_weights = {s: v / total_active for s, v in sector_eq.items()}

    max_cw = max(cluster_weights.values(), default=0.0)
    violation = max_cw > max_cluster_weight_threshold

    return ClusterSnapshot(
        day=day,
        cluster_weights=cluster_weights,
        sector_weights=sector_weights,
        max_cluster_weight=max_cw,
        violation=violation,
        n_held=n_held,
    )


def build_cluster_result(
    snapshots: list[ClusterSnapshot],
    n_clusters: int = 6,
) -> ClusterTrackingResult:
    """Aggregate per-snapshot data into a summary ClusterTrackingResult."""
    if not snapshots:
        return ClusterTrackingResult(n_clusters=n_clusters)

    n_violations = sum(1 for s in snapshots if s.violation)
    max_weights = [s.max_cluster_weight for s in snapshots]
    avg_max = float(np.mean(max_weights))
    worst_max = float(np.max(max_weights))

    # Build timeline matrix (n_snapshots, n_clusters)
    timeline = np.zeros((len(snapshots), n_clusters), dtype=np.float64)
    for ri, snap in enumerate(snapshots):
        for cid, w in snap.cluster_weights.items():
            if 0 <= cid < n_clusters:
                timeline[ri, cid] = w

    return ClusterTrackingResult(
        snapshots=snapshots,
        n_violation_days=n_violations,
        avg_max_cluster_weight=avg_max,
        worst_max_cluster_weight=worst_max,
        cluster_timeline=timeline,
        n_clusters=n_clusters,
    )
