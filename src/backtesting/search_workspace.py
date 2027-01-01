"""Bounded, search-local reuse for deterministic ranks and raw momentum."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps

import numpy as np


@dataclass(kw_only=True)
class SimulationCounts:
    requested: int = 0
    sims: int = 0
    hits: int = 0


simulation_counts: ContextVar[SimulationCounts | None] = ContextVar("simulation_counts", default=None)


@contextmanager
def count_simulations(counts: SimulationCounts):
    token = simulation_counts.set(counts)
    try:
        yield
    finally:
        simulation_counts.reset(token)


# Store both exact input bytes and output. Cap payload and entry count/pool;
# stop admitting rather than cycling the cache on long multi-window scans.
_LIMIT = 128 * 1024**2
_pool = ContextVar("rank_pool", default=None)
_MOMENTUM_LIMIT = 128 * 1024**2
_MOMENTUM_ENTRIES = 4096


@dataclass
class _MomentumPool:
    entries: dict[tuple, tuple[bytes, np.dtype]] = field(default_factory=dict)
    nbytes: int = 0

    def score(self, rows: tuple, compute, *args) -> np.ndarray:
        """Snapshot only the day's consumed rows, never pin a window or trust its identity."""
        key = tuple(None if x is None else (x.dtype, x.shape, x.tobytes()) for x in rows)
        cached = self.entries.get(key)
        if cached is None:
            result = compute(*args)
            size = result.nbytes + sum(x.nbytes for x in rows if x is not None)
            if self.nbytes + size > _MOMENTUM_LIMIT or len(self.entries) >= _MOMENTUM_ENTRIES:
                return result
            cached = result.tobytes(), result.dtype
            self.entries[key] = cached
            self.nbytes += size
        # Fresh array metadata over immutable bytes: neither setflags nor a
        # caller changing its own view's shape can corrupt another simulation.
        return np.frombuffer(cached[0], dtype=cached[1])


# Classifier inputs -> (type, confidence bucket). Some 200 bytes an entry.
TYPE_POOL_ENTRIES = 200_000
type_pool: ContextVar[dict | None] = ContextVar("type_pool", default=None)
momentum_pool: ContextVar[_MomentumPool | None] = ContextVar("momentum_pool", default=None)


@contextmanager
def reuse_ranks():
    """A search owns its pools. Nested searches can share the same exact inputs."""
    if _pool.get() is not None:
        yield
        return
    token = _pool.set({})
    momentum_token = momentum_pool.set(_MomentumPool())
    type_token = type_pool.set({})
    try:
        yield
    finally:
        type_pool.reset(type_token)
        momentum_pool.reset(momentum_token)
        _pool.reset(token)


def memoize_rank(fn):
    @wraps(fn)
    def rank(x):
        pool = _pool.get()
        if pool is None:
            return fn(x)
        key = (x.dtype, x.shape, x.tobytes())
        if key in pool:
            return pool[key]
        result = fn(x)
        size = pool.get(None, 0) + x.nbytes + result.nbytes
        if size <= _LIMIT and len(pool) < 16384:
            result.flags.writeable = False
            pool[key] = result
            pool[None] = size
        return result

    return rank
