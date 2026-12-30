"""Bounded, search-local reuse for deterministic cross-sectional ranks."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

# Store both exact input bytes and output. Cap payload and entry count/pool;
# stop admitting rather than cycling the cache on long multi-window scans.
_LIMIT = 128 * 1024**2
_pool = ContextVar("rank_pool", default=None)


@contextmanager
def reuse_ranks():
    """A search owns its pool. Nested searches can share the same exact inputs."""
    if _pool.get() is not None:
        yield
        return
    token = _pool.set({})
    try:
        yield
    finally:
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
