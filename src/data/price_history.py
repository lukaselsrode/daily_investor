"""Bounded, adjusted Yahoo histories. The fresh SPY bar anchors each run."""

import datetime as dt
import os
import tempfile
import time
from urllib.parse import quote

import numpy as np
import pandas as pd

from data import freshness as pc


def _file(sym):
    return pc.ROOT / "closes" / (quote(sym, safe="") + ".parquet")


def _valid(s):
    return (
        isinstance(s, pd.Series)
        and not s.empty
        and isinstance(s.index, pd.DatetimeIndex)
        and s.index.is_unique
        and s.index.is_monotonic_increasing
        and not s.index.hasnans
        and s.index.tz is None
        and pd.api.types.is_numeric_dtype(s.dtype)
        and np.isfinite(s).all()
        and (s > 0).all()
    )


def invalidate(sym):
    try:
        _file(sym).unlink(missing_ok=True)
    except OSError:
        pass


def _save(sym, s):
    path = _file(sym)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as fh:
        tmp = fh.name
    try:
        s.tail(230).to_frame(name=sym).to_parquet(tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _join(old, tail):
    if not _valid(tail):
        return None
    common = old.index.intersection(tail.index)
    if len(common) < 3 or not old.index[old.index >= tail.index[0]].isin(common).all():
        return None
    # A split or dividend changes the adjusted history before the overlap too.
    if not np.allclose(old.loc[common], tail.loc[common], rtol=1e-6, atol=1e-8):
        return None
    return pd.concat([old[old.index < tail.index[0]], tail]).tail(230)


def closes(cache, batch, reference, download, threaded):
    start = time.monotonic()
    now = dt.datetime.fromtimestamp(pc.now(), pc.ET)
    cutoff = now.replace(hour=17, minute=0, second=0, microsecond=0)
    completed = reference and (
        reference < now.date() or (reference == now.date() and now >= cutoff)
    )
    result, partial, full = {}, {}, []
    for sym in batch:
        path = _file(sym)
        age = None
        if not cache.force and reference and path.exists():
            try:
                age = pc.now() - path.stat().st_mtime
                old = pd.read_parquet(path, columns=[sym])[sym]
                if _valid(old) and 0 <= age < 7 * 86400:
                    gap = (reference - old.index[-1].date()).days
                    # Yahoo can publish today's settled symbol before the SPY bar.
                    # A lagging benchmark must not trigger a full download of that close.
                    ahead = gap < 0 and old.index[-1].date() == now.date() and now >= cutoff
                    if (gap == 0 and completed) or ahead:
                        cache.note("Yahoo prices", age, hit=1, avoided=1)
                        result[sym] = old
                        continue
                    if 0 <= gap <= 30 and len(old) >= 10:
                        partial[sym] = old
            except Exception:
                cache.note("Yahoo prices", invalid=1)
        cache.note("Yahoo prices", age, miss=1, expired=int(age is not None))
        if sym not in partial:
            full.append(sym)
    if partial:
        since = min(s.index[-10].date() for s in partial.values())
        try:
            tails = download(list(partial), threaded=threaded, start=since)
        except Exception:
            tails = {}
        for sym, old in partial.items():
            merged = _join(old, tails.get(sym))
            if merged is None or merged.index[-1].date() < reference:
                full.append(sym)
                cache.note("Yahoo prices", rebuild=1)
            else:
                result[sym] = merged
                cache.note("Yahoo prices", incremental=1)
    if full:
        cache.note("Yahoo prices", full=len(full))
        try:
            result.update(download(full, threaded=threaded))
        except Exception:
            if not result:
                raise
    for sym in list(result):
        s = result[sym]
        if not _valid(s) or s.index[-1].date() > now.date():
            result.pop(sym)
            cache.note("Yahoo prices", invalid=1)
            continue
        if sym not in partial and sym not in full:
            continue
        cache.note("Yahoo prices", refreshed=1)
        # Never persist a partial intraday bar as a completed close.
        last = s.index[-1].date()
        if reference and (last == reference or (reference < last == now.date() and now >= cutoff)):
            # Decide settlement from the symbol's own date, not the benchmark's.
            closed = s if last < now.date() or now >= cutoff else s.iloc[:-1]
            if closed.empty:
                continue
            try:
                _save(sym, closed)
            except Exception:
                cache.note("Yahoo prices", failed=1)
    cache.note("Yahoo prices", seconds=time.monotonic() - start, failed=len(batch) - len(result))
    cache.report("Yahoo prices")
    return result
