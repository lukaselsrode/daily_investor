"""core/ratelimit.py — one request budget per external host. No project imports.

The refresh pipeline now runs several stages at once, and three of them
(fundamentals/quotes, market structure, news) talk to api.robinhood.com. Each was
only ever proven on its own: 250 batch calls in 18s (~14/s) for fundamentals +
quotes, three calls per symbol at 0.235s (~13/s) for market structure, ~4/s for
news (run logs, 2026-11/12). Fanning them out independently would multiply those
rates; a shared bucket keeps the combined rate at what one stage has been seen to
sustain, however many threads ask.

    from core.ratelimit import robinhood_limiter
    robinhood_limiter().acquire()   # before every HTTP request to api.robinhood.com
"""

from __future__ import annotations

import os
import threading
import time

# The highest rate a single stage has sustained against api.robinhood.com.
DEFAULT_ROBINHOOD_RPS = 12.0


class RateLimiter:
    """Thread-safe token bucket: ``rate`` requests per second, bursts up to ``burst``.

    A rate <= 0 disables the limit (acquire returns at once)."""

    def __init__(self, rate: float, burst: float | None = None) -> None:
        self.rate = float(rate)
        self.burst = float(burst) if burst is not None else max(1.0, self.rate)
        self._tokens = self.burst
        self._stamp = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        """Block until one request may be sent."""
        if self.rate <= 0:
            return
        while True:
            with self._lock:
                now = time.monotonic()
                self._tokens = min(self.burst, self._tokens + (now - self._stamp) * self.rate)
                self._stamp = now
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return
                wait = (1.0 - self._tokens) / self.rate
            time.sleep(wait)


_robinhood: RateLimiter | None = None
_robinhood_lock = threading.Lock()


def robinhood_limiter() -> RateLimiter:
    """The process-wide budget for api.robinhood.com (ROBINHOOD_MAX_RPS overrides
    the rate; 0 removes the limit)."""
    global _robinhood
    with _robinhood_lock:
        if _robinhood is None:
            raw = os.getenv("ROBINHOOD_MAX_RPS", "").strip()
            try:
                rate = float(raw) if raw else DEFAULT_ROBINHOOD_RPS
            except ValueError:
                rate = DEFAULT_ROBINHOOD_RPS
            _robinhood = RateLimiter(rate)
        return _robinhood
