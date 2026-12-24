"""data/background.py — run one fetch beside the main pipeline thread.

The refresh pipeline is a chain, but a few links do not wait on each other
(market structure only needs the symbol list; the FMP cache reads only need the
symbols and the date). BackgroundTask runs such a link on its own thread and
hands back its result — or its exception — at the point the serial code would
have produced it, so the caller's failure handling does not change.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from typing import Generic, TypeVar

T = TypeVar("T")

# Long enough to be free, short enough that a KeyboardInterrupt injected into the
# waiting thread (the dashboard's abort) is acted on at once: an exception set on
# a thread blocked in an untimed wait is only seen when that wait returns.
_POLL_SECONDS = 0.2


def serial_mode() -> bool:
    """DAILY_INVESTOR_SERIAL=1 runs every stage one after another, as before."""
    return os.getenv("DAILY_INVESTOR_SERIAL", "").strip().lower() in ("1", "true", "yes")


class BackgroundTask(Generic[T]):
    """``fn()`` on a daemon thread; ``result()`` returns its value or re-raises.

    Daemon on purpose: when the run is aborted the pipeline thread unwinds without
    waiting, and a worker still inside a network call must not keep the process
    alive. Anything such a worker writes has to be written atomically.
    """

    def __init__(self, fn: Callable[[], T], name: str) -> None:
        from contextvars import copy_context

        ctx = copy_context()
        self._fn = lambda: ctx.run(fn)
        self._finished = threading.Event()
        self._value: T | None = None
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            self._value = self._fn()
        except BaseException as exc:
            self._error = exc
        finally:
            self._finished.set()

    def wait(self) -> None:
        """Block until the task is over, whatever its outcome."""
        while not self._finished.wait(_POLL_SECONDS):
            pass

    def result(self) -> T:
        self.wait()
        if self._error is not None:
            raise self._error
        return self._value  # type: ignore[return-value]  # set whenever _error is None
