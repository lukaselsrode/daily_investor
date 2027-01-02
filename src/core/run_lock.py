"""At most one live run at a time, from the dashboard, a terminal or a schedule.

The lock is a kernel lock on an open file. It ends with the process that holds it, so a crashed
or killed run leaves nothing to clean up.
"""

from __future__ import annotations

import datetime
import fcntl
import functools
import json
import logging
import os
import time

from core import progress
from core.paths import DATA_DIRECTORY

logger = logging.getLogger("investment_bot")

_LOCK_FILE = os.path.join(DATA_DIRECTORY, "live_run.lock")


# A page that looks whether a run is going holds the lock for an instant. That must not turn a run
# away, so a start keeps trying for this long.
_WAIT_S = 5.0
_PAUSE_S = 0.25


class Refused(str):
    """Returned instead of running: the reason why this run was not started."""


def live_run_active() -> bool:
    """Whether another process, or another part of this one, holds the lock."""
    try:
        with open(_LOCK_FILE) as fh:
            fcntl.flock(fh, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except FileNotFoundError:
        return False
    except BlockingIOError:
        return True
    return False


def holder() -> str:
    """Words about the run that holds the lock, from what it wrote into the file."""
    try:
        with open(_LOCK_FILE) as fh:
            row = json.load(fh)
        who = f"running since {row['since']}, process {int(row['pid'])}"
    except (OSError, ValueError, KeyError, TypeError):
        who = "start time and process not known"
    return f"{who}; it may be waiting at a question in its terminal"


def _take(fh) -> bool:
    deadline = time.monotonic() + _WAIT_S
    while True:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            if time.monotonic() >= deadline:
                return False
            time.sleep(_PAUSE_S)


def one_live_run(run):
    """Decorator: refuse to start while another live run is going."""

    @functools.wraps(run)
    def guarded(*args, **kwargs):
        with open(_LOCK_FILE, "a") as fh:
            if not _take(fh):
                reason = f"Another live run is in progress; this one was not started ({holder()})"
                logger.error(reason)
                progress.observe("outcome", status="FAILED", reason=reason)
                return Refused(reason)
            fh.truncate(0)
            json.dump(
                {"pid": os.getpid(), "since": f"{datetime.datetime.now():%Y-%m-%d %H:%M}"}, fh
            )
            fh.flush()
            return run(*args, **kwargs)

    return guarded
