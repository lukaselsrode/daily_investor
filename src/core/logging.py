"""
core/logging.py — Centralized logging configuration.

All modules call get_logger(__name__) to get their logger.
configure_logging() is called once at startup from cli/main.py.
"""

from __future__ import annotations

import logging
import os
import re
import sys
from typing import Literal

# yfinance logs download failures for delisted/bad tickers at ERROR level, e.g.:
#   ['ITT']: AttributeError("'Response' object has no attribute 'get'")
# Our code handles missing symbols via per-symbol None checks, so these are noise.
_YF_FAIL_RE = re.compile(r"^\[")
_yf_logger = logging.getLogger("yfinance")
_yf_logger.addFilter(
    type(
        "_YfDownloadFailFilter",
        (logging.Filter,),
        {
            "filter": staticmethod(
                lambda r: (
                    not (r.levelno >= logging.ERROR and bool(_YF_FAIL_RE.match(r.getMessage())))
                )
            )
        },
    )()
)

_LOG_FILE = "investment_bot.log"
_FMT = "%(asctime)s [%(levelname)s] %(name)s — %(message)s"
_DATE_FMT = "%Y-%m-%d %H:%M:%S"


def configure_logging(
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO",
    log_file: str | None = _LOG_FILE,
    json_mode: bool = False,
) -> None:
    """
    Configure root logger once at startup.

    json_mode: emit JSON lines instead of human-readable text.
    Set DAILY_INVESTOR_LOG_LEVEL env var to override level at runtime.
    """
    # DAILY_INVESTOR_LOG_FILE redirects the file handler (the test suite points it
    # at os.devnull so it cannot write into the production log).
    log_file = os.environ.get("DAILY_INVESTOR_LOG_FILE", log_file)
    env_level = os.environ.get("DAILY_INVESTOR_LOG_LEVEL", level).upper()
    numeric_level = getattr(logging, env_level, logging.INFO)

    # On an interactive terminal the console gets compact coloured records that
    # share one rich console with the progress bars (core.progress), so log lines
    # scroll above a live bar instead of tearing it. Pipes, cron, JSON mode and
    # DAILY_INVESTOR_PLAIN=1 keep the plain stream handler. The FILE handler always
    # keeps the full timestamped format — the log on disk is unchanged.
    console_handler: logging.Handler | None = None
    if not json_mode:
        from core.progress import make_console_log_handler

        console_handler = make_console_log_handler()

    file_formatter: logging.Formatter = (
        _JsonFormatter() if json_mode else logging.Formatter(_FMT, datefmt=_DATE_FMT)
    )
    handlers: list[logging.Handler] = []
    if console_handler is not None:
        handlers.append(console_handler)
    else:
        stream = logging.StreamHandler(sys.stdout)
        stream.setFormatter(file_formatter)
        handlers.append(stream)
    if log_file:
        fh = logging.FileHandler(log_file)
        fh.setFormatter(file_formatter)
        handlers.append(fh)

    logging.basicConfig(level=numeric_level, handlers=handlers, force=True)


def get_logger(name: str) -> logging.Logger:
    """Return a module-level logger. Use as: logger = get_logger(__name__)"""
    return logging.getLogger(name)


class _JsonFormatter(logging.Formatter):
    """Minimal JSON-lines formatter for structured log ingestion."""

    def format(self, record: logging.LogRecord) -> str:
        import json

        payload: dict = {
            "ts": self.formatTime(record, self.datefmt or _DATE_FMT),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload)
